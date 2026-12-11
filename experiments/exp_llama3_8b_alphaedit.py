"""Headline SOTA Benchmark: Direct-Key-DREGA + Official AlphaEdit / ENCORE on Llama-3-8B.

Tests upstream training-time complementarity at standard 8B / 2,000-edit SOTA scale:
- Model: ``meta-llama/Meta-Llama-3-8B`` (if ``HF_TOKEN`` set) or ungated exact weights
  mirror ``unsloth/llama-3-8b`` (32L, hidden=4096, inter=14336, ``prepend_bos=True``).
- Exact AlphaEdit layer alignment:
    * ``edit_layers = (4, 5, 6, 7, 8)``
    * ``key_layers = (4, 5, 6, 7, 8)`` (SwiGLU ``mlp.down_proj`` inputs, dim 14336)
    * ``drega_layers = (5, 6, 7, 8)`` with ``16 x 256D`` exact-orthogonal Direct DREGA
    * ``trainable_layers = (2, 3, 4, 5, 6, 7, 8, 9)`` (~1.75B params; ``embed_tokens``,
      ``layers[0,1]``, ``layers[10..31]``, ``norm``, ``lm_head`` frozen -> ~3.5 GB SSD slices!)
- Strictly paired zero-leakage adaptation (450 steps, ``lr=2e-5``, cosine decay,
  ``BF16MasterAdamW`` with exact 32-bit master weights, SHA-256 identical LM batches on
  50% WikiText-2 + 50% strictly disjoint CF-train subject-position pairs — ZERO CF-eval
  and ZERO ZsRE subjects seen!) across:
    1. ``pretrained_base``
    2. ``vanilla_ft``
    3. ``contrastive_drega_ft`` (all DREGA hooks removed -> 100% standard LlamaForCausalLM)
- Benchmarks per arm:
    1. Subject-position SwiGLU key geometry (``Edit SIR_nb``, ``Edit SIR_sv``, rank) & WT2 PPL parity.
    2. **2,000 sequential CounterFact edits** (20 batches x 100 edits, no reset) with exact
       AlphaEdit (and optional ENCORE) closed-form null-space solver, evaluated at
       ``@500, @1000, @1500, @2000`` on Efficacy, Generalization, Specificity, Neighborhood KL,
       Wave-1..4 retention, WT2 PPL / ``ΔPPL``, Fluency ``GE``, and cumulative ``||ΔW||_F``.
    3. **1,000 sequential multi-token ZsRE edits** (10 batches x 100 edits, zero ZsRE seen)
       evaluated at ``@500, @1000`` on Efficacy, Generalization, Specificity + greedy EM/F1.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_qwen_contrastive_drega import ARM_TO_MODE  # noqa: E402
from exp_qwen_drega_edit import evaluate_wikitext_ppl  # noqa: E402
from kr.alphaedit_solver import (  # noqa: E402
    AlphaEditConfig,
    AlphaEditSolver,
    BF16MasterAdamW,
    attach_lora_to_llama_layers,
    build_alphaedit_projectors,
    evaluate_counterfact_checkpoint,
    evaluate_zsre_checkpoint,
    load_alphaedit_counterfact_splits,
    load_alphaedit_zsre_eval,
    measure_subject_key_geometry,
    merge_and_remove_lora,
    precompute_cf_neighborhood_baseline,
    precompute_zsre_locality_targets,
)
from kr.llama_utils import (  # noqa: E402
    MODEL_PRESETS,
    ModelPreset,
    build_wikitext_chunks_for_tokenizer,
    load_preset_model_and_tokenizer,
    load_trainable_slice,
    save_trainable_slice,
)
from kr.qwen_drega import DirectKeyDREGAAdapter, sample_content_positions  # noqa: E402
from kr.qwen_scratch import atomic_json_gz  # noqa: E402

DEFAULT_ARMS = ("pretrained_base", "vanilla_ft", "contrastive_drega_ft")


def collate_subject_pair_batch(
    batch_pairs: list[dict],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad ``[main_full; para_full]`` and return subject-last-token positions for layers[4..8]."""
    seqs = [p["main_full"] for p in batch_pairs] + [p["para_full"] for p in batch_pairs]
    max_len = max(len(s) for s in seqs)
    full = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for idx, seq in enumerate(seqs):
        full[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    inp = full[:, :-1]
    tgt = full[:, 1:]
    mask = (inp != pad_id).long()
    main_pos = torch.tensor([min(p["main_subj_pos"], inp.shape[1] - 1) for p in batch_pairs], dtype=torch.long, device=device)
    para_pos = torch.tensor([min(p["para_subj_pos"], inp.shape[1] - 1) for p in batch_pairs], dtype=torch.long, device=device)
    return inp, tgt, mask, main_pos, para_pos


def _cumulative_delta_norm(model, originals: dict[int, torch.Tensor]) -> tuple[float, dict[str, float]]:
    per_layer: dict[str, float] = {}
    sq_sum = 0.0
    for l, orig in originals.items():
        w = model.model.layers[l].mlp.down_proj.weight.detach()
        n = float((w.float() - orig.to(device=w.device, dtype=torch.float32)).norm().item())
        per_layer[str(l)] = round(n, 4)
        sq_sum += n * n
    return math.sqrt(sq_sum), per_layer


def adapt_llama3_8b_arm(
    base_slice_path: Path,
    model,
    preset: ModelPreset,
    arm: str,
    train_chunks: torch.Tensor,
    train_pairs: list[dict],
    pad_id: int,
    args,
    device: torch.device,
    use_lora: bool = False,
) -> tuple[float, dict, str]:
    """Adapt ``layers[2..9]`` on identical 50/50 WT2 + subject-disjoint CF-train.

    On A100 (>=34 GB), uses full-rank ``BF16MasterAdamW``; on L4 (24 GB), uses
    mergeable ``LoRA (r=64, alpha=128)`` folded permanently via ``W += (alpha/r) B A``
    before saving so both regimes produce 100% inference-identical ``LlamaForCausalLM`` weights.
    """
    load_trainable_slice(model, base_slice_path)
    if arm == "pretrained_base":
        return 0.0, {}, ""

    mode = ARM_TO_MODE[arm]
    trainable_layers = preset.resolved_trainable_layers()
    for p in model.parameters():
        p.requires_grad_(False)

    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    use_gc = total_vram_gb < 55.0
    if use_gc and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    torch.manual_seed(args.seed + 303)
    if use_lora:
        backbone_trainable = attach_lora_to_llama_layers(
            model, trainable_layers, rank=args.lora_rank, alpha=args.lora_alpha
        )
    else:
        for idx in trainable_layers:
            for p in model.model.layers[idx].parameters():
                p.requires_grad_(True)
        backbone_trainable = [p for p in model.parameters() if p.requires_grad]

    adapter = DirectKeyDREGAAdapter(
        model,
        mode=mode,
        drega_layers=preset.drega_layers,
        key_layers=preset.key_layers,
        queue_size=args.queue_size,
        direct_weight=args.direct_weight,
        readout_interf_weight=args.readout_interf_weight,
        key_interf_weight=args.key_interf_weight,
        key_top_k=args.key_top_k,
        num_groups=preset.num_groups,
    ).to(device)

    trainable = backbone_trainable + list(adapter.parameters())
    eff_lr = args.lora_lr if use_lora else args.lr
    if use_lora:
        optimizer = torch.optim.AdamW(trainable, lr=eff_lr, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        optimizer = BF16MasterAdamW(trainable, lr=eff_lr, betas=(0.9, 0.95), weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=eff_lr * 0.1)

    wt_gen = torch.Generator(device="cpu").manual_seed(args.seed + 7819)
    cf_gen = torch.Generator(device="cpu").manual_seed(args.seed + 8821)
    pos_gen = torch.Generator(device="cpu").manual_seed(args.seed + 9911)
    sampling = hashlib.sha256()

    grad_accum = 2 if use_lora else 1
    wt_micro = max(1, args.batch_size // grad_accum)
    cf_micro = max(2, args.pair_batch_size // grad_accum)

    torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    adapter.train()
    diagnostics: dict[str, dict] = {}

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ramp = min(1.0, step / max(1, min(60, args.steps // 4)))
        wt_ce_val = 0.0
        cf_ce_val = 0.0
        wt_stats: dict = {}
        cf_stats: dict = {}

        for acc_i in range(grad_accum):
            # 1. WikiText-2 prose micro-batch (preserves general fluency & cross-doc key repulsion).
            wt_idx = torch.randint(0, len(train_chunks), (wt_micro,), generator=wt_gen)
            if step in (1, args.steps):
                sampling.update(wt_idx.numpy().tobytes())
            wt_batch = train_chunks[wt_idx].to(device)
            wt_inp, wt_tgt = wt_batch[:, :-1], wt_batch[:, 1:]
            wt_mask = torch.ones_like(wt_inp)
            wt_hidden = model.model(input_ids=wt_inp, attention_mask=wt_mask, use_cache=False).last_hidden_state
            wt_ce = sum(
                F.cross_entropy(model.lm_head(wt_hidden[b]).float(), wt_tgt[b])
                for b in range(wt_hidden.shape[0])
            ) / float(wt_hidden.shape[0])
            rows, cols, docs = sample_content_positions(wt_mask, tokens_per_seq=2, generator=pos_gen)
            wt_aux, wt_stats = adapter.compute_loss(rows, cols, docs, ramp=ramp * 0.5, update_queues=False)
            wt_loss = (0.5 / grad_accum) * (wt_ce + wt_aux)
            if not bool(torch.isfinite(wt_loss)):
                raise RuntimeError(f"Non-finite WT loss for {arm} at step {step}")
            wt_ce_val += float(wt_ce.detach()) / grad_accum
            wt_loss.backward()
            del wt_hidden, wt_ce, wt_aux, wt_loss, wt_batch, wt_inp, wt_tgt, wt_mask
            adapter._captured_hidden.clear()
            adapter._captured_keys.clear()

            # 2. Subject-disjoint CF-train pair micro-batch (aligns exact subject-last-token SwiGLU keys!).
            cf_idx = torch.randint(0, len(train_pairs), (cf_micro,), generator=cf_gen)
            if step in (1, args.steps):
                sampling.update(cf_idx.numpy().tobytes())
            batch_pairs = [train_pairs[int(i)] for i in cf_idx]
            cf_inp, cf_tgt, cf_mask, main_pos, para_pos = collate_subject_pair_batch(batch_pairs, pad_id, device)
            cf_hidden = model.model(input_ids=cf_inp, attention_mask=cf_mask, use_cache=False).last_hidden_state
            valid_mask = cf_tgt.reshape(-1) != pad_id
            cf_ce = F.cross_entropy(
                model.lm_head(cf_hidden.reshape(-1, cf_hidden.shape[-1])[valid_mask]).float(),
                cf_tgt.reshape(-1)[valid_mask],
            )
            cf_aux, cf_stats = adapter.compute_contrastive_pair_loss(
                main_pos,
                para_pos,
                ramp=ramp,
                pos_weight=args.pos_weight,
                pos_margin=args.pos_margin,
                update_queues=True,
            )
            cf_loss = (0.5 / grad_accum) * (cf_ce + cf_aux)
            if not bool(torch.isfinite(cf_loss)):
                raise RuntimeError(f"Non-finite CF loss for {arm} at step {step}")
            cf_ce_val += float(cf_ce.detach()) / grad_accum
            cf_loss.backward()
            del cf_hidden, cf_ce, cf_aux, cf_loss, cf_inp, cf_tgt, cf_mask
            adapter._captured_hidden.clear()
            adapter._captured_keys.clear()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        schedule.step()

        if step in (1, args.steps):
            diagnostics[str(step)] = {
                "wt_ce": wt_ce_val,
                "cf_ce": cf_ce_val,
                **wt_stats,
                **cf_stats,
            }
        if step % 50 == 0 or step == args.steps:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"L8B_ADAPT {arm} mode={'lora_merge' if use_lora else 'full_rank'} "
                f"step={step}/{args.steps} wt_ce={wt_ce_val:.3f} cf_ce={cf_ce_val:.3f} "
                f"pos={cf_stats.get('cf_pos_loss', 0.0):.4f} neg={cf_stats.get('cf_neg_loss', 0.0):.4f} "
                f"dir={cf_stats.get('cf_direct_term', 0.0):.4f} peak_vram={peak_gb:.1f}GB",
                flush=True,
            )

    if use_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    adapter.remove()
    assert len(adapter._handles) == 0, "DREGA hooks were not cleanly removed!"
    if use_lora:
        merged = merge_and_remove_lora(model, trainable_layers)
        assert merged > 0, "Expected LoRA modules to be merged into base layers"
    del adapter, optimizer, schedule, backbone_trainable, trainable
    for p in model.parameters():
        p.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    model.eval()
    return elapsed, diagnostics, sampling.hexdigest()


def run_cf_sequential_benchmark(
    model,
    tokenizer,
    cf_cases: list[dict],
    projectors: dict[int, torch.Tensor],
    cfg: AlphaEditConfig,
    val_chunks: torch.Tensor,
    base_ppl: float,
    pad_id: int,
    device: torch.device,
    prepend_bos: bool,
    batch_size: int = 100,
    eval_batch_size: int = 64,
    checkpoints: tuple[int, ...] = (500, 1000, 1500, 2000),
    label: str = "alphaedit",
) -> dict:
    """Run 20 x 100 = 2,000 sequential CounterFact edits without reset and log standard SOTA metrics."""
    originals = {
        l: model.model.layers[l].mlp.down_proj.weight.detach().cpu().clone()
        for l in cfg.edit_layers
    }
    pre_nb = precompute_cf_neighborhood_baseline(
        model, cf_cases, pad_id, device, batch_size=eval_batch_size, kl_subset=500
    )
    solver = AlphaEditSolver(model, tokenizer, projectors, cfg, device, prepend_bos=prepend_bos)
    ckpt_rows: list[dict] = []
    batch_diags: list[dict] = []
    started = time.perf_counter()

    try:
        n_total = len(cf_cases)
        for b_start in range(0, n_total, batch_size):
            b_end = min(n_total, b_start + batch_size)
            b_num = (b_start // batch_size) + 1
            b_info = solver.apply_batch_edit(cf_cases[b_start:b_end])
            cum_norm, per_layer_norms = _cumulative_delta_norm(model, originals)
            b_info["batch_num"] = b_num
            b_info["cum_edits"] = b_end
            b_info["cumulative_delta_norm"] = cum_norm
            b_info["per_layer_delta_norms"] = per_layer_norms
            batch_diags.append(b_info)

            if b_num in (1, 5, 10, 15, 20) or b_end == n_total:
                l_last = str(cfg.edit_layers[-1])
                ld = b_info["layers"][l_last]
                print(
                    f"L8B_CF_BATCH {label} b={b_num} edits={b_end} time={b_info['elapsed_seconds']:.1f}s "
                    f"z_steps={b_info['mean_z_steps']:.1f} nll={b_info['mean_final_nll']:.3f} "
                    f"k2={ld['median_key_norm_sq']:.1f} pk2={ld['median_proj_key_norm_sq']:.1f} "
                    f"bNorm={ld['batch_delta_norm']:.3f} cumNorm={cum_norm:.3f}",
                    flush=True,
                )

            if b_end in checkpoints or b_end == n_total:
                metrics = evaluate_counterfact_checkpoint(
                    model=model,
                    cases_so_far=cf_cases[:b_end],
                    pre_nb=pre_nb,
                    val_chunks=val_chunks,
                    eval_ppl_fn=evaluate_wikitext_ppl,
                    base_ppl=base_ppl,
                    tokenizer=tokenizer,
                    pad_id=pad_id,
                    device=device,
                    prepend_bos=prepend_bos,
                    batch_size=eval_batch_size,
                    wave_size=500,
                    gen_n=100,
                    compute_fluency=True,
                )
                metrics["cumulative_delta_norm"] = cum_norm
                metrics["per_layer_delta_norms"] = per_layer_norms
                metrics["elapsed_seconds"] = time.perf_counter() - started
                ckpt_rows.append(metrics)
                w1 = metrics["wave_retention"]["wave_1"]
                print(
                    f"L8B_CF_CKPT {label} @{b_end} eff={metrics['efficacy_gt']:.3f}/{metrics['efficacy_top1']:.3f} "
                    f"gen={metrics['generalization_gt']:.3f}/{metrics['generalization_top1']:.3f} "
                    f"spec={metrics['specificity_gt_all']:.3f}/{metrics['specificity_top1_pre']:.3f} "
                    f"nbKL={metrics['nb_mean_kl']:.3f} w1={w1['efficacy_gt']:.3f}/{w1['efficacy_top1']:.3f} "
                    f"dPPL={metrics['delta_ppl']:+.3f} GE={metrics['fluency_ge_100']:.1f} cumNorm={cum_norm:.2f}",
                    flush=True,
                )
    finally:
        with torch.no_grad():
            for l, orig in originals.items():
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig)
        solver.reset_state()
        del pre_nb, originals, solver
        gc.collect()
        torch.cuda.empty_cache()

    # Keep batch diagnostics compact (<5 KB) while retaining full per-checkpoint results.
    compact_batches = [
        {
            "batch_num": b["batch_num"],
            "cum_edits": b["cum_edits"],
            "elapsed_seconds": round(b["elapsed_seconds"], 2),
            "mean_z_steps": round(b["mean_z_steps"], 2),
            "mpes_early_stopped_frac": round(b["mpes_early_stopped_frac"], 3),
            "mean_final_nll": round(b["mean_final_nll"], 4),
            "cumulative_delta_norm": round(b["cumulative_delta_norm"], 4),
            "l_last_k2": round(b["layers"][str(cfg.edit_layers[-1])]["median_key_norm_sq"], 2),
            "l_last_pk2": round(b["layers"][str(cfg.edit_layers[-1])]["median_proj_key_norm_sq"], 2),
        }
        for b in batch_diags
    ]
    return {
        "n_edits": len(cf_cases),
        "batch_size": batch_size,
        "base_ppl": base_ppl,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoints": ckpt_rows,
        "batches": compact_batches,
    }


def run_zsre_sequential_benchmark(
    model,
    tokenizer,
    zsre_cases: list[dict],
    projectors: dict[int, torch.Tensor],
    cfg: AlphaEditConfig,
    pad_id: int,
    device: torch.device,
    prepend_bos: bool,
    batch_size: int = 100,
    eval_batch_size: int = 64,
    checkpoints: tuple[int, ...] = (500, 1000),
    label: str = "alphaedit",
) -> dict:
    """Run 10 x 100 = 1,000 sequential multi-token ZsRE edits without reset."""
    originals = {
        l: model.model.layers[l].mlp.down_proj.weight.detach().cpu().clone()
        for l in cfg.edit_layers
    }
    pre_loc = precompute_zsre_locality_targets(model, zsre_cases, pad_id, device, batch_size=eval_batch_size)
    solver = AlphaEditSolver(model, tokenizer, projectors, cfg, device, prepend_bos=prepend_bos)
    ckpt_rows: list[dict] = []
    started = time.perf_counter()

    try:
        n_total = len(zsre_cases)
        for b_start in range(0, n_total, batch_size):
            b_end = min(n_total, b_start + batch_size)
            b_info = solver.apply_batch_edit(zsre_cases[b_start:b_end])
            cum_norm, per_layer_norms = _cumulative_delta_norm(model, originals)
            if b_end in checkpoints or b_end == n_total:
                metrics = evaluate_zsre_checkpoint(
                    model=model,
                    cases_so_far=zsre_cases[:b_end],
                    pre_loc_preds=pre_loc,
                    tokenizer=tokenizer,
                    pad_id=pad_id,
                    device=device,
                    batch_size=eval_batch_size,
                    gen_subset=128,
                )
                metrics["cumulative_delta_norm"] = cum_norm
                metrics["per_layer_delta_norms"] = per_layer_norms
                metrics["mean_z_steps"] = b_info["mean_z_steps"]
                metrics["elapsed_seconds"] = time.perf_counter() - started
                ckpt_rows.append(metrics)
                print(
                    f"L8B_ZSRE_CKPT {label} @{b_end} eff={metrics['efficacy_tok']:.3f}/{metrics['efficacy_exact']:.3f} "
                    f"gen={metrics['generalization_tok']:.3f}/{metrics['generalization_exact']:.3f} "
                    f"spec={metrics['specificity_tok']:.3f} "
                    f"EM(ed/rep)={metrics['gen_edit_em']:.3f}/{metrics['gen_rephrase_em']:.3f} "
                    f"F1(ed/rep)={metrics['gen_edit_f1']:.3f}/{metrics['gen_rephrase_f1']:.3f} cumNorm={cum_norm:.2f}",
                    flush=True,
                )
    finally:
        with torch.no_grad():
            for l, orig in originals.items():
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig)
        solver.reset_state()
        del pre_loc, originals, solver
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "n_edits": len(zsre_cases),
        "batch_size": batch_size,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoints": ckpt_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--cov-seq-len", type=int, default=256)
    parser.add_argument("--cov-chunks", type=int, default=400)
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=128.0)
    parser.add_argument("--direct-weight", type=float, default=0.10)
    parser.add_argument("--readout-interf-weight", type=float, default=0.15)
    parser.add_argument("--key-interf-weight", type=float, default=3.6)
    parser.add_argument("--pos-weight", type=float, default=1.8)
    parser.add_argument("--pos-margin", type=float, default=0.85)
    parser.add_argument("--key-top-k", type=int, default=8)
    # Exact AlphaEdit / ENCORE solver hyperparameters
    parser.add_argument("--nullspace-threshold", type=float, default=2e-2)
    parser.add_argument("--projector-mode", default="hard_threshold", choices=("hard_threshold", "smooth_ridge"))
    parser.add_argument("--alphaedit-lambda", type=float, default=10.0)
    parser.add_argument("--v-num-grad-steps", type=int, default=25)
    parser.add_argument("--v-lr", type=float, default=0.5)
    parser.add_argument("--v-weight-decay", type=float, default=0.5)
    parser.add_argument("--kl-factor", type=float, default=0.0625)
    parser.add_argument("--clamp-norm-factor", type=float, default=0.75)
    parser.add_argument("--z-batch-size", type=int, default=20)
    parser.add_argument("--encore-target-prob", type=float, default=0.0)
    parser.add_argument("--encore-max-batch-norm", type=float, default=1.5)
    parser.add_argument("--run-encore", action="store_true")
    parser.add_argument("--cf-n", type=int, default=2000)
    parser.add_argument("--zsre-n", type=int, default=1000)
    parser.add_argument("--edit-batch-size", type=int, default=100)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/llama3_8b_alphaedit"))
    args = parser.parse_args()

    preset = MODEL_PRESETS["llama3_8b"]
    selected = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    if total_vram_gb < 20.0:
        raise RuntimeError(f"Llama-3-8B requires at least L4 (24 GB) or A100 (40/80 GB); detected {total_vram_gb:.1f} GB")
    use_lora = total_vram_gb < 34.0
    if use_lora:
        args.z_batch_size = min(args.z_batch_size, 8)
    eval_bs = 32 if use_lora else 64
    ppl_bs = 4 if use_lora else 8

    model, tokenizer, resolved_repo = load_preset_model_and_tokenizer(preset, device=device, model_dtype=torch.bfloat16)
    pad_id = int(tokenizer.pad_token_id)
    prepend_bos = tokenizer.bos_token_id is not None
    assert prepend_bos, "Llama-3-8B must have bos_token_id set"
    print(
        f"L8B_MODEL repo={resolved_repo} device={torch.cuda.get_device_name()} vram={total_vram_gb:.1f}GB "
        f"adapt_mode={'lora_merge_r' + str(args.lora_rank) if use_lora else 'full_rank_bf16master'} "
        f"edit_layers={preset.key_layers} drega_layers={preset.drega_layers} "
        f"trainable_layers={preset.resolved_trainable_layers()} groups={preset.num_groups}x{preset.expected_hidden_size // preset.num_groups}",
        flush=True,
    )

    # Load evaluation pools FIRST so train_pairs excludes every CF-eval and ZsRE-eval subject.
    zsre_cases = load_alphaedit_zsre_eval(tokenizer, n_eval=args.zsre_n, prepend_bos=prepend_bos)
    zsre_subjects = {c["subject"].strip().lower() for c in zsre_cases if c.get("subject")}
    train_pairs, cf_eval_cases = load_alphaedit_counterfact_splits(
        tokenizer,
        n_eval=args.cf_n,
        max_train_pairs=8000,
        prepend_bos=prepend_bos,
        extra_excluded_subjects=zsre_subjects,
    )

    # Keep canonical order for seed 0 (exact AlphaEdit order); shuffle eval order for seeds > 0.
    if args.seed != 0:
        perm_cf = torch.randperm(len(cf_eval_cases), generator=torch.Generator().manual_seed(args.seed + 4141)).tolist()
        cf_eval_cases = [cf_eval_cases[i] for i in perm_cf]
        perm_z = torch.randperm(len(zsre_cases), generator=torch.Generator().manual_seed(args.seed + 5151)).tolist()
        zsre_cases = [zsre_cases[i] for i in perm_z]

    adapt_wt_chunks = build_wikitext_chunks_for_tokenizer(
        tokenizer, "train", args.seq_len, max_chunks=2500, prepend_bos=prepend_bos
    )
    cov_wt_chunks = build_wikitext_chunks_for_tokenizer(
        tokenizer, "train", args.cov_seq_len, max_chunks=args.cov_chunks, prepend_bos=prepend_bos
    )
    val_wt_chunks = build_wikitext_chunks_for_tokenizer(
        tokenizer, "validation", args.cov_seq_len, max_chunks=128, prepend_bos=prepend_bos
    )
    print(
        f"L8B_DATA wt_adapt={len(adapt_wt_chunks)}x{args.seq_len} wt_cov={len(cov_wt_chunks)}x{args.cov_seq_len} "
        f"({len(cov_wt_chunks) * (args.cov_seq_len - 1)} tok) wt_val={len(val_wt_chunks)} "
        f"cf_train={len(train_pairs)} cf_eval={len(cf_eval_cases)} zsre_eval={len(zsre_cases)} (disjoint verified)",
        flush=True,
    )

    ckpt_dir = args.output_dir / f"ckpts_seed{args.seed}"
    base_slice_path = ckpt_dir / "base_trainable.pt"
    trainable_layers = preset.resolved_trainable_layers()
    if not base_slice_path.exists():
        save_trainable_slice(
            model,
            base_slice_path,
            preset.trainable_start_layer,
            trainable_layers=trainable_layers,
            include_final_norm=preset.include_final_norm,
        )

    def load_arm_weights(arm_name: str) -> None:
        if arm_name == "pretrained_base":
            load_trainable_slice(model, base_slice_path)
        else:
            load_trainable_slice(model, ckpt_dir / f"{arm_name}.pt")

    meta_path = args.output_dir / f"seed{args.seed}_meta.json.gz"
    prev_meta: dict = {}
    if meta_path.exists():
        try:
            with gzip.open(meta_path, "rt") as handle:
                prev_meta = json.load(handle)
        except Exception:
            prev_meta = {}

    meta = {
        "complete": False,
        "preset": preset.name,
        "resolved_model_id": resolved_repo,
        "model_type": str(model.config.model_type),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "hidden_size": int(model.config.hidden_size),
        "intermediate_size": int(model.config.intermediate_size),
        "edit_layers": list(preset.key_layers),
        "drega_layers": list(preset.drega_layers),
        "trainable_layers": list(trainable_layers),
        "num_groups": preset.num_groups,
        "slot_dim": preset.expected_hidden_size // preset.num_groups,
        "prepend_bos": prepend_bos,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lora_lr if use_lora else args.lr,
        "adapt_mode": f"lora_merge_r{args.lora_rank}" if use_lora else "full_rank_bf16master",
        "device": torch.cuda.get_device_name(),
        "vram_gb": round(total_vram_gb, 1),
        "nullspace_threshold": args.nullspace_threshold,
        "projector_mode": args.projector_mode,
        "alphaedit_lambda": args.alphaedit_lambda,
        "cf_n": len(cf_eval_cases),
        "zsre_n": len(zsre_cases),
        "edit_batch_size": args.edit_batch_size,
        "run_encore": bool(args.run_encore),
        "disjoint_verified": True,
        "arms": list(selected),
        "sampling_sha256": prev_meta.get("sampling_sha256"),
        "methods": prev_meta.get("methods", {}),
        "geometry": prev_meta.get("geometry", {}),
        "nullspace_stats": prev_meta.get("nullspace_stats", {}),
        "completed_cf_runs": prev_meta.get("completed_cf_runs", []),
        "completed_zsre_runs": prev_meta.get("completed_zsre_runs", []),
    }

    # Stage 1: Adapt arms & verify WT2 PPL parity + subject-position SwiGLU key geometry.
    fp: str | None = meta["sampling_sha256"]
    for arm in selected:
        arm_ckpt = ckpt_dir / f"{arm}.pt"
        if arm in meta["methods"] and arm in meta["geometry"] and (arm == "pretrained_base" or arm_ckpt.exists()):
            print(f"L8B_ARM_RESUMED {arm} ppl={meta['methods'][arm]['wikitext2_val_ppl']:.3f}", flush=True)
            continue

        elapsed, diag, local_fp = adapt_llama3_8b_arm(
            base_slice_path,
            model,
            preset,
            arm,
            adapt_wt_chunks,
            train_pairs,
            pad_id,
            args,
            device,
            use_lora=use_lora,
        )
        if local_fp:
            if fp is not None and local_fp != fp:
                raise RuntimeError("LM batch sampling order mismatch across arms")
            fp = local_fp
            meta["sampling_sha256"] = fp

        val_ppl = evaluate_wikitext_ppl(model, val_wt_chunks, device, batch_size=ppl_bs)
        geom = measure_subject_key_geometry(
            model, cf_eval_cases[:128], preset.key_layers, tokenizer, pad_id, device, prepend_bos=prepend_bos
        )
        meta["methods"][arm] = {
            "train_seconds": elapsed,
            "wikitext2_val_ppl": val_ppl,
            "diagnostics": diag,
        }
        meta["geometry"][arm] = geom
        if arm != "pretrained_base":
            save_trainable_slice(
                model,
                arm_ckpt,
                preset.trainable_start_layer,
                trainable_layers=trainable_layers,
                include_final_norm=preset.include_final_norm,
            )
        print(
            f"L8B_ARM_READY {arm} ppl={val_ppl:.3f} time={elapsed:.1f}s "
            f"rank={geom['mean_rank']:.1f} para={geom['mean_para_cos']:.3f} "
            f"nb={geom['mean_nb_overlap']:.3f} sv={geom['mean_sv_overlap']:.3f} "
            f"SIR_nb={geom['mean_sir_neighborhood']:.3f} SIR_sv={geom['mean_sir_same_value']:.3f}",
            flush=True,
        )
        atomic_json_gz(meta_path, meta)

    # Stage 2: Exact AlphaEdit (+ optional ENCORE) 2,000-edit CounterFact + 1,000-edit ZsRE per arm.
    solvers: list[tuple[str, AlphaEditConfig]] = [
        (
            "alphaedit",
            AlphaEditConfig(
                edit_layers=preset.key_layers,
                nullspace_threshold=args.nullspace_threshold,
                projector_mode=args.projector_mode,
                alphaedit_lambda=args.alphaedit_lambda,
                v_num_grad_steps=args.v_num_grad_steps,
                v_lr=args.v_lr,
                v_weight_decay=args.v_weight_decay,
                kl_factor=args.kl_factor,
                clamp_norm_factor=args.clamp_norm_factor,
                z_batch_size=args.z_batch_size,
                encore_mpes=False,
                encore_max_batch_norm=None,
            ),
        )
    ]
    if args.run_encore:
        solvers.append(
            (
                "encore",
                AlphaEditConfig(
                    edit_layers=preset.key_layers,
                    nullspace_threshold=args.nullspace_threshold,
                    projector_mode=args.projector_mode,
                    alphaedit_lambda=args.alphaedit_lambda,
                    v_num_grad_steps=args.v_num_grad_steps,
                    v_lr=args.v_lr,
                    v_weight_decay=args.v_weight_decay,
                    kl_factor=args.kl_factor,
                    clamp_norm_factor=args.clamp_norm_factor,
                    z_batch_size=args.z_batch_size,
                    encore_mpes=True,
                    encore_target_prob=args.encore_target_prob,
                    encore_max_batch_norm=args.encore_max_batch_norm,
                ),
            )
        )

    cf_ckpts = tuple(c for c in (500, 1000, 1500, 2000) if c <= len(cf_eval_cases))
    zsre_ckpts = tuple(c for c in (500, 1000) if c <= len(zsre_cases))

    for arm in selected:
        needed_cf = [s_name for s_name, _ in solvers if f"{arm}_{s_name}" not in meta["completed_cf_runs"]]
        needed_zsre = [s_name for s_name, _ in solvers if f"{arm}_{s_name}" not in meta["completed_zsre_runs"]]
        if not needed_cf and not needed_zsre:
            continue

        load_arm_weights(arm)
        base_ppl = float(meta["methods"][arm]["wikitext2_val_ppl"])

        t_proj = time.perf_counter()
        projectors, ns_stats = build_alphaedit_projectors(
            model=model,
            token_chunks=cov_wt_chunks,
            layer_indices=preset.key_layers,
            device=device,
            nullspace_threshold=args.nullspace_threshold,
            projector_mode=args.projector_mode,
            batch_size=4 if use_lora else 8,
            max_chunks=args.cov_chunks,
            store_on_cpu=True,
            stream_cov_to_cpu=use_lora,
        )
        proj_sec = time.perf_counter() - t_proj
        meta["nullspace_stats"][arm] = {
            str(l): {k: round(v, 5) if isinstance(v, float) else v for k, v in st.items()}
            for l, st in ns_stats.items()
        }
        mean_null_frac = sum(st["null_fraction"] for st in ns_stats.values()) / len(ns_stats)
        print(
            f"L8B_PROJECTORS {arm} time={proj_sec:.1f}s mean_null_frac={mean_null_frac:.3f} "
            f"p50={ns_stats[preset.key_layers[-1]]['cov_p50']:.5f} p90={ns_stats[preset.key_layers[-1]]['cov_p90']:.5f} "
            f"max={ns_stats[preset.key_layers[-1]]['cov_max_eig']:.3f}",
            flush=True,
        )
        atomic_json_gz(meta_path, meta)

        for s_name, cfg in solvers:
            run_key = f"{arm}_{s_name}"
            if s_name in needed_cf:
                cf_res = run_cf_sequential_benchmark(
                    model=model,
                    tokenizer=tokenizer,
                    cf_cases=cf_eval_cases,
                    projectors=projectors,
                    cfg=cfg,
                    val_chunks=val_wt_chunks,
                    base_ppl=base_ppl,
                    pad_id=pad_id,
                    device=device,
                    prepend_bos=prepend_bos,
                    batch_size=args.edit_batch_size,
                    eval_batch_size=eval_bs,
                    checkpoints=cf_ckpts,
                    label=run_key,
                )
                payload = {
                    "complete": True,
                    "seed": args.seed,
                    "arm": arm,
                    "solver": s_name,
                    "result": cf_res,
                }
                sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_cf_{run_key}.json.gz", payload)
                meta["completed_cf_runs"].append(run_key)
                atomic_json_gz(meta_path, meta)
                print(f"L8B_CF_SAVED {run_key} sz={sz}B", flush=True)

            if s_name in needed_zsre:
                zsre_res = run_zsre_sequential_benchmark(
                    model=model,
                    tokenizer=tokenizer,
                    zsre_cases=zsre_cases,
                    projectors=projectors,
                    cfg=cfg,
                    pad_id=pad_id,
                    device=device,
                    prepend_bos=prepend_bos,
                    batch_size=args.edit_batch_size,
                    eval_batch_size=eval_bs,
                    checkpoints=zsre_ckpts,
                    label=run_key,
                )
                payload = {
                    "complete": True,
                    "seed": args.seed,
                    "arm": arm,
                    "solver": s_name,
                    "result": zsre_res,
                }
                sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_zsre_{run_key}.json.gz", payload)
                meta["completed_zsre_runs"].append(run_key)
                atomic_json_gz(meta_path, meta)
                print(f"L8B_ZSRE_SAVED {run_key} sz={sz}B", flush=True)

        del projectors
        gc.collect()
        torch.cuda.empty_cache()

    meta["complete"] = True
    atomic_json_gz(meta_path, meta)
    print("L8B_BENCHMARK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
