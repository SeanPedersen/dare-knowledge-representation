"""All-Layer DREGA Basin & Loss Config Study (56.2M Qwen2ForCausalLM, 100% Unlabeled).

Compares 6 strictly paired, inference-identical 56.2M Qwen2ForCausalLM arms
(8 layers, hidden=512, inter=2048, 8 Q / 2 KV heads, tied GPT-2 BPE 50,257)
trained from bit-identical fp32 weights on identical SHA-256-verified batches
(80% real WikiText-103 prose + 20% canonical declarative facts; ZERO paraphrases,
ZERO neighborhood prompts, ZERO labeled contrastive pairs exposed in training):

1. ``vanilla``                 Standard dense Qwen2ForCausalLM (LM CE only).
2. ``drega_3L_base``            Prior 3-layer DREGA-Scale baseline (L4..L6: fac + key_neg + rep).
3. ``drega_allL_fac_slot``      All 8 layers (L0..L7) orthogonal fac + slot_interf, mid-upper
                               keys (L2..L6) key_neg + rep, cosine cooldown.
4. ``drega_allL_group_basin``   All 8 layers orthogonal fac + DREGA-Group InfoNCE consensus
                               basin (blind per-slot projections + FIFO queue), L2..L6 key_neg.
5. ``drega_allL_fast_ebm``      All 8 layers orthogonal fac + O(BKr) asymmetric chimeric EBM
                               basin + slot_interf, L2..L6 key_neg.
6. ``drega_allL_unified_basin`` All 8 layers fac + DREGA-Group + Fast Chimeric EBM + slot_interf
                               + L1..L6 key_neg + hinged key-kurtosis outlier cap + light rep.

Evaluates every arm on:
- Training overhead & steady-state ms/step
- WikiText-103 Val PPL & clean zero-shot unseen paraphrase accuracy
- All-8-layer (L0..L7) RTN quantization (W8A8, W4A16-g128, W4A16-perch, W4A8-g128) & outliers
- Intrinsic Wikipedia article-splice OOD AUROC (NLL + Group/EBM basin novelty)
- Multi-layer SwiGLU key geometry (L3..L6: Rank, cov_max_eig, paraCos, nbOvlp, svOvlp, SIR)
- Single-fact rank-1 ROME (N=48, caps 0.7/1.0/1.5/2.0), 3x32 sequential ROME (cap=1.5),
  and 2x48 multi-layer (L4..L6) WikiText-103 null-space sequential editing.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_drega_scale_scratch import (  # noqa: E402
    NS_CHECKPOINTS,
    SCALE_TARGET_LAYERS,
    _build_optimizer,
    _summarize_seq,
    _summarize_single,
    build_wikitext103_chunks,
    calibrate_nullspace_cap,
    run_multilayer_nullspace_sequential,
)
from kr.drega_basin import (  # noqa: E402
    BasinArmConfig,
    DREGABasinAdapter,
    aux_ramp_cooldown,
    sample_content_positions_masked,
)
from kr.drega_scale import (  # noqa: E402
    build_content_token_mask,
    find_same_doc_repeat_pairs_static,
)
from kr.nullspace_edit import (  # noqa: E402
    build_nullspace_projectors_multi,
    estimate_key_covariances_multi,
)
from kr.quant_eval import evaluate_quantization_suite  # noqa: E402
from kr.qwen_drega import sample_content_positions_fast  # noqa: E402
from kr.qwen_scratch import (  # noqa: E402
    SCRATCH_EDIT_LAYER,
    SCRATCH_SEQ_CHECKPOINTS,
    amp_dtype_safe,
    atomic_json_gz,
    build_same_value_peer_map,
    build_small_qwen_model,
    build_zero_leakage_counterfact_splits,
    collate_lm_sequences,
    evaluate_cf_eval_facts,
    evaluate_wikitext_ppl_safe,
    lr_with_warmup_cosine,
    measure_key_geometry,
    run_sequential_edits_scratch,
    run_single_edits_scratch,
)

ALL_8_LAYERS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
EVAL_GEOM_LAYERS: tuple[int, ...] = (3, 4, 5, 6)
WT_STREAM_WEIGHT = 0.80
FACT_STREAM_WEIGHT = 0.20

BASIN_ARM_SPECS: dict[str, BasinArmConfig] = {
    "vanilla": BasinArmConfig(name="vanilla", use_drega=False),
    "drega_3L_base": BasinArmConfig(
        name="drega_3L_base",
        use_drega=True,
        residual_layers=(4, 5, 6),
        key_layers=(4, 5, 6),
        basin_layers=(),
        num_groups=16,
        edge_scale=1.0,
        fac_weight=0.05,
        key_neg_weight=0.75,
        repeat_pos_weight=0.10,
        repeat_margin=0.78,
        cooldown_frac=0.0,
        cooldown_min_scale=1.0,
    ),
    "drega_allL_fac_slot": BasinArmConfig(
        name="drega_allL_fac_slot",
        use_drega=True,
        residual_layers=ALL_8_LAYERS,
        key_layers=(2, 3, 4, 5, 6),
        basin_layers=(),
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.05,
        slot_interf_weight=0.08,
        key_neg_weight=0.80,
        repeat_pos_weight=0.10,
        repeat_margin=0.78,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
    ),
    "drega_allL_group_basin": BasinArmConfig(
        name="drega_allL_group_basin",
        use_drega=True,
        residual_layers=ALL_8_LAYERS,
        key_layers=(2, 3, 4, 5, 6),
        basin_layers=ALL_8_LAYERS,
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.05,
        group_weight=0.03,
        group_dim=32,
        group_temp=0.25,
        key_neg_weight=0.80,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
    ),
    "drega_allL_fast_ebm": BasinArmConfig(
        name="drega_allL_fast_ebm",
        use_drega=True,
        residual_layers=ALL_8_LAYERS,
        key_layers=(2, 3, 4, 5, 6),
        basin_layers=ALL_8_LAYERS,
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.05,
        slot_interf_weight=0.05,
        ebm_weight=0.08,
        ebm_rank=32,
        ebm_margin=1.0,
        ebm_temp=0.25,
        key_neg_weight=0.80,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
    ),
    "drega_early_L0_3": BasinArmConfig(
        name="drega_early_L0_3",
        use_drega=True,
        residual_layers=(0, 1, 2, 3),
        key_layers=(1, 2, 3),
        basin_layers=(0, 1, 2, 3),
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.05,
        slot_interf_weight=0.05,
        group_weight=0.025,
        group_dim=32,
        group_temp=0.25,
        ebm_weight=0.06,
        ebm_rank=32,
        ebm_margin=1.0,
        ebm_temp=0.25,
        key_neg_weight=0.80,
        key_kurt_weight=0.015,
        key_kurt_target=12.0,
        repeat_pos_weight=0.08,
        repeat_margin=0.78,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
    ),
    "drega_allL_fac_slot_kurt": BasinArmConfig(
        name="drega_allL_fac_slot_kurt",
        use_drega=True,
        residual_layers=ALL_8_LAYERS,
        key_layers=(2, 3, 4, 5, 6),
        basin_layers=(),
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.05,
        slot_interf_weight=0.06,
        key_neg_weight=0.80,
        key_kurt_weight=0.015,
        key_kurt_target=12.0,
        repeat_pos_weight=0.08,
        repeat_margin=0.78,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
    ),
    "drega_allL_kneg045": BasinArmConfig(
        name="drega_allL_kneg045",
        use_drega=True,
        residual_layers=ALL_8_LAYERS,
        key_layers=(2, 3, 4, 5, 6),
        basin_layers=(),
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.04,
        slot_interf_weight=0.03,
        key_neg_weight=0.45,
        key_kurt_weight=0.012,
        key_kurt_target=12.0,
        repeat_pos_weight=0.08,
        repeat_margin=0.78,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
        every_n_steps=1,
    ),
    "drega_allL_kneg025": BasinArmConfig(
        name="drega_allL_kneg025",
        use_drega=True,
        residual_layers=ALL_8_LAYERS,
        key_layers=(2, 3, 4, 5, 6),
        basin_layers=(),
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.04,
        slot_interf_weight=0.03,
        key_neg_weight=0.25,
        key_kurt_weight=0.010,
        key_kurt_target=12.0,
        repeat_pos_weight=0.08,
        repeat_margin=0.78,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
        every_n_steps=1,
    ),
    "drega_allL_kneg045_e2": BasinArmConfig(
        name="drega_allL_kneg045_e2",
        use_drega=True,
        residual_layers=ALL_8_LAYERS,
        key_layers=(2, 3, 4, 5, 6),
        basin_layers=(),
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.04,
        slot_interf_weight=0.03,
        key_neg_weight=0.45,
        key_kurt_weight=0.012,
        key_kurt_target=12.0,
        repeat_pos_weight=0.08,
        repeat_margin=0.78,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
        every_n_steps=2,
    ),
    "drega_allL_unified_basin": BasinArmConfig(
        name="drega_allL_unified_basin",
        use_drega=True,
        residual_layers=ALL_8_LAYERS,
        key_layers=(1, 2, 3, 4, 5, 6),
        basin_layers=ALL_8_LAYERS,
        num_groups=16,
        edge_scale=0.5,
        fac_weight=0.05,
        slot_interf_weight=0.05,
        group_weight=0.025,
        group_dim=32,
        group_temp=0.25,
        ebm_weight=0.06,
        ebm_rank=32,
        ebm_margin=1.0,
        ebm_temp=0.25,
        key_neg_weight=0.80,
        key_kurt_weight=0.015,
        key_kurt_target=12.0,
        repeat_pos_weight=0.08,
        repeat_margin=0.78,
        cooldown_frac=0.15,
        cooldown_min_scale=0.25,
    ),
}
DEFAULT_ARM_ORDER: tuple[str, ...] = (
    "vanilla",
    "drega_3L_base",
    "drega_early_L0_3",
    "drega_allL_fac_slot",
    "drega_allL_group_basin",
    "drega_allL_fast_ebm",
    "drega_allL_unified_basin",
)


def _auroc_binary(id_scores: list[float], ood_scores: list[float]) -> float:
    """Exact rank-based AUROC (higher score = more OOD)."""
    n_id = len(id_scores)
    n_ood = len(ood_scores)
    if n_id == 0 or n_ood == 0:
        return 0.5
    tagged = [(s, 0) for s in id_scores] + [(s, 1) for s in ood_scores]
    tagged.sort(key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(tagged):
        j = i + 1
        while j < len(tagged) and tagged[j][0] == tagged[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            if tagged[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_ood * (n_ood + 1) / 2.0) / float(n_id * n_ood)


def build_article_splice_ood_chunks(val_chunks: Tensor, seed: int = 123) -> tuple[Tensor, Tensor]:
    """Create paired ID validation chunks and chimeric half-spliced OOD chunks."""
    n = min(128, len(val_chunks))
    id_chunks = val_chunks[:n].clone()
    half = id_chunks.shape[1] // 2
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shift = torch.randint(1, max(2, n), (n,), generator=gen)
    perm = (torch.arange(n) + shift) % n
    ood_chunks = torch.cat((id_chunks[:, :half], id_chunks[perm, half:]), dim=1)
    return id_chunks, ood_chunks


@torch.no_grad()
def _score_half_nll(model: torch.nn.Module, chunks: Tensor, device: torch.device, batch_size: int = 16) -> list[float]:
    """Second-half mean token NLL per sequence (baseline OOD detector)."""
    model.eval()
    dtype = amp_dtype_safe(device)
    scores: list[float] = []
    half = (chunks.shape[1] - 1) // 2
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size].to(device)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits = model(input_ids=inp, use_cache=False).logits
        loss_tok = F.cross_entropy(
            logits[:, half:, :].float().reshape(-1, logits.shape[-1]),
            tgt[:, half:].reshape(-1),
            reduction="none",
        ).reshape(inp.shape[0], -1)
        scores.extend(loss_tok.mean(dim=1).cpu().tolist())
    return scores


def evaluate_splice_ood(
    model: torch.nn.Module,
    adapter: DREGABasinAdapter | None,
    id_chunks: Tensor,
    ood_chunks: Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate Wikipedia article-splice OOD AUROC for NLL and active DREGA basin heads."""
    id_nll = _score_half_nll(model, id_chunks, device)
    ood_nll = _score_half_nll(model, ood_chunks, device)
    res: dict[str, float] = {"nll_auroc": round(_auroc_binary(id_nll, ood_nll), 4)}
    if adapter is not None:
        dtype = amp_dtype_safe(device)
        id_nov = adapter.score_sequence_novelty(model, id_chunks, device, amp_dtype=dtype)
        ood_nov = adapter.score_sequence_novelty(model, ood_chunks, device, amp_dtype=dtype)
        for key in id_nov:
            if key in ood_nov:
                res[f"{key}_auroc"] = round(_auroc_binary(id_nov[key], ood_nov[key]), 4)
    return res


def train_basin_arm(
    cfg: BasinArmConfig,
    base_state: dict[str, torch.Tensor],
    vocab_size: int,
    eos_id: int,
    train_chunks: torch.Tensor,
    content_mask: torch.Tensor,
    cf_eval_facts: list[dict],
    val_chunks: torch.Tensor,
    id_ood_pair: tuple[torch.Tensor, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    """Train one arm from bit-identical init & batches, scoring basin OOD before hook removal."""
    model = build_small_qwen_model(
        vocab_size=vocab_size, eos_token_id=eos_id, seed=args.seed, max_position_embeddings=512
    ).to(device)
    model.load_state_dict(base_state, strict=True)

    adapter: DREGABasinAdapter | None = None
    if cfg.use_drega:
        adapter = DREGABasinAdapter(model, cfg).to(device)

    optimizer = _build_optimizer(model, adapter, lr=args.lr, weight_decay=args.weight_decay)
    dtype = amp_dtype_safe(device)
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    fact_seqs = [c["canonical_full"] for c in cf_eval_facts]
    n_wt = len(train_chunks)
    n_facts = len(fact_seqs)
    content_mask_dev = content_mask.to(device)
    pairs_per_seq = max(1, (64 + args.wt_batch_size - 1) // args.wt_batch_size)
    repeat_start = int(round(args.steps * cfg.repeat_start_frac))

    gen = torch.Generator(device="cpu").manual_seed(args.seed * 10007 + 77)
    digest = hashlib.sha256()
    history: list[dict] = []
    total_tokens = 0
    warmup_timing = min(20, max(1, args.steps // 20))

    model.train()
    if adapter is not None:
        adapter.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    timing_start = started

    for step in range(1, args.steps + 1):
        if step == warmup_timing + 1:
            if device.type == "cuda":
                torch.cuda.synchronize()
            timing_start = time.perf_counter()

        lr_now = args.lr * lr_with_warmup_cosine(step, args.steps, warmup_steps=args.warmup_steps, min_ratio=0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        wt_idx = torch.randint(0, n_wt, (args.wt_batch_size,), generator=gen)
        fact_idx = torch.randint(0, n_facts, (args.fact_batch_size,), generator=gen)
        digest.update(wt_idx.numpy().tobytes())
        digest.update(fact_idx.numpy().tobytes())

        wt_batch = train_chunks[wt_idx].to(device, non_blocking=True)
        wt_inp = wt_batch[:, :-1]
        wt_tgt = wt_batch[:, 1:]
        fact_inp, fact_tgt, fact_mask = collate_lm_sequences([fact_seqs[int(i)] for i in fact_idx], eos_id, device)
        total_tokens += int(wt_tgt.numel()) + int((fact_tgt != -100).sum().item())

        is_log = (step % args.log_every == 0) or (step == args.steps)
        aux_scale = (
            aux_ramp_cooldown(
                step,
                args.steps,
                ramp_steps=cfg.ramp_steps,
                cooldown_frac=cfg.cooldown_frac,
                min_scale=cfg.cooldown_min_scale,
            )
            if cfg.use_drega
            else 0.0
        )

        optimizer.zero_grad(set_to_none=True)
        aux_stats: dict[str, float] = {}
        drega_step_active = (adapter is not None) and (
            cfg.every_n_steps <= 1 or (step % cfg.every_n_steps == 0)
        )

        if adapter is not None:
            adapter.capture_enabled = drega_step_active
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            wt_logits = model(input_ids=wt_inp, use_cache=False).logits
            wt_ce = F.cross_entropy(wt_logits.reshape(-1, wt_logits.shape[-1]), wt_tgt.reshape(-1))

        if drega_step_active and adapter is not None:
            if args.sample_content:
                rows, cols, docs = sample_content_positions_masked(
                    wt_inp, content_mask_dev, tokens_per_seq=args.tokens_per_seq
                )
            else:
                rows, cols, docs = sample_content_positions_fast(
                    torch.ones_like(wt_inp), tokens_per_seq=args.tokens_per_seq, all_valid=True
                )
            rep_active = (step >= repeat_start) and (cfg.repeat_pos_weight > 0.0)
            rep = (
                find_same_doc_repeat_pairs_static(
                    wt_inp, content_mask_dev, min_distance=16, pairs_per_seq=pairs_per_seq
                )
                if rep_active
                else None
            )
            aux_loss, aux_stats = adapter.compute_loss(
                rows,
                cols,
                docs,
                repeat_triples=rep,
                scale=aux_scale,
                repeat_active=rep_active,
                update_queues=True,
                collect_stats=is_log,
            )
            adapter.capture_enabled = bool(args.include_fact_stream)
            scaler.scale(WT_STREAM_WEIGHT * (wt_ce.float() + aux_loss)).backward()
        else:
            scaler.scale(WT_STREAM_WEIGHT * wt_ce.float()).backward()

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            fact_logits = model(input_ids=fact_inp, attention_mask=fact_mask, use_cache=False).logits
            fact_ce = F.cross_entropy(
                fact_logits.reshape(-1, fact_logits.shape[-1]),
                fact_tgt.reshape(-1),
                ignore_index=-100,
            )
        if drega_step_active and adapter is not None and args.include_fact_stream:
            f_rows, f_cols, f_docs = sample_content_positions_fast(fact_mask, tokens_per_seq=2, all_valid=False)
            f_aux, _ = adapter.compute_loss(
                f_rows,
                f_cols,
                f_docs,
                repeat_triples=None,
                scale=aux_scale,
                repeat_active=False,
                update_queues=True,
                collect_stats=False,
            )
            adapter.capture_enabled = False
            scaler.scale(FACT_STREAM_WEIGHT * (fact_ce.float() + f_aux)).backward()
        else:
            scaler.scale(FACT_STREAM_WEIGHT * fact_ce.float()).backward()
        scaler.unscale_(optimizer)
        params_clip = list(model.parameters()) + (list(adapter.parameters()) if adapter is not None else [])
        torch.nn.utils.clip_grad_norm_(params_clip, 1.0)
        scaler.step(optimizer)
        scaler.update()

        if is_log:
            row = {
                "step": step,
                "lr": round(lr_now, 7),
                "aux_scale": round(aux_scale, 4),
                "wt_ce": round(float(wt_ce.detach().item()), 4),
                "fact_ce": round(float(fact_ce.detach().item()), 4),
                **{k: round(v, 5) for k, v in aux_stats.items()},
            }
            history.append(row)
            aux_msg = (
                f" aux={aux_stats.get('aux_total', 0):.4f} fac={aux_stats.get('fac', 0):.4f}"
                f" slot={aux_stats.get('slot_interf', 0):.4f} grp={aux_stats.get('group_basin', 0):.4f}"
                f" ebm={aux_stats.get('ebm_basin', 0):.4f} neg={aux_stats.get('key_neg', 0):.4f}"
                f" kurt={aux_stats.get('key_kurt', 0):.4f}"
                if aux_stats
                else ""
            )
            print(
                f"TRAIN [{cfg.name}] step={step}/{args.steps} wt_ce={row['wt_ce']:.3f} "
                f"fact_ce={row['fact_ce']:.3f} sc={aux_scale:.2f}{aux_msg}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - started
    steady_steps = max(1, args.steps - warmup_timing)
    steady_ms = 1000.0 * (time.perf_counter() - timing_start) / float(steady_steps)

    # Evaluate intrinsic article-splice OOD BEFORE removing training-only basin heads.
    ood_metrics = evaluate_splice_ood(model, adapter, id_ood_pair[0], id_ood_pair[1], device)

    if adapter is not None:
        adapter.remove()
    del adapter, optimizer
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    val_ppl = evaluate_wikitext_ppl_safe(model, val_chunks, device)
    meta = {
        "config": asdict(cfg),
        "train_seconds": round(total_elapsed, 2),
        "steady_ms_per_step": round(steady_ms, 3),
        "total_tokens": total_tokens,
        "sampling_sha256": digest.hexdigest()[:16],
        "wt103_val_ppl": round(val_ppl, 4),
        "splice_ood": ood_metrics,
        "history": history,
    }
    return model, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=120)
    parser.add_argument("--wt-batch-size", type=int, default=24)
    parser.add_argument("--fact-batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--tokens-per-seq", type=int, default=4)
    parser.add_argument("--max-wt-train-chunks", type=int, default=100000)
    parser.add_argument("--max-wt-val-chunks", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--max-eval-facts", type=int, default=1200)
    parser.add_argument("--single-n", type=int, default=48)
    parser.add_argument("--rome-seq-count", type=int, default=3)
    parser.add_argument("--rome-seq-len", type=int, default=32)
    parser.add_argument("--ns-seq-count", type=int, default=2)
    parser.add_argument("--ns-seq-len", type=int, default=48)
    parser.add_argument("--out-dir", type=str, default="results/drega_all_layers_basin")
    parser.add_argument("--ckpt-dir", type=str, default="/content/drega_basin_ckpts")
    parser.add_argument("--arms", type=str, default=",".join(DEFAULT_ARM_ORDER))
    parser.add_argument("--sample-content", action="store_true")
    parser.add_argument("--include-fact-stream", action="store_true")
    parser.add_argument("--log-every", type=int, default=400)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in BASIN_ARM_SPECS:
            raise ValueError(f"Unknown arm: {arm}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEVICE={device} AMP={amp_dtype_safe(device)} ARMS={arms} STEPS={args.steps}", flush=True)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    eos_id = int(tokenizer.eos_token_id)
    vocab_size = int(tokenizer.vocab_size)

    t0 = time.perf_counter()
    wt_cache = ckpt_dir / f"wt103_cache_s{args.seq_len}_tr{args.max_wt_train_chunks}_va{args.max_wt_val_chunks}.pt"
    if wt_cache.exists():
        cached = torch.load(wt_cache, map_location="cpu", weights_only=True)
        wt_train, wt_val = cached["wt_train"], cached["wt_val"]
    else:
        wt_train = build_wikitext103_chunks(tokenizer, "train", seq_len=args.seq_len, max_chunks=args.max_wt_train_chunks)
        wt_val = build_wikitext103_chunks(tokenizer, "validation", seq_len=args.seq_len, max_chunks=args.max_wt_val_chunks)
        torch.save({"wt_train": wt_train, "wt_val": wt_val}, wt_cache)
    id_ood_pair = build_article_splice_ood_chunks(wt_val, seed=args.seed + 123)
    content_mask = build_content_token_mask(wt_train, vocab_size=vocab_size, top_stopword_count=512, excluded_ids=(eos_id,))
    print(
        f"WT103_READY train_chunks={len(wt_train)} val_chunks={len(wt_val)} "
        f"content_vocab={int(content_mask.sum())}/{vocab_size} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    cf_test_raw = load_dataset("azhx/counterfact", split="test")
    cf_train_raw = load_dataset("azhx/counterfact", split="train")
    cf_eval_facts, _ = build_zero_leakage_counterfact_splits(
        cf_test_raw,
        cf_train_raw,
        encode_fn=lambda s: tokenizer.encode(s, add_special_tokens=False),
        max_eval=args.max_eval_facts,
        max_train_pairs=16,
    )
    print(f"CF_EVAL_FACTS={len(cf_eval_facts)} (100% unlabeled canonical LM only)", flush=True)

    # Bit-identical fp32 initialization shared by all 6 arms.
    init_model = build_small_qwen_model(vocab_size=vocab_size, eos_token_id=eos_id, seed=args.seed, max_position_embeddings=512)
    base_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    init_hash = hashlib.sha256(base_state["model.layers.5.mlp.down_proj.weight"].numpy().tobytes()).hexdigest()[:16]
    n_params = sum(p.numel() for p in init_model.parameters())
    del init_model
    print(f"INIT_READY params={n_params:,} init_hash={init_hash}", flush=True)

    # Phase 1: Train all arms & save checkpoints locally on VM SSD.
    train_meta: dict[str, dict] = {}
    known_sets: dict[str, set[int]] = {}
    batch_hashes: dict[str, str] = {}

    for arm_name in arms:
        cfg = BASIN_ARM_SPECS[arm_name]
        model, meta = train_basin_arm(
            cfg=cfg,
            base_state=base_state,
            vocab_size=vocab_size,
            eos_id=eos_id,
            train_chunks=wt_train,
            content_mask=content_mask,
            cf_eval_facts=cf_eval_facts,
            val_chunks=wt_val,
            id_ood_pair=id_ood_pair,
            args=args,
            device=device,
        )
        known_idx, cf_clean = evaluate_cf_eval_facts(model, cf_eval_facts, eos_id, device)
        known_sets[arm_name] = set(known_idx)
        batch_hashes[arm_name] = meta["sampling_sha256"]
        meta["clean_cf"] = cf_clean
        train_meta[arm_name] = meta

        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_dir / f"seed{args.seed}_{arm_name}.pt")
        print(
            f"TRAIN_DONE {arm_name} time={meta['train_seconds']:.1f}s ms/step={meta['steady_ms_per_step']:.1f} "
            f"wt103_ppl={meta['wt103_val_ppl']:.2f} known={len(known_idx)}/{len(cf_eval_facts)} "
            f"para_t1={cf_clean['paraphrase_top1_acc']*100:.1f}% para_gt={cf_clean['paraphrase_true_gt_new_acc']*100:.1f}% "
            f"ood={meta['splice_ood']}",
            flush=True,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert len(set(batch_hashes.values())) == 1, f"Batch hash mismatch across arms: {batch_hashes}"

    # Build strictly shared common-known paired evaluation pool across all arms.
    common_idx = sorted(set.intersection(*known_sets.values()))
    common_cases = [cf_eval_facts[i] for i in common_idx]
    perm = torch.randperm(len(common_cases), generator=torch.Generator().manual_seed(args.seed + 4242)).tolist()
    shuffled = [common_cases[i] for i in perm]

    n_cal = 8
    n_single = min(args.single_n, max(0, len(shuffled) - n_cal))
    cal_cases = shuffled[:n_cal]
    single_cases = shuffled[n_cal : n_cal + n_single]
    rome_seq_pool = shuffled[n_cal : n_cal + args.rome_seq_count * args.rome_seq_len]
    rome_sequences = [
        rome_seq_pool[i * args.rome_seq_len : (i + 1) * args.rome_seq_len]
        for i in range(args.rome_seq_count)
        if len(rome_seq_pool[i * args.rome_seq_len : (i + 1) * args.rome_seq_len]) == args.rome_seq_len
    ]
    ns_seq_pool = shuffled[n_cal : n_cal + args.ns_seq_count * args.ns_seq_len]
    ns_sequences = [
        ns_seq_pool[i * args.ns_seq_len : (i + 1) * args.ns_seq_len]
        for i in range(args.ns_seq_count)
        if len(ns_seq_pool[i * args.ns_seq_len : (i + 1) * args.ns_seq_len]) == args.ns_seq_len
    ]
    excluded_ids = {c["case_id"] for c in (single_cases + rome_seq_pool + ns_seq_pool)}
    peer_map = build_same_value_peer_map(common_cases, excluded_ids, max_peers=6)
    geom_cases = shuffled[: min(96, len(shuffled))]
    rank_cases = shuffled[: min(512, len(shuffled))]

    ids_hash = hashlib.sha256(",".join(str(c["case_id"]) for c in single_cases).encode()).hexdigest()[:16]
    print(
        f"COMMON_KNOWN={len(common_cases)} single={len(single_cases)} "
        f"rome_seqs={len(rome_sequences)}x{args.rome_seq_len} "
        f"ns_seqs={len(ns_sequences)}x{args.ns_seq_len} ids_hash={ids_hash}",
        flush=True,
    )

    # Phase 2: Calibrate 3L null-space cap on vanilla.
    ns_cap = 1.2
    cal_summary: dict = {}
    if "vanilla" in arms and cal_cases:
        van_model = build_small_qwen_model(vocab_size=vocab_size, eos_token_id=eos_id, seed=args.seed, max_position_embeddings=512).to(device)
        van_model.load_state_dict(torch.load(ckpt_dir / f"seed{args.seed}_vanilla.pt", map_location="cpu", weights_only=True), strict=True)
        van_model.eval()
        van_covs = estimate_key_covariances_multi(van_model, wt_train, SCALE_TARGET_LAYERS, device, batch_size=16, max_chunks=128)
        van_projs, _ = build_nullspace_projectors_multi(van_covs, ridge_scale=0.05)
        ns_cap, cal_summary = calibrate_nullspace_cap(van_model, cal_cases, van_projs, SCALE_TARGET_LAYERS, eos_id, device)
        print(f"CALIBRATED_3L_NS_CAP={ns_cap} summary={cal_summary}", flush=True)
        del van_model, van_projs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    single_budgets = [0.7, 1.0, 1.5, 2.0]
    rome_seq_budget = 1.5
    vanilla_ms = train_meta["vanilla"]["steady_ms_per_step"] if "vanilla" in train_meta else 1.0

    # Phase 3: Full paired evaluation across quantization, outliers, key geometry, and editing.
    summary_all: dict[str, dict] = {}
    for arm_name in arms:
        model = build_small_qwen_model(vocab_size=vocab_size, eos_token_id=eos_id, seed=args.seed, max_position_embeddings=512).to(device)
        model.load_state_dict(torch.load(ckpt_dir / f"seed{args.seed}_{arm_name}.pt", map_location="cpu", weights_only=True), strict=True)
        model.eval()
        base_ppl = train_meta[arm_name]["wt103_val_ppl"]

        quant = evaluate_quantization_suite(model, wt_val, ALL_8_LAYERS, device, batch_size=16)
        geom_by_layer = {
            str(l): measure_key_geometry(model, geom_cases, eos_id, device, key_layer=l, rank_cases=rank_cases)
            for l in EVAL_GEOM_LAYERS
        }

        single_rows = run_single_edits_scratch(
            model, single_cases, peer_map, single_budgets, eos_id, device, edit_layer=SCRATCH_EDIT_LAYER
        )
        single_sum = _summarize_single(single_rows, single_budgets)

        rome_reports = run_sequential_edits_scratch(
            model,
            rome_sequences,
            peer_map,
            wt_val,
            rome_seq_budget,
            eos_id,
            device,
            edit_layer=SCRATCH_EDIT_LAYER,
            checkpoints=SCRATCH_SEQ_CHECKPOINTS,
        )
        rome_sum = _summarize_seq(rome_reports, target_step=args.rome_seq_len, ppl_key="wikitext2_val_ppl", base_ppl=base_ppl)

        covs = estimate_key_covariances_multi(model, wt_train, SCALE_TARGET_LAYERS, device, batch_size=16, max_chunks=128)
        projs, proj_stats_raw = build_nullspace_projectors_multi(covs, ridge_scale=0.05)
        proj_stats = {str(k): v for k, v in proj_stats_raw.items()}
        ns_reports = run_multilayer_nullspace_sequential(
            model,
            ns_sequences,
            peer_map,
            wt_val,
            projs,
            SCALE_TARGET_LAYERS,
            ns_cap,
            eos_id,
            device,
            checkpoints=NS_CHECKPOINTS,
        )
        ns_sum = _summarize_seq(ns_reports, target_step=args.ns_seq_len, ppl_key="wt103_val_ppl", base_ppl=base_ppl)

        overhead_pct = 100.0 * (train_meta[arm_name]["steady_ms_per_step"] / max(1e-6, vanilla_ms) - 1.0)
        arm_payload = {
            "complete": True,
            "seed": args.seed,
            "arm": arm_name,
            "n_params": n_params,
            "init_hash": init_hash,
            "ids_hash": ids_hash,
            "common_known_count": len(common_cases),
            "overhead_pct": round(overhead_pct, 2),
            "train": train_meta[arm_name],
            "quantization": quant,
            "key_geometry": geom_by_layer,
            "projector_stats": proj_stats,
            "single_summary": single_sum,
            "rome_seq_summary": rome_sum,
            "ns_3l_summary": ns_sum,
            "rome_seq_reports": rome_reports,
            "ns_3l_reports": ns_reports,
        }
        atomic_json_gz(out_dir / f"seed{args.seed}_{arm_name}.json.gz", arm_payload)

        l5 = geom_by_layer["5"]
        q_w4a8 = quant["quant_ppl"]["w4a8_g128"]
        res_kurts = [quant["outliers"][str(l)]["res_kurtosis"] for l in ALL_8_LAYERS]
        key_kurts = [quant["outliers"][str(l)]["key_kurtosis"] for l in EVAL_GEOM_LAYERS]
        s15 = single_sum["1.5"]
        print(
            f"EVAL_DONE {arm_name:24s} ovh={overhead_pct:+5.1f}% ppl={base_ppl:6.2f} "
            f"W4A8={q_w4a8['ppl']:6.2f}({q_w4a8['rel_pct']:+.2f}%) "
            f"resK={sum(res_kurts)/len(res_kurts):4.2f} keyK={sum(key_kurts)/len(key_kurts):5.1f} "
            f"L5_SIR={l5['edit_sir_neighborhood']:.2f}/{l5['edit_sir_same_value']:.2f} "
            f"S1.5={s15['success_rate']*100:4.1f}%/nb={s15['nb_t1']*100:4.1f}% "
            f"R32={rome_sum['edited_top1']*100:4.1f}%/p={rome_sum['para_gt']*100:4.1f}%/nb={rome_sum['nb_t1']*100:4.1f}% "
            f"NS48={ns_sum['edited_top1']*100:4.1f}%/p={ns_sum['para_gt']*100:4.1f}%/nb={ns_sum['nb_t1']*100:4.1f}%/kl={ns_sum['nb_kl']:.3f}",
            flush=True,
        )
        summary_all[arm_name] = {
            "overhead_pct": round(overhead_pct, 2),
            "wt103_val_ppl": base_ppl,
            "clean_para_t1": train_meta[arm_name]["clean_cf"]["paraphrase_top1_acc"],
            "clean_para_gt": train_meta[arm_name]["clean_cf"]["paraphrase_true_gt_new_acc"],
            "splice_ood": train_meta[arm_name]["splice_ood"],
            "quant_ppl": quant["quant_ppl"],
            "mean_all8_res_kurt": round(sum(res_kurts) / len(res_kurts), 3),
            "mean_mid4_key_kurt": round(sum(key_kurts) / len(key_kurts), 3),
            "l5_geom": l5,
            "l5_cov_max_eig": proj_stats["5"]["cov_max_eig"],
            "single_1.5": s15,
            "rome_32": rome_sum,
            "ns_48": ns_sum,
        }

        del model, covs, projs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    atomic_json_gz(
        out_dir / f"seed{args.seed}_meta.json.gz",
        {
            "complete": True,
            "seed": args.seed,
            "n_params": n_params,
            "init_hash": init_hash,
            "ids_hash": ids_hash,
            "common_known_count": len(common_cases),
            "calibrated_3l_ns_cap": ns_cap,
            "cal_summary": cal_summary,
            "arms": arms,
            "summary": summary_all,
        },
    )
    print("ALL_ARMS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
