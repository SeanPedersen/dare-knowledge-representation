"""Phase A: Cross-Family Transfer & Scale-Up of Continual DREGA to Llama-3.2-1B (1.24B, 16L).

Executes the full 4-axis continual-learning benchmark with zero inference overhead:
- Model: ``meta-llama/Llama-3.2-1B`` (if ``HF_TOKEN`` is set) or exact ungated mirror
  ``unsloth/Llama-3.2-1B`` (verified ``llama``, 16L, hidden=2048, inter=8192).
- Architecture-matched DREGA & editing block (~50-80% depth):
  ``key_layers = (8, 9, 10, 11, 12, 13)``, ``drega_layers = (9, 10, 11, 12, 13)``,
  ``num_groups = 16`` (16 x 128D), ``trainable_start_layer = 6`` (layers 6..15 + norm).
- Identical 400-step adaptation across ``vanilla_ft`` and ``contrastive_drega_ft``
  (50% WT2 + 50% strictly subject-/case-/prompt-disjoint CF-train, SHA-256 verified;
  ZERO CF-test or ZsRE seen) plus ``pretrained_base``.
- Calibrates 6L Frobenius cap FIRST on 16 disjoint cases (``caps = 0.3, 0.5, 0.7``).
- Evaluates:
  1. Axis 1: Key geometry across ``layers[8..13]`` + WT2 Val PPL parity.
  2. Axis 2: ``4 x 64 = 256`` cumulative CounterFact edits (no reset) at calibrated 6L cap
     across ``base_no_sleep``, ``vanilla_no_sleep``, ``vanilla_cov_refresh``,
     ``drega_no_sleep``, and ``drega_cov_refresh``.
  3. Axis 3: Zero-shot multi-token 3-shot ``ZsRE`` (N=64 single + 32-edit sequential).
  4. Axis 4: Closed-loop 160-event mixed stream (64 known + 64 conflict + 32 novel) on
     ``contrastive_drega_ft`` comparing ``always_write``, ``oracle_gate``, and live ``nll_gate``
     (with ``tau_nll`` calibrated strictly on a disjoint 80-event val split).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_qwen_contrastive_drega import ARM_TO_MODE  # noqa: E402
from exp_qwen_continual_m2 import (  # noqa: E402
    build_closed_loop_events,
    collate_statement_pair_batch,
)
from exp_qwen_drega_edit import evaluate_wikitext_ppl, filter_known_cases  # noqa: E402
from kr.closed_loop import (  # noqa: E402
    calibrate_gate_thresholds,
    evaluate_detection_aurocs,
    run_closed_loop_stream,
    score_statement_batch,
)
from kr.continual_eval import (  # noqa: E402
    eval_controls_batched,
    load_disjoint_counterfact_pools,
    measure_multilayer_key_geometry,
    run_multiwave_sleep_loop,
)
from kr.llama_utils import (  # noqa: E402
    MODEL_PRESETS,
    ModelPreset,
    build_wikitext_chunks_for_tokenizer,
    choose_projector_dtype,
    is_low_vram_gpu,
    load_preset_model_and_tokenizer,
    load_trainable_slice,
    save_trainable_slice,
    select_calibrated_cap,
)
from kr.multihop_eval import load_zsre_multitoken_cases, run_zsre_multitoken_eval  # noqa: E402
from kr.nullspace_edit import (  # noqa: E402
    build_nullspace_projectors_multi,
    edit_qwen_mlp_nullspace_multi,
    estimate_key_covariances_multi,
)
from kr.qwen_drega import DirectKeyDREGAAdapter, sample_content_positions  # noqa: E402
from kr.qwen_scratch import amp_dtype_safe, atomic_json_gz  # noqa: E402

DEFAULT_ARMS = ("pretrained_base", "vanilla_ft", "contrastive_drega_ft")
AXIS2_SPECS = (
    ("base_no_sleep", "pretrained_base", "no_sleep"),
    ("vanilla_no_sleep", "vanilla_ft", "no_sleep"),
    ("vanilla_cov_refresh", "vanilla_ft", "cov_refresh_only"),
    ("drega_no_sleep", "contrastive_drega_ft", "no_sleep"),
    ("drega_cov_refresh", "contrastive_drega_ft", "cov_refresh_only"),
)
AXIS4_POLICIES = ("always_write", "oracle_gate", "nll_gate")


def adapt_preset_arm(
    base_slice_path: Path,
    model,
    preset: ModelPreset,
    arm: str,
    train_chunks: torch.Tensor,
    train_pairs: list[dict],
    period_id: int,
    pad_id: int,
    args,
    device: torch.device,
) -> tuple[float, dict, str, DirectKeyDREGAAdapter | None]:
    """Adapt ``layers[trainable_start..end] + norm`` on identical 50/50 WT2 + disjoint CF-train."""
    load_trainable_slice(model, base_slice_path)
    if arm == "pretrained_base":
        return 0.0, {}, "", None

    mode = ARM_TO_MODE[arm]
    for p in model.parameters():
        p.requires_grad_(False)
    for idx in range(preset.trainable_start_layer, preset.expected_layers):
        for p in model.model.layers[idx].parameters():
            p.requires_grad_(True)
    for p in model.model.norm.parameters():
        p.requires_grad_(True)

    use_gc = is_low_vram_gpu(device)
    if use_gc and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    torch.manual_seed(args.seed + 303)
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

    trainable = [p for p in model.parameters() if p.requires_grad] + list(adapter.parameters())
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=(not use_gc)
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
    dtype = amp_dtype_safe(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    wt_gen = torch.Generator(device="cpu").manual_seed(args.seed + 7819)
    cf_gen = torch.Generator(device="cpu").manual_seed(args.seed + 8821)
    pos_gen = torch.Generator(device="cpu").manual_seed(args.seed + 9911)
    sampling = hashlib.sha256()

    torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    adapter.train()
    diagnostics: dict[str, dict] = {}

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ramp = min(1.0, step / max(1, min(50, args.steps // 4)))

        wt_idx = torch.randint(0, len(train_chunks), (args.batch_size,), generator=wt_gen)
        if step in (1, args.steps):
            sampling.update(wt_idx.numpy().tobytes())
        wt_batch = train_chunks[wt_idx].to(device)
        wt_inp, wt_tgt = wt_batch[:, :-1], wt_batch[:, 1:]
        wt_mask = torch.ones_like(wt_inp)
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            wt_hidden = model.model(input_ids=wt_inp, attention_mask=wt_mask, use_cache=False).last_hidden_state
            wt_ce = sum(
                F.cross_entropy(model.lm_head(wt_hidden[b]), wt_tgt[b])
                for b in range(wt_hidden.shape[0])
            ) / float(wt_hidden.shape[0])
        rows, cols, docs = sample_content_positions(wt_mask, tokens_per_seq=2, generator=pos_gen)
        wt_aux, wt_stats = adapter.compute_loss(rows, cols, docs, ramp=ramp * 0.5, update_queues=False)
        wt_loss = 0.5 * (wt_ce.float() + wt_aux)
        if not bool(torch.isfinite(wt_loss)):
            raise RuntimeError(f"Non-finite WT loss for {arm} at step {step}")
        wt_ce_val = float(wt_ce.detach())
        scaler.scale(wt_loss).backward()
        del wt_hidden, wt_ce, wt_aux, wt_loss
        adapter._captured_hidden.clear()
        adapter._captured_keys.clear()

        cf_idx = torch.randint(0, len(train_pairs), (args.pair_batch_size,), generator=cf_gen)
        if step in (1, args.steps):
            sampling.update(cf_idx.numpy().tobytes())
        batch_pairs = [train_pairs[int(i)] for i in cf_idx]
        cf_inp, cf_tgt, cf_mask, main_pos, para_pos, main_ans_pos = collate_statement_pair_batch(
            batch_pairs, period_id, pad_id, device
        )
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            cf_hidden = model.model(input_ids=cf_inp, attention_mask=cf_mask, use_cache=False).last_hidden_state
            valid_mask = cf_tgt.reshape(-1) != pad_id
            cf_ce = F.cross_entropy(
                model.lm_head(cf_hidden.reshape(-1, cf_hidden.shape[-1])[valid_mask]),
                cf_tgt.reshape(-1)[valid_mask],
            )

        stmt_rows = torch.arange(len(batch_pairs), device=device)
        stmt_ebm = adapter.compute_statement_ebm_loss(stmt_rows, main_ans_pos, update_queues=True, clear_captures=False)
        cf_aux, cf_stats = adapter.compute_contrastive_pair_loss(
            main_pos,
            para_pos,
            ramp=ramp,
            pos_weight=args.pos_weight,
            pos_margin=args.pos_margin,
            update_queues=True,
        )
        cf_total_aux = cf_aux + ramp * args.stmt_ebm_weight * stmt_ebm
        cf_loss = 0.5 * (cf_ce.float() + cf_total_aux)
        if not bool(torch.isfinite(cf_loss)):
            raise RuntimeError(f"Non-finite CF loss for {arm} at step {step}")
        cf_ce_val = float(cf_ce.detach())
        stmt_ebm_val = float(stmt_ebm.detach())
        scaler.scale(cf_loss).backward()
        del cf_hidden, cf_ce, stmt_ebm, cf_aux, cf_total_aux, cf_loss
        adapter._captured_hidden.clear()
        adapter._captured_keys.clear()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            schedule.step()

        if step in (1, args.steps):
            diagnostics[str(step)] = {
                "wt_ce": wt_ce_val,
                "cf_ce": cf_ce_val,
                "stmt_ebm": stmt_ebm_val,
                **wt_stats,
                **cf_stats,
            }
        if step % 100 == 0 or step == args.steps:
            print(
                f"LLAMA_ADAPT {arm} step={step} wt_ce={wt_ce_val:.3f} "
                f"cf_ce={cf_ce_val:.3f} stmt_ebm={stmt_ebm_val:.4f} "
                f"pos={cf_stats.get('cf_pos_loss', 0.0):.4f} neg={cf_stats.get('cf_neg_loss', 0.0):.4f}",
                flush=True,
            )

    if use_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    adapter.remove()
    saved_adapter = adapter.cpu().eval() if mode == "direct_key_drega" else None
    del optimizer, schedule
    if saved_adapter is None:
        del adapter
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    model.eval()
    return elapsed, diagnostics, sampling.hexdigest(), saved_adapter


def run_6l_cap_calibration(
    model,
    cal_cases: list[dict],
    key_layers: tuple[int, ...],
    projectors: dict[int, torch.Tensor],
    pad_id: int,
    caps: tuple[float, ...],
    step_size: float,
    edit_steps: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Calibrate 6L distributed null-space Frobenius caps on disjoint CounterFact cases."""
    pre = eval_controls_batched(model, cal_cases, pad_id, device)
    originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in key_layers}
    out: dict[str, dict[str, float]] = {}

    try:
        for cap in caps:
            succ = steps_sum = para_gt = para_t1 = para_tot = nb_t1_pre = nb_t1_pres = nb_gt_pre = nb_gt_pres = 0
            kl_sum = 0.0
            for idx, case in enumerate(cal_cases):
                with torch.no_grad():
                    for l, orig in originals.items():
                        model.model.layers[l].mlp.down_proj.weight.copy_(orig)
                res = edit_qwen_mlp_nullspace_multi(
                    model,
                    key_layers,
                    case["prompt_ids"],
                    case["new_id"],
                    pad_id,
                    device,
                    projectors=projectors,
                    max_total_norm=cap,
                    step_size=step_size,
                    max_steps=edit_steps,
                    target_probability=0.8,
                    rank_one=True,
                )
                post = eval_controls_batched(model, [case], pad_id, device)[0]
                succ += int(res["success"])
                steps_sum += int(res["steps"])
                para_gt += int(post["para_new_gt_true"].sum())
                para_t1 += int(post["para_argmax_new"].sum())
                para_tot += int(post["para_new_gt_true"].numel())
                m_gt = pre[idx]["nb_true_gt_new"]
                m_t1 = pre[idx]["nb_argmax_true"]
                nb_gt_pre += int(m_gt.sum())
                nb_gt_pres += int(post["nb_true_gt_new"][m_gt].sum())
                nb_t1_pre += int(m_t1.sum())
                nb_t1_pres += int(post["nb_argmax_true"][m_t1].sum())
                pre_lp = pre[idx]["nb_logp"].float()
                post_lp = post["nb_logp"].float()
                kl = (pre_lp.exp() * (pre_lp - post_lp)).sum(dim=-1)
                kl_sum += float(kl.mean())

            out[str(cap)] = {
                "n": len(cal_cases),
                "success_rate": succ / max(1, len(cal_cases)),
                "mean_steps": steps_sum / max(1, len(cal_cases)),
                "para_gt": para_gt / max(1, para_tot),
                "para_top1": para_t1 / max(1, para_tot),
                "nb_gt": nb_gt_pres / max(1, nb_gt_pre),
                "nb_top1": nb_t1_pres / max(1, nb_t1_pre),
                "nb_kl": kl_sum / max(1, len(cal_cases)),
            }
    finally:
        with torch.no_grad():
            for l, orig in originals.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(orig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--direct-weight", type=float, default=0.10)
    parser.add_argument("--readout-interf-weight", type=float, default=0.15)
    parser.add_argument("--key-interf-weight", type=float, default=3.6)
    parser.add_argument("--pos-weight", type=float, default=1.8)
    parser.add_argument("--pos-margin", type=float, default=0.85)
    parser.add_argument("--stmt-ebm-weight", type=float, default=0.15)
    parser.add_argument("--key-top-k", type=int, default=8)
    parser.add_argument("--ridge-scale", type=float, default=0.05)
    parser.add_argument("--edited-cov-weight", type=float, default=0.5)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--edit-step-size", type=float, default=0.15)
    parser.add_argument("--mt-budget", type=float, default=1.2)
    parser.add_argument("--mt-step-size", type=float, default=0.20)
    parser.add_argument("--mt-edit-steps", type=int, default=25)
    parser.add_argument("--waves", type=int, default=4)
    parser.add_argument("--wave-size", type=int, default=64)
    parser.add_argument("--zsre-single-n", type=int, default=64)
    parser.add_argument("--zsre-seq-n", type=int, default=32)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/llama32_1b_continual"))
    args = parser.parse_args()

    preset = MODEL_PRESETS["llama32_1b"]
    selected = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # T4 (16 GB) safety: halve micro-batch if low VRAM; L4 (24 GB) keeps full batch_size=8.
    if is_low_vram_gpu(device):
        args.batch_size = min(args.batch_size, 4)
        args.pair_batch_size = min(args.pair_batch_size, 4)

    model, tokenizer, resolved_repo = load_preset_model_and_tokenizer(preset, device=device, model_dtype=torch.float32)
    pad_id = int(tokenizer.pad_token_id)
    prepend_bos = tokenizer.bos_token_id is not None
    period_ids = tokenizer.encode(".", add_special_tokens=False)
    period_id = int(period_ids[0]) if period_ids else int(tokenizer.eos_token_id)
    proj_dtype = choose_projector_dtype(device, preset.expected_intermediate_size)
    print(
        f"LLAMA_MODEL repo={resolved_repo} device={torch.cuda.get_device_name()} "
        f"amp={amp_dtype_safe(device)} proj_dtype={proj_dtype} bos={prepend_bos} "
        f"key_layers={preset.key_layers} drega_layers={preset.drega_layers} groups={preset.num_groups}x{preset.expected_hidden_size // preset.num_groups}",
        flush=True,
    )

    train_chunks = build_wikitext_chunks_for_tokenizer(tokenizer, "train", args.seq_len, max_chunks=2500, prepend_bos=prepend_bos)
    val_chunks = build_wikitext_chunks_for_tokenizer(tokenizer, "validation", args.seq_len, max_chunks=128, prepend_bos=prepend_bos)
    train_pairs, eval_candidates = load_disjoint_counterfact_pools(
        tokenizer,
        max_eval_candidates=6000,
        max_train_pairs=5000,
        train_tail_eval_rows=5000,
        prepend_bos=prepend_bos,
    )
    train_subjects = {p["subject"].strip().lower() for p in train_pairs}
    zsre_all = load_zsre_multitoken_cases(
        tokenizer,
        excluded_subjects=train_subjects,
        max_cases=128,
        min_answer_tokens=2,
        max_answer_tokens=8,
        prepend_bos=prepend_bos,
    )
    print(
        f"LLAMA_DATA wt2_train={len(train_chunks)} wt2_val={len(val_chunks)} "
        f"cf_train={len(train_pairs)} cf_eval={len(eval_candidates)} zsre_mt={len(zsre_all)} (disjoint verified)",
        flush=True,
    )

    ckpt_dir = args.output_dir / "ckpts"
    base_slice_path = ckpt_dir / "base_trainable.pt"
    if not base_slice_path.exists():
        save_trainable_slice(model, base_slice_path, preset.trainable_start_layer)

    def load_arm_weights(arm_name: str) -> None:
        if arm_name == "pretrained_base":
            load_trainable_slice(model, base_slice_path)
        else:
            load_trainable_slice(model, ckpt_dir / f"{arm_name}.pt")

    meta = {
        "complete": False,
        "preset": preset.name,
        "resolved_model_id": resolved_repo,
        "model_type": str(model.config.model_type),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "hidden_size": int(model.config.hidden_size),
        "intermediate_size": int(model.config.intermediate_size),
        "num_groups": preset.num_groups,
        "slot_dim": preset.expected_hidden_size // preset.num_groups,
        "key_layers": list(preset.key_layers),
        "drega_layers": list(preset.drega_layers),
        "trainable_start_layer": preset.trainable_start_layer,
        "prepend_bos": prepend_bos,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype_safe(device)),
        "projector_dtype": str(proj_dtype),
        "ridge_scale": args.ridge_scale,
        "edited_cov_weight": args.edited_cov_weight,
        "mt_budget": args.mt_budget,
        "waves": args.waves,
        "wave_size": args.wave_size,
        "disjoint_verified": True,
        "arms": list(selected),
        "sampling_sha256": None,
        "calibrated_6l_cap": None,
        "methods": {},
        "geometry": {},
        "nullspace_stats": {},
        "calibration_complete": False,
        "completed_axis2_conditions": [],
        "completed_axis3_arms": [],
        "axis4_complete": False,
    }

    # Stage 1: Adapt arms (resuming already-saved arms on SSD if present) and build common-known pools.
    import gzip
    import json

    meta_path = args.output_dir / f"seed{args.seed}_meta.json.gz"
    prev_meta: dict = {}
    if meta_path.exists():
        try:
            with gzip.open(meta_path, "rt") as handle:
                prev_meta = json.load(handle)
        except Exception:
            prev_meta = {}

    known_sets: dict[str, set[int]] = {}
    drega_known_indices: list[int] = []
    drega_adapter_cpu: DirectKeyDREGAAdapter | None = None
    fp: str | None = prev_meta.get("sampling_sha256")
    if fp:
        meta["sampling_sha256"] = fp

    for arm in selected:
        can_resume = (
            arm != "contrastive_drega_ft"
            and arm in prev_meta.get("methods", {})
            and (arm == "pretrained_base" or (ckpt_dir / f"{arm}.pt").exists())
        )
        if can_resume:
            load_arm_weights(arm)
            known = filter_known_cases(model, eval_candidates, pad_id, device)
            known_sets[arm] = set(known)
            meta["methods"][arm] = prev_meta["methods"][arm]
            print(
                f"LLAMA_ARM_RESUMED {arm} ppl={meta['methods'][arm]['wikitext2_val_ppl']:.3f} "
                f"known={len(known)}/{len(eval_candidates)}",
                flush=True,
            )
            atomic_json_gz(meta_path, meta)
            continue

        torch.cuda.empty_cache()
        elapsed, diag, local_fp, saved_adapter = adapt_preset_arm(
            base_slice_path, model, preset, arm, train_chunks, train_pairs, period_id, pad_id, args, device
        )
        if local_fp:
            if fp is not None and local_fp != fp:
                raise RuntimeError("LM batch sampling order mismatch across arms")
            fp = local_fp
            meta["sampling_sha256"] = fp
        if saved_adapter is not None:
            drega_adapter_cpu = saved_adapter

        val_ppl = evaluate_wikitext_ppl(model, val_chunks, device)
        known = filter_known_cases(model, eval_candidates, pad_id, device)
        known_sets[arm] = set(known)
        if arm == "contrastive_drega_ft":
            drega_known_indices = known
        meta["methods"][arm] = {
            "train_seconds": elapsed,
            "wikitext2_val_ppl": val_ppl,
            "cf_known_top1": len(known),
            "cf_candidates": len(eval_candidates),
            "diagnostics": diag,
        }
        if arm != "pretrained_base":
            save_trainable_slice(model, ckpt_dir / f"{arm}.pt", preset.trainable_start_layer)
        print(
            f"LLAMA_ARM_READY {arm} ppl={val_ppl:.3f} known={len(known)}/{len(eval_candidates)} time={elapsed:.1f}s",
            flush=True,
        )
        atomic_json_gz(meta_path, meta)

    common_all = sorted(set.intersection(*(known_sets[a] for a in selected)))
    common_ft = sorted(set.intersection(*(known_sets[a] for a in selected if a != "pretrained_base")))
    meta["common_known_all_arms"] = len(common_all)
    meta["common_known_ft_arms"] = len(common_ft)
    print(f"LLAMA_POOLS common_all={len(common_all)} common_ft={len(common_ft)}", flush=True)

    cal_n = 16
    total_edits = args.waves * args.wave_size
    if len(common_all) < cal_n + total_edits:
        raise RuntimeError(
            f"Insufficient common_all pool ({len(common_all)}) for {cal_n} cal + {total_edits} Axis-2 edits"
        )
    order_all = torch.randperm(len(common_all), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
    cal_cases = [eval_candidates[common_all[i]] for i in order_all[:cal_n]]
    axis2_cases = [eval_candidates[common_all[i]] for i in order_all[cal_n : cal_n + total_edits]]
    axis2_waves = [axis2_cases[w * args.wave_size : (w + 1) * args.wave_size] for w in range(args.waves)]
    meta["axis2_case_ids_hash"] = hashlib.sha256(
        ",".join(str(c["case_id"]) for c in axis2_cases).encode()
    ).hexdigest()[:16]
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

    # Stage 2 (Axis 1 + Cap Calibration FIRST): Key geometry on layers[8..13] & 6L cap sweep (0.3, 0.5, 0.7).
    calibration: dict[str, dict[str, dict[str, float]]] = {}
    for arm in selected:
        load_arm_weights(arm)
        geom = measure_multilayer_key_geometry(model, axis2_cases[:64], preset.key_layers, pad_id, device)
        meta["geometry"][arm] = geom
        print(
            f"LLAMA_GEOM {arm} mean_rank={geom['mean_rank']:.1f} mean_para={geom['mean_para_cos']:.3f} "
            f"mean_nb={geom['mean_nb_overlap']:.3f} mean_sv={geom['mean_sv_overlap']:.3f} "
            f"mean_SIR_nb={geom['mean_sir_neighborhood']:.3f} mean_SIR_sv={geom['mean_sir_same_value']:.3f}",
            flush=True,
        )

        if arm in ("vanilla_ft", "contrastive_drega_ft"):
            covs = estimate_key_covariances_multi(model, train_chunks, preset.key_layers, device, batch_size=8, max_chunks=24)
            projectors, ns_stats = build_nullspace_projectors_multi(
                covs, ridge_scale=args.ridge_scale, projector_dtype=proj_dtype, free_covs=True
            )
            del covs
            meta["nullspace_stats"][arm] = {
                str(l): {k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()}
                for l, st in ns_stats.items()
            }
            calibration[arm] = run_6l_cap_calibration(
                model,
                cal_cases,
                preset.key_layers,
                projectors,
                pad_id,
                preset.calibration_caps,
                args.edit_step_size,
                args.edit_steps,
                device,
            )
            del projectors
            torch.cuda.empty_cache()
            for cap_s, row in calibration[arm].items():
                print(
                    f"LLAMA_CAL {arm} cap={cap_s} succ={row['success_rate']:.3f} "
                    f"para_gt={row['para_gt']:.3f} nb_t1={row['nb_top1']:.3f} nbKL={row['nb_kl']:.3f}",
                    flush=True,
                )

    cal_source = calibration.get("contrastive_drega_ft") or calibration.get("vanilla_ft") or {}
    calibrated_cap = select_calibrated_cap(cal_source, caps=preset.calibration_caps)
    meta["calibrated_6l_cap"] = calibrated_cap
    meta["calibration_complete"] = True
    atomic_json_gz(
        args.output_dir / f"seed{args.seed}_calibration.json.gz",
        {"complete": True, "selected_cap": calibrated_cap, "calibration": calibration},
    )
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
    print(f"LLAMA_CAL_SELECTED calibrated_6l_cap={calibrated_cap}", flush=True)

    # Stage 3 (Axis 2): 4 x 64 = 256 cumulative CounterFact edits without reset at calibrated 6L cap.
    for cond_name, arm_name, policy in AXIS2_SPECS:
        if arm_name not in selected:
            continue
        load_arm_weights(arm_name)
        a2_res = run_multiwave_sleep_loop(
            model,
            axis2_waves,
            train_chunks,
            val_chunks,
            evaluate_wikitext_ppl,
            pad_id,
            condition=policy,
            layer_indices=preset.key_layers,
            drega_layers=preset.drega_layers,
            num_groups=preset.num_groups,
            projector_dtype=proj_dtype,
            ridge_scale=args.ridge_scale,
            edited_cov_weight=args.edited_cov_weight,
            max_total_norm=calibrated_cap,
            step_size=args.edit_step_size,
            edit_steps=args.edit_steps,
            device=device,
            seed=args.seed,
        )
        post_geom = measure_multilayer_key_geometry(model, axis2_cases[:64], preset.key_layers, pad_id, device)
        payload = {
            "complete": True,
            "seed": args.seed,
            "name": cond_name,
            "arm": arm_name,
            "policy": policy,
            "max_total_norm": calibrated_cap,
            "result": a2_res,
            "post_256_geometry": {
                "mean_rank": post_geom["mean_rank"],
                "mean_para_cos": post_geom["mean_para_cos"],
                "mean_nb_overlap": post_geom["mean_nb_overlap"],
                "mean_sv_overlap": post_geom["mean_sv_overlap"],
                "mean_sir_neighborhood": post_geom["mean_sir_neighborhood"],
                "mean_sir_same_value": post_geom["mean_sir_same_value"],
            },
        }
        sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_a2_{cond_name}.json.gz", payload)
        meta["completed_axis2_conditions"].append(cond_name)
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

        last = a2_res["stages"][-1]
        w1 = last["per_wave_retention"]["wave_1"]
        print(
            f"LLAMA_A2_DONE {cond_name} @256 cap={calibrated_cap} "
            f"t1={last['edited_top1_retention']:.3f} gt={last['edited_gt_retention']:.3f} "
            f"w1_t1={w1['top1']:.3f} para={last['paraphrase_gt_retention']:.3f}/{last['paraphrase_top1_retention']:.3f} "
            f"nb={last['nb_gt_preservation']:.3f}/{last['nb_top1_preservation']:.3f} "
            f"nbKL={last['nb_mean_kl']:.3f} dPPL={last['delta_ppl']:+.3f} sz={sz}B",
            flush=True,
        )

    # Stage 4 (Axis 3): Zero-shot multi-token 3-shot ZsRE (N=64 single + 32-edit sequential).
    zsre_single = zsre_all[: args.zsre_single_n]
    zsre_seq = zsre_all[: args.zsre_seq_n]
    meta["zsre_single_n"] = len(zsre_single)
    meta["zsre_seq_n"] = len(zsre_seq)
    for arm in selected:
        load_arm_weights(arm)
        covs = estimate_key_covariances_multi(model, train_chunks, preset.key_layers, device, batch_size=8, max_chunks=24)
        projectors, _ = build_nullspace_projectors_multi(
            covs, ridge_scale=args.ridge_scale, projector_dtype=proj_dtype, free_covs=True
        )
        del covs
        zsre_res = run_zsre_multitoken_eval(
            model,
            zsre_single,
            zsre_seq,
            preset.key_layers,
            projectors,
            tokenizer,
            pad_id,
            max_total_norm=args.mt_budget,
            step_size=args.mt_step_size,
            edit_steps=args.mt_edit_steps,
            device=device,
        )
        del projectors
        torch.cuda.empty_cache()

        a3_payload = {"complete": True, "seed": args.seed, "arm": arm, "zsre": zsre_res}
        sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_a3_{arm}.json.gz", a3_payload)
        meta["completed_axis3_arms"].append(arm)
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

        zs = zsre_res["single"]
        z32 = zsre_res["sequential"][-1]
        print(
            f"LLAMA_A3_DONE {arm} ZsRE_1(em={zs['edit_em']:.3f},repEM={zs['rephrase_em']:.3f},locF1={zs['locality_unchanged_f1']:.3f}) "
            f"ZsRE_32(em={z32['edit_em']:.3f},f1={z32['edit_f1']:.3f},repEM={z32['rephrase_em']:.3f},repF1={z32['rephrase_f1']:.3f}) sz={sz}B",
            flush=True,
        )

    # Stage 5 (Axis 4): Closed-loop 160-event mixed stream on contrastive_drega_ft at calibrated 6L cap.
    if drega_adapter_cpu is not None and "contrastive_drega_ft" in selected:
        load_arm_weights("contrastive_drega_ft")
        adapter = drega_adapter_cpu.to(device).eval()

        cal_ids = {c["case_id"] for c in cal_cases}
        val_events, val_ids = build_closed_loop_events(
            eval_candidates,
            drega_known_indices,
            seed=args.seed + 500,
            n_known=32,
            n_conflict=32,
            n_novel=16,
            exclude_case_ids=cal_ids,
        )
        test_events, _ = build_closed_loop_events(
            eval_candidates,
            drega_known_indices,
            seed=args.seed + 900,
            n_known=64,
            n_conflict=64,
            n_novel=32,
            exclude_case_ids=cal_ids | val_ids,
        )

        adapter._attach(model)
        val_scores = score_statement_batch(model, adapter, val_events, pad_id, device, batch_size=32)
        test_scores = score_statement_batch(model, adapter, test_events, pad_id, device, batch_size=32)
        adapter.remove()

        thresholds = calibrate_gate_thresholds(val_scores, [e["category"] for e in val_events])
        val_aurocs = evaluate_detection_aurocs(val_scores, [e["category"] for e in val_events], thresholds["combo_stats"])
        test_aurocs = evaluate_detection_aurocs(test_scores, [e["category"] for e in test_events], thresholds["combo_stats"])
        print(
            f"LLAMA_A4_AUROC overall(E={test_aurocs['drega_energy']['overall_auroc']:.3f}, "
            f"NLL={test_aurocs['token_nll']['overall_auroc']:.3f}, MSP={test_aurocs['one_minus_msp']['overall_auroc']:.3f}) "
            f"conflict(E={test_aurocs['drega_energy']['conflict_auroc']:.3f}, NLL={test_aurocs['token_nll']['conflict_auroc']:.3f}) "
            f"novel(E={test_aurocs['drega_energy']['novel_auroc']:.3f}, NLL={test_aurocs['token_nll']['novel_auroc']:.3f})",
            flush=True,
        )

        covs = estimate_key_covariances_multi(model, train_chunks, preset.key_layers, device, batch_size=8, max_chunks=24)
        projectors, _ = build_nullspace_projectors_multi(
            covs, ridge_scale=args.ridge_scale, projector_dtype=proj_dtype, free_covs=True
        )
        del covs

        policy_results = {}
        for pol in AXIS4_POLICIES:
            res = run_closed_loop_stream(
                model,
                adapter,
                test_events,
                policy=pol,
                thresholds=thresholds,
                layer_indices=preset.key_layers,
                projectors=projectors,
                val_chunks=val_chunks,
                eval_ppl_fn=evaluate_wikitext_ppl,
                pad_id=pad_id,
                max_total_norm=calibrated_cap,
                step_size=args.edit_step_size,
                edit_steps=args.edit_steps,
                device=device,
            )
            policy_results[pol] = res
            print(
                f"LLAMA_A4_POLICY {pol} writes={res['writes_total']}/{res['stream_len']} "
                f"saved={res['write_compute_saved_frac']:.3f} fp_known={res['false_write_rate_known']:.3f} "
                f"acc={res['overall_stream_acc']:.3f} (k={res['known_consistent_acc']:.3f},c={res['conflicting_acc']:.3f},n={res['novel_acc']:.3f}) "
                f"nb_t1={res['nb_top1_preservation']:.3f} nbKL={res['nb_mean_kl']:.3f} dPPL={res['delta_ppl']:+.3f}",
                flush=True,
            )
        del projectors
        torch.cuda.empty_cache()

        a4_payload = {
            "complete": True,
            "seed": args.seed,
            "max_total_norm": calibrated_cap,
            "val_stream_len": len(val_events),
            "test_stream_len": len(test_events),
            "thresholds": thresholds,
            "val_aurocs": val_aurocs,
            "test_aurocs": test_aurocs,
            "policies": policy_results,
        }
        sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_a4_closed_loop.json.gz", a4_payload)
        meta["axis4_complete"] = True
        print(f"LLAMA_A4_SAVED sz={sz}B", flush=True)

    meta["complete"] = True
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
    print("LLAMA_BENCHMARK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
