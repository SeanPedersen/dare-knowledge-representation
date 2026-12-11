"""Head-to-head from-scratch validation of 100% unlabeled, scale-native DREGA variants.

Compares four strictly paired ~56.2M Qwen2ForCausalLM arms trained from scratch
on real WikiText-103 prose (80% stream) + canonical factual statements (20% stream,
ZERO paraphrase prompts, ZERO neighborhood prompts, ZERO labeled pairs):

1. ``vanilla``           Standard dense Qwen2ForCausalLM (LM CE only).
2. ``drega_scale``        Dense Qwen2ForCausalLM + lean zero-EBM DREGAScaleAdapter on
                         layers[4,5,6] (16x32D orthogonal Fac + cross-doc top-8 key
                         repulsion + 100% unlabeled same-doc distant repeat alignment;
                         all hooks removed at inference -> zero overhead).
3. ``sdr_swiglu``        Native SDR-SwiGLU (magnitude Top-k sparse keys annealed from
                         2048 -> 256 [87.5% sparse] across all 8 layers + Switch load
                         balancing; zero contrastive loss, zero slot loss).
4. ``sdr_drega_hybrid``   Native SDR-SwiGLU + lean DREGAScaleAdapter (orthogonal Fac +
                         same-doc distant repeat alignment + light cross-doc repulsion).

All four arms share identical fp32 parameter initialization, identical parameter count,
and bit-identical SHA-256-verified LM batches. Evaluates WikiText-103 Val PPL, wall-clock
overhead, multi-layer key geometry, single-fact ROME edits, 3x32 sequential ROME edits,
and 2x48 multi-layer (3L) WikiText-103 null-space sequential edits.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from kr.drega_scale import (  # noqa: E402
    SCALE_ARM_OVERRIDES,
    SCALE_ARMS,
    SCALE_TARGET_LAYERS,
    DREGAScaleAdapter,
    anneal_sdr_gates,
    attach_sdr_swiglu,
    build_content_token_mask,
    collect_sdr_lb_loss,
    find_same_doc_repeat_pairs_static,
)
from kr.nullspace_edit import (  # noqa: E402
    build_nullspace_projectors_multi,
    edit_qwen_mlp_nullspace_multi,
    estimate_key_covariances_multi,
)
from kr.qwen_drega import next_token_logits_batch, sample_content_positions_fast  # noqa: E402
from kr.qwen_scratch import (  # noqa: E402
    SCRATCH_EDIT_LAYER,
    SCRATCH_SEQ_CHECKPOINTS,
    _eval_case_controls_extended,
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

WT_STREAM_WEIGHT = 0.80
FACT_STREAM_WEIGHT = 0.20
NS_CHECKPOINTS = (1, 8, 16, 24, 32, 48)


def build_wikitext103_chunks(
    tokenizer,
    split: str,
    seq_len: int = 256,
    max_chunks: int | None = None,
) -> torch.Tensor:
    """Fast batched tokenization of WikiText-103 into contiguous ``[N, seq_len + 1]`` chunks."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    texts = [row["text"].strip() for row in ds if isinstance(row.get("text"), str) and len(row["text"].strip()) >= 40]
    eos_id = int(tokenizer.eos_token_id)
    stride = seq_len + 1
    need_tokens = (max_chunks * stride) if max_chunks is not None else None

    all_ids: list[int] = []
    batch_size = 2048
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[start : start + batch_size],
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        for seq in enc:
            if seq:
                all_ids.extend(seq)
                all_ids.append(eos_id)
        if need_tokens is not None and len(all_ids) >= need_tokens:
            break

    n_chunks = len(all_ids) // stride
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)
    if n_chunks == 0:
        raise RuntimeError(f"No complete chunks built for WikiText-103 split={split}")
    return torch.tensor(all_ids[: n_chunks * stride], dtype=torch.long).reshape(n_chunks, stride)


def _build_optimizer(model: torch.nn.Module, adapter: torch.nn.Module | None, lr: float, weight_decay: float):
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    if adapter is not None:
        for param in adapter.parameters():
            if param.requires_grad:
                no_decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


@torch.no_grad()
def measure_key_sparsity_and_dead_neurons(
    model: torch.nn.Module,
    val_chunks: torch.Tensor,
    layer_indices: tuple[int, ...],
    device: torch.device,
    max_chunks: int = 32,
    batch_size: int = 16,
) -> dict[str, dict[str, float]]:
    """Measure exact zero-fraction and dead-channel fraction of SwiGLU keys entering ``down_proj``."""
    model.eval()
    dtype = amp_dtype_safe(device)
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for l in layer_indices:
        def _hook(_mod, inputs, idx=l):
            captured[idx] = inputs[0]
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_hook))

    zero_counts = {l: 0 for l in layer_indices}
    elem_counts = {l: 0 for l in layer_indices}
    channel_hits: dict[int, torch.Tensor] = {}
    try:
        n_chunks = min(len(val_chunks), max_chunks)
        for start in range(0, n_chunks, batch_size):
            batch = val_chunks[start : start + batch_size].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                model(input_ids=batch[:, :-1], use_cache=False)
            for l in layer_indices:
                k = captured[l].detach().float()
                nonzero = k.abs() > 1e-8
                zero_counts[l] += int((~nonzero).sum().item())
                elem_counts[l] += int(k.numel())
                hits = nonzero.reshape(-1, k.shape[-1]).any(dim=0)
                channel_hits[l] = hits if l not in channel_hits else (channel_hits[l] | hits)
            captured.clear()
    finally:
        for h in handles:
            h.remove()

    return {
        str(l): {
            "exact_zero_frac": zero_counts[l] / max(1, elem_counts[l]),
            "alive_channel_frac": float(channel_hits[l].float().mean().item()) if l in channel_hits else 1.0,
        }
        for l in layer_indices
    }


def build_arm_model(
    arm: str,
    base_state: dict[str, torch.Tensor],
    vocab_size: int,
    eos_id: int,
    sdr_k: int,
    device: torch.device,
    active_k: int | None = None,
):
    """Instantiate a fresh arm model with bit-identical fp32 weights and optional SDR-SwiGLU gates."""
    model = build_small_qwen_model(vocab_size=vocab_size, eos_token_id=eos_id, seed=0, max_position_embeddings=512)
    gates = []
    if arm in ("sdr_swiglu", "sdr_drega_hybrid"):
        gates = attach_sdr_swiglu(model, target_k=sdr_k)
        if active_k is not None:
            for g in gates:
                g.set_active_k(active_k)
    missing, unexpected = model.load_state_dict(base_state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State mismatch for {arm}: missing={missing}, unexpected={unexpected}")
    return model.to(device), gates


def train_scale_arm(
    arm: str,
    base_state: dict[str, torch.Tensor],
    vocab_size: int,
    eos_id: int,
    train_chunks: torch.Tensor,
    content_mask: torch.Tensor,
    cf_eval_facts: list[dict],
    args,
    device: torch.device,
) -> tuple[torch.nn.Module, float, dict, str, int]:
    """Train one 100% unlabeled from-scratch arm with bit-identical LM batches."""
    model, sdr_gates = build_arm_model(arm, base_state, vocab_size, eos_id, args.sdr_k, device)
    for p in model.parameters():
        p.requires_grad_(True)

    adapter: DREGAScaleAdapter | None = None
    if arm in ("drega_scale", "sdr_drega_hybrid") or arm in SCALE_ARM_OVERRIDES:
        torch.manual_seed(args.seed + 303)
        ov = SCALE_ARM_OVERRIDES.get(arm, {})
        default_neg_w = args.hybrid_key_neg_weight if arm == "sdr_drega_hybrid" else args.key_neg_weight
        adapter = DREGAScaleAdapter(
            model,
            target_layers=SCALE_TARGET_LAYERS,
            num_groups=int(ov.get("num_groups", args.num_groups)),
            queue_size=args.queue_size,
            key_top_k=args.key_top_k,
            fac_weight=float(ov.get("fac_weight", args.fac_weight)),
            key_neg_weight=float(ov.get("key_neg_weight", default_neg_w)),
            repeat_pos_weight=float(ov.get("repeat_pos_weight", args.repeat_pos_weight)),
            repeat_margin=float(ov.get("repeat_margin", args.repeat_margin)),
        ).to(device)

    optimizer = _build_optimizer(model, adapter, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_with_warmup_cosine(s + 1, args.steps, args.warmup_steps, min_ratio=0.1),
    )
    dtype = amp_dtype_safe(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    trainable = [p for p in model.parameters() if p.requires_grad]
    if adapter is not None:
        trainable.extend(adapter.parameters())

    wt_gen = torch.Generator(device="cpu").manual_seed(args.seed + 7819)
    fact_gen = torch.Generator(device="cpu").manual_seed(args.seed + 8123)
    pos_gen = torch.Generator(device="cpu").manual_seed(args.seed + 9911)
    sampling = hashlib.sha256()

    anneal_steps = int(round(args.anneal_frac * args.steps))
    repeat_start_step = int(round(args.repeat_start_frac * args.steps))

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    if adapter is not None:
        adapter.train()

    diagnostics: dict[str, dict] = {}
    total_tokens = 0
    content_mask_dev = content_mask.to(device)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ramp = min(1.0, step / max(1, args.aux_warmup_steps))
        cur_k = anneal_sdr_gates(sdr_gates, step, anneal_steps)
        repeat_active = step > repeat_start_step
        should_log = (
            step in (1, args.aux_warmup_steps, repeat_start_step + 1, args.steps)
            or step % max(1, args.log_every) == 0
        )

        # Stream 1 (80%): Real WikiText-103 prose (bit-identical across all arms).
        wt_idx = torch.randint(0, len(train_chunks), (args.wt_batch_size,), generator=wt_gen)
        sampling.update(wt_idx.numpy().tobytes())
        wt_batch = train_chunks[wt_idx].to(device)
        wt_inp, wt_tgt = wt_batch[:, :-1], wt_batch[:, 1:]
        wt_mask = torch.ones_like(wt_inp)
        total_tokens += int(wt_tgt.numel())

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            wt_logits = model(input_ids=wt_inp, attention_mask=wt_mask, use_cache=False).logits
            wt_ce = F.cross_entropy(wt_logits.reshape(-1, wt_logits.shape[-1]), wt_tgt.reshape(-1))

        wt_aux = wt_ce.new_zeros((), dtype=torch.float32)
        wt_stats: dict[str, float] = {}
        if adapter is not None:
            rows, cols, docs = sample_content_positions_fast(wt_mask, tokens_per_seq=3, all_valid=True)
            rep_triples = (
                find_same_doc_repeat_pairs_static(
                    wt_inp,
                    content_mask_dev,
                    min_distance=args.repeat_min_dist,
                    pairs_per_seq=max(1, (args.repeat_max_pairs + args.wt_batch_size - 1) // args.wt_batch_size),
                )
                if repeat_active
                else None
            )
            wt_aux, wt_stats = adapter.compute_loss(
                rows,
                cols,
                docs,
                repeat_triples=rep_triples,
                ramp=ramp,
                repeat_active=repeat_active,
                update_queues=True,
                collect_stats=should_log,
            )
        sdr_lb, sdr_stats = collect_sdr_lb_loss(sdr_gates, device)
        wt_total_aux = wt_aux + (ramp * args.sdr_lb_weight * sdr_lb)
        wt_loss = WT_STREAM_WEIGHT * (wt_ce.float() + wt_total_aux)
        if should_log and not bool(torch.isfinite(wt_loss)):
            raise RuntimeError(f"Non-finite WT loss for {arm} at step {step}")
        scaler.scale(wt_loss).backward()

        # Stream 2 (20%): Canonical declarative statements only (100% unlabeled, ZERO paraphrases/neighbors).
        fact_idx = torch.randint(0, len(cf_eval_facts), (args.fact_batch_size,), generator=fact_gen)
        sampling.update(fact_idx.numpy().tobytes())
        fact_seqs = [cf_eval_facts[int(i)]["canonical_full"] for i in fact_idx]
        f_inp, f_tgt, f_mask = collate_lm_sequences(fact_seqs, eos_id, device)
        total_tokens += int((f_tgt != -100).sum().item())

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            f_logits = model(input_ids=f_inp, attention_mask=f_mask, use_cache=False).logits
            f_ce = F.cross_entropy(
                f_logits.reshape(-1, f_logits.shape[-1]),
                f_tgt.reshape(-1),
                ignore_index=-100,
            )

        f_aux = f_ce.new_zeros((), dtype=torch.float32)
        if adapter is not None:
            f_rows, f_cols, f_docs = sample_content_positions_fast(f_mask, tokens_per_seq=2, all_valid=False)
            f_aux, _ = adapter.compute_loss(
                f_rows,
                f_cols,
                f_docs,
                repeat_triples=None,
                ramp=ramp,
                repeat_active=False,
                update_queues=True,
                collect_stats=False,
            )
        f_lb, _ = collect_sdr_lb_loss(sdr_gates, device)
        f_loss = FACT_STREAM_WEIGHT * (f_ce.float() + f_aux + ramp * args.sdr_lb_weight * f_lb)
        if should_log and not bool(torch.isfinite(f_loss)):
            raise RuntimeError(f"Non-finite fact loss for {arm} at step {step}")
        scaler.scale(f_loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            schedule.step()

        if step in (1, args.aux_warmup_steps, repeat_start_step + 1, args.steps):
            diagnostics[str(step)] = {
                "wt_ce": round(float(wt_ce.detach()), 4),
                "fact_ce": round(float(f_ce.detach()), 4),
                "wt_aux": round(float(wt_total_aux.detach()), 5),
                "sdr_k": int(cur_k),
                **{k: round(v, 5) for k, v in wt_stats.items()},
                **{k: round(v, 5) for k, v in sdr_stats.items()},
            }
        if step % max(1, args.log_every) == 0 or step == args.steps:
            print(
                f"SCALE_TRAIN {arm} step={step}/{args.steps} wt_ce={float(wt_ce.detach()):.3f} "
                f"fact_ce={float(f_ce.detach()):.3f} aux={float(wt_total_aux.detach()):.4f} "
                f"k={cur_k} rep_pairs={int(wt_stats.get('repeat_pairs', 0))} "
                f"rep_cos={wt_stats.get('repeat_cos', 0.0):.3f} "
                f"alive={sdr_stats.get('sdr_alive_frac', 1.0):.3f}",
                flush=True,
            )

    if adapter is not None:
        adapter.remove()
    del adapter, optimizer, schedule
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    model.eval()
    return model, elapsed, diagnostics, sampling.hexdigest(), total_tokens


def calibrate_nullspace_cap(
    model: torch.nn.Module,
    cal_cases: list[dict],
    projectors: dict[int, torch.Tensor],
    layer_indices: tuple[int, ...],
    pad_id: int,
    device: torch.device,
    candidate_caps: tuple[float, ...] = (0.8, 1.2, 1.6, 2.0),
) -> tuple[float, dict[str, dict[str, float]]]:
    """Select smallest non-saturated 3L null-space Frobenius cap achieving >=87.5% success."""
    params = [model.model.layers[l].mlp.down_proj.weight for l in layer_indices]
    originals = [p.detach().clone() for p in params]
    summary: dict[str, dict[str, float]] = {}
    chosen = candidate_caps[-1]

    for cap in candidate_caps:
        succ = 0
        norms: list[float] = []
        for case in cal_cases:
            with torch.no_grad():
                for p, orig in zip(params, originals):
                    p.copy_(orig)
            res = edit_qwen_mlp_nullspace_multi(
                model,
                layer_indices=layer_indices,
                prompt_ids=case["prompt_ids"],
                target_new_ids=case["new_id"],
                pad_token_id=pad_id,
                device=device,
                projectors=projectors,
                max_total_norm=cap,
                step_size=0.18,
                max_steps=25,
                target_probability=0.8,
                rank_one=True,
            )
            if res["success"]:
                succ += 1
            norms.append(float(res["weight_delta_norm"]))
        rate = succ / max(1, len(cal_cases))
        summary[str(cap)] = {"success_rate": rate, "mean_norm": sum(norms) / max(1, len(norms))}
        if chosen == candidate_caps[-1] and rate >= 0.875:
            chosen = cap

    with torch.no_grad():
        for p, orig in zip(params, originals):
            p.copy_(orig)
    return chosen, summary


def run_multilayer_nullspace_sequential(
    model: torch.nn.Module,
    sequences: list[list[dict]],
    peer_map: dict[int, list[list[int]]],
    val_chunks: torch.Tensor,
    projectors: dict[int, torch.Tensor],
    layer_indices: tuple[int, ...],
    seq_budget: float,
    pad_id: int,
    device: torch.device,
    checkpoints: tuple[int, ...] = NS_CHECKPOINTS,
) -> list[dict]:
    """Long-horizon multi-layer null-space sequential editing without reset + WT103 PPL drift."""
    params = [model.model.layers[l].mlp.down_proj.weight for l in layer_indices]
    originals = [p.detach().clone() for p in params]
    reports: list[dict] = []

    for seq_id, seq_cases in enumerate(sequences):
        with torch.no_grad():
            for p, orig in zip(params, originals):
                p.copy_(orig)
        pre_controls = [
            _eval_case_controls_extended(model, c, peer_map.get(c["true_id"], []), pad_id, device)
            for c in seq_cases
        ]
        ckpt_rows: list[dict] = []

        for step_num, case in enumerate(seq_cases, start=1):
            step_res = edit_qwen_mlp_nullspace_multi(
                model,
                layer_indices=layer_indices,
                prompt_ids=case["prompt_ids"],
                target_new_ids=case["new_id"],
                pad_token_id=pad_id,
                device=device,
                projectors=projectors,
                max_total_norm=seq_budget,
                step_size=0.18,
                max_steps=25,
                target_probability=0.8,
                rank_one=True,
            )
            if step_num in checkpoints or step_num == len(seq_cases):
                with torch.no_grad():
                    ed_logits = next_token_logits_batch(
                        model, [c["prompt_ids"] for c in seq_cases[:step_num]], pad_id, device
                    )
                    ed_top1 = sum(int(ed_logits[k].argmax()) == seq_cases[k]["new_id"] for k in range(step_num))
                    ed_gt = sum(
                        float(ed_logits[k, seq_cases[k]["new_id"]]) > float(ed_logits[k, seq_cases[k]["true_id"]])
                        for k in range(step_num)
                    )
                    para_ok = para_t1 = para_tot = 0
                    nb_pre = nb_pres = nb_t1_pre = nb_t1_pres = 0
                    sv_pre = sv_pres = sv_t1_pre = sv_t1_pres = 0
                    nb_kl_sum = 0.0
                    sv_kl_sum = 0.0
                    sv_kl_cnt = 0

                    for k in range(step_num):
                        peers = peer_map.get(seq_cases[k]["true_id"], [])
                        post = _eval_case_controls_extended(model, seq_cases[k], peers, pad_id, device)
                        para_tot += int(post["para_new_gt_true"].numel())
                        para_ok += int(post["para_new_gt_true"].sum())
                        para_t1 += int(post["para_argmax_new"].sum())

                        m_gt = pre_controls[k]["nb_true_gt_new"]
                        m_t1 = pre_controls[k]["nb_argmax_true"]
                        nb_pre += int(m_gt.sum())
                        nb_pres += int(post["nb_true_gt_new"][m_gt].sum())
                        nb_t1_pre += int(m_t1.sum())
                        nb_t1_pres += int(post["nb_argmax_true"][m_t1].sum())
                        kl = (
                            pre_controls[k]["nb_logp"].exp()
                            * (pre_controls[k]["nb_logp"] - post["nb_logp"])
                        ).sum(dim=-1)
                        nb_kl_sum += float(kl.mean())

                        sm_gt = pre_controls[k]["sv_true_gt_new"]
                        sm_t1 = pre_controls[k]["sv_argmax_true"]
                        sv_pre += int(sm_gt.sum())
                        sv_pres += int(post["sv_true_gt_new"][sm_gt].sum())
                        sv_t1_pre += int(sm_t1.sum())
                        sv_t1_pres += int(post["sv_argmax_true"][sm_t1].sum())
                        if pre_controls[k]["sv_logp"].shape[0] > 0:
                            skl = (
                                pre_controls[k]["sv_logp"].exp()
                                * (pre_controls[k]["sv_logp"] - post["sv_logp"])
                            ).sum(dim=-1)
                            sv_kl_sum += float(skl.mean())
                            sv_kl_cnt += 1

                ppl = evaluate_wikitext_ppl_safe(model, val_chunks, device)
                cum_norm = math.sqrt(sum(float((p - orig).detach().float().norm().square()) for p, orig in zip(params, originals)))
                ckpt_rows.append(
                    {
                        "step": step_num,
                        "last_edit_success": bool(step_res["success"]),
                        "edited_top1_retention": ed_top1 / step_num,
                        "edited_gt_retention": ed_gt / step_num,
                        "paraphrase_gt_retention": para_ok / max(1, para_tot),
                        "paraphrase_top1_retention": para_t1 / max(1, para_tot),
                        "nb_gt_preservation": nb_pres / max(1, nb_pre),
                        "nb_top1_preservation": nb_t1_pres / max(1, nb_t1_pre),
                        "nb_pre_gt_count": nb_pre,
                        "nb_pre_top1_count": nb_t1_pre,
                        "nb_mean_kl": nb_kl_sum / step_num,
                        "sv_gt_preservation": sv_pres / max(1, sv_pre) if sv_pre else 0.0,
                        "sv_top1_preservation": sv_t1_pres / max(1, sv_t1_pre) if sv_t1_pre else 0.0,
                        "sv_pre_top1_count": sv_t1_pre,
                        "sv_mean_kl": sv_kl_sum / max(1, sv_kl_cnt),
                        "wt103_val_ppl": ppl,
                        "cumulative_weight_delta_norm": cum_norm,
                    }
                )
        reports.append({"sequence_id": seq_id, "budget": seq_budget, "checkpoints": ckpt_rows})

    with torch.no_grad():
        for p, orig in zip(params, originals):
            p.copy_(orig)
    return reports


def _summarize_single(rows: list[dict], budgets: list[float]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for b in budgets:
        sub = [r for r in rows if abs(r["budget"] - b) < 1e-9]
        n = max(1, len(sub))
        p_tot = max(1, sum(r["para_n"] for r in sub))
        nb_gt_pre = max(1, sum(r["nb_pre_true_gt_new"] for r in sub))
        nb_t1_pre = max(1, sum(r["nb_pre_top1"] for r in sub))
        sv_t1_pre = max(1, sum(r["sv_pre_top1"] for r in sub))
        out[str(b)] = {
            "n": len(sub),
            "success_rate": sum(1 for r in sub if r["success"]) / n,
            "para_gt": sum(r["para_new_gt_true"] for r in sub) / p_tot,
            "para_t1": sum(r["para_argmax_new"] for r in sub) / p_tot,
            "nb_gt": sum(r["nb_preserved_true_gt_new"] for r in sub) / nb_gt_pre,
            "nb_t1": sum(r["nb_preserved_top1"] for r in sub) / nb_t1_pre,
            "nb_kl": sum(r["nb_mean_kl"] for r in sub) / n,
            "sv_t1": sum(r["sv_preserved_top1"] for r in sub) / sv_t1_pre,
            "sv_kl": sum(r["sv_mean_kl"] for r in sub) / n,
        }
    return out


def _summarize_seq(reports: list[dict], target_step: int, ppl_key: str, base_ppl: float) -> dict[str, float]:
    rows = [ck for rep in reports for ck in rep["checkpoints"] if ck["step"] == target_step]
    if not rows:
        return {}
    n = float(len(rows))
    return {
        "step": target_step,
        "edited_top1": sum(r["edited_top1_retention"] for r in rows) / n,
        "edited_gt": sum(r["edited_gt_retention"] for r in rows) / n,
        "para_gt": sum(r["paraphrase_gt_retention"] for r in rows) / n,
        "para_t1": sum(r["paraphrase_top1_retention"] for r in rows) / n,
        "nb_gt": sum(r["nb_gt_preservation"] for r in rows) / n,
        "nb_t1": sum(r["nb_top1_preservation"] for r in rows) / n,
        "nb_kl": sum(r["nb_mean_kl"] for r in rows) / n,
        "sv_t1": sum(r["sv_top1_preservation"] for r in rows) / n,
        "sv_kl": sum(r["sv_mean_kl"] for r in rows) / n,
        "post_ppl": sum(r[ppl_key] for r in rows) / n,
        "delta_ppl": (sum(r[ppl_key] for r in rows) / n) - base_ppl,
        "cum_norm": sum(r["cumulative_weight_delta_norm"] for r in rows) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--warmup-steps", type=int, default=120)
    parser.add_argument("--aux-warmup-steps", type=int, default=200)
    parser.add_argument("--wt-batch-size", type=int, default=32)
    parser.add_argument("--fact-batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-wt-train-chunks", type=int, default=120000)
    parser.add_argument("--max-wt-val-chunks", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--num-groups", type=int, default=16)
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--key-top-k", type=int, default=8)
    parser.add_argument("--fac-weight", type=float, default=0.03)
    parser.add_argument("--key-neg-weight", type=float, default=0.15)
    parser.add_argument("--hybrid-key-neg-weight", type=float, default=0.05)
    parser.add_argument("--repeat-pos-weight", type=float, default=0.25)
    parser.add_argument("--repeat-margin", type=float, default=0.70)
    parser.add_argument("--repeat-min-dist", type=int, default=16)
    parser.add_argument("--repeat-max-pairs", type=int, default=64)
    parser.add_argument("--repeat-start-frac", type=float, default=0.25)
    parser.add_argument("--sdr-k", type=int, default=256)
    parser.add_argument("--anneal-frac", type=float, default=0.25)
    parser.add_argument("--sdr-lb-weight", type=float, default=0.01)
    parser.add_argument("--max-eval-facts", type=int, default=1200)
    parser.add_argument("--single-n", type=int, default=48)
    parser.add_argument("--rome-seq-count", type=int, default=3)
    parser.add_argument("--rome-seq-len", type=int, default=32)
    parser.add_argument("--ns-seq-count", type=int, default=2)
    parser.add_argument("--ns-seq-len", type=int, default=48)
    parser.add_argument("--out-dir", type=str, default="results/drega_scale_scratch")
    parser.add_argument("--ckpt-dir", type=str, default="/content/drega_scale_ckpts")
    parser.add_argument("--arms", type=str, default=",".join(SCALE_ARMS))
    parser.add_argument("--log-every", type=int, default=300)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in SCALE_ARMS:
            raise ValueError(f"Unknown arm: {arm}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEVICE={device} AMP={amp_dtype_safe(device)} ARMS={arms} STEPS={args.steps}", flush=True)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    eos_id = int(tokenizer.eos_token_id)
    vocab_size = int(tokenizer.vocab_size)

    t0 = time.perf_counter()
    wt_train = build_wikitext103_chunks(tokenizer, "train", seq_len=args.seq_len, max_chunks=args.max_wt_train_chunks)
    wt_val = build_wikitext103_chunks(tokenizer, "validation", seq_len=args.seq_len, max_chunks=args.max_wt_val_chunks)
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
    print(f"CF_EVAL_FACTS={len(cf_eval_facts)} (canonical LM only, 0 paraphrases/neighbors in train)", flush=True)

    # Bit-identical fp32 base initialization across all arms.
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

    for arm in arms:
        model, elapsed, diagnostics, batch_hash, total_toks = train_scale_arm(
            arm=arm,
            base_state=base_state,
            vocab_size=vocab_size,
            eos_id=eos_id,
            train_chunks=wt_train,
            content_mask=content_mask,
            cf_eval_facts=cf_eval_facts,
            args=args,
            device=device,
        )
        batch_hashes[arm] = batch_hash
        val_ppl = evaluate_wikitext_ppl_safe(model, wt_val, device)
        known_idx, cf_clean = evaluate_cf_eval_facts(model, cf_eval_facts, eos_id, device)
        known_sets[arm] = set(known_idx)
        sparsity = measure_key_sparsity_and_dead_neurons(model, wt_val, SCALE_TARGET_LAYERS, device)

        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_dir / f"seed{args.seed}_{arm}.pt")
        train_meta[arm] = {
            "train_seconds": round(elapsed, 2),
            "total_tokens": total_toks,
            "sampling_sha256": batch_hash,
            "wt103_val_ppl": round(val_ppl, 4),
            "clean_cf": cf_clean,
            "key_sparsity": sparsity,
            "diagnostics": diagnostics,
        }
        print(
            f"TRAIN_DONE {arm} time={elapsed:.1f}s wt103_ppl={val_ppl:.2f} "
            f"known={len(known_idx)}/{len(cf_eval_facts)} "
            f"para_t1={cf_clean['paraphrase_top1_acc']*100:.1f}% "
            f"para_gt={cf_clean['paraphrase_true_gt_new_acc']*100:.1f}% "
            f"L5_zero={sparsity['5']['exact_zero_frac']*100:.1f}% "
            f"L5_alive={sparsity['5']['alive_channel_frac']*100:.1f}%",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert len(set(batch_hashes.values())) == 1, f"Batch hash mismatch across arms: {batch_hashes}"

    # Build common-known paired evaluation pool across all arms.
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

    # Phase 2: Calibrate 3L null-space cap on vanilla, then evaluate all arms identically.
    ns_cap = 1.2
    cal_summary: dict = {}
    if "vanilla" in arms and cal_cases:
        van_state = torch.load(ckpt_dir / f"seed{args.seed}_vanilla.pt", map_location="cpu", weights_only=True)
        van_model, _ = build_arm_model("vanilla", van_state, vocab_size, eos_id, args.sdr_k, device)
        van_covs = estimate_key_covariances_multi(van_model, wt_train, SCALE_TARGET_LAYERS, device, batch_size=16, max_chunks=128)
        van_projs, _ = build_nullspace_projectors_multi(van_covs, ridge_scale=0.05)
        ns_cap, cal_summary = calibrate_nullspace_cap(van_model, cal_cases, van_projs, SCALE_TARGET_LAYERS, eos_id, device)
        print(f"CALIBRATED_3L_NS_CAP={ns_cap} summary={cal_summary}", flush=True)
        del van_model, van_projs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    single_budgets = [0.7, 1.0, 1.5, 2.0]
    rome_seq_budget = 1.5
    vanilla_time = train_meta["vanilla"]["train_seconds"] if "vanilla" in train_meta else 1.0

    summary_all: dict[str, dict] = {}
    for arm in arms:
        state = torch.load(ckpt_dir / f"seed{args.seed}_{arm}.pt", map_location="cpu", weights_only=True)
        model, _ = build_arm_model(arm, state, vocab_size, eos_id, args.sdr_k, device, active_k=args.sdr_k)
        model.eval()
        base_ppl = train_meta[arm]["wt103_val_ppl"]

        # Multi-layer key geometry across layers[4, 5, 6].
        geom_by_layer = {
            str(l): measure_key_geometry(model, geom_cases, eos_id, device, key_layer=l, rank_cases=rank_cases)
            for l in SCALE_TARGET_LAYERS
        }

        # Single-fact & sequential ROME rank-1 on layer 5.
        single_rows = run_single_edits_scratch(
            model, single_cases, peer_map, single_budgets, eos_id, device, edit_layer=SCRATCH_EDIT_LAYER
        )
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

        # Multi-layer (3L) WikiText-103 null-space sequential editing.
        covs = estimate_key_covariances_multi(model, wt_train, SCALE_TARGET_LAYERS, device, batch_size=16, max_chunks=128)
        projs, proj_stats = build_nullspace_projectors_multi(covs, ridge_scale=0.05)
        ns_reports = run_multilayer_nullspace_sequential(
            model,
            ns_sequences,
            peer_map,
            wt_val,
            projs,
            SCALE_TARGET_LAYERS,
            seq_budget=ns_cap,
            pad_id=eos_id,
            device=device,
            checkpoints=NS_CHECKPOINTS,
        )

        arm_payload = {
            "arm": arm,
            "seed": args.seed,
            "params": n_params,
            "init_hash": init_hash,
            "ids_hash": ids_hash,
            "overhead_pct_vs_vanilla": round(100.0 * (train_meta[arm]["train_seconds"] / max(1e-6, vanilla_time) - 1.0), 2),
            **train_meta[arm],
            "geometry_by_layer": geom_by_layer,
            "nullspace_projector_stats": {str(k): v for k, v in proj_stats.items()},
            "single_summary": _summarize_single(single_rows, single_budgets),
            "rome_seq32_summary": _summarize_seq(rome_reports, args.rome_seq_len, "wikitext2_val_ppl", base_ppl),
            "ns_seq48_summary": _summarize_seq(ns_reports, args.ns_seq_len, "wt103_val_ppl", base_ppl),
            "rome_seq_reports": rome_reports,
            "ns_seq_reports": ns_reports,
        }
        out_path = out_dir / f"seed{args.seed}_{arm}.json.gz"
        sz = atomic_json_gz(out_path, arm_payload)
        summary_all[arm] = {
            "wt103_val_ppl": arm_payload["wt103_val_ppl"],
            "train_seconds": arm_payload["train_seconds"],
            "overhead_pct": arm_payload["overhead_pct_vs_vanilla"],
            "L5_sir_nb": round(geom_by_layer["5"]["edit_sir_neighborhood"], 3),
            "L5_sir_sv": round(geom_by_layer["5"]["edit_sir_same_value"], 3),
            "L5_para_cos": round(geom_by_layer["5"]["paraphrase_key_cosine"], 3),
            "L5_nb_ovlp": round(geom_by_layer["5"]["neighborhood_key_overlap"], 3),
            "L5_rank": round(geom_by_layer["5"]["key_effective_rank"], 1),
            "rome32": arm_payload["rome_seq32_summary"],
            "ns48": arm_payload["ns_seq48_summary"],
            "single_1.5": arm_payload["single_summary"].get("1.5", {}),
        }
        r32 = arm_payload["rome_seq32_summary"]
        n48 = arm_payload["ns_seq48_summary"]
        print(
            f"EVAL_DONE {arm} ({sz}B) ovh={arm_payload['overhead_pct_vs_vanilla']:+.1f}% "
            f"ppl={base_ppl:.2f} SIR_nb={geom_by_layer['5']['edit_sir_neighborhood']:.2f} "
            f"ROME@32[ret={r32.get('edited_top1',0)*100:.1f}% para={r32.get('para_gt',0)*100:.1f}/{r32.get('para_t1',0)*100:.1f}% "
            f"nb={r32.get('nb_gt',0)*100:.1f}/{r32.get('nb_t1',0)*100:.1f}% kl={r32.get('nb_kl',0):.3f} dPPL={r32.get('delta_ppl',0):+.2f}] "
            f"NS3L@48[ret={n48.get('edited_top1',0)*100:.1f}% para={n48.get('para_gt',0)*100:.1f}/{n48.get('para_t1',0)*100:.1f}% "
            f"nb={n48.get('nb_gt',0)*100:.1f}/{n48.get('nb_t1',0)*100:.1f}% kl={n48.get('nb_kl',0):.3f} dPPL={n48.get('delta_ppl',0):+.2f}]",
            flush=True,
        )
        del model, projs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta_payload = {
        "complete": True,
        "seed": args.seed,
        "params": n_params,
        "init_hash": init_hash,
        "ids_hash": ids_hash,
        "batch_sha256": next(iter(batch_hashes.values())),
        "common_known": len(common_cases),
        "calibrated_3l_ns_cap": ns_cap,
        "cal_summary": cal_summary,
        "arms": arms,
        "summary": summary_all,
    }
    meta_sz = atomic_json_gz(out_dir / f"seed{args.seed}_meta.json.gz", meta_payload)
    print(f"ALL_COMPLETE meta_bytes={meta_sz}", flush=True)


if __name__ == "__main__":
    main()
