"""Milestone 1: Multi-Layer Distributed Null-Space (200 Edits) + Multi-Wave Sleep/Consolidation (256 Edits).

Benchmarks Pillars 1 and 2 on ``Qwen/Qwen2.5-0.5B`` (zero inference overhead):
1. Pillar 1 — Multi-Layer Distributed Null-Space Editing across ``layers[13..18]``:
   - Extends ``DirectKeyDREGAAdapter`` to shape SwiGLU keys across ``layers[13..18]``
     alongside exact-orthogonal Direct DREGA on ``layers[14..18]``.
   - Calibrates Frobenius caps ``(0.5, 0.7, 1.0)`` on single-layer vs. multi-layer null-space.
   - Evaluates ``200`` consecutive CounterFact edits without reset (checkpoints
     ``@1, 16, 32, 64, 128, 200``) comparing ``pretrained_base``, ``vanilla_ft``, and
     ``contrastive_drega_ft`` under single-layer vs. multi-layer null-space projection at
     exact matched total Frobenius budget.
2. Pillar 2 — Online Fast-Writes + Periodic "Sleep / Consolidation" Passes:
   - ``4`` waves x ``64`` edits = ``256`` cumulative edits comparing ``no_sleep``,
     ``cov_refresh_only``, ``drega_sleep_zero_replay``, ``vanilla_sleep_light_replay``,
     and ``drega_sleep_light_replay`` (plus ``vanilla_no_sleep`` anchor).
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

from exp_qwen_contrastive_drega import (  # noqa: E402
    ARM_TO_MODE,
    TRAINABLE_START_LAYER,
    collate_pair_batch,
)
from exp_qwen_drega_edit import (  # noqa: E402
    MODEL_ID,
    build_wikitext_chunks,
    evaluate_wikitext_ppl,
    filter_known_cases,
)
from kr.continual_eval import (  # noqa: E402
    MULTI_DREGA_LAYERS,
    MULTI_KEY_LAYERS,
    SINGLE_EDIT_LAYER,
    eval_controls_batched,
    load_disjoint_counterfact_pools,
    measure_multilayer_key_geometry,
    run_multiwave_sleep_loop,
    run_sequential_cf_multi,
)
from kr.nullspace_edit import (  # noqa: E402
    build_nullspace_projectors_multi,
    edit_qwen_mlp_nullspace_multi,
    estimate_key_covariances_multi,
)
from kr.qwen_drega import DirectKeyDREGAAdapter, sample_content_positions  # noqa: E402
from kr.qwen_scratch import amp_dtype_safe, atomic_json_gz  # noqa: E402

DEFAULT_ARMS = ("pretrained_base", "vanilla_ft", "contrastive_drega_ft")
P1_CHECKPOINTS = (1, 16, 32, 64, 128, 200)
P1_PPL_CHECKPOINTS = (16, 32, 64, 128, 200)
P2_SPECS = (
    ("vanilla_no_sleep", "vanilla_ft", "no_sleep"),
    ("drega_no_sleep", "contrastive_drega_ft", "no_sleep"),
    ("drega_cov_refresh", "contrastive_drega_ft", "cov_refresh_only"),
    ("drega_sleep_zero_replay", "contrastive_drega_ft", "drega_sleep_zero_replay"),
    ("vanilla_sleep_light_replay", "contrastive_drega_ft", "vanilla_sleep_light_replay"),
    ("drega_sleep_light_replay", "contrastive_drega_ft", "drega_sleep_light_replay"),
)


def adapt_multilayer_arm(
    base_ckpt_path: Path,
    model,
    arm: str,
    train_chunks: torch.Tensor,
    train_pairs: list[dict],
    pad_id: int,
    args,
    device: torch.device,
) -> tuple[float, dict, str]:
    """Adapt layers 8..23 + norm on matched 50/50 WT2 + disjoint CounterFact-train."""
    model.load_state_dict(torch.load(base_ckpt_path, map_location="cpu", weights_only=True), strict=True)
    gc.collect()
    if arm == "pretrained_base":
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        return 0.0, {}, ""

    mode = ARM_TO_MODE[arm]
    for p in model.parameters():
        p.requires_grad_(False)
    for idx in range(TRAINABLE_START_LAYER, len(model.model.layers)):
        for p in model.model.layers[idx].parameters():
            p.requires_grad_(True)
    for p in model.model.norm.parameters():
        p.requires_grad_(True)

    torch.manual_seed(args.seed + 303)
    adapter = DirectKeyDREGAAdapter(
        model,
        mode=mode,
        drega_layers=MULTI_DREGA_LAYERS,
        key_layers=MULTI_KEY_LAYERS,
        queue_size=args.queue_size,
        direct_weight=args.direct_weight,
        readout_interf_weight=args.readout_interf_weight,
        key_interf_weight=args.key_interf_weight,
        key_top_k=args.key_top_k,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad] + list(adapter.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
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
    diagnostics = {}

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
            wt_logits = model(input_ids=wt_inp, attention_mask=wt_mask, use_cache=False).logits
            wt_ce = F.cross_entropy(wt_logits.reshape(-1, wt_logits.shape[-1]), wt_tgt.reshape(-1))
        rows, cols, docs = sample_content_positions(wt_mask, tokens_per_seq=2, generator=pos_gen)
        wt_aux, wt_stats = adapter.compute_loss(rows, cols, docs, ramp=ramp * 0.5, update_queues=False)
        wt_loss = 0.5 * (wt_ce.float() + wt_aux)
        if not bool(torch.isfinite(wt_loss)):
            raise RuntimeError(f"Non-finite WT loss for {arm} at step {step}")
        scaler.scale(wt_loss).backward()

        cf_idx = torch.randint(0, len(train_pairs), (args.pair_batch_size,), generator=cf_gen)
        if step in (1, args.steps):
            sampling.update(cf_idx.numpy().tobytes())
        batch_pairs = [train_pairs[int(i)] for i in cf_idx]
        cf_inp, cf_tgt, cf_mask, main_pos, para_pos = collate_pair_batch(batch_pairs, pad_id, device)
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            cf_logits = model(input_ids=cf_inp, attention_mask=cf_mask, use_cache=False).logits
            cf_ce = F.cross_entropy(
                cf_logits.reshape(-1, cf_logits.shape[-1]),
                cf_tgt.reshape(-1),
                ignore_index=pad_id,
            )
        cf_aux, cf_stats = adapter.compute_contrastive_pair_loss(
            main_pos,
            para_pos,
            ramp=ramp,
            pos_weight=args.pos_weight,
            pos_margin=args.pos_margin,
            update_queues=True,
        )
        cf_loss = 0.5 * (cf_ce.float() + cf_aux)
        if not bool(torch.isfinite(cf_loss)):
            raise RuntimeError(f"Non-finite CF loss for {arm} at step {step}")
        scaler.scale(cf_loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            schedule.step()

        step_ce = 0.5 * (float(wt_ce.detach()) + float(cf_ce.detach()))
        step_aux = 0.5 * (float(wt_aux.detach()) + float(cf_aux.detach()))
        if step in (1, args.steps):
            diagnostics[str(step)] = {"ce": step_ce, "aux": step_aux, **wt_stats, **cf_stats}
        if step % 100 == 0 or step == args.steps:
            print(
                f"M1_ADAPT {arm} step={step} wt_ce={float(wt_ce.detach()):.3f} "
                f"cf_ce={float(cf_ce.detach()):.3f} aux={step_aux:.4f} "
                f"pos={cf_stats.get('cf_pos_loss', 0.0):.4f} neg={cf_stats.get('cf_neg_loss', 0.0):.4f}",
                flush=True,
            )

    adapter.remove()
    del adapter, optimizer, schedule
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    model.eval()
    return elapsed, diagnostics, sampling.hexdigest()


def run_cap_calibration(
    model,
    cal_cases: list[dict],
    projectors: dict[int, torch.Tensor],
    pad_id: int,
    caps: tuple[float, ...],
    step_size: float,
    edit_steps: int,
    device: torch.device,
) -> dict:
    """Calibrate single-layer vs. multi-layer null-space Frobenius caps on disjoint cases."""
    out: dict[str, dict[str, dict]] = {"single_layer_ns": {}, "multi_layer_ns": {}}
    pre = eval_controls_batched(model, cal_cases, pad_id, device)

    for editor_name, layers in (("single_layer_ns", SINGLE_EDIT_LAYER), ("multi_layer_ns", MULTI_KEY_LAYERS)):
        originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in layers}
        sub_proj = {l: projectors[l] for l in layers}
        for cap in caps:
            succ = steps_sum = para_gt = para_tot = nb_t1_pre = nb_t1_pres = 0
            kl_sum = 0.0
            for idx, case in enumerate(cal_cases):
                with torch.no_grad():
                    for l, orig in originals.items():
                        model.model.layers[l].mlp.down_proj.weight.copy_(orig)
                res = edit_qwen_mlp_nullspace_multi(
                    model,
                    layers,
                    case["prompt_ids"],
                    case["new_id"],
                    pad_id,
                    device,
                    projectors=sub_proj,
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
                para_tot += int(post["para_new_gt_true"].numel())
                m_t1 = pre[idx]["nb_argmax_true"]
                nb_t1_pre += int(m_t1.sum())
                nb_t1_pres += int(post["nb_argmax_true"][m_t1].sum())
                kl = (pre[idx]["nb_logp"].exp() * (pre[idx]["nb_logp"] - post["nb_logp"])).sum(dim=-1)
                kl_sum += float(kl.mean())
            with torch.no_grad():
                for l, orig in originals.items():
                    model.model.layers[l].mlp.down_proj.weight.copy_(orig)
            out[editor_name][str(cap)] = {
                "n": len(cal_cases),
                "success_rate": succ / max(1, len(cal_cases)),
                "mean_steps": steps_sum / max(1, len(cal_cases)),
                "para_gt": para_gt / max(1, para_tot),
                "nb_top1": nb_t1_pres / max(1, nb_t1_pre),
                "nb_kl": kl_sum / max(1, len(cal_cases)),
            }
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
    parser.add_argument("--key-top-k", type=int, default=8)
    parser.add_argument("--ridge-scale", type=float, default=0.05)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--edit-step-size", type=float, default=0.15)
    parser.add_argument("--seq-budget", type=float, default=0.7)
    parser.add_argument("--p1-edits", type=int, default=200)
    parser.add_argument("--p2-waves", type=int, default=4)
    parser.add_argument("--p2-wave-size", type=int, default=64)
    parser.add_argument("--sleep-steps", type=int, default=60)
    parser.add_argument("--sleep-lr", type=float, default=8e-6)
    parser.add_argument("--replay-fraction", type=float, default=0.25)
    parser.add_argument("--edited-cov-weight", type=float, default=0.5)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/qwen_continual_m1"))
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    selected = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    train_chunks = build_wikitext_chunks(tokenizer, "train", args.seq_len, max_chunks=2500)
    val_chunks = build_wikitext_chunks(tokenizer, "validation", args.seq_len, max_chunks=128)
    train_pairs, eval_candidates = load_disjoint_counterfact_pools(
        tokenizer, max_eval_candidates=5500, max_train_pairs=5000, train_tail_eval_rows=4500
    )
    print(
        f"M1_DATA wt2_train={len(train_chunks)} wt2_val={len(val_chunks)} "
        f"cf_train_pairs={len(train_pairs)} cf_eval_cands={len(eval_candidates)} (disjoint verified)",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
    ckpt_dir = args.output_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt_path = ckpt_dir / "base_state.pt"
    if not base_ckpt_path.exists():
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, base_ckpt_path)
    gc.collect()

    def load_arm_weights(arm_name: str) -> None:
        model.load_state_dict(torch.load(base_ckpt_path, map_location="cpu", weights_only=True), strict=True)
        arm_ckpt = ckpt_dir / f"{arm_name}.pt"
        if arm_name != "pretrained_base" and arm_ckpt.exists():
            model.load_state_dict(torch.load(arm_ckpt, map_location="cpu", weights_only=True), strict=False)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        gc.collect()

    meta = {
        "complete": False,
        "model_id": MODEL_ID,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype_safe(device)),
        "key_layers": list(MULTI_KEY_LAYERS),
        "drega_layers": list(MULTI_DREGA_LAYERS),
        "single_edit_layer": list(SINGLE_EDIT_LAYER),
        "ridge_scale": args.ridge_scale,
        "seq_budget": args.seq_budget,
        "p1_edits": args.p1_edits,
        "p2_waves": args.p2_waves,
        "p2_wave_size": args.p2_wave_size,
        "sleep_steps": args.sleep_steps,
        "sleep_lr": args.sleep_lr,
        "replay_fraction": args.replay_fraction,
        "edited_cov_weight": args.edited_cov_weight,
        "disjoint_verified": True,
        "arms": list(selected),
        "completed_p1_arms": [],
        "completed_p2_conditions": [],
        "sampling_sha256": None,
        "methods": {},
        "geometry": {},
        "nullspace_stats": {},
    }

    # Pass 1: Adapt arms and build strictly paired common-known pool (checkpoints stored on SSD to save CPU RAM).
    known_sets: dict[str, set[int]] = {}
    fp = None

    for arm in selected:
        elapsed, diag, local_fp = adapt_multilayer_arm(
            base_ckpt_path, model, arm, train_chunks, train_pairs, pad_id, args, device
        )
        if local_fp:
            if fp is not None and local_fp != fp:
                raise RuntimeError("LM batch sampling order mismatch across arms")
            fp = local_fp
            meta["sampling_sha256"] = fp
        val_ppl = evaluate_wikitext_ppl(model, val_chunks, device)
        known = filter_known_cases(model, eval_candidates, pad_id, device)
        known_sets[arm] = set(known)
        meta["methods"][arm] = {
            "train_seconds": elapsed,
            "wikitext2_val_ppl": val_ppl,
            "cf_known_top1": len(known),
            "cf_candidates": len(eval_candidates),
            "diagnostics": diag,
        }
        if arm != "pretrained_base":
            arm_slice = {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
                if k.startswith("model.norm.")
                or any(k.startswith(f"model.layers.{i}.") for i in range(TRAINABLE_START_LAYER, len(model.model.layers)))
            }
            torch.save(arm_slice, ckpt_dir / f"{arm}.pt")
            del arm_slice
            gc.collect()
        print(
            f"M1_ARM_READY {arm} ppl={val_ppl:.3f} known={len(known)}/{len(eval_candidates)} time={elapsed:.1f}s",
            flush=True,
        )
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

    common_all = sorted(set.intersection(*(known_sets[a] for a in selected)))
    common_ft = sorted(set.intersection(*(known_sets[a] for a in selected if a != "pretrained_base")))
    meta["common_known_all_arms"] = len(common_all)
    meta["common_known_ft_arms"] = len(common_ft)
    print(f"M1_POOLS common_all={len(common_all)} common_ft={len(common_ft)}", flush=True)

    p1_needed = args.p1_edits
    cal_n = 16
    if len(common_all) < p1_needed + cal_n:
        raise RuntimeError(f"Insufficient common-known pool ({len(common_all)}) for {p1_needed}+{cal_n}")
    order_all = torch.randperm(len(common_all), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
    cal_cases = [eval_candidates[common_all[i]] for i in order_all[:cal_n]]
    p1_cases = [eval_candidates[common_all[i]] for i in order_all[cal_n : cal_n + p1_needed]]

    # Pillar 2 needs 4 x 64 = 256 cases known by both adapted FT arms (reusing p1_cases + 56 fresh common_ft cases).
    p2_total = args.p2_waves * args.p2_wave_size
    p1_cids = {c["case_id"] for c in p1_cases}
    cal_cids = {c["case_id"] for c in cal_cases}
    extra_ft_indices = [
        idx for idx in common_ft if eval_candidates[idx]["case_id"] not in (p1_cids | cal_cids)
    ]
    extra_order = torch.randperm(len(extra_ft_indices), generator=torch.Generator().manual_seed(args.seed + 7717)).tolist()
    p2_cases = list(p1_cases)
    for i in extra_order:
        if len(p2_cases) >= p2_total:
            break
        p2_cases.append(eval_candidates[extra_ft_indices[i]])
    if len(p2_cases) < p2_total:
        raise RuntimeError(f"Insufficient Pillar-2 cases: {len(p2_cases)} < {p2_total}")
    p2_waves = [
        p2_cases[w * args.p2_wave_size : (w + 1) * args.p2_wave_size] for w in range(args.p2_waves)
    ]
    meta["p1_case_ids_hash"] = hashlib.sha256(
        ",".join(str(c["case_id"]) for c in p1_cases).encode()
    ).hexdigest()[:16]
    meta["p2_case_ids_hash"] = hashlib.sha256(
        ",".join(str(c["case_id"]) for c in p2_cases).encode()
    ).hexdigest()[:16]
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

    # Pass 2: Calibration + Pillar 1 (200 consecutive CounterFact edits, single-layer vs. multi-layer NS).
    calibration: dict[str, dict] = {}
    for arm in selected:
        load_arm_weights(arm)

        geom = measure_multilayer_key_geometry(model, p1_cases[:64], MULTI_KEY_LAYERS, pad_id, device)
        meta["geometry"][arm] = geom
        print(
            f"M1_GEOM {arm} mean_rank={geom['mean_rank']:.1f} mean_para={geom['mean_para_cos']:.3f} "
            f"mean_nb={geom['mean_nb_overlap']:.3f} mean_SIR_nb={geom['mean_sir_neighborhood']:.3f} "
            f"mean_SIR_sv={geom['mean_sir_same_value']:.3f}",
            flush=True,
        )

        covs = estimate_key_covariances_multi(model, train_chunks, MULTI_KEY_LAYERS, device, batch_size=8, max_chunks=24)
        projectors, ns_stats = build_nullspace_projectors_multi(covs, ridge_scale=args.ridge_scale)
        del covs
        meta["nullspace_stats"][arm] = {
            str(l): {k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()}
            for l, st in ns_stats.items()
        }

        if arm in ("vanilla_ft", "contrastive_drega_ft"):
            calibration[arm] = run_cap_calibration(
                model, cal_cases, projectors, pad_id, (0.5, 0.7, 1.0), args.edit_step_size, args.edit_steps, device
            )
            atomic_json_gz(args.output_dir / f"seed{args.seed}_calibration.json.gz", {"complete": True, "calibration": calibration})

        single_res = run_sequential_cf_multi(
            model,
            p1_cases,
            SINGLE_EDIT_LAYER,
            {15: projectors[15]},
            val_chunks,
            evaluate_wikitext_ppl,
            pad_id,
            max_total_norm=args.seq_budget,
            step_size=args.edit_step_size,
            edit_steps=args.edit_steps,
            device=device,
            checkpoints=P1_CHECKPOINTS,
            ppl_checkpoints=P1_PPL_CHECKPOINTS,
        )
        multi_res = run_sequential_cf_multi(
            model,
            p1_cases,
            MULTI_KEY_LAYERS,
            projectors,
            val_chunks,
            evaluate_wikitext_ppl,
            pad_id,
            max_total_norm=args.seq_budget,
            step_size=args.edit_step_size,
            edit_steps=args.edit_steps,
            device=device,
            checkpoints=P1_CHECKPOINTS,
            ppl_checkpoints=P1_PPL_CHECKPOINTS,
        )
        del projectors
        torch.cuda.empty_cache()

        arm_payload = {
            "complete": True,
            "seed": args.seed,
            "arm": arm,
            "single_layer_ns": single_res,
            "multi_layer_ns": multi_res,
        }
        sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_p1_{arm}.json.gz", arm_payload)
        meta["completed_p1_arms"].append(arm)
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

        s_last = single_res["checkpoints"][-1]
        m_last = multi_res["checkpoints"][-1]
        print(
            f"P1_DONE {arm} @200 "
            f"1L(t1={s_last['edited_top1_retention']:.3f},nb1={s_last['nb_top1_preservation']:.3f},dPPL={s_last['delta_ppl']:+.3f}) "
            f"6L(t1={m_last['edited_top1_retention']:.3f},nb1={m_last['nb_top1_preservation']:.3f},dPPL={m_last['delta_ppl']:+.3f}) "
            f"sz={sz}B",
            flush=True,
        )

    # Pass 3: Pillar 2 — 4 waves x 64 edits = 256 cumulative edits with vs. without DREGA sleep consolidation.
    for cond_name, arm_name, policy in P2_SPECS:
        if arm_name not in selected:
            continue
        load_arm_weights(arm_name)

        p2_res = run_multiwave_sleep_loop(
            model,
            p2_waves,
            train_chunks,
            val_chunks,
            evaluate_wikitext_ppl,
            pad_id,
            condition=policy,
            layer_indices=MULTI_KEY_LAYERS,
            drega_layers=MULTI_DREGA_LAYERS,
            ridge_scale=args.ridge_scale,
            edited_cov_weight=args.edited_cov_weight,
            max_total_norm=args.seq_budget,
            step_size=args.edit_step_size,
            edit_steps=args.edit_steps,
            sleep_steps=args.sleep_steps,
            sleep_lr=args.sleep_lr,
            replay_fraction=args.replay_fraction,
            device=device,
            seed=args.seed,
        )
        post_geom = measure_multilayer_key_geometry(model, p1_cases[:64], MULTI_KEY_LAYERS, pad_id, device)
        p2_payload = {
            "complete": True,
            "seed": args.seed,
            "name": cond_name,
            "arm": arm_name,
            "policy": policy,
            "result": p2_res,
            "post_256_geometry": {
                "mean_rank": post_geom["mean_rank"],
                "mean_para_cos": post_geom["mean_para_cos"],
                "mean_nb_overlap": post_geom["mean_nb_overlap"],
                "mean_sir_neighborhood": post_geom["mean_sir_neighborhood"],
                "mean_sir_same_value": post_geom["mean_sir_same_value"],
            },
        }
        sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_p2_{cond_name}.json.gz", p2_payload)
        meta["completed_p2_conditions"].append(cond_name)
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

        last = p2_res["stages"][-1]
        w1 = last["per_wave_retention"]["wave_1"]
        print(
            f"P2_DONE {cond_name} @256 "
            f"all_t1={last['edited_top1_retention']:.3f} w1_t1={w1['top1']:.3f} "
            f"w1_unrep={w1.get('unreplayed_top1', w1['top1']):.3f} "
            f"para_gt={last['paraphrase_gt_retention']:.3f} nb_t1={last['nb_top1_preservation']:.3f} "
            f"nbKL={last['nb_mean_kl']:.3f} dPPL={last['delta_ppl']:+.3f} sz={sz}B",
            flush=True,
        )

    meta["complete"] = True
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
    print("MILESTONE_1_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
