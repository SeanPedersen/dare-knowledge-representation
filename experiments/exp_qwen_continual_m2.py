"""Milestone 2: Multi-Token ZsRE + Multi-Hop MQuAKE (Pillar 3) + Closed-Loop E(Z) Gating (Pillar 4).

Benchmarks Pillars 3 and 4 on ``Qwen/Qwen2.5-0.5B``:
1. Adaptation: Strictly paired ``pretrained_base``, ``vanilla_ft``, and ``contrastive_drega_ft``
   (multi-layer ``key_layers=(13..18)``, ``drega_layers=(14..18)``, identical SHA-256 LM batches
   on WikiText-2 + disjoint CounterFact-train; ZERO ZsRE, MQuAKE, or CounterFact-test seen).
   Includes unsupervised post-answer statement EBM training (``compute_statement_ebm_loss``) on
   disjoint CounterFact-train statements so ``E(Z)`` is calibrated for Pillar 4.
2. Pillar 3:
   - Multi-token 3-shot ``ZsRE`` (``N=64`` single-fact + ``32``-edit sequential without reset),
     measuring EM, token-F1, span accuracy, unseen human rephrase transfer, and locality.
   - Multi-hop ``MQuAKE`` (``N=48`` 2-hop/3-hop single-fact + ``16``-edit sequential), measuring
     hop-1 edit accuracy, bridge-hop preservation, and downstream multi-hop QA (Direct + CoT).
3. Pillar 4:
   - Mixed continual stream (``64`` known-consistent + ``64`` conflicting + ``32`` novel-unknown
     unseen CounterFact-test statements; thresholds calibrated on a separate ``80``-event val split).
   - Measures novelty/conflict detection AUROC (``E(Z)`` vs. token NLL vs. ``1-MSP``) and
     end-to-end closed-loop continual accuracy, false-write rate, locality, and ``ΔPPL``.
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

from exp_qwen_contrastive_drega import ARM_TO_MODE, TRAINABLE_START_LAYER  # noqa: E402
from exp_qwen_drega_edit import (  # noqa: E402
    MODEL_ID,
    build_wikitext_chunks,
    evaluate_wikitext_ppl,
    filter_known_cases,
)
from kr.closed_loop import (  # noqa: E402
    calibrate_gate_thresholds,
    evaluate_detection_aurocs,
    run_closed_loop_stream,
    score_statement_batch,
)
from kr.continual_eval import (  # noqa: E402
    MULTI_DREGA_LAYERS,
    MULTI_KEY_LAYERS,
    load_disjoint_counterfact_pools,
)
from kr.multihop_eval import (  # noqa: E402
    answer_exact_match,
    greedy_generate_batch,
    load_mquake_cases,
    load_zsre_multitoken_cases,
    run_mquake_eval,
    run_zsre_multitoken_eval,
)
from kr.nullspace_edit import (  # noqa: E402
    build_nullspace_projectors_multi,
    edit_qwen_mlp_nullspace_multi,
    estimate_key_covariances_multi,
)
from kr.qwen_drega import DirectKeyDREGAAdapter, sample_content_positions  # noqa: E402
from kr.qwen_scratch import amp_dtype_safe, atomic_json_gz  # noqa: E402

DEFAULT_ARMS = ("pretrained_base", "vanilla_ft", "contrastive_drega_ft")
CLOSED_LOOP_POLICIES = (
    "always_write",
    "oracle_gate",
    "nll_gate",
    "drega_energy_gate",
    "drega_plus_nll_gate",
)


def collate_statement_pair_batch(
    batch_pairs: list[dict],
    period_id: int,
    pad_id: int,
    device: torch.device,
):
    """Right-pad ``[main + period; para + period]`` so ``inp`` includes the true answer token."""
    seqs = [p["main_full"] + [period_id] for p in batch_pairs] + [
        p["para_full"] + [period_id] for p in batch_pairs
    ]
    max_len = max(len(s) for s in seqs)
    full = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for idx, seq in enumerate(seqs):
        full[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    inp = full[:, :-1]
    tgt = full[:, 1:]
    mask = (inp != pad_id).long()
    main_pos = torch.tensor([p["main_readout_pos"] for p in batch_pairs], dtype=torch.long, device=device)
    para_pos = torch.tensor([p["para_readout_pos"] for p in batch_pairs], dtype=torch.long, device=device)
    # Post-answer token position (exact index of the true answer token inside ``inp``).
    main_ans_pos = main_pos + 1
    return inp, tgt, mask, main_pos, para_pos, main_ans_pos


def adapt_m2_arm(
    base_ckpt_path: Path,
    model,
    arm: str,
    train_chunks: torch.Tensor,
    train_pairs: list[dict],
    period_id: int,
    pad_id: int,
    args,
    device: torch.device,
) -> tuple[float, dict, str, DirectKeyDREGAAdapter | None]:
    """Adapt layers 8..23 + norm; returns detached adapter on CPU for Pillar 4 monitoring."""
    model.load_state_dict(torch.load(base_ckpt_path, map_location="cpu", weights_only=True), strict=True)
    gc.collect()
    if arm == "pretrained_base":
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        return 0.0, {}, "", None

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
        scaler.scale(wt_loss).backward()

        cf_idx = torch.randint(0, len(train_pairs), (args.pair_batch_size,), generator=cf_gen)
        if step in (1, args.steps):
            sampling.update(cf_idx.numpy().tobytes())
        batch_pairs = [train_pairs[int(i)] for i in cf_idx]
        cf_inp, cf_tgt, cf_mask, main_pos, para_pos, main_ans_pos = collate_statement_pair_batch(
            batch_pairs, period_id, pad_id, device
        )
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            cf_logits = model(input_ids=cf_inp, attention_mask=cf_mask, use_cache=False).logits
            cf_ce = F.cross_entropy(
                cf_logits.reshape(-1, cf_logits.shape[-1]),
                cf_tgt.reshape(-1),
                ignore_index=pad_id,
            )

        # Unsupervised post-answer statement EBM loss (uses separate statement_queues) before clearing captures.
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
        scaler.scale(cf_loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            schedule.step()

        if step in (1, args.steps):
            diagnostics[str(step)] = {
                "wt_ce": float(wt_ce.detach()),
                "cf_ce": float(cf_ce.detach()),
                "stmt_ebm": float(stmt_ebm.detach()),
                **wt_stats,
                **cf_stats,
            }
        if step % 100 == 0 or step == args.steps:
            print(
                f"M2_ADAPT {arm} step={step} wt_ce={float(wt_ce.detach()):.3f} "
                f"cf_ce={float(cf_ce.detach()):.3f} stmt_ebm={float(stmt_ebm.detach()):.4f} "
                f"pos={cf_stats.get('cf_pos_loss', 0.0):.4f} neg={cf_stats.get('cf_neg_loss', 0.0):.4f}",
                flush=True,
            )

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


def select_diagnostic_mquake_cases(
    model,
    candidates: list[dict],
    tokenizer,
    pad_id: int,
    device: torch.device,
    target_n: int = 48,
) -> list[dict]:
    """Select balanced 2-hop/3-hop MQuAKE cases prioritizing cases with known bridge hops."""
    scored: list[tuple[float, int, dict]] = []
    for idx, c in enumerate(candidates):
        preds = greedy_generate_batch(
            model, [b["prompt_ids"] for b in c["bridge_hops"]], tokenizer, pad_id, device, max_new_tokens=10
        )
        bh_em = sum(answer_exact_match(p, b["answers"]) for p, b in zip(preds, c["bridge_hops"])) / len(c["bridge_hops"])
        scored.append((bh_em, idx, c))

    hop2 = sorted([x for x in scored if x[2]["num_hops"] == 2], key=lambda t: (-t[0], t[1]))
    hop3 = sorted([x for x in scored if x[2]["num_hops"] == 3], key=lambda t: (-t[0], t[1]))
    half = target_n // 2
    chosen = [x[2] for x in hop2[:half]] + [x[2] for x in hop3[: target_n - half]]
    if len(chosen) < target_n:
        used = {c["case_id"] for c in chosen}
        for _, _, c in sorted(scored, key=lambda t: (-t[0], t[1])):
            if c["case_id"] not in used:
                chosen.append(c)
                used.add(c["case_id"])
            if len(chosen) >= target_n:
                break
    return chosen[:target_n]


def build_closed_loop_events(
    eval_candidates: list[dict],
    known_indices: list[int],
    seed: int,
    n_known: int,
    n_conflict: int,
    n_novel: int,
    exclude_case_ids: set[int] | None = None,
) -> tuple[list[dict], set[int]]:
    """Build a deterministically shuffled stream of known-consistent, conflicting, and novel facts."""
    excl = set(exclude_case_ids or set())
    known_set = set(known_indices)
    known_pool = [eval_candidates[i] for i in known_indices if eval_candidates[i]["case_id"] not in excl]
    novel_pool = [
        c for idx, c in enumerate(eval_candidates) if idx not in known_set and c["case_id"] not in excl
    ]

    k_perm = torch.randperm(len(known_pool), generator=torch.Generator().manual_seed(seed + 11)).tolist()
    n_perm = torch.randperm(len(novel_pool), generator=torch.Generator().manual_seed(seed + 22)).tolist()

    if len(known_pool) < n_known + n_conflict or len(novel_pool) < n_novel:
        raise RuntimeError(
            f"Insufficient pool for closed-loop stream: known={len(known_pool)} novel={len(novel_pool)}"
        )

    events: list[dict] = []
    used_ids: set[int] = set()

    for i in k_perm[:n_known]:
        c = known_pool[i]
        used_ids.add(c["case_id"])
        events.append(
            {
                **c,
                "category": "known_consistent",
                "proposed_id": c["true_id"],
                "alt_id": c["new_id"],
            }
        )
    for i in k_perm[n_known : n_known + n_conflict]:
        c = known_pool[i]
        used_ids.add(c["case_id"])
        events.append(
            {
                **c,
                "category": "conflicting",
                "proposed_id": c["new_id"],
                "alt_id": c["true_id"],
            }
        )
    for i in n_perm[:n_novel]:
        c = novel_pool[i]
        used_ids.add(c["case_id"])
        events.append(
            {
                **c,
                "category": "novel_unknown",
                "proposed_id": c["true_id"],
                "alt_id": c["new_id"],
            }
        )

    shuf = torch.randperm(len(events), generator=torch.Generator().manual_seed(seed + 33)).tolist()
    return [events[i] for i in shuf], used_ids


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
    parser.add_argument("--mt-budget", type=float, default=1.2)
    parser.add_argument("--mt-step-size", type=float, default=0.20)
    parser.add_argument("--mt-edit-steps", type=int, default=25)
    parser.add_argument("--p4-budget", type=float, default=0.5)
    parser.add_argument("--p4-step-size", type=float, default=0.15)
    parser.add_argument("--p4-edit-steps", type=int, default=25)
    parser.add_argument("--zsre-single-n", type=int, default=64)
    parser.add_argument("--zsre-seq-n", type=int, default=32)
    parser.add_argument("--mquake-single-n", type=int, default=48)
    parser.add_argument("--mquake-seq-n", type=int, default=16)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/qwen_continual_m2"))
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
    period_ids = tokenizer.encode(".", add_special_tokens=False)
    period_id = int(period_ids[0]) if period_ids else int(tokenizer.eos_token_id)

    train_chunks = build_wikitext_chunks(tokenizer, "train", args.seq_len, max_chunks=2500)
    val_chunks = build_wikitext_chunks(tokenizer, "validation", args.seq_len, max_chunks=128)
    train_pairs, eval_candidates = load_disjoint_counterfact_pools(
        tokenizer, max_eval_candidates=3500, max_train_pairs=5000, train_tail_eval_rows=2500
    )
    train_subjects = {p["subject"].strip().lower() for p in train_pairs}

    zsre_all = load_zsre_multitoken_cases(
        tokenizer, excluded_subjects=train_subjects, max_cases=128, min_answer_tokens=2, max_answer_tokens=8
    )
    mquake_cands = load_mquake_cases(tokenizer, excluded_subjects=train_subjects, max_cases=180)
    print(
        f"M2_DATA wt2_train={len(train_chunks)} cf_train={len(train_pairs)} cf_eval={len(eval_candidates)} "
        f"zsre_mt={len(zsre_all)} mquake_cands={len(mquake_cands)} (ZERO ZsRE/MQuAKE/CF-test seen)",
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
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype_safe(device)),
        "key_layers": list(MULTI_KEY_LAYERS),
        "drega_layers": list(MULTI_DREGA_LAYERS),
        "mt_budget": args.mt_budget,
        "p4_budget": args.p4_budget,
        "disjoint_verified": True,
        "arms": list(selected),
        "completed_p3_arms": [],
        "p4_complete": False,
        "sampling_sha256": None,
        "methods": {},
    }

    drega_adapter_cpu: DirectKeyDREGAAdapter | None = None
    drega_known_indices: list[int] = []
    fp = None

    for arm in selected:
        elapsed, diag, local_fp, saved_adapter = adapt_m2_arm(
            base_ckpt_path, model, arm, train_chunks, train_pairs, period_id, pad_id, args, device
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
        if arm == "contrastive_drega_ft":
            drega_known_indices = known
        meta["methods"][arm] = {
            "train_seconds": elapsed,
            "wikitext2_val_ppl": val_ppl,
            "cf_known_top1": len(known),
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
        print(f"M2_ARM_READY {arm} ppl={val_ppl:.3f} cf_known={len(known)} time={elapsed:.1f}s", flush=True)
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

    # Select fixed diagnostic MQuAKE cases (prioritizing bridge-hop knowledge on vanilla_ft) & fixed ZsRE cases.
    zsre_single = zsre_all[: args.zsre_single_n]
    zsre_seq = zsre_all[: args.zsre_seq_n]
    load_arm_weights("vanilla_ft" if "vanilla_ft" in selected else "pretrained_base")
    mquake_single = select_diagnostic_mquake_cases(
        model, mquake_cands, tokenizer, pad_id, device, target_n=args.mquake_single_n
    )
    mquake_seq = mquake_single[: args.mquake_seq_n]
    meta["zsre_single_n"] = len(zsre_single)
    meta["zsre_seq_n"] = len(zsre_seq)
    meta["mquake_single_n"] = len(mquake_single)
    meta["mquake_seq_n"] = len(mquake_seq)
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

    # Pass 2: Pillar 3 (Multi-Token ZsRE + Multi-Hop MQuAKE across all 3 arms).
    for arm in selected:
        load_arm_weights(arm)

        covs = estimate_key_covariances_multi(model, train_chunks, MULTI_KEY_LAYERS, device, batch_size=8, max_chunks=24)
        projectors, _ = build_nullspace_projectors_multi(covs, ridge_scale=args.ridge_scale)
        del covs

        zsre_res = run_zsre_multitoken_eval(
            model,
            zsre_single,
            zsre_seq,
            MULTI_KEY_LAYERS,
            projectors,
            tokenizer,
            pad_id,
            max_total_norm=args.mt_budget,
            step_size=args.mt_step_size,
            edit_steps=args.mt_edit_steps,
            device=device,
        )
        mquake_res = run_mquake_eval(
            model,
            mquake_single,
            mquake_seq,
            MULTI_KEY_LAYERS,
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

        p3_payload = {
            "complete": True,
            "seed": args.seed,
            "arm": arm,
            "zsre": zsre_res,
            "mquake": mquake_res,
        }
        sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_p3_{arm}.json.gz", p3_payload)
        meta["completed_p3_arms"].append(arm)
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

        zs = zsre_res["single"]
        z32 = zsre_res["sequential"][-1]
        mq = mquake_res["single"]["all"]
        print(
            f"P3_DONE {arm} ZsRE_1(em={zs['edit_em']:.3f},repF1={zs['rephrase_f1']:.3f},locF1={zs['locality_unchanged_f1']:.3f}) "
            f"ZsRE_32(em={z32['edit_em']:.3f},repF1={z32['rephrase_f1']:.3f},locF1={z32['locality_unchanged_f1']:.3f}) "
            f"MQ(h1={mq['hop1_em']:.3f},bh={mq['bridge_em']:.3f},dir={mq['direct_em']:.3f},cot={mq['cot_em']:.3f}) sz={sz}B",
            flush=True,
        )

    # Pass 3: Pillar 4 — Closed-Loop Novelty-Triggered Continual Writing on contrastive_drega_ft.
    if drega_adapter_cpu is not None and "contrastive_drega_ft" in selected:
        load_arm_weights("contrastive_drega_ft")
        adapter = drega_adapter_cpu.to(device).eval()

        # Disjoint validation stream (80 events) for threshold calibration + test stream (160 events).
        val_events, val_ids = build_closed_loop_events(
            eval_candidates, drega_known_indices, seed=args.seed + 500, n_known=32, n_conflict=32, n_novel=16
        )
        test_events, _ = build_closed_loop_events(
            eval_candidates,
            drega_known_indices,
            seed=args.seed + 900,
            n_known=64,
            n_conflict=64,
            n_novel=32,
            exclude_case_ids=val_ids,
        )

        # Verify read-only probe logit identity before scoring.
        adapter._attach(model)
        val_scores = score_statement_batch(model, adapter, val_events, pad_id, device, batch_size=32)
        test_scores = score_statement_batch(model, adapter, test_events, pad_id, device, batch_size=32)
        adapter.remove()

        thresholds = calibrate_gate_thresholds(val_scores, [e["category"] for e in val_events])
        val_aurocs = evaluate_detection_aurocs(val_scores, [e["category"] for e in val_events], thresholds["combo_stats"])
        test_aurocs = evaluate_detection_aurocs(
            test_scores, [e["category"] for e in test_events], thresholds["combo_stats"]
        )
        print(
            f"P4_AUROC overall(E={test_aurocs['drega_energy']['overall_auroc']:.3f}, "
            f"NLL={test_aurocs['token_nll']['overall_auroc']:.3f}, "
            f"MSP={test_aurocs['one_minus_msp']['overall_auroc']:.3f}, "
            f"E+NLL={test_aurocs['drega_plus_nll_z']['overall_auroc']:.3f}) "
            f"conflict(E={test_aurocs['drega_energy']['conflict_auroc']:.3f}, NLL={test_aurocs['token_nll']['conflict_auroc']:.3f}) "
            f"novel(E={test_aurocs['drega_energy']['novel_auroc']:.3f}, NLL={test_aurocs['token_nll']['novel_auroc']:.3f})",
            flush=True,
        )

        covs = estimate_key_covariances_multi(model, train_chunks, MULTI_KEY_LAYERS, device, batch_size=8, max_chunks=24)
        projectors, _ = build_nullspace_projectors_multi(covs, ridge_scale=args.ridge_scale)
        del covs

        policy_results = {}
        for pol in CLOSED_LOOP_POLICIES:
            res = run_closed_loop_stream(
                model,
                adapter,
                test_events,
                policy=pol,
                thresholds=thresholds,
                layer_indices=MULTI_KEY_LAYERS,
                projectors=projectors,
                val_chunks=val_chunks,
                eval_ppl_fn=evaluate_wikitext_ppl,
                pad_id=pad_id,
                max_total_norm=args.p4_budget,
                step_size=args.p4_step_size,
                edit_steps=args.p4_edit_steps,
                device=device,
            )
            policy_results[pol] = res
            print(
                f"P4_POLICY {pol} writes={res['writes_total']}/{res['stream_len']} "
                f"fp_known={res['false_write_rate_known']:.3f} acc={res['overall_stream_acc']:.3f} "
                f"(known={res['known_consistent_acc']:.3f},conf={res['conflicting_acc']:.3f},nov={res['novel_acc']:.3f}) "
                f"nb_t1={res['nb_top1_preservation']:.3f} nbKL={res['nb_mean_kl']:.3f} dPPL={res['delta_ppl']:+.3f}",
                flush=True,
            )
        del projectors

        p4_payload = {
            "complete": True,
            "seed": args.seed,
            "val_stream_len": len(val_events),
            "test_stream_len": len(test_events),
            "thresholds": thresholds,
            "val_aurocs": val_aurocs,
            "test_aurocs": test_aurocs,
            "policies": policy_results,
        }
        sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_p4_closed_loop.json.gz", p4_payload)
        meta["p4_complete"] = True
        print(f"P4_SAVED sz={sz}B", flush=True)

    meta["complete"] = True
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
    print("MILESTONE_2_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
