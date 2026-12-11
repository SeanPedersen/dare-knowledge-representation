"""Empirical verification of Bars 1–4 for 100% unlabeled zero-sync DREGA-Scale.

Supports two focused modes:
- ``--mode quant56m``:
    1) Evaluates PTQ (FP / W8A8 / W4A16-g128 / W4A16-perch / W4A8-g128) + key outlier
       statistics on saved 56M from-scratch checkpoints (``vanilla`` vs tuned ``drega_*``).
    2) Benchmarks exact zero-sync wall-clock training overhead at ``every_n_steps in (1, 2, 4)``.

- ``--mode midtrain1b``:
    Runs 100% unlabeled ``drega_scale`` vs matched ``vanilla_midtrain`` on ``Llama-3.2-1B``
    (``1.24B``, ``16L``, pure WikiText-103 prose — ZERO CounterFact or ZsRE data seen):
    1) Bar 2: Exact zero-sync per-rank overhead at ``1.24B`` (``every_n_steps in (1, 2, 4)``).
    2) Bar 1: ``WT103 Val PPL`` + zero-shot ``ARC-Easy``, ``HellaSwag``, and ``MMLU`` parity.
    3) Bar 4: Low-bit quantization robustness (``W8A8``, ``W4A16``, ``W4A8``) + key outliers.
    4) Bar 3: 100% unlabeled ``6L`` Null-Space + Covariance Refresh continual editing
       (``4x32 = 128`` CounterFact edits + zero-shot multi-token ``ZsRE@32``).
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

from exp_drega_scale_scratch import build_arm_model, build_wikitext103_chunks  # noqa: E402
from kr.continual_eval import (  # noqa: E402
    load_disjoint_counterfact_pools,
    measure_multilayer_key_geometry,
    run_multiwave_sleep_loop,
)
from kr.drega_scale import (  # noqa: E402
    SCALE_TARGET_LAYERS,
    DREGAScaleAdapter,
    build_content_token_mask,
    find_same_doc_repeat_pairs_static,
)
from kr.llama_utils import (  # noqa: E402
    MODEL_PRESETS,
    choose_projector_dtype,
    load_preset_model_and_tokenizer,
)
from kr.multihop_eval import load_zsre_multitoken_cases, run_zsre_multitoken_eval  # noqa: E402
from kr.nullspace_edit import build_nullspace_projectors_multi, estimate_key_covariances_multi  # noqa: E402
from kr.quant_eval import (  # noqa: E402
    evaluate_quantization_suite,
    load_standard_mc_suite,
    score_mc_examples,
)
from kr.qwen_drega import sample_content_positions_fast  # noqa: E402
from kr.qwen_scratch import (  # noqa: E402
    amp_dtype_safe,
    atomic_json_gz,
    build_small_qwen_model,
    evaluate_wikitext_ppl_safe,
    lr_with_warmup_cosine,
)

LLAMA1B_EDIT_LAYERS = (8, 9, 10, 11, 12, 13)
LLAMA1B_TRAIN_LAYERS = tuple(range(6, 16))


def benchmark_zero_sync_overhead(
    model: torch.nn.Module,
    train_chunks: torch.Tensor,
    content_mask: torch.Tensor,
    target_layers: tuple[int, ...],
    num_groups: int,
    batch_size: int,
    steps: int,
    warmup: int,
    device: torch.device,
    lr: float = 2e-5,
) -> dict[str, dict[str, float]]:
    """Measure exact CUDA-synchronized training step wall-clock overhead for every_n_steps in {1, 2, 4}."""
    dtype = amp_dtype_safe(device)
    content_mask_dev = content_mask.to(device)
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = [p for _, p in trainable_named]
    base_snap = {n: p.detach().cpu().clone() for n, p in trainable_named}

    results: dict[str, dict[str, float]] = {}
    configs = (
        ("vanilla", None),
        ("drega_every1", 1),
        ("drega_every2", 2),
        ("drega_every4", 4),
    )

    for label, every_n in configs:
        with torch.no_grad():
            for n, p in trainable_named:
                p.copy_(base_snap[n].to(device=device, dtype=p.dtype))
        model.train()
        adapter = None
        opt_params = list(trainable)
        if every_n is not None:
            adapter = DREGAScaleAdapter(
                model,
                target_layers=target_layers,
                num_groups=num_groups,
                queue_size=256,
                key_top_k=8,
                fac_weight=0.05,
                key_neg_weight=0.50,
                repeat_pos_weight=0.40,
                repeat_margin=0.90,
            ).to(device)
            opt_params = opt_params + list(adapter.parameters())

        optimizer = torch.optim.AdamW(opt_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
        gen = torch.Generator(device="cpu").manual_seed(1234)
        pairs_per_seq = max(1, (64 + batch_size - 1) // batch_size)

        t0 = 0.0
        total_steps = warmup + steps
        for s in range(1, total_steps + 1):
            if s == warmup + 1:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            idx = torch.randint(0, len(train_chunks), (batch_size,), generator=gen)
            batch = train_chunks[idx].to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            mask = torch.ones_like(inp)

            if adapter is not None:
                adapter.capture_enabled = ((s - 1) % every_n == 0)

            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))

            loss = ce.float()
            if adapter is not None and adapter.capture_enabled:
                rows, cols, docs = sample_content_positions_fast(mask, tokens_per_seq=3, all_valid=True)
                rep = find_same_doc_repeat_pairs_static(
                    inp, content_mask_dev, min_distance=16, pairs_per_seq=pairs_per_seq
                )
                aux, _ = adapter.compute_loss(
                    rows, cols, docs, repeat_triples=rep, ramp=1.0, repeat_active=True, update_queues=True, collect_stats=False
                )
                loss = loss + aux

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        ms_per_step = 1000.0 * elapsed / max(1, steps)
        results[label] = {"seconds": round(elapsed, 3), "ms_per_step": round(ms_per_step, 2)}
        if adapter is not None:
            adapter.remove()
        del adapter, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with torch.no_grad():
        for n, p in trainable_named:
            p.copy_(base_snap[n].to(device=device, dtype=p.dtype))
    base_ms = results["vanilla"]["ms_per_step"]
    for label, row in results.items():
        row["overhead_pct"] = round(100.0 * (row["ms_per_step"] / max(1e-6, base_ms) - 1.0), 2)
    return results


def run_quant56m_mode(args, device: torch.device) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    eos_id = int(tokenizer.eos_token_id)
    vocab_size = int(tokenizer.vocab_size)
    wt_train = build_wikitext103_chunks(tokenizer, "train", seq_len=256, max_chunks=4000)
    wt_val = build_wikitext103_chunks(tokenizer, "validation", seq_len=256, max_chunks=256)
    content_mask = build_content_token_mask(wt_train, vocab_size=vocab_size, top_stopword_count=512, excluded_ids=(eos_id,))

    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    quant_results: dict[str, dict] = {}
    for arm in arms:
        ckpt_path = ckpt_dir / f"seed{args.seed}_{arm}.pt"
        if not ckpt_path.exists():
            print(f"SKIP missing {ckpt_path}", flush=True)
            continue
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model, _ = build_arm_model(arm, state, vocab_size, eos_id, sdr_k=256, device=device)
        qres = evaluate_quantization_suite(model, wt_val, SCALE_TARGET_LAYERS, device, batch_size=16)
        quant_results[arm] = qres
        qp = qres["quant_ppl"]
        o5 = qres["outliers"]["5"]
        print(
            f"QUANT_56M {arm} FP={qp['fp']['ppl']:.2f} "
            f"W8A8={qp['w8a8']['ppl']:.2f}({qp['w8a8']['rel_pct']:+.2f}%) "
            f"W4g128={qp['w4a16_g128']['ppl']:.2f}({qp['w4a16_g128']['rel_pct']:+.2f}%) "
            f"W4ch={qp['w4a16_perch']['ppl']:.2f}({qp['w4a16_perch']['rel_pct']:+.2f}%) "
            f"W4A8={qp['w4a8_g128']['ppl']:.2f}({qp['w4a8_g128']['rel_pct']:+.2f}%) "
            f"L5_max_rms={o5['key_max_to_rms']:.2f} L5_kurt={o5['key_kurtosis']:.1f}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Exact zero-sync overhead benchmark on 56M.
    bench_model = build_small_qwen_model(vocab_size=vocab_size, eos_token_id=eos_id, seed=0, max_position_embeddings=512).to(device)
    for p in bench_model.parameters():
        p.requires_grad_(True)
    overhead = benchmark_zero_sync_overhead(
        bench_model,
        wt_train,
        content_mask,
        target_layers=SCALE_TARGET_LAYERS,
        num_groups=args.num_groups,
        batch_size=24,
        steps=50,
        warmup=10,
        device=device,
        lr=6e-4,
    )
    print(f"OVERHEAD_56M_ZEROSYNC {overhead}", flush=True)

    payload = {"complete": True, "mode": "quant56m", "quant_results": quant_results, "overhead_56m": overhead}
    sz = atomic_json_gz(out_dir / f"seed{args.seed}_quant56m_overhead.json.gz", payload)
    print(f"QUANT56M_COMPLETE bytes={sz}", flush=True)


def _train_llama1b_unlabeled(
    model: torch.nn.Module,
    base_trainable_state: dict[str, torch.Tensor],
    arm: str,
    wt_train: torch.Tensor,
    content_mask: torch.Tensor,
    args,
    device: torch.device,
) -> tuple[float, str, dict]:
    """100% unlabeled WikiText-103 mid-training of Llama-3.2-1B layers[6..15] + norm."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in base_trainable_state:
                param.copy_(base_trainable_state[name].to(device=device, dtype=param.dtype))

    trainable_names = set(base_trainable_state.keys())
    for name, param in model.named_parameters():
        param.requires_grad_(name in trainable_names)

    adapter: DREGAScaleAdapter | None = None
    if arm == "drega_scale_midtrain":
        torch.manual_seed(args.seed + 303)
        adapter = DREGAScaleAdapter(
            model,
            target_layers=LLAMA1B_EDIT_LAYERS,
            num_groups=args.num_groups,
            queue_size=256,
            key_top_k=8,
            fac_weight=args.fac_weight,
            key_neg_weight=args.key_neg_weight,
            repeat_pos_weight=args.repeat_pos_weight,
            repeat_margin=args.repeat_margin,
        ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if adapter is not None:
        trainable.extend(adapter.parameters())

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_with_warmup_cosine(s + 1, args.steps, args.warmup_steps, min_ratio=0.1),
    )
    dtype = amp_dtype_safe(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    content_mask_dev = content_mask.to(device)
    wt_gen = torch.Generator(device="cpu").manual_seed(args.seed + 7819)
    sampling = hashlib.sha256()

    repeat_start = int(round(0.20 * args.steps))
    pairs_per_seq = max(1, (64 + args.batch_size - 1) // args.batch_size)
    grad_accum = max(1, int(args.grad_accum))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.train()
    if adapter is not None:
        adapter.train()
    diags: dict[str, dict] = {}

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ramp = min(1.0, step / max(1, args.aux_warmup_steps))
        repeat_active = step > repeat_start
        should_log = step in (1, args.aux_warmup_steps, args.steps) or step % max(1, args.log_every) == 0

        ce_acc = 0.0
        aux_acc = 0.0
        last_stats: dict[str, float] = {}
        for micro in range(grad_accum):
            idx = torch.randint(0, len(wt_train), (args.batch_size,), generator=wt_gen)
            sampling.update(idx.numpy().tobytes())
            batch = wt_train[idx].to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            mask = torch.ones_like(inp)

            apply_drega = (adapter is not None) and ((step - 1) % max(1, args.every_n_steps) == 0)
            if adapter is not None:
                adapter.capture_enabled = apply_drega

            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))

            aux = ce.new_zeros((), dtype=torch.float32)
            if apply_drega and adapter is not None:
                rows, cols, docs = sample_content_positions_fast(mask, tokens_per_seq=3, all_valid=True)
                rep = (
                    find_same_doc_repeat_pairs_static(
                        inp, content_mask_dev, min_distance=16, pairs_per_seq=pairs_per_seq
                    )
                    if repeat_active
                    else None
                )
                aux, st = adapter.compute_loss(
                    rows,
                    cols,
                    docs,
                    repeat_triples=rep,
                    ramp=ramp,
                    repeat_active=repeat_active,
                    update_queues=True,
                    collect_stats=(should_log and micro == grad_accum - 1),
                )
                if st:
                    last_stats = st

            loss = (ce.float() + aux) / float(grad_accum)
            scaler.scale(loss).backward()
            if should_log:
                ce_acc += float(ce.detach()) / float(grad_accum)
                aux_acc += float(aux.detach()) / float(grad_accum)

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            schedule.step()

        if should_log:
            diags[str(step)] = {"wt_ce": round(ce_acc, 4), "aux": round(aux_acc, 5), **{k: round(v, 4) for k, v in last_stats.items()}}
            print(
                f"MIDTRAIN_1B {arm} step={step}/{args.steps} wt_ce={ce_acc:.3f} aux={aux_acc:.4f} "
                f"rep_cos={last_stats.get('repeat_cos', 0.0):.3f} key_neg={last_stats.get('key_neg', 0.0):.4f}",
                flush=True,
            )

    if adapter is not None:
        adapter.remove()
    del adapter, optimizer, schedule
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    model.eval()
    return elapsed, sampling.hexdigest(), diags


def run_midtrain1b_mode(args, device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    preset = MODEL_PRESETS["llama32_1b"]
    model, tokenizer, model_id = load_preset_model_and_tokenizer(
        preset,
        device=device,
        model_dtype=torch.float32,
    )
    pad_id = int(tokenizer.pad_token_id)
    prepend_bos = tokenizer.bos_token_id is not None
    vocab_size = int(model.config.vocab_size)
    proj_dtype = choose_projector_dtype(device, preset.expected_intermediate_size)
    print(f"LOADED_1B model={model_id} prepend_bos={prepend_bos} layers={len(model.model.layers)} proj={proj_dtype}", flush=True)

    wt_train = build_wikitext103_chunks(tokenizer, "train", seq_len=256, max_chunks=40000)
    wt_val = build_wikitext103_chunks(tokenizer, "validation", seq_len=256, max_chunks=256)
    content_mask = build_content_token_mask(wt_train, vocab_size=vocab_size, top_stopword_count=512, excluded_ids=(pad_id,))
    print(f"WT103_1B_READY train={len(wt_train)} val={len(wt_val)}", flush=True)

    # Identify trainable parameter slice (layers[6..15] + final norm).
    # Keep frozen layers in fp16/bf16 on low-VRAM GPUs to save ~1.3 GB while trainable weights stay fp32.
    trainable_prefixes = tuple(f"model.layers.{l}." for l in LLAMA1B_TRAIN_LAYERS) + ("model.norm.",)
    frozen_dtype = amp_dtype_safe(device)
    base_trainable_state: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        is_tr = name.startswith(trainable_prefixes)
        param.requires_grad_(is_tr)
        if is_tr:
            base_trainable_state[name] = param.detach().cpu().clone()
        elif device.type == "cuda":
            param.data = param.data.to(dtype=frozen_dtype)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step A (Bar 2): Exact zero-sync overhead benchmark at 1.24B scale!
    overhead_1b = benchmark_zero_sync_overhead(
        model,
        wt_train,
        content_mask,
        target_layers=LLAMA1B_EDIT_LAYERS,
        num_groups=args.num_groups,
        batch_size=args.batch_size,
        steps=24,
        warmup=6,
        device=device,
        lr=args.lr,
    )
    print(f"OVERHEAD_1B_ZEROSYNC {overhead_1b}", flush=True)

    # Restore exact pretrained weights after overhead micro-benchmark.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in base_trainable_state:
                param.copy_(base_trainable_state[name].to(device=device, dtype=param.dtype))

    # Load evaluation suites (ZERO seen in training!).
    mc_suite = load_standard_mc_suite(arc_n=args.arc_n, hellaswag_n=args.hellaswag_n, mmlu_n=args.mmlu_n)
    print("MC_SUITE_LOADED:", {k: len(v) for k, v in mc_suite.items()}, flush=True)

    _, cf_eval_candidates = load_disjoint_counterfact_pools(
        tokenizer,
        max_eval_candidates=3000,
        max_train_pairs=16,
        train_tail_eval_rows=2000,
        prepend_bos=prepend_bos,
    )
    zsre_cases = load_zsre_multitoken_cases(
        tokenizer,
        excluded_subjects=set(),
        max_cases=32,
        min_answer_tokens=2,
        max_answer_tokens=8,
        prepend_bos=prepend_bos,
    )
    print(f"EDIT_POOLS cf_candidates={len(cf_eval_candidates)} zsre={len(zsre_cases)}", flush=True)

    arms = ("pretrained_base", "vanilla_midtrain", "drega_scale_midtrain")
    arm_meta: dict[str, dict] = {}
    known_sets: dict[str, set[int]] = {}
    batch_hashes: dict[str, str] = {}

    for arm in arms:
        if arm == "pretrained_base":
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in base_trainable_state:
                        param.copy_(base_trainable_state[name].to(device=device, dtype=param.dtype))
            elapsed, bhash, diags = 0.0, "base", {}
        else:
            elapsed, bhash, diags = _train_llama1b_unlabeled(
                model, base_trainable_state, arm, wt_train, content_mask, args, device
            )
            batch_hashes[arm] = bhash

        # Save trainable slice on VM SSD.
        snap = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in base_trainable_state}
        torch.save(snap, ckpt_dir / f"seed{args.seed}_{arm}.pt")

        # Bar 1 + Bar 4: Quantization suite (includes FP WT103 PPL) & MC capability suite.
        qres = evaluate_quantization_suite(model, wt_val, LLAMA1B_EDIT_LAYERS, device, batch_size=4)
        mc_scores = {
            task: round(score_mc_examples(model, tokenizer, exs, device, prepend_bos=prepend_bos), 4)
            for task, exs in mc_suite.items()
        }

        # Find known CounterFact cases for paired editing evaluation.
        known_idx: list[int] = []
        model.eval()
        dtype = amp_dtype_safe(device)
        with torch.no_grad():
            for start in range(0, len(cf_eval_candidates), 32):
                chunk = cf_eval_candidates[start : start + 32]
                max_len = max(len(c["prompt_ids"]) for c in chunk)
                ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
                last = torch.empty(len(chunk), dtype=torch.long, device=device)
                for idx_c, c in enumerate(chunk):
                    ids[idx_c, : len(c["prompt_ids"])] = torch.tensor(c["prompt_ids"], dtype=torch.long, device=device)
                    mask[idx_c, : len(c["prompt_ids"])] = 1
                    last[idx_c] = len(c["prompt_ids"]) - 1
                with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                preds = logits[torch.arange(len(chunk), device=device), last].argmax(dim=-1).tolist()
                for offset, (pred, c) in enumerate(zip(preds, chunk)):
                    if pred == c["true_id"]:
                        known_idx.append(start + offset)
        known_sets[arm] = set(known_idx)

        arm_meta[arm] = {
            "train_seconds": round(elapsed, 2),
            "sampling_sha256": bhash,
            "wt103_val_ppl": qres["quant_ppl"]["fp"]["ppl"],
            "quant": qres,
            "mc_scores": mc_scores,
            "known_cf": len(known_idx),
            "diagnostics": diags,
        }
        qp = qres["quant_ppl"]
        print(
            f"EVAL_1B_CLEAN {arm} time={elapsed:.1f}s FP={qp['fp']['ppl']:.2f} "
            f"W8A8={qp['w8a8']['ppl']:.2f}({qp['w8a8']['rel_pct']:+.2f}%) "
            f"W4g128={qp['w4a16_g128']['ppl']:.2f}({qp['w4a16_g128']['rel_pct']:+.2f}%) "
            f"W4ch={qp['w4a16_perch']['ppl']:.2f}({qp['w4a16_perch']['rel_pct']:+.2f}%) "
            f"W4A8={qp['w4a8_g128']['ppl']:.2f}({qp['w4a8_g128']['rel_pct']:+.2f}%) "
            f"MC={mc_scores} known_cf={len(known_idx)}",
            flush=True,
        )

    assert len(set(batch_hashes.values())) == 1, f"Batch hash mismatch: {batch_hashes}"

    # Bar 3: Paired 100% unlabeled 6L Null-Space + Covariance Refresh continual editing (4x32=128) + ZsRE@32!
    common_idx = sorted(set.intersection(*known_sets.values()))
    common_cases = [cf_eval_candidates[i] for i in common_idx]
    perm = torch.randperm(len(common_cases), generator=torch.Generator().manual_seed(args.seed + 4242)).tolist()
    shuffled = [common_cases[i] for i in perm]
    edit_cases = shuffled[: min(args.cf_edits, len(shuffled))]
    geom_cases = shuffled[: min(64, len(shuffled))]
    print(f"COMMON_KNOWN_1B={len(common_cases)} cf_edit_stream={len(edit_cases)}", flush=True)

    wave_size = 32
    n_waves = max(1, len(edit_cases) // wave_size)
    edit_cases = edit_cases[: n_waves * wave_size]
    cf_waves = [edit_cases[w * wave_size : (w + 1) * wave_size] for w in range(n_waves)]

    summary_all: dict[str, dict] = {}
    for arm in arms:
        snap = torch.load(ckpt_dir / f"seed{args.seed}_{arm}.pt", map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in snap:
                    param.copy_(snap[name].to(device=device, dtype=param.dtype))
        model.eval()

        geom = measure_multilayer_key_geometry(model, geom_cases, LLAMA1B_EDIT_LAYERS, pad_id, device)
        wave_res = run_multiwave_sleep_loop(
            model,
            cf_waves,
            wt_train,
            wt_val,
            lambda m, vc, d: evaluate_wikitext_ppl_safe(m, vc, d, batch_size=8),
            pad_id,
            condition="cov_refresh_only",
            layer_indices=LLAMA1B_EDIT_LAYERS,
            drega_layers=preset.drega_layers,
            num_groups=args.num_groups,
            projector_dtype=proj_dtype,
            ridge_scale=0.05,
            edited_cov_weight=0.5,
            max_total_norm=0.5,
            step_size=0.15,
            edit_steps=25,
            device=device,
            seed=args.seed,
        )

        # Restore clean arm weights before ZsRE@32.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in snap:
                    param.copy_(snap[name].to(device=device, dtype=param.dtype))
        covs_wt = estimate_key_covariances_multi(model, wt_train, LLAMA1B_EDIT_LAYERS, device, batch_size=8, max_chunks=24)
        projs_wt, _ = build_nullspace_projectors_multi(covs_wt, ridge_scale=0.05, projector_dtype=proj_dtype, free_covs=True)
        del covs_wt
        zsre_res = run_zsre_multitoken_eval(
            model=model,
            single_cases=[],
            seq_cases=zsre_cases,
            layer_indices=LLAMA1B_EDIT_LAYERS,
            projectors=projs_wt,
            tokenizer=tokenizer,
            pad_id=pad_id,
            max_total_norm=1.2,
            step_size=0.20,
            edit_steps=25,
            device=device,
            seq_checkpoints=(16, len(zsre_cases)),
        )

        arm_payload = {
            "arm": arm,
            "seed": args.seed,
            "model_id": model_id,
            **arm_meta[arm],
            "geometry": geom,
            "wave_cf": wave_res,
            "zsre_seq32": zsre_res,
        }
        sz = atomic_json_gz(out_dir / f"seed{args.seed}_1b_{arm}.json.gz", arm_payload)
        last = wave_res["stages"][-1] if wave_res.get("stages") else {}
        w1 = last.get("per_wave_retention", {}).get("wave_1", {})
        seq_list = zsre_res.get("sequential", [])
        z32 = seq_list[-1] if seq_list else {}
        summary_all[arm] = {
            "wt103_ppl": arm_meta[arm]["wt103_val_ppl"],
            "mc_scores": arm_meta[arm]["mc_scores"],
            "quant_ppl": arm_meta[arm]["quant"]["quant_ppl"],
            "mean_sir_nb": round(geom.get("mean_sir_neighborhood", 0.0), 3),
            "mean_sir_sv": round(geom.get("mean_sir_same_value", 0.0), 3),
            "cf_final_wave": last,
            "zsre32": z32,
        }
        print(
            f"EVAL_1B_DONE {arm} ({sz}B) SIR_nb={geom.get('mean_sir_neighborhood',0):.2f} "
            f"CF@{len(edit_cases)}[ret={last.get('edited_top1_retention',0)*100:.1f}% "
            f"W1={w1.get('top1',0)*100:.1f}% "
            f"para={last.get('paraphrase_gt_retention',0)*100:.1f}/{last.get('paraphrase_top1_retention',0)*100:.1f}% "
            f"nb={last.get('nb_gt_preservation',0)*100:.1f}/{last.get('nb_top1_preservation',0)*100:.1f}% "
            f"kl={last.get('nb_mean_kl',0):.3f} dPPL={last.get('delta_ppl',0):+.3f}] "
            f"ZsRE@32[EM={z32.get('edit_em',0)*100:.1f}% repEM={z32.get('rephrase_em',0)*100:.1f}% locF1={z32.get('locality_unchanged_f1',0)*100:.1f}%]",
            flush=True,
        )
        del projs_wt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta_payload = {
        "complete": True,
        "mode": "midtrain1b",
        "model_id": model_id,
        "seed": args.seed,
        "overhead_1b": overhead_1b,
        "common_known_cf": len(common_cases),
        "summary": summary_all,
    }
    msz = atomic_json_gz(out_dir / f"seed{args.seed}_1b_meta.json.gz", meta_payload)
    print(f"MIDTRAIN1B_COMPLETE meta_bytes={msz}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quant56m", "midtrain1b"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arms", type=str, default="vanilla,drega_k8_neg050_m90,drega_k16_neg050_m90,drega_k32_neg050_m90,drega_k16_neg100_m90")
    parser.add_argument("--ckpt-dir", type=str, default="/content/drega_tune_ckpts")
    parser.add_argument("--out-dir", type=str, default="/content/drega_bars_out")
    parser.add_argument("--num-groups", type=int, default=16)
    parser.add_argument("--fac-weight", type=float, default=0.05)
    parser.add_argument("--key-neg-weight", type=float, default=0.50)
    parser.add_argument("--repeat-pos-weight", type=float, default=0.40)
    parser.add_argument("--repeat-margin", type=float, default=0.90)
    parser.add_argument("--every-n-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--aux-warmup-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--arc-n", type=int, default=200)
    parser.add_argument("--hellaswag-n", type=int, default=200)
    parser.add_argument("--mmlu-n", type=int, default=300)
    parser.add_argument("--cf-edits", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "quant56m":
        run_quant56m_mode(args, device)
    else:
        run_midtrain1b_mode(args, device)


if __name__ == "__main__":
    main()
