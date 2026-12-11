"""From-scratch ~50M Qwen2.5 (Qwen2ForCausalLM) DREGA pretraining & long-horizon editing benchmark.

Tests whether training a small Qwen2.5 architecture (RoPE + GQA + RMSNorm + SwiGLU, 8 layers,
hidden=512 [8x64D], intermediate=2048, GPT-2 BPE 50,257 vocab) FROM SCRATCH with
``direct_key_drega`` prevents the low-rank SwiGLU Edit SIR < 1 attractor from ever forming:

1. ``qwen_scratch_vanilla``           Next-token LM CE only.
2. ``qwen_scratch_unlabeled_drega``    100% unlabeled Direct-Key-DREGA from step 1 (cross-doc
                                      top_k=8 SwiGLU key repulsion + 8x64D orthogonal Direct DREGA
                                      on layers[5, 6]; ZERO paraphrase pairs or position labels).
3. ``qwen_scratch_contrastive_drega``  Direct-Key-DREGA + subject-contrastive paraphrase loss on
                                      strictly subject- and case-disjoint CounterFact train pairs.

Zero-leakage rules:
- ``cf_contrastive_train`` and ``cf_eval_facts`` are strictly disjoint in case_id, subject, and
  every held-out paraphrase/neighborhood prompt (asserted before training).
- For ``cf_eval_facts``, ONLY the canonical declarative statement is exposed during LM pretraining;
  all paraphrase_prompts and neighborhood_prompts are strictly held out from pretraining and
  contrastive supervision.
- All 3 arms initialize from the exact same shared random weights and see the exact same LM
  cross-entropy batches across all steps (verified by SHA-256).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_qwen_drega_edit import build_wikitext_chunks  # noqa: E402
from kr.qwen_drega import (  # noqa: E402
    DirectKeyDREGAAdapter,
    edit_qwen_mlp_weight,
    sample_content_positions,
)
from kr.qwen_scratch import (  # noqa: E402
    SCRATCH_ARM_SPECS,
    SCRATCH_ARMS,
    SCRATCH_DREGA_LAYERS,
    SCRATCH_EDIT_LAYER,
    SCRATCH_KEY_LAYER,
    SCRATCH_SEQ_CHECKPOINTS,
    amp_dtype_safe,
    atomic_json_gz,
    build_same_value_peer_map,
    build_small_qwen_model,
    build_zero_leakage_counterfact_splits,
    collate_contrastive_pairs,
    collate_lm_sequences,
    evaluate_cf_eval_facts,
    evaluate_wikitext_ppl_safe,
    lr_with_warmup_cosine,
    measure_key_geometry,
    run_sequential_edits_scratch,
    run_single_edits_scratch,
    verify_zero_leakage,
)

WT_STREAM_WEIGHT = 0.50
EVAL_STREAM_WEIGHT = 0.25
CF_STREAM_WEIGHT = 0.25


def _build_optimizer(model: torch.nn.Module, adapter: torch.nn.Module, lr: float, weight_decay: float):
    """Decoupled AdamW: decay only on 2D+ non-embedding backbone weights."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    for param in adapter.parameters():
        if param.requires_grad:
            no_decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def train_scratch_arm(
    base_state: dict[str, torch.Tensor],
    model: torch.nn.Module,
    arm: str,
    train_chunks: torch.Tensor,
    cf_eval_facts: list[dict],
    cf_contrastive_train: list[dict],
    pad_id: int,
    args,
    device: torch.device,
) -> tuple[float, dict, str, int]:
    """Train one from-scratch Qwen2.5 arm with strictly paired LM batches."""
    model.load_state_dict(base_state, strict=True)
    for param in model.parameters():
        param.requires_grad_(True)

    spec = SCRATCH_ARM_SPECS[arm]
    mode = spec["mode"]
    contrastive_start_step = (
        int(round(spec["contrastive_start_frac"] * args.steps))
        if spec["contrastive_start_frac"] is not None
        else None
    )
    torch.manual_seed(args.seed + 303)
    adapter = DirectKeyDREGAAdapter(
        model,
        mode=mode,
        drega_layers=SCRATCH_DREGA_LAYERS,
        key_layer=SCRATCH_KEY_LAYER,
        queue_size=args.queue_size,
        direct_weight=args.direct_weight,
        readout_interf_weight=args.readout_interf_weight,
        key_interf_weight=args.key_interf_weight,
        key_top_k=args.key_top_k,
        num_groups=spec["num_groups"],
    ).to(device)

    optimizer = _build_optimizer(model, adapter, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_with_warmup_cosine(s + 1, args.steps, args.warmup_steps, min_ratio=0.1),
    )
    dtype = amp_dtype_safe(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    trainable = [p for p in model.parameters() if p.requires_grad] + list(adapter.parameters())

    wt_gen = torch.Generator(device="cpu").manual_seed(args.seed + 7819)
    eval_gen = torch.Generator(device="cpu").manual_seed(args.seed + 8123)
    cf_gen = torch.Generator(device="cpu").manual_seed(args.seed + 8821)
    pos_gen = torch.Generator(device="cpu").manual_seed(args.seed + 9911)
    sampling = hashlib.sha256()

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    adapter.train()
    diagnostics: dict[str, dict] = {}
    total_tokens = 0

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ramp = min(1.0, step / max(1, args.aux_warmup_steps))

        # Stream 1: WikiText-2 train prose (identical LM batch across all 3 arms).
        wt_idx = torch.randint(0, len(train_chunks), (args.wt_batch_size,), generator=wt_gen)
        sampling.update(wt_idx.numpy().tobytes())
        wt_batch = train_chunks[wt_idx].to(device)
        wt_inp, wt_tgt = wt_batch[:, :-1], wt_batch[:, 1:]
        wt_mask = torch.ones_like(wt_inp)
        total_tokens += int(wt_tgt.numel())

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            wt_logits = model(input_ids=wt_inp, attention_mask=wt_mask, use_cache=False).logits
            wt_ce = F.cross_entropy(wt_logits.reshape(-1, wt_logits.shape[-1]), wt_tgt.reshape(-1))
        rows, cols, docs = sample_content_positions(wt_mask, tokens_per_seq=3, generator=pos_gen)
        wt_aux, wt_stats = adapter.compute_loss(rows, cols, docs, ramp=ramp, update_queues=True)
        wt_loss = WT_STREAM_WEIGHT * (wt_ce.float() + wt_aux)
        if not bool(torch.isfinite(wt_loss)):
            raise RuntimeError(f"Non-finite WT loss for {arm} at step {step}")
        scaler.scale(wt_loss).backward()

        # Stream 2: cf_eval_facts canonical declarative statements ONLY (identical LM batch across all 3 arms;
        # ZERO paraphrase pairs, ZERO neighborhood prompts, ZERO contrastive supervision).
        ev_idx = torch.randint(0, len(cf_eval_facts), (args.eval_batch_size,), generator=eval_gen)
        sampling.update(ev_idx.numpy().tobytes())
        ev_seqs = [cf_eval_facts[int(i)]["canonical_full"] for i in ev_idx]
        ev_inp, ev_tgt, ev_mask = collate_lm_sequences(ev_seqs, pad_id, device)
        total_tokens += int((ev_tgt != -100).sum().item())

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            ev_logits = model(input_ids=ev_inp, attention_mask=ev_mask, use_cache=False).logits
            ev_ce = F.cross_entropy(
                ev_logits.reshape(-1, ev_logits.shape[-1]),
                ev_tgt.reshape(-1),
                ignore_index=-100,
            )
        ev_rows, ev_cols, ev_docs = sample_content_positions(ev_mask, tokens_per_seq=2, generator=pos_gen)
        ev_aux, ev_stats = adapter.compute_loss(ev_rows, ev_cols, ev_docs, ramp=ramp, update_queues=True)
        ev_loss = EVAL_STREAM_WEIGHT * (ev_ce.float() + ev_aux)
        if not bool(torch.isfinite(ev_loss)):
            raise RuntimeError(f"Non-finite eval-fact loss for {arm} at step {step}")
        scaler.scale(ev_loss).backward()

        # Stream 3: Strictly disjoint cf_contrastive_train pairs [main; para] (identical LM CE across all 3 arms).
        cf_idx = torch.randint(0, len(cf_contrastive_train), (args.pair_batch_size,), generator=cf_gen)
        sampling.update(cf_idx.numpy().tobytes())
        batch_pairs = [cf_contrastive_train[int(i)] for i in cf_idx]
        cf_inp, cf_tgt, cf_mask, main_pos, para_pos = collate_contrastive_pairs(batch_pairs, pad_id, device)
        total_tokens += int((cf_tgt != -100).sum().item())

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            cf_logits = model(input_ids=cf_inp, attention_mask=cf_mask, use_cache=False).logits
            cf_ce = F.cross_entropy(
                cf_logits.reshape(-1, cf_logits.shape[-1]),
                cf_tgt.reshape(-1),
                ignore_index=-100,
            )

        use_contrastive = contrastive_start_step is not None and step > contrastive_start_step
        if use_contrastive:
            eff_pos_w = args.pos_weight if spec["pos_weight_override"] is None else spec["pos_weight_override"]
            cf_aux, cf_stats = adapter.compute_contrastive_pair_loss(
                main_pos,
                para_pos,
                ramp=ramp,
                pos_weight=eff_pos_w,
                pos_margin=spec["pos_margin"],
                neg_weight=spec["cf_neg_weight_override"],
                update_queues=True,
            )
        elif mode != "vanilla":
            # 100% unlabeled: sample random interior positions from main half only (zero pair correspondence).
            half_mask = cf_mask[: args.pair_batch_size]
            u_rows, u_cols, u_docs = sample_content_positions(half_mask, tokens_per_seq=2, generator=pos_gen)
            cf_aux, cf_stats = adapter.compute_loss(u_rows, u_cols, u_docs, ramp=ramp, update_queues=False)
        else:
            cf_aux, cf_stats = adapter.compute_loss(
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                ramp=ramp,
                update_queues=False,
            )

        cf_loss = CF_STREAM_WEIGHT * (cf_ce.float() + cf_aux)
        if not bool(torch.isfinite(cf_loss)):
            raise RuntimeError(f"Non-finite CF-train loss for {arm} at step {step}")
        scaler.scale(cf_loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            schedule.step()

        step_ce = (
            WT_STREAM_WEIGHT * float(wt_ce.detach())
            + EVAL_STREAM_WEIGHT * float(ev_ce.detach())
            + CF_STREAM_WEIGHT * float(cf_ce.detach())
        )
        step_aux = (
            WT_STREAM_WEIGHT * float(wt_aux.detach())
            + EVAL_STREAM_WEIGHT * float(ev_aux.detach())
            + CF_STREAM_WEIGHT * float(cf_aux.detach())
        )
        if step in (1, args.aux_warmup_steps, args.steps):
            diagnostics[str(step)] = {
                "wt_ce": round(float(wt_ce.detach()), 4),
                "eval_ce": round(float(ev_ce.detach()), 4),
                "cf_ce": round(float(cf_ce.detach()), 4),
                "step_ce": round(step_ce, 4),
                "step_aux": round(step_aux, 4),
                **{f"wt_{k}": round(v, 5) for k, v in wt_stats.items()},
                **{f"ev_{k}": round(v, 5) for k, v in ev_stats.items()},
                **{f"cf_{k}": round(v, 5) for k, v in cf_stats.items()},
            }
        if step % 250 == 0 or step == args.steps:
            print(
                f"SCRATCH_TRAIN {arm} step={step}/{args.steps} "
                f"wt_ce={float(wt_ce.detach()):.3f} ev_ce={float(ev_ce.detach()):.3f} "
                f"cf_ce={float(cf_ce.detach()):.3f} aux={step_aux:.4f} "
                f"pos={cf_stats.get('cf_pos_loss', 0.0):.4f} "
                f"neg={cf_stats.get('cf_neg_loss', wt_stats.get('key_interf', 0.0)):.4f}",
                flush=True,
            )

    adapter.remove()
    del adapter, optimizer, schedule
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    model.eval()
    return elapsed, diagnostics, sampling.hexdigest(), total_tokens


def _checkpoint_path(ckpt_dir: Path, seed: int, arm: str) -> Path:
    return ckpt_dir / f"seed{seed}_{arm}.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--aux-warmup-steps", type=int, default=200)
    parser.add_argument("--wt-batch-size", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--pair-batch-size", type=int, default=12)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-eval-facts", type=int, default=1200)
    parser.add_argument("--max-train-pairs", type=int, default=2500)
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--direct-weight", type=float, default=0.08)
    parser.add_argument("--readout-interf-weight", type=float, default=0.12)
    parser.add_argument("--key-interf-weight", type=float, default=0.8)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--key-top-k", type=int, default=8)
    parser.add_argument("--max-edits", type=int, default=64)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--edit-step-size", type=float, default=0.15)
    parser.add_argument("--budgets", default="0.2,0.4,0.6,0.8")
    parser.add_argument("--seq-budget", type=float, default=0.6)
    parser.add_argument("--seq-edit-len", type=int, default=32)
    parser.add_argument("--seq-count", type=int, default=3)
    parser.add_argument("--arms", default=",".join(SCRATCH_ARMS))
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--reuse-checkpoints", action="store_true")
    parser.add_argument("--eval-per-arm", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints/qwen_scratch"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/qwen_scratch"))
    args = parser.parse_args()

    import datasets
    from transformers import AutoTokenizer

    selected = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    vocab_size = int(len(tokenizer))

    train_chunks = build_wikitext_chunks(tokenizer, "train", args.seq_len, max_chunks=25000)
    val_chunks = build_wikitext_chunks(tokenizer, "validation", args.seq_len, max_chunks=256)

    raw_cf_test = datasets.load_dataset("azhx/counterfact", split="test")
    raw_cf_train = datasets.load_dataset("azhx/counterfact", split="train")
    encode_fn = lambda text: tokenizer.encode(text, add_special_tokens=False)
    cf_eval_facts, cf_contrastive_train = build_zero_leakage_counterfact_splits(
        raw_cf_test,
        raw_cf_train,
        encode_fn,
        max_eval=args.max_eval_facts,
        max_train_pairs=args.max_train_pairs,
    )
    split_stats = verify_zero_leakage(cf_contrastive_train, cf_eval_facts)
    print(
        f"Loaded GPT-2 vocab={vocab_size} | WT2 train={len(train_chunks)} val={len(val_chunks)} | "
        f"CF eval_facts={split_stats['eval_facts']} ({split_stats['eval_unique_subjects']} subj) | "
        f"CF train_pairs={split_stats['train_pairs']} ({split_stats['train_unique_subjects']} subj) | "
        f"zero_leakage=VERIFIED",
        flush=True,
    )

    model = build_small_qwen_model(vocab_size=vocab_size, eos_token_id=pad_id, seed=args.seed).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_hash = hashlib.sha256(
        base_state["model.layers.5.mlp.down_proj.weight"].numpy().tobytes()
    ).hexdigest()[:16]
    print(
        f"Small Qwen2.5 built: params={param_count/1e6:.2f}M | device={torch.cuda.get_device_name() if device.type=='cuda' else 'cpu'} "
        f"| amp={amp_dtype_safe(device)} | init_hash={init_hash}",
        flush=True,
    )

    if args.calibrate:
        arm = "qwen_scratch_vanilla"
        ckpt_path = _checkpoint_path(args.checkpoint_dir, args.seed, arm)
        if args.reuse_checkpoints and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["state_dict"], strict=True)
            elapsed = ckpt["train_seconds"]
            diag = ckpt["diagnostics"]
            fp = ckpt["sampling_sha256"]
            total_tok = ckpt["total_tokens"]
            print(f"CALIBRATE reloaded {ckpt_path}", flush=True)
        else:
            elapsed, diag, fp, total_tok = train_scratch_arm(
                base_state, model, arm, train_chunks, cf_eval_facts, cf_contrastive_train, pad_id, args, device
            )
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "train_seconds": elapsed,
                    "diagnostics": diag,
                    "sampling_sha256": fp,
                    "total_tokens": total_tok,
                    "steps": args.steps,
                    "lr": args.lr,
                    "seed": args.seed,
                    "init_hash": init_hash,
                },
                ckpt_path,
            )

        val_ppl = evaluate_wikitext_ppl_safe(model, val_chunks, device)
        known, cf_metrics = evaluate_cf_eval_facts(model, cf_eval_facts, pad_id, device)
        down_norm = float(model.model.layers[SCRATCH_EDIT_LAYER].mlp.down_proj.weight.detach().float().norm())
        geom_cases = [cf_eval_facts[i] for i in known[:64]]
        geom = measure_key_geometry(model, geom_cases, pad_id, device, key_layer=SCRATCH_KEY_LAYER) if geom_cases else {}
        print(
            f"CALIBRATE vanilla ppl={val_ppl:.3f} known={len(known)}/{len(cf_eval_facts)} "
            f"({cf_metrics['canonical_top1_acc']:.3f}) para_t1={cf_metrics['paraphrase_top1_acc']:.3f} "
            f"para_gt={cf_metrics['paraphrase_true_gt_new_acc']:.3f} "
            f"nb_t1={cf_metrics['neighborhood_top1_acc']:.3f} down_norm={down_norm:.3f}",
            flush=True,
        )
        print("CALIBRATE geom:", geom, flush=True)

        probe_cases = [cf_eval_facts[i] for i in known[:12]]
        param = model.model.layers[SCRATCH_EDIT_LAYER].mlp.down_proj.weight
        orig = param.detach().clone()
        cap_table = []
        for cap in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
            succ = 0
            probs = []
            for case in probe_cases:
                with torch.no_grad():
                    param.copy_(orig)
                res = edit_qwen_mlp_weight(
                    model, SCRATCH_EDIT_LAYER, case["prompt_ids"], case["new_id"], pad_id, device,
                    max_norm=cap, step_size=args.edit_step_size, max_steps=args.edit_steps,
                    rank_one=True, target_probability=0.8,
                )
                succ += int(res["success"])
                probs.append(round(res["target_probability"], 3))
            cap_table.append({"cap": cap, "succ": succ, "total": len(probe_cases), "mean_prob": sum(probs) / max(1, len(probs))})
            print(f"CALIBRATE cap={cap}: succ={succ}/{len(probe_cases)} mean_prob={cap_table[-1]['mean_prob']:.3f} probs={probs}", flush=True)
        with torch.no_grad():
            param.copy_(orig)
        cal_payload = {
            "complete": True,
            "seed": args.seed,
            "steps": args.steps,
            "total_tokens": total_tok,
            "train_seconds": elapsed,
            "param_count": param_count,
            "init_hash": init_hash,
            "sampling_sha256": fp,
            "down_proj_norm": down_norm,
            "wikitext2_val_ppl": val_ppl,
            "cf_metrics": cf_metrics,
            "geometry": geom,
            "cap_probe": cap_table,
            "diagnostics": diag,
            "split_stats": split_stats,
        }
        atomic_json_gz(args.output_dir / "calibrate.json.gz", cal_payload)
        print("CALIBRATE_DONE", flush=True)
        return

    meta = {
        "complete": False,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "param_count": param_count,
        "init_hash": init_hash,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype_safe(device)),
        "drega_layers": list(SCRATCH_DREGA_LAYERS),
        "key_layer": SCRATCH_KEY_LAYER,
        "edit_layer": SCRATCH_EDIT_LAYER,
        "queue_size": args.queue_size,
        "key_top_k": args.key_top_k,
        "direct_weight": args.direct_weight,
        "readout_interf_weight": args.readout_interf_weight,
        "key_interf_weight": args.key_interf_weight,
        "pos_weight": args.pos_weight,
        "budgets": args.budgets,
        "seq_budget": args.seq_budget,
        "seq_edit_len": args.seq_edit_len,
        "seq_count": args.seq_count,
        "max_edits": args.max_edits,
        "split_stats": split_stats,
        "disjoint_verified": True,
        "arms": list(selected),
        "completed_arms": [],
        "methods": {},
        "geometry": {},
    }

    # Pass 1: Train (or reload verified checkpoint) for all arms and collect known cf_eval_facts.
    # With --eval-per-arm, evaluate and write compact .json.gz artifacts immediately after each arm
    # finishes training so incremental collection secures every arm as soon as it completes.
    known_sets: dict[str, set[int]] = {}
    expected_fp: str | None = None
    budgets = [float(b.strip()) for b in args.budgets.split(",") if b.strip()]

    def _eval_and_save_arm(arm_name: str, eval_indices: list[int]) -> None:
        needed_total = max(args.max_edits, args.seq_count * args.seq_edit_len)
        order = torch.randperm(len(eval_indices), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
        ordered_pool = [cf_eval_facts[eval_indices[i]] for i in order]
        chosen = ordered_pool[:needed_total]
        single_sub = chosen[: args.max_edits]
        seqs = [
            chosen[s * args.seq_edit_len : (s + 1) * args.seq_edit_len]
            for s in range(args.seq_count)
            if (s + 1) * args.seq_edit_len <= len(chosen)
        ]
        chosen_ids_set = {c["case_id"] for c in chosen}
        pmap = build_same_value_peer_map(ordered_pool, excluded_case_ids=chosen_ids_set, max_peers=6)
        single_ids_hash = hashlib.sha256(
            ",".join(str(c["case_id"]) for c in single_sub).encode()
        ).hexdigest()[:16]

        geom = measure_key_geometry(
            model, chosen, pad_id, device, key_layer=SCRATCH_KEY_LAYER, rank_cases=ordered_pool[:512]
        )
        meta["geometry"][arm_name] = geom
        meta["methods"][arm_name]["known_indices_sha256"] = hashlib.sha256(
            ",".join(str(i) for i in eval_indices).encode()
        ).hexdigest()[:16]
        meta["methods"][arm_name]["single_case_ids_sha256"] = single_ids_hash
        meta["common_known_cases"] = len(eval_indices)
        meta["single_eval_cases"] = len(single_sub)
        meta["num_sequences"] = len(seqs)
        meta["seq_total_edits"] = sum(len(s) for s in seqs)
        meta["peer_values_covered"] = len(pmap)

        single = run_single_edits_scratch(
            model,
            single_sub,
            pmap,
            budgets,
            pad_id,
            device,
            edit_layer=SCRATCH_EDIT_LAYER,
            edit_step_size=args.edit_step_size,
            edit_steps=args.edit_steps,
        )
        single_path = args.output_dir / f"seed{args.seed}_{arm_name}_single.json.gz"
        single_sz = atomic_json_gz(
            single_path,
            {"seed": args.seed, "arm": arm_name, "budgets": budgets, "edits": single, "complete": True},
        )

        seq = run_sequential_edits_scratch(
            model,
            seqs,
            pmap,
            val_chunks,
            args.seq_budget,
            pad_id,
            device,
            edit_layer=SCRATCH_EDIT_LAYER,
            edit_step_size=args.edit_step_size,
            edit_steps=args.edit_steps,
            checkpoints=SCRATCH_SEQ_CHECKPOINTS,
        )
        seq_path = args.output_dir / f"seed{args.seed}_{arm_name}_seq.json.gz"
        seq_sz = atomic_json_gz(
            seq_path,
            {"seed": args.seed, "arm": arm_name, "seq_budget": args.seq_budget, "sequences": seq, "complete": True},
        )

        meta["completed_arms"].append(arm_name)
        meta_sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
        print(
            f"ARM_EVAL_READY {arm_name} rank={geom['key_effective_rank']:.1f} "
            f"paraCos={geom['paraphrase_key_cosine']:.3f} nbOvlp={geom['neighborhood_key_overlap']:.3f} "
            f"svOvlp={geom['same_value_key_overlap']:.3f} SIR_nb={geom['edit_sir_neighborhood']:.3f} "
            f"SIR_sv={geom['edit_sir_same_value']:.3f} ids_hash={single_ids_hash} "
            f"sizes=({single_sz},{seq_sz},{meta_sz})",
            flush=True,
        )

    for arm in selected:
        ckpt_path = _checkpoint_path(args.checkpoint_dir, args.seed, arm)
        reloaded = False
        if args.reuse_checkpoints and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if (
                ckpt.get("steps") == args.steps
                and ckpt.get("seed") == args.seed
                and ckpt.get("init_hash") == init_hash
                and abs(float(ckpt.get("lr", -1)) - args.lr) < 1e-12
            ):
                model.load_state_dict(ckpt["state_dict"], strict=True)
                elapsed = float(ckpt["train_seconds"])
                diag = ckpt["diagnostics"]
                local_fp = str(ckpt["sampling_sha256"])
                total_tok = int(ckpt["total_tokens"])
                reloaded = True
                print(f"REUSED_CKPT {arm} from {ckpt_path}", flush=True)

        if not reloaded:
            elapsed, diag, local_fp, total_tok = train_scratch_arm(
                base_state, model, arm, train_chunks, cf_eval_facts, cf_contrastive_train, pad_id, args, device
            )
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "train_seconds": elapsed,
                    "diagnostics": diag,
                    "sampling_sha256": local_fp,
                    "total_tokens": total_tok,
                    "steps": args.steps,
                    "lr": args.lr,
                    "seed": args.seed,
                    "init_hash": init_hash,
                },
                ckpt_path,
            )

        if expected_fp is not None and local_fp != expected_fp:
            raise RuntimeError(f"Sampling order SHA-256 mismatch on {arm}: {local_fp} != {expected_fp}")
        expected_fp = local_fp
        meta["sampling_sha256"] = expected_fp

        val_ppl = evaluate_wikitext_ppl_safe(model, val_chunks, device)
        known, cf_metrics = evaluate_cf_eval_facts(model, cf_eval_facts, pad_id, device)
        known_sets[arm] = set(known)
        down_norm = float(model.model.layers[SCRATCH_EDIT_LAYER].mlp.down_proj.weight.detach().float().norm())
        meta["methods"][arm] = {
            "train_seconds": elapsed,
            "total_tokens": total_tok,
            "wikitext2_val_ppl": val_ppl,
            "down_proj_norm": down_norm,
            **cf_metrics,
            "diagnostics": diag,
        }
        print(
            f"ARM_TRAINED {arm} ppl={val_ppl:.3f} known={len(known)}/{len(cf_eval_facts)} "
            f"({cf_metrics['canonical_top1_acc']:.3f}) para_t1={cf_metrics['paraphrase_top1_acc']:.3f} "
            f"para_gt={cf_metrics['paraphrase_true_gt_new_acc']:.3f} time={elapsed:.1f}s",
            flush=True,
        )
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
        if args.eval_per_arm:
            _eval_and_save_arm(arm, sorted(known))

    if not args.eval_per_arm:
        common_indices = sorted(set.intersection(*(known_sets[a] for a in selected)))
        if len(common_indices) < args.seq_edit_len:
            raise RuntimeError(f"Too few common known cf_eval_facts across arms: {len(common_indices)}")
        print(
            f"COMMON_POOL common_known={len(common_indices)} single={min(args.max_edits, len(common_indices))} "
            f"seqs={args.seq_count}x{args.seq_edit_len}",
            flush=True,
        )
        for arm in selected:
            ckpt = torch.load(_checkpoint_path(args.checkpoint_dir, args.seed, arm), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()
            _eval_and_save_arm(arm, common_indices)

    meta["complete"] = True
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
    print("QWEN_SCRATCH_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
