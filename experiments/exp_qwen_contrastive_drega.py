"""Subject-contrastive Direct-Key-DREGA adaptation & editing on Qwen/Qwen2.5-0.5B.

Addresses the exact bottleneck diagnosed in ``results/exp_qwen_drega_report.md``:
unlabeled cross-doc key repulsion alone lowered neighborhood overlap (0.563 -> 0.533)
but also lowered paraphrase key cosine (0.495 -> 0.457), keeping Edit SIR < 1.0.

Zero-leakage protocol:
- Training stream = 50% WikiText-2 train + 50% CounterFact TRAIN split strictly filtered
  to subjects and case_ids DISJOINT from the CounterFact TEST split.
- Every adapted arm (``vanilla_ft``, ``contrastive_key_only_ft``, ``contrastive_drega_ft``)
  sees the EXACT same WikiText-2 + CounterFact-train LM batches (verified by SHA-256).
- ``contrastive_key_only_ft`` adds subject-contrastive SwiGLU key loss (``L_pos + L_neg``)
  at layer 15; ``contrastive_drega_ft`` additionally adds exact-orthogonal Direct DREGA
  (14x64D, layers 14-16).
- Evaluation runs on 100% UNSEEN CounterFact TEST subjects/facts (single-fact rank-1
  editing + 3x16 sequential editing without reset + WikiText-2 PPL drift).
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

from exp_bios_editing import atomic_json  # noqa: E402
from exp_bios_ufo_v2 import amp_dtype  # noqa: E402
from exp_qwen_drega_edit import (  # noqa: E402
    EDIT_LAYER,
    KEY_LAYER,
    MODEL_ID,
    build_wikitext_chunks,
    evaluate_wikitext_ppl,
    filter_known_cases,
    load_counterfact_candidates,
    measure_counterfact_key_geometry,
    run_sequential_counterfact_edits,
    run_single_counterfact_edits,
)
from kr.qwen_drega import DirectKeyDREGAAdapter, sample_content_positions  # noqa: E402

DREGA_LAYERS = (14, 15, 16)
TRAINABLE_START_LAYER = 8
DEFAULT_ARMS = ("pretrained_base", "vanilla_ft", "contrastive_key_only_ft", "contrastive_drega_ft")
ARM_TO_MODE = {
    "vanilla_ft": "vanilla",
    "contrastive_key_only_ft": "key_interf_only",
    "contrastive_drega_ft": "direct_key_drega",
}


def filter_disjoint_train_pairs(
    raw_train_rows,
    test_case_ids: set[int],
    test_subjects: set[str],
    tokenizer,
    max_pairs: int = 4000,
) -> list[dict]:
    """Build (main_prompt+true, paraphrase+true) training pairs strictly disjoint from test."""
    pairs = []
    for row in raw_train_rows:
        cid = int(row["case_id"])
        rw = row["requested_rewrite"]
        subj = rw["subject"].strip()
        if cid in test_case_ids or subj.lower() in test_subjects:
            continue
        paraphrases = [p.strip() for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and len(p.strip()) > 3]
        if not paraphrases:
            continue
        main_prompt = rw["prompt"].format(rw["subject"])
        true_str = " " + rw["target_true"]["str"].strip()
        true_ids = tokenizer.encode(true_str, add_special_tokens=False)
        if len(true_ids) != 1:
            continue
        main_ids = tokenizer.encode(main_prompt, add_special_tokens=False)
        para_ids = tokenizer.encode(paraphrases[0], add_special_tokens=False)
        if not main_ids or not para_ids or len(main_ids) > 80 or len(para_ids) > 80:
            continue
        pairs.append(
            {
                "case_id": cid,
                "subject": subj,
                "main_full": main_ids + true_ids,
                "para_full": para_ids + true_ids,
                "main_readout_pos": len(main_ids) - 1,
                "para_readout_pos": len(para_ids) - 1,
            }
        )
        if len(pairs) >= max_pairs:
            break
    return pairs


def collate_pair_batch(batch_pairs: list[dict], pad_id: int, device: torch.device):
    """Right-pad ``[main_0..B-1, para_0..B-1]`` into ``(inp, tgt, mask, main_pos, para_pos)``."""
    seqs = [p["main_full"] for p in batch_pairs] + [p["para_full"] for p in batch_pairs]
    max_len = max(len(s) for s in seqs)
    full = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for idx, seq in enumerate(seqs):
        full[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    inp = full[:, :-1]
    tgt = full[:, 1:]
    mask = (inp != pad_id).long()
    main_pos = torch.tensor([p["main_readout_pos"] for p in batch_pairs], dtype=torch.long, device=device)
    para_pos = torch.tensor([p["para_readout_pos"] for p in batch_pairs], dtype=torch.long, device=device)
    return inp, tgt, mask, main_pos, para_pos


def adapt_contrastive_arm(
    base_state: dict[str, torch.Tensor],
    model,
    arm: str,
    train_chunks: torch.Tensor,
    train_pairs: list[dict],
    pad_id: int,
    args,
    device: torch.device,
) -> tuple[float, dict, str]:
    """Adapt layers 8..23 + norm on matched 50/50 WikiText-2 + disjoint CounterFact-train."""
    model.load_state_dict(base_state, strict=True)
    if arm == "pretrained_base":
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
        drega_layers=DREGA_LAYERS,
        key_layer=KEY_LAYER,
        queue_size=args.queue_size,
        direct_weight=args.direct_weight,
        readout_interf_weight=args.readout_interf_weight,
        key_interf_weight=args.key_interf_weight,
        key_top_k=args.key_top_k,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad] + list(adapter.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
    dtype = amp_dtype(device)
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

        # Micro-batch 1: Unlabeled WikiText-2 (preserves general English fluency + cross-doc orthogonal keys).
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

        # Micro-batch 2: Disjoint CounterFact-train pairs [main; para] (LM CE identical for all arms;
        # subject-contrastive key + DREGA loss active on contrastive_* arms).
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
            main_pos, para_pos, ramp=ramp, pos_weight=args.pos_weight, update_queues=True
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
                "QWEN_CTR", arm, step,
                "wt_ce", round(float(wt_ce.detach()), 3),
                "cf_ce", round(float(cf_ce.detach()), 3),
                "aux", round(step_aux, 4),
                "pos", round(cf_stats.get("cf_pos_loss", 0.0), 4),
                "neg", round(cf_stats.get("cf_neg_loss", 0.0), 4),
                flush=True,
            )

    adapter.remove()
    del adapter, optimizer, schedule
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    model.eval()
    return elapsed, diagnostics, sampling.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--direct-weight", type=float, default=0.10)
    parser.add_argument("--readout-interf-weight", type=float, default=0.15)
    parser.add_argument("--key-interf-weight", type=float, default=2.0)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--key-top-k", type=int, default=8)
    parser.add_argument("--max-edits", type=int, default=48)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--edit-step-size", type=float, default=0.15)
    parser.add_argument("--budgets", default="0.3,0.5,0.7,1.0")
    parser.add_argument("--seq-budget", type=float, default=0.7)
    parser.add_argument("--seq-edit-len", type=int, default=16)
    parser.add_argument("--seq-count", type=int, default=3)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/qwen_contrastive"))
    args = parser.parse_args()

    import datasets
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
    test_candidates = load_counterfact_candidates(tokenizer, max_candidates=2200)
    test_case_ids = {c["case_id"] for c in test_candidates}
    test_subjects = {c["subject"].strip().lower() for c in test_candidates}

    raw_cf_train = datasets.load_dataset("azhx/counterfact", split="train")
    train_pairs = filter_disjoint_train_pairs(raw_cf_train, test_case_ids, test_subjects, tokenizer, max_pairs=5000)
    assert not ({p["case_id"] for p in train_pairs} & test_case_ids), "case_id leakage!"
    assert not ({p["subject"].lower() for p in train_pairs} & test_subjects), "subject leakage!"
    print(
        f"Loaded WT2 train={len(train_chunks)} val={len(val_chunks)} | "
        f"CF disjoint train_pairs={len(train_pairs)} test_candidates={len(test_candidates)}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    meta = {
        "model_id": MODEL_ID,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype(device)),
        "trainable_start_layer": TRAINABLE_START_LAYER,
        "drega_layers": list(DREGA_LAYERS),
        "key_layer": KEY_LAYER,
        "edit_layer": EDIT_LAYER,
        "pos_weight": args.pos_weight,
        "key_interf_weight": args.key_interf_weight,
        "key_top_k": args.key_top_k,
        "disjoint_train_pairs": len(train_pairs),
        "disjoint_subject_verified": True,
        "budgets": args.budgets,
        "seq_budget": args.seq_budget,
        "arms": list(selected),
        "methods": {},
        "geometry": {},
    }

    adapted_slices: dict[str, dict[str, torch.Tensor]] = {}
    known_sets: dict[str, set[int]] = {}
    fp = None

    for arm in selected:
        elapsed, diag, local_fp = adapt_contrastive_arm(
            base_state, model, arm, train_chunks, train_pairs, pad_id, args, device
        )
        if local_fp:
            if fp is not None and local_fp != fp:
                raise RuntimeError("Sampling order mismatch across arms")
            fp = local_fp
        val_ppl = evaluate_wikitext_ppl(model, val_chunks, device)
        known = filter_known_cases(model, test_candidates, pad_id, device)
        known_sets[arm] = set(known)
        meta["methods"][arm] = {
            "train_seconds": elapsed,
            "wikitext2_val_ppl": val_ppl,
            "counterfact_known_top1": len(known),
            "counterfact_candidates": len(test_candidates),
            "diagnostics": diag,
        }
        adapted_slices[arm] = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if k.startswith("model.norm.")
            or any(k.startswith(f"model.layers.{i}.") for i in range(TRAINABLE_START_LAYER, len(model.model.layers)))
        }
        print(f"ARM_ADAPTED {arm} ppl={val_ppl:.3f} known={len(known)}/{len(test_candidates)} time={elapsed:.1f}s", flush=True)
        atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    common_indices = sorted(set.intersection(*(known_sets[a] for a in selected)))
    if len(common_indices) < args.seq_edit_len:
        raise RuntimeError(f"Too few common known CounterFact test cases: {len(common_indices)}")
    order = torch.randperm(len(common_indices), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
    chosen_cases = [test_candidates[common_indices[i]] for i in order[: args.max_edits]]
    sequences = [
        chosen_cases[s * args.seq_edit_len : (s + 1) * args.seq_edit_len]
        for s in range(args.seq_count)
        if (s + 1) * args.seq_edit_len <= len(chosen_cases)
    ]
    meta["common_known_cases"] = len(common_indices)
    meta["selected_cases"] = len(chosen_cases)
    meta["num_sequences"] = len(sequences)
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    for arm in selected:
        model.load_state_dict(base_state, strict=True)
        model.load_state_dict(adapted_slices[arm], strict=False)
        model.eval()
        meta["geometry"][arm] = measure_counterfact_key_geometry(model, chosen_cases, pad_id, device)
        single = run_single_counterfact_edits(model, chosen_cases, pad_id, args, device)
        atomic_json(
            args.output_dir / f"seed{args.seed}_{arm}_single.json",
            {"seed": args.seed, "arm": arm, "edits": single, "complete": True},
        )
        seq = run_sequential_counterfact_edits(model, sequences, val_chunks, pad_id, args, device)
        atomic_json(
            args.output_dir / f"seed{args.seed}_{arm}_seq.json",
            {"seed": args.seed, "arm": arm, "sequences": seq, "complete": True},
        )
        atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)
        print(
            "QWEN_CTR_DONE", arm,
            "paraCos=", round(meta["geometry"][arm]["paraphrase_key_cosine"], 3),
            "nbOvlp=", round(meta["geometry"][arm]["neighborhood_key_overlap"], 3),
            "SIR_nb=", round(meta["geometry"][arm]["edit_sir_neighborhood"], 3),
            flush=True,
        )

    meta["complete"] = True
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)
    print("QWEN_CONTRASTIVE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
