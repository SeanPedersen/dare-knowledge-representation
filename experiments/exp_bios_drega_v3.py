"""BioS v3 DREGA-Edit benchmark: full PGD, ROME-style rank-1 PGD, and 16-fact sequential editing.

Compares five inference-identical 13M GPT arms (identical backbone init, data order,
primary next-token CE, and zero inference overhead):
  vanilla, direct_fixed, key_interf_only, direct_orth_interf, direct_key_drega

Evaluates:
1. Clean canonical & held-out paraphrase accuracy (800 test facts).
2. Residual + MLP-2 key-space geometry (effective rank, paraphrase key alignment,
   same-value key overlap, and editing Signal-to-Interference Ratio).
3. Single-fact full-matrix PGD edits (64 common-known facts, caps 0.3, 0.5, 0.7, 1.0).
4. Single-fact ROME-style rank-1 PGD edits (same 64 facts, rank_one=True).
5. Sequential 16-fact editing without reset (3 independent sequences, checking edit
   retention, paraphrase retention, old-value neighbor retention, and full unedited
   corpus accuracy at steps 1, 4, 8, 12, 16).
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

from exp_bios_editing import (  # noqa: E402
    atomic_json,
    control_groups,
    evaluate_controls,
    init_model,
    predict,
)
from exp_bios_ufo_v2 import amp_dtype, mean_absolute_overlap  # noqa: E402
from kr.bios_editing import (  # noqa: E402
    ATTRIBUTES,
    alternate_training_ids,
    answer_logits,
    batch_prefixes,
    edit_weight,
    profiles_from_corpus,
    question_prefix,
)
from kr.drega_edit import (  # noqa: E402
    KEY_LAYER,
    SHARED_TARGET,
    V3_ARMS,
    build_v3_arm,
    key_signal_to_interference,
    v3_auxiliary_loss,
)
from kr.lm import build_factual_lm_corpus  # noqa: E402
from kr.metrics import effective_rank  # noqa: E402

SEQ_CHECKPOINTS = (1, 4, 8, 12, 16)


def train_v3_arm(model, name: str, data, corpus, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=3e-5)
    gen = torch.Generator(device=device).manual_seed(args.seed + 7819)
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    torch.backends.cuda.matmul.allow_tf32 = True

    captured: dict[str, torch.Tensor] = {}
    handle = None
    if name in ("key_interf_only", "direct_key_drega"):
        def _hook(_mod, _inp, out):
            captured["keys"] = out
        handle = model.blocks[KEY_LAYER].mlp[1].register_forward_hook(_hook)

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    diagnostics = {}
    sampling = hashlib.sha256()
    last_stats = {}

    for step in range(1, args.steps + 1):
        rows = torch.randint(0, len(data), (args.batch_size,), generator=gen, device=device)
        if step in (1, args.steps):
            sampling.update(rows.cpu().numpy().tobytes())
        batch = data[rows]
        inp, tgt = batch[:, :-1], batch[:, 1:]

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits, _, hidden = model(inp, inp != corpus.pad_id)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=corpus.pad_id)

        ramp = min(1.0, step / 200)
        aux, last_stats = v3_auxiliary_loss(name, model, hidden, captured.get("keys"), inp, corpus, ramp)
        loss = ce.float() + aux
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Non-finite loss for {name}")

        if name != "vanilla" and step in (1, args.steps):
            probe_param = model.blocks[KEY_LAYER].mlp[0].weight
            lm_grad = torch.autograd.grad(ce.float(), probe_param, retain_graph=True)[0]
            aux_grad = (
                torch.autograd.grad(aux, probe_param, retain_graph=True, allow_unused=True)[0]
                if aux.requires_grad
                else None
            )
            diagnostics[str(step)] = {
                "aux_grad_norm": float(aux_grad.norm()) if aux_grad is not None else 0.0,
                "lm_grad_norm": float(lm_grad.norm()),
                "aux_loss": float(aux.detach()),
                "loss": float(loss.detach()),
            }

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()

        if step % 400 == 0 or step == args.steps:
            print("V3_TRAIN", name, step, "ce", round(float(ce.detach()), 4), flush=True)

    if handle is not None:
        handle.remove()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - started, diagnostics, sampling.hexdigest(), last_stats


@torch.no_grad()
def collect_geometry(model, entries, profiles, corpus, device) -> dict:
    """Measure residual and MLP-2 key-space geometry (rank, overlap, paraphrase alignment, SIR)."""
    model.eval()
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out):
        captured["keys"] = out

    handle = model.blocks[KEY_LAYER].mlp[1].register_forward_hook(_hook)
    try:
        canonical = entries[0::2]
        alternate = entries[1::2]
        can_prefixes = [question_prefix(profiles[i], a, corpus.vocab, v) for i, a, v in canonical]
        alt_prefixes = [question_prefix(profiles[i], a, corpus.vocab, v) for i, a, v in alternate]

        ids_c, last_c = batch_prefixes(can_prefixes, corpus.pad_id, device)
        _, _, hid_c = model(ids_c, ids_c != corpus.pad_id)
        rows = torch.arange(ids_c.shape[0], device=device)
        res_c = hid_c[-1][rows, last_c].float()
        keys_c = captured["keys"][rows, last_c].float()

        ids_a, last_a = batch_prefixes(alt_prefixes, corpus.pad_id, device)
        model(ids_a, ids_a != corpus.pad_id)
        keys_a = captured["keys"][rows, last_a].float()
    finally:
        handle.remove()

    attrs = [a for _, a, _ in canonical]
    vals = [profiles[i].values[a] for i, a, _ in canonical]
    key_stats = key_signal_to_interference(keys_c, keys_a, attrs, vals)
    return {
        "residual_effective_rank": effective_rank(res_c),
        "residual_overlap": mean_absolute_overlap(res_c),
        "mlp2_key_effective_rank": effective_rank(keys_c),
        **key_stats,
    }


def run_single_edits(model, name: str, chosen, profiles, corpus, args, device, rank_one: bool) -> list[dict]:
    """Single-fact isolated edits (resetting SHARED_TARGET cleanly before every fact/budget)."""
    model.eval()
    param = dict(model.named_parameters())[SHARED_TARGET]
    original = param.detach().clone()
    results = []
    budgets = list(map(float, args.budgets.split(",")))

    for fact_idx, (i, attr, new_val) in enumerate(chosen):
        with torch.no_grad():
            param.copy_(original)
        prefix = question_prefix(profiles[i], attr, corpus.vocab)
        alt = question_prefix(profiles[i], attr, corpus.vocab, 1)
        groups = control_groups(i, attr, new_val, profiles, args.test_indices)
        before = {g: evaluate_controls(model, rows, profiles, corpus, device) for g, rows in groups.items() if rows}

        for budget in budgets:
            with torch.no_grad():
                param.copy_(original)
            edit = edit_weight(
                model, SHARED_TARGET, prefix, new_val, corpus.pad_id, device,
                budget, 0.2, args.edit_steps, rank_one=rank_one,
            )
            if edit["weight_delta_norm"] > budget + 1e-5:
                raise RuntimeError("Update cap exceeded")
            with torch.no_grad():
                alt_probs = answer_logits(model, [alt], corpus.pad_id, device).softmax(-1)[0]
                controls = {}
                for group, pre in before.items():
                    post = evaluate_controls(model, groups[group], profiles, corpus, device)
                    correct = pre["correct"]
                    kl = (pre["log_probs"].exp() * (pre["log_probs"] - post["log_probs"])).sum(-1)
                    controls[group] = {
                        "n": len(correct),
                        "pre_correct": int(correct.sum()),
                        "preserved": int(post["correct"][correct].sum()),
                        "mean_kl": float(kl.mean()),
                    }
            results.append(
                {
                    "fact_index": fact_idx,
                    "entity_index": i,
                    "attribute": ATTRIBUTES[attr],
                    "budget": budget,
                    "rank_one": rank_one,
                    **edit,
                    "alternate_predicts_new": int(alt_probs.argmax()) == new_val,
                    "controls": controls,
                }
            )
    with torch.no_grad():
        param.copy_(original)
    return results


def run_sequential_edits(
    model,
    sequences: list[list[tuple[int, int, int]]],
    entries,
    labels: list[int],
    profiles,
    corpus,
    args,
    device,
    budget: float,
    rank_one: bool,
) -> list[dict]:
    """Apply K consecutive edits WITHOUT resetting weights, scoring retention & collateral drift."""
    model.eval()
    param = dict(model.named_parameters())[SHARED_TARGET]
    original = param.detach().clone()
    seq_reports = []
    entry_index = {(i, a, v): idx for idx, (i, a, v) in enumerate(entries)}

    for seq_id, seq_facts in enumerate(sequences):
        with torch.no_grad():
            param.copy_(original)
        edited_so_far: list[tuple[int, int, int]] = []
        edited_keys: set[tuple[int, int]] = set()
        old_value_pairs: set[tuple[int, int]] = set()
        checkpoints = []

        for step_num, (i, attr, new_val) in enumerate(seq_facts, start=1):
            prefix = question_prefix(profiles[i], attr, corpus.vocab)
            step_res = edit_weight(
                model, SHARED_TARGET, prefix, new_val, corpus.pad_id, device,
                budget, 0.2, args.edit_steps, rank_one=rank_one,
            )
            edited_so_far.append((i, attr, new_val))
            edited_keys.add((i, attr))
            old_value_pairs.add((attr, profiles[i].values[attr]))

            if step_num in SEQ_CHECKPOINTS or step_num == len(seq_facts):
                preds = predict(model, entries, profiles, corpus, device)
                ed_can = sum(preds[entry_index[(ei, ea, 0)]] == nv for ei, ea, nv in edited_so_far)
                ed_alt = sum(preds[entry_index[(ei, ea, 1)]] == nv for ei, ea, nv in edited_so_far)

                un_can_ok = un_can_tot = un_alt_ok = un_alt_tot = ov_ok = ov_tot = 0
                for j in range(0, len(entries), 2):
                    ei, ea, _ = entries[j]
                    if (ei, ea) in edited_keys:
                        continue
                    un_can_tot += 1
                    un_alt_tot += 1
                    un_can_ok += int(preds[j] == labels[j])
                    un_alt_ok += int(preds[j + 1] == labels[j + 1])
                    if (ea, profiles[ei].values[ea]) in old_value_pairs:
                        ov_tot += 1
                        ov_ok += int(preds[j] == labels[j])

                checkpoints.append(
                    {
                        "step": step_num,
                        "last_edit_success": bool(step_res["success"]),
                        "edited_retention": ed_can / step_num,
                        "edited_paraphrase_retention": ed_alt / step_num,
                        "unedited_canonical_acc": un_can_ok / max(1, un_can_tot),
                        "unedited_heldout_acc": un_alt_ok / max(1, un_alt_tot),
                        "old_value_neighbors_acc": ov_ok / max(1, ov_tot),
                        "cumulative_weight_delta_norm": float((param - original).norm()),
                    }
                )
        seq_reports.append({"sequence_id": seq_id, "budget": budget, "rank_one": rank_one, "checkpoints": checkpoints})

    with torch.no_grad():
        param.copy_(original)
    if not torch.equal(param, original):
        raise RuntimeError("Sequential edit reset failed")
    return seq_reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--max-edits", type=int, default=64)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--budgets", default="0.3,0.5,0.7,1.0")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--seq-count", type=int, default=3)
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    parser.add_argument("--arms", default=",".join(V3_ARMS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/drega_v3"))
    args = parser.parse_args()

    selected = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    unknown = [a for a in selected if a not in V3_ARMS]
    if not selected or unknown:
        raise SystemExit(f"Unknown arms {unknown}; valid: {V3_ARMS}")

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    assert torch.cuda.is_available() and any(n in torch.cuda.get_device_name() for n in ("L4", "T4"))

    corpus = build_factual_lm_corpus()
    profiles = profiles_from_corpus(corpus)
    perm = torch.randperm(320, generator=torch.Generator().manual_seed(2026)).tolist()
    test_indices = perm[160:]
    args.test_indices = test_indices
    data = torch.cat((corpus.train_ids, alternate_training_ids(corpus, profiles, perm[:160]))).to(device)

    torch.manual_seed(args.seed)
    ref = init_model(corpus, args.dim, 4, 8, False)
    backbone = {k: v.clone() for k, v in ref.state_dict().items()}
    del ref

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype(device)),
        "arms": list(selected),
        "budgets": args.budgets,
        "max_edits": args.max_edits,
        "seq_len": args.seq_len,
        "seq_count": args.seq_count,
        "methods": {},
        "geometry": {},
    }

    models = {}
    fp = None
    for name in selected:
        torch.manual_seed(args.seed + 101)
        model = build_v3_arm(name, corpus, args.dim, 4, 8, backbone, device)
        elapsed, diag, local_fp, aux_stats = train_v3_arm(model, name, data, corpus, args, device)
        if fp is not None and local_fp != fp:
            raise RuntimeError("Sampling mismatch across arms")
        fp = local_fp
        model.eval()
        models[name] = model
        meta["methods"][name] = {
            "train_seconds": elapsed,
            "parameters": sum(p.numel() for p in model.parameters()),
            "diagnostics": diag,
            "aux_stats": aux_stats,
        }
        atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    if args.smoke:
        for name in selected:
            if name != "vanilla":
                assert meta["methods"][name]["diagnostics"][str(args.steps)]["aux_grad_norm"] > 0, name
        meta["smoke"] = {"passed": True, "full_size": args.dim == 512, "arms": list(selected)}
        atomic_json(args.output_dir / "smoke.json", meta)
        print("V3_SMOKE_COMPLETE", flush=True)
        return

    entries = [(i, a, v) for i in test_indices for a in range(5) for v in (0, 1)]
    labels = [profiles[i].values[a] for i, a, _ in entries]
    preds = {name: predict(model, entries, profiles, corpus, device) for name, model in models.items()}
    for name, pred in preds.items():
        meta["methods"][name].update(
            {
                "known_both_forms": sum(pred[j] == labels[j] and pred[j + 1] == labels[j + 1] for j in range(0, len(entries), 2)),
                "canonical_accuracy": sum(pred[j] == labels[j] for j in range(0, len(entries), 2)) / 800,
                "heldout_accuracy": sum(pred[j] == labels[j] for j in range(1, len(entries), 2)) / 800,
            }
        )
        meta["geometry"][name] = collect_geometry(models[name], entries, profiles, corpus, device)
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    if args.min_accuracy > 0:
        for name in selected:
            acc = meta["methods"][name]["canonical_accuracy"]
            if acc < args.min_accuracy:
                raise RuntimeError(f"Quality gate failed for {name}: {acc:.4f} < {args.min_accuracy}")

    eligible = []
    for j in range(0, len(entries), 2):
        i, attr, _ = entries[j]
        if all(preds[name][j] == labels[j] and preds[name][j + 1] == labels[j + 1] for name in selected):
            choices = [
                profiles[k]
                for k in test_indices
                if k != i and k % 8 == i % 8 and profiles[k].values[attr] != profiles[i].values[attr]
            ]
            if choices:
                eligible.append((i, attr, choices[0].values[attr]))

    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
    chosen = [eligible[idx] for idx in order[: args.max_edits]]
    sequences = [
        chosen[s * args.seq_len : (s + 1) * args.seq_len]
        for s in range(args.seq_count)
        if (s + 1) * args.seq_len <= len(chosen)
    ]
    meta["eligible_common"] = len(eligible)
    meta["selected_facts"] = len(chosen)
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    for name in selected:
        model = models[name]
        full_edits = run_single_edits(model, name, chosen, profiles, corpus, args, device, rank_one=False)
        atomic_json(
            args.output_dir / f"seed{args.seed}_{name}_full.json",
            {"seed": args.seed, "method": name, "regime": "single_full", "edits": full_edits, "complete": True},
        )
        rank1_edits = run_single_edits(model, name, chosen, profiles, corpus, args, device, rank_one=True)
        atomic_json(
            args.output_dir / f"seed{args.seed}_{name}_rank1.json",
            {"seed": args.seed, "method": name, "regime": "single_rank1", "edits": rank1_edits, "complete": True},
        )
        seq_full = run_sequential_edits(model, sequences, entries, labels, profiles, corpus, args, device, budget=0.7, rank_one=False)
        seq_rank1 = run_sequential_edits(model, sequences, entries, labels, profiles, corpus, args, device, budget=1.0, rank_one=True)
        atomic_json(
            args.output_dir / f"seed{args.seed}_{name}_seq.json",
            {
                "seed": args.seed,
                "method": name,
                "regime": "sequential",
                "sequential_full_0.7": seq_full,
                "sequential_rank1_1.0": seq_rank1,
                "complete": True,
            },
        )
        print("V3_ARM_DONE", args.seed, name, flush=True)

    meta["complete"] = True
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)
    print("V3_SEED_COMPLETE", args.seed, flush=True)


if __name__ == "__main__":
    main()
