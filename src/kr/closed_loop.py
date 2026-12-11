"""Closed-loop novelty-triggered continual writing via DREGA bilinear energy E(Z) (Pillar 4).

Unifies Chapter 1 (intrinsic chimeric/novelty energy ``E(Z)``) with Chapter 2 (multi-layer
null-space continual editing):
- Scores incoming factual statements ``(prompt, proposed_answer)`` in a single forward pass
  using DREGA's cosine bilinear energy head ``E(Z)`` at the post-answer token position,
  compared against token NLL and ``1 - MSP``.
- Evaluates novelty/conflict detection AUROC across three stream categories:
  ``known_consistent`` (should NOT trigger writes) vs. ``conflicting`` updates and
  ``novel_unknown`` facts (SHOULD trigger writes).
- Runs an end-to-end closed-loop continual stream comparing ``always_write``, ``oracle_gate``,
  ``nll_gate``, ``drega_energy_gate``, and ``drega_plus_nll_gate`` on final stream accuracy,
  false-write rate, write compute saved, neighborhood preservation, and WikiText-2 ``ΔPPL``.
"""

from __future__ import annotations

import time
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .continual_eval import _aggregate_checkpoint_metrics, eval_controls_batched
from .metrics import auroc
from .nullspace_edit import edit_qwen_mlp_nullspace_multi
from .qwen_drega import DirectKeyDREGAAdapter, next_token_logits_batch


@torch.no_grad()
def score_statement_batch(
    model: nn.Module,
    adapter: DirectKeyDREGAAdapter | None,
    events: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, list[float]]:
    """Score ``(prompt_ids + [proposed_id])`` statements in a single forward pass.

    Returns lists aligned with ``events`` for:
    - ``token_nll``: ``-log p(proposed_id | prompt_ids)``
    - ``one_minus_msp``: ``1 - max_v p(v | prompt_ids)``
    - ``drega_energy``: mean cosine bilinear energy ``E(Z)`` at the post-answer token position
      (available when ``adapter`` has DREGA energy heads, else ``0.0``).
    - ``drega_prompt_energy``: ``E(Z)`` at the prompt readout position (diagnostic).
    """
    model.eval()
    if adapter is not None:
        adapter.eval()
    nll_out: list[float] = []
    msp_out: list[float] = []
    drega_out: list[float] = []
    drega_prompt_out: list[float] = []

    for start in range(0, len(events), batch_size):
        chunk = events[start : start + batch_size]
        seqs = [e["prompt_ids"] + [int(e["proposed_id"])] for e in chunk]
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        readout_pos = torch.empty(len(chunk), dtype=torch.long, device=device)
        post_ans_pos = torch.empty(len(chunk), dtype=torch.long, device=device)
        targets = torch.empty(len(chunk), dtype=torch.long, device=device)
        for idx, (e, seq) in enumerate(zip(chunk, seqs)):
            ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[idx, : len(seq)] = 1
            readout_pos[idx] = len(e["prompt_ids"]) - 1
            post_ans_pos[idx] = len(e["prompt_ids"])
            targets[idx] = int(e["proposed_id"])

        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        rows = torch.arange(len(chunk), device=device)
        pred_logits = logits[rows, readout_pos].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        probs = log_probs.exp()
        nll = -log_probs[rows, targets]
        one_minus_msp = 1.0 - probs.max(dim=-1).values

        nll_out.extend(nll.cpu().tolist())
        msp_out.extend(one_minus_msp.cpu().tolist())

        if adapter is not None and adapter.mode in ("direct_orth_interf", "direct_key_drega"):
            e_prompt = adapter.compute_drega_energy(rows, readout_pos, clear_captures=False)
            e_post = adapter.compute_drega_energy(rows, post_ans_pos, clear_captures=True)
            drega_prompt_out.extend(e_prompt.cpu().tolist())
            drega_out.extend(e_post.cpu().tolist())
        else:
            drega_prompt_out.extend([0.0] * len(chunk))
            drega_out.extend([0.0] * len(chunk))

    return {
        "token_nll": nll_out,
        "one_minus_msp": msp_out,
        "drega_energy": drega_out,
        "drega_prompt_energy": drega_prompt_out,
    }


def _standardize_pair(
    a: list[float],
    b: list[float],
    stats: dict[str, float] | None = None,
) -> tuple[list[float], dict[str, float]]:
    ta = torch.tensor(a, dtype=torch.float32)
    tb = torch.tensor(b, dtype=torch.float32)
    if stats is None:
        stats = {
            "a_mean": float(ta.mean()),
            "a_std": max(1e-6, float(ta.std(unbiased=False))),
            "b_mean": float(tb.mean()),
            "b_std": max(1e-6, float(tb.std(unbiased=False))),
        }
    za = (ta - stats["a_mean"]) / stats["a_std"]
    zb = (tb - stats["b_mean"]) / stats["b_std"]
    return (za + zb).tolist(), stats


def evaluate_detection_aurocs(
    scores: dict[str, list[float]],
    categories: list[str],
    combo_stats: dict[str, float] | None = None,
) -> dict:
    """Compute rank-based AUROC for overall, conflict-only, and novel-only detection."""
    combo, _ = _standardize_pair(scores["drega_energy"], scores["token_nll"], stats=combo_stats)
    all_signals = {
        "drega_energy": scores["drega_energy"],
        "drega_prompt_energy": scores["drega_prompt_energy"],
        "token_nll": scores["token_nll"],
        "one_minus_msp": scores["one_minus_msp"],
        "drega_plus_nll_z": combo,
    }

    out: dict[str, dict[str, float]] = {}
    for sig_name, vals in all_signals.items():
        t_vals = torch.tensor(vals, dtype=torch.float32)
        known_mask = torch.tensor([c == "known_consistent" for c in categories], dtype=torch.bool)
        conf_mask = torch.tensor([c == "conflicting" for c in categories], dtype=torch.bool)
        nov_mask = torch.tensor([c == "novel_unknown" for c in categories], dtype=torch.bool)
        pos_mask = conf_mask | nov_mask

        entry: dict[str, float] = {}
        if bool(known_mask.any()) and bool(pos_mask.any()):
            entry["overall_auroc"] = float(auroc(t_vals[known_mask], t_vals[pos_mask]))
        if bool(known_mask.any()) and bool(conf_mask.any()):
            entry["conflict_auroc"] = float(auroc(t_vals[known_mask], t_vals[conf_mask]))
        if bool(known_mask.any()) and bool(nov_mask.any()):
            entry["novel_auroc"] = float(auroc(t_vals[known_mask], t_vals[nov_mask]))
        entry["mean_known"] = float(t_vals[known_mask].mean()) if bool(known_mask.any()) else 0.0
        entry["mean_conflict"] = float(t_vals[conf_mask].mean()) if bool(conf_mask.any()) else 0.0
        entry["mean_novel"] = float(t_vals[nov_mask].mean()) if bool(nov_mask.any()) else 0.0
        out[sig_name] = entry
    return out


def select_best_f1_threshold(scores: list[float], is_positive: list[bool]) -> dict[str, float]:
    """Select the threshold maximizing binary F1 strictly on validation scores."""
    pairs = sorted(zip(scores, is_positive), key=lambda x: x[0])
    total_pos = sum(1 for p in is_positive if p)
    total_neg = len(is_positive) - total_pos
    best = {"threshold": 0.0, "f1": -1.0, "tpr": 0.0, "fpr": 1.0}

    candidates = [pairs[0][0] - 1e-4] + [0.5 * (pairs[i][0] + pairs[i + 1][0]) for i in range(len(pairs) - 1)] + [pairs[-1][0] + 1e-4]
    for tau in candidates:
        tp = sum(1 for s, p in pairs if s >= tau and p)
        fp = sum(1 for s, p in pairs if s >= tau and not p)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, total_pos)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best["f1"]:
            best = {
                "threshold": float(tau),
                "f1": float(f1),
                "tpr": float(rec),
                "fpr": float(fp / max(1, total_neg)),
            }
    return best


def calibrate_gate_thresholds(val_scores: dict[str, list[float]], val_categories: list[str]) -> dict:
    """Calibrate detection thresholds for ``drega_energy``, ``token_nll``, and ``drega_plus_nll_z``."""
    is_pos = [c != "known_consistent" for c in val_categories]
    combo_vals, combo_stats = _standardize_pair(val_scores["drega_energy"], val_scores["token_nll"])
    return {
        "drega_energy": select_best_f1_threshold(val_scores["drega_energy"], is_pos),
        "token_nll": select_best_f1_threshold(val_scores["token_nll"], is_pos),
        "drega_plus_nll_z": select_best_f1_threshold(combo_vals, is_pos),
        "combo_stats": combo_stats,
    }


def run_closed_loop_stream(
    model: nn.Module,
    adapter: DirectKeyDREGAAdapter,
    stream_events: list[dict],
    policy: str,
    thresholds: dict,
    layer_indices: tuple[int, ...],
    projectors: dict[int, Tensor] | None,
    val_chunks: Tensor,
    eval_ppl_fn: Callable[[nn.Module, Tensor, torch.device], float],
    pad_id: int,
    max_total_norm: float,
    step_size: float,
    edit_steps: int,
    device: torch.device,
) -> dict:
    """Run an end-to-end closed-loop continual stream under a specified write-gating policy.

    Policies: ``always_write``, ``oracle_gate``, ``nll_gate``, ``drega_energy_gate``,
    ``drega_plus_nll_gate``.
    """
    valid = ("always_write", "oracle_gate", "nll_gate", "drega_energy_gate", "drega_plus_nll_gate")
    if policy not in valid:
        raise ValueError(f"Unknown gating policy: {policy!r}")

    layers = tuple(int(l) for l in layer_indices)
    for p in model.parameters():
        p.requires_grad_(False)
    originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in layers}
    # Ensure hooks are detached during baseline eval and PGD edits, attached only during scoring.
    adapter.remove()
    pre_controls = eval_controls_batched(model, stream_events, pad_id, device)
    base_ppl = eval_ppl_fn(model, val_chunks, device)
    started = time.perf_counter()

    writes_total = 0
    writes_known = 0
    writes_conflict = 0
    writes_novel = 0
    cstats = thresholds["combo_stats"]

    try:
        for event in stream_events:
            cat = event["category"]
            if policy == "always_write":
                should_write = True
            elif policy == "oracle_gate":
                should_write = cat != "known_consistent"
            else:
                use_adapter = policy in ("drega_energy_gate", "drega_plus_nll_gate")
                if use_adapter:
                    adapter._attach(model)
                sc = score_statement_batch(
                    model, adapter if use_adapter else None, [event], pad_id, device, batch_size=1
                )
                if use_adapter:
                    adapter.remove()
                nll_val = sc["token_nll"][0]
                drega_val = sc["drega_energy"][0]
                if policy == "nll_gate":
                    should_write = nll_val >= thresholds["token_nll"]["threshold"]
                elif policy == "drega_energy_gate":
                    should_write = drega_val >= thresholds["drega_energy"]["threshold"]
                else:
                    z_combo = (
                        (drega_val - cstats["a_mean"]) / cstats["a_std"]
                        + (nll_val - cstats["b_mean"]) / cstats["b_std"]
                    )
                    should_write = z_combo >= thresholds["drega_plus_nll_z"]["threshold"]

            if should_write:
                writes_total += 1
                if cat == "known_consistent":
                    writes_known += 1
                elif cat == "conflicting":
                    writes_conflict += 1
                else:
                    writes_novel += 1
                edit_qwen_mlp_nullspace_multi(
                    model,
                    layers,
                    event["prompt_ids"],
                    int(event["proposed_id"]),
                    pad_id,
                    device,
                    projectors=projectors,
                    max_total_norm=max_total_norm,
                    step_size=step_size,
                    max_steps=edit_steps,
                    target_probability=0.8,
                    rank_one=True,
                )

        # Evaluate final end-to-end continual knowledge accuracy, paraphrase transfer, locality, and PPL.
        preds: list[int] = []
        for start in range(0, len(stream_events), 32):
            chunk = stream_events[start : start + 32]
            logits = next_token_logits_batch(model, [e["prompt_ids"] for e in chunk], pad_id, device)
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            del logits

        def _cat_acc(target_cat: str) -> float:
            idxs = [i for i, e in enumerate(stream_events) if e["category"] == target_cat]
            if not idxs:
                return 0.0
            return sum(int(preds[i] == int(stream_events[i]["proposed_id"])) for i in idxs) / len(idxs)

        overall_acc = sum(
            int(preds[i] == int(stream_events[i]["proposed_id"])) for i in range(len(stream_events))
        ) / max(1, len(stream_events))

        agg = _aggregate_checkpoint_metrics(model, stream_events, pre_controls, pad_id, device, batch_size=32)

        # Evaluate paraphrase transfer toward proposed_id on conflicting/novel events in chunks.
        para_ok = para_t1 = para_tot = 0
        pos_para_prompts: list[list[int]] = []
        pos_para_targets: list[tuple[int, int]] = []
        for event in stream_events:
            if event["category"] != "known_consistent":
                for p_ids in event["paraphrase_ids"]:
                    pos_para_prompts.append(p_ids)
                    pos_para_targets.append((int(event["proposed_id"]), int(event["alt_id"])))
        para_tot = len(pos_para_prompts)
        for start in range(0, para_tot, 32):
            p_logits = next_token_logits_batch(model, pos_para_prompts[start : start + 32], pad_id, device)
            p_arg = p_logits.argmax(dim=-1).cpu().tolist()
            for offset, (prop_id, alt_id) in enumerate(pos_para_targets[start : start + 32]):
                para_t1 += int(p_arg[offset] == prop_id)
                para_ok += int(float(p_logits[offset, prop_id]) > float(p_logits[offset, alt_id]))
            del p_logits

        post_ppl = eval_ppl_fn(model, val_chunks, device)
    finally:
        adapter.remove()
        with torch.no_grad():
            for l, orig in originals.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(orig)

    n_known = sum(1 for e in stream_events if e["category"] == "known_consistent")
    n_conf = sum(1 for e in stream_events if e["category"] == "conflicting")
    n_nov = sum(1 for e in stream_events if e["category"] == "novel_unknown")
    return {
        "policy": policy,
        "stream_len": len(stream_events),
        "writes_total": writes_total,
        "write_compute_saved_frac": 1.0 - (writes_total / max(1, len(stream_events))),
        "false_write_rate_known": writes_known / max(1, n_known),
        "true_write_recall_conflict": writes_conflict / max(1, n_conf),
        "true_write_recall_novel": writes_novel / max(1, n_nov),
        "true_write_recall_all_pos": (writes_conflict + writes_novel) / max(1, n_conf + n_nov),
        "overall_stream_acc": overall_acc,
        "known_consistent_acc": _cat_acc("known_consistent"),
        "conflicting_acc": _cat_acc("conflicting"),
        "novel_acc": _cat_acc("novel_unknown"),
        "update_paraphrase_gt": para_ok / max(1, para_tot),
        "update_paraphrase_top1": para_t1 / max(1, para_tot),
        "nb_gt_preservation": agg["nb_gt_preservation"],
        "nb_top1_preservation": agg["nb_top1_preservation"],
        "nb_mean_kl": agg["nb_mean_kl"],
        "base_ppl": base_ppl,
        "wikitext2_val_ppl": post_ppl,
        "delta_ppl": post_ppl - base_ppl,
        "elapsed_seconds": time.perf_counter() - started,
    }
