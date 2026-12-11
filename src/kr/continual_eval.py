"""Multi-layer continual editing, batched control evaluation, and sleep/consolidation utilities.

Supports Milestone 1 (Pillar 1: 200-edit multi-layer distributed null-space editing across
``layers[13..18]``; Pillar 2: 4-wave x 64-edit = 256-edit online fast-writes + periodic
DREGA sleep/consolidation passes) on ``Qwen/Qwen2.5-0.5B`` with zero inference overhead.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .metrics import effective_rank
from .nullspace_edit import (
    build_nullspace_projectors_multi,
    edit_qwen_mlp_nullspace_multi,
    estimate_key_covariances_multi,
    estimate_prompt_key_covariances_multi,
)
from .qwen_drega import (
    DirectKeyDREGAAdapter,
    next_token_logits_batch,
    sample_content_positions,
)
from .qwen_scratch import amp_dtype_safe

MULTI_KEY_LAYERS = (13, 14, 15, 16, 17, 18)
MULTI_DREGA_LAYERS = (14, 15, 16, 17, 18)
SINGLE_EDIT_LAYER = (15,)
SLEEP_TRAINABLE_LAYERS = (10, 11, 12, 13, 14, 15, 16, 17, 18)


def _parse_single_token_cf_row(row: dict, tokenizer, bos_id: int | None = None) -> dict | None:
    """Parse one CounterFact row into a clean single-token evaluation record."""
    rw = row["requested_rewrite"]
    subject = str(rw["subject"]).strip()
    prompt = rw["prompt"].format(subject)
    true_ids = tokenizer.encode(" " + str(rw["target_true"]["str"]).strip(), add_special_tokens=False)
    new_ids = tokenizer.encode(" " + str(rw["target_new"]["str"]).strip(), add_special_tokens=False)
    if len(true_ids) != 1 or len(new_ids) != 1 or true_ids[0] == new_ids[0]:
        return None
    paraphrases = [p.strip() for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and len(p.strip()) > 3][:3]
    neighbors = [p.strip() for p in row.get("neighborhood_prompts", []) if isinstance(p, str) and len(p.strip()) > 3][:6]
    if not paraphrases or len(neighbors) < 2:
        return None
    prefix = [bos_id] if bos_id is not None else []
    prompt_ids = prefix + tokenizer.encode(prompt, add_special_tokens=False)
    para_ids = [prefix + tokenizer.encode(p, add_special_tokens=False) for p in paraphrases]
    nb_ids = [prefix + tokenizer.encode(p, add_special_tokens=False) for p in neighbors]
    if not prompt_ids or any(not x for x in para_ids) or any(not x for x in nb_ids):
        return None
    if len(prompt_ids) > 80 or max(len(x) for x in para_ids) > 80 or max(len(x) for x in nb_ids) > 80:
        return None
    return {
        "case_id": int(row["case_id"]),
        "relation_id": str(rw["relation_id"]),
        "subject": subject,
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "true_id": int(true_ids[0]),
        "new_id": int(new_ids[0]),
        "paraphrase_ids": para_ids,
        "neighborhood_ids": nb_ids,
    }


def load_disjoint_counterfact_pools(
    tokenizer,
    max_eval_candidates: int = 5500,
    max_train_pairs: int = 5000,
    train_tail_eval_rows: int = 4500,
    prepend_bos: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Build strictly subject- and case-disjoint CounterFact ``(train_pairs, eval_candidates)``.

    Uses all ``azhx/counterfact`` ``test`` rows plus a reserved tail slice of ``train`` for
    evaluation (so 200- and 256-edit common-known pools are well-populated even for
    ``pretrained_base``), while drawing contrastive training pairs strictly from the head
    of ``train`` after filtering out every evaluation ``case_id``, normalized ``subject``,
    and prompt string.
    """
    import datasets

    bos_id = int(tokenizer.bos_token_id) if (prepend_bos and tokenizer.bos_token_id is not None) else None
    prefix = [bos_id] if bos_id is not None else []

    raw_test = datasets.load_dataset("azhx/counterfact", split="test")
    raw_train = datasets.load_dataset("azhx/counterfact", split="train")
    n_train = len(raw_train)
    head_limit = max(0, n_train - train_tail_eval_rows)

    eval_candidates: list[dict] = []
    seen_eval_cids: set[int] = set()
    for row in raw_test:
        parsed = _parse_single_token_cf_row(row, tokenizer, bos_id=bos_id)
        if parsed is not None and parsed["case_id"] not in seen_eval_cids:
            seen_eval_cids.add(parsed["case_id"])
            eval_candidates.append(parsed)
        if len(eval_candidates) >= max_eval_candidates:
            break

    if len(eval_candidates) < max_eval_candidates:
        for idx in range(head_limit, n_train):
            parsed = _parse_single_token_cf_row(raw_train[idx], tokenizer, bos_id=bos_id)
            if parsed is not None and parsed["case_id"] not in seen_eval_cids:
                seen_eval_cids.add(parsed["case_id"])
                eval_candidates.append(parsed)
            if len(eval_candidates) >= max_eval_candidates:
                break

    eval_case_ids = {c["case_id"] for c in eval_candidates}
    eval_subjects = {c["subject"].strip().lower() for c in eval_candidates}
    eval_prompts = {c["prompt"].strip().lower() for c in eval_candidates}

    train_pairs: list[dict] = []
    for idx in range(head_limit):
        row = raw_train[idx]
        cid = int(row["case_id"])
        rw = row["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        if cid in eval_case_ids or subj.lower() in eval_subjects:
            continue
        paraphrases = [p.strip() for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and len(p.strip()) > 3]
        if not paraphrases:
            continue
        main_prompt = rw["prompt"].format(subj)
        if main_prompt.strip().lower() in eval_prompts:
            continue
        true_ids = tokenizer.encode(" " + str(rw["target_true"]["str"]).strip(), add_special_tokens=False)
        if len(true_ids) != 1:
            continue
        main_ids = prefix + tokenizer.encode(main_prompt, add_special_tokens=False)
        para_ids = prefix + tokenizer.encode(paraphrases[0], add_special_tokens=False)
        if not main_ids or not para_ids or len(main_ids) > 80 or len(para_ids) > 80:
            continue
        train_pairs.append(
            {
                "case_id": cid,
                "subject": subj,
                "prompt": main_prompt,
                "main_full": main_ids + true_ids,
                "para_full": para_ids + true_ids,
                "main_readout_pos": len(main_ids) - 1,
                "para_readout_pos": len(para_ids) - 1,
            }
        )
        if len(train_pairs) >= max_train_pairs:
            break

    train_cids = {p["case_id"] for p in train_pairs}
    train_subjs = {p["subject"].strip().lower() for p in train_pairs}
    train_prompts = {p["prompt"].strip().lower() for p in train_pairs}
    assert not (train_cids & eval_case_ids), "CounterFact case_id leakage detected"
    assert not (train_subjs & eval_subjects), "CounterFact subject leakage detected"
    assert not (train_prompts & eval_prompts), "CounterFact prompt leakage detected"
    return train_pairs, eval_candidates


@torch.no_grad()
def _batched_next_token_logits(
    model: nn.Module,
    seq_lists: list[list[int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> Tensor:
    """Compute final-position float32 logits for arbitrarily many prompts in batches."""
    if not seq_lists:
        return torch.empty((0, int(model.config.vocab_size)), dtype=torch.float32)
    chunks = []
    for start in range(0, len(seq_lists), batch_size):
        logits = next_token_logits_batch(model, seq_lists[start : start + batch_size], pad_id, device)
        chunks.append(logits.cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def eval_controls_batched(
    model: nn.Module,
    cases: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
    return_logp: bool = True,
) -> list[dict]:
    """Memory-lean batched control evaluator (streams vocab logits in small chunks, fp16 logp)."""
    model.eval()
    results: list[dict] = [{} for _ in range(len(cases))]

    # Stream paraphrase prompts without ever materializing full [N, V] float32 matrix.
    para_flat: list[list[int]] = []
    para_owner: list[tuple[int, int, int]] = []
    for idx, c in enumerate(cases):
        for p_ids in c["paraphrase_ids"]:
            para_flat.append(p_ids)
            para_owner.append((idx, int(c["true_id"]), int(c["new_id"])))

    para_gt_lists: list[list[bool]] = [[] for _ in range(len(cases))]
    para_t1_lists: list[list[bool]] = [[] for _ in range(len(cases))]
    for start in range(0, len(para_flat), batch_size):
        chunk = para_flat[start : start + batch_size]
        logits = next_token_logits_batch(model, chunk, pad_id, device)
        argmax = logits.argmax(dim=-1).cpu().tolist()
        for offset, (owner, tid, nid) in enumerate(para_owner[start : start + batch_size]):
            para_gt_lists[owner].append(bool(float(logits[offset, nid]) > float(logits[offset, tid])))
            para_t1_lists[owner].append(bool(argmax[offset] == nid))
        del logits

    # Stream neighborhood prompts; optionally store fp16 log-probs for exact full-vocab KL.
    nb_flat: list[list[int]] = []
    nb_owner: list[tuple[int, int, int]] = []
    for idx, c in enumerate(cases):
        for n_ids in c["neighborhood_ids"]:
            nb_flat.append(n_ids)
            nb_owner.append((idx, int(c["true_id"]), int(c["new_id"])))

    nb_gt_lists: list[list[bool]] = [[] for _ in range(len(cases))]
    nb_t1_lists: list[list[bool]] = [[] for _ in range(len(cases))]
    nb_logp_lists: list[list[Tensor]] = [[] for _ in range(len(cases))]
    for start in range(0, len(nb_flat), batch_size):
        chunk = nb_flat[start : start + batch_size]
        logits = next_token_logits_batch(model, chunk, pad_id, device)
        argmax = logits.argmax(dim=-1).cpu().tolist()
        logp_half = F.log_softmax(logits, dim=-1).to(dtype=torch.float16).cpu() if return_logp else None
        for offset, (owner, tid, nid) in enumerate(nb_owner[start : start + batch_size]):
            nb_gt_lists[owner].append(bool(float(logits[offset, nid]) < float(logits[offset, tid])))
            nb_t1_lists[owner].append(bool(argmax[offset] == tid))
            if logp_half is not None:
                nb_logp_lists[owner].append(logp_half[offset])
        del logits, logp_half

    for idx in range(len(cases)):
        entry = {
            "nb_true_gt_new": torch.tensor(nb_gt_lists[idx], dtype=torch.bool),
            "nb_argmax_true": torch.tensor(nb_t1_lists[idx], dtype=torch.bool),
            "para_new_gt_true": torch.tensor(para_gt_lists[idx], dtype=torch.bool),
            "para_argmax_new": torch.tensor(para_t1_lists[idx], dtype=torch.bool),
        }
        if return_logp:
            entry["nb_logp"] = torch.stack(nb_logp_lists[idx], dim=0)
        results[idx] = entry
    return results


@torch.no_grad()
def measure_multilayer_key_geometry(
    model: nn.Module,
    cases: list[dict],
    layer_indices: tuple[int, ...],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    """Measure SwiGLU key effective rank, paraphrase cosine, overlap, and Edit SIR per layer."""
    layers = tuple(int(l) for l in layer_indices)
    model.eval()
    captured: dict[int, Tensor] = {}
    handles = []
    for layer_idx in layers:
        def _pre_hook(_mod, inputs, idx=layer_idx):
            captured[idx] = inputs[0]
        handles.append(model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_pre_hook))

    def extract_multi(seq_lists: list[list[int]]) -> dict[int, Tensor]:
        per_layer: dict[int, list[Tensor]] = {l: [] for l in layers}
        for start in range(0, len(seq_lists), batch_size):
            chunk = seq_lists[start : start + batch_size]
            max_len = max(len(s) for s in chunk)
            ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            last = torch.empty(len(chunk), dtype=torch.long, device=device)
            for idx, seq in enumerate(chunk):
                ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[idx, : len(seq)] = 1
                last[idx] = len(seq) - 1
            model(input_ids=ids, attention_mask=mask, use_cache=False)
            rows = torch.arange(len(chunk), device=device)
            for l in layers:
                per_layer[l].append(captured[l][rows, last].detach().float().cpu())
            captured.clear()
        return {l: torch.cat(per_layer[l], dim=0) for l in layers}

    try:
        main_keys = extract_multi([c["prompt_ids"] for c in cases])
        para_flat: list[list[int]] = []
        para_slices: list[tuple[int, int]] = []
        nb_flat: list[list[int]] = []
        nb_slices: list[tuple[int, int]] = []
        for c in cases:
            p0 = len(para_flat)
            para_flat.extend(c["paraphrase_ids"])
            para_slices.append((p0, len(para_flat)))
            n0 = len(nb_flat)
            nb_flat.extend(c["neighborhood_ids"])
            nb_slices.append((n0, len(nb_flat)))
        para_keys = extract_multi(para_flat)
        nb_keys = extract_multi(nb_flat)
    finally:
        for h in handles:
            h.remove()

    per_layer_stats: dict[str, dict[str, float]] = {}
    true_ids = torch.tensor([c["true_id"] for c in cases])
    n = len(cases)
    off_diag = ~torch.eye(n, dtype=torch.bool)
    same_val = (true_ids.unsqueeze(0) == true_ids.unsqueeze(1)) & off_diag

    for l in layers:
        mk = main_keys[l]
        mk_n = F.normalize(mk, p=2, dim=-1, eps=1e-6)
        pk_n = F.normalize(para_keys[l], p=2, dim=-1, eps=1e-6)
        nk_n = F.normalize(nb_keys[l], p=2, dim=-1, eps=1e-6)

        para_vals = [float((pk_n[p0:p1] @ mk_n[idx]).mean()) for idx, (p0, p1) in enumerate(para_slices)]
        nb_vals = [float((nk_n[n0:n1] @ mk_n[idx]).abs().mean()) for idx, (n0, n1) in enumerate(nb_slices)]
        gram = (mk_n @ mk_n.T).abs()
        all_ov = float(gram[off_diag].mean()) if n > 1 else 0.0
        sv_ov = float(gram[same_val].mean()) if bool(same_val.any()) else 0.0

        para_cos = sum(para_vals) / max(1, len(para_vals))
        nb_ov = sum(nb_vals) / max(1, len(nb_vals))
        per_layer_stats[str(l)] = {
            "key_effective_rank": effective_rank(mk),
            "paraphrase_key_cosine": para_cos,
            "neighborhood_key_overlap": nb_ov,
            "same_value_key_overlap": sv_ov,
            "all_pair_key_overlap": all_ov,
            "edit_sir_neighborhood": para_cos / max(nb_ov, 1e-6),
            "edit_sir_same_value": para_cos / max(sv_ov, 1e-6),
        }

    def _mean(field: str) -> float:
        return sum(per_layer_stats[str(l)][field] for l in layers) / len(layers)

    return {
        "layers": list(layers),
        "per_layer": per_layer_stats,
        "mean_rank": _mean("key_effective_rank"),
        "mean_para_cos": _mean("paraphrase_key_cosine"),
        "mean_nb_overlap": _mean("neighborhood_key_overlap"),
        "mean_sv_overlap": _mean("same_value_key_overlap"),
        "mean_sir_neighborhood": _mean("edit_sir_neighborhood"),
        "mean_sir_same_value": _mean("edit_sir_same_value"),
    }


@torch.no_grad()
def _score_prompt_targets_batched(
    model: nn.Module,
    cases: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[int, int]:
    """Return ``(top1_new_count, new_gt_true_count)`` without storing full vocab logits."""
    model.eval()
    top1 = 0
    gt = 0
    for start in range(0, len(cases), batch_size):
        chunk = cases[start : start + batch_size]
        logits = next_token_logits_batch(model, [c["prompt_ids"] for c in chunk], pad_id, device)
        argmax = logits.argmax(dim=-1).cpu().tolist()
        for offset, c in enumerate(chunk):
            nid, tid = int(c["new_id"]), int(c["true_id"])
            top1 += int(argmax[offset] == nid)
            gt += int(float(logits[offset, nid]) > float(logits[offset, tid]))
        del logits
    return top1, gt


@torch.no_grad()
def _aggregate_checkpoint_metrics(
    model: nn.Module,
    cases_so_far: list[dict],
    pre_controls: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    """Compute exact retention, paraphrase transfer, and streaming full-vocab KL over ``cases_so_far``."""
    step_num = len(cases_so_far)
    ed_top1, ed_gt = _score_prompt_targets_batched(model, cases_so_far, pad_id, device, batch_size=batch_size)

    # Stream paraphrase controls
    para_flat: list[list[int]] = []
    para_owner: list[tuple[int, int]] = []
    for c in cases_so_far:
        for p_ids in c["paraphrase_ids"]:
            para_flat.append(p_ids)
            para_owner.append((int(c["true_id"]), int(c["new_id"])))
    para_ok = para_t1 = 0
    para_tot = len(para_flat)
    for start in range(0, para_tot, batch_size):
        chunk = para_flat[start : start + batch_size]
        logits = next_token_logits_batch(model, chunk, pad_id, device)
        argmax = logits.argmax(dim=-1).cpu().tolist()
        for offset, (tid, nid) in enumerate(para_owner[start : start + batch_size]):
            para_ok += int(float(logits[offset, nid]) > float(logits[offset, tid]))
            para_t1 += int(argmax[offset] == nid)
        del logits

    # Stream neighborhood controls + on-the-fly exact full-vocab KL on GPU (0 MB post-edit logp retained).
    nb_flat: list[list[int]] = []
    nb_meta: list[tuple[int, int, int, int]] = []  # (case_idx, local_nb_idx, true_id, new_id)
    for k, c in enumerate(cases_so_far):
        for j, n_ids in enumerate(c["neighborhood_ids"]):
            nb_flat.append(n_ids)
            nb_meta.append((k, j, int(c["true_id"]), int(c["new_id"])))

    nb_pre = nb_pres = nb_t1_pre = nb_t1_pres = 0
    case_kl_sums = [0.0] * step_num
    case_nb_counts = [len(c["neighborhood_ids"]) for c in cases_so_far]

    for start in range(0, len(nb_flat), batch_size):
        chunk = nb_flat[start : start + batch_size]
        meta_chunk = nb_meta[start : start + batch_size]
        logits = next_token_logits_batch(model, chunk, pad_id, device)
        post_logp = F.log_softmax(logits, dim=-1)
        argmax = logits.argmax(dim=-1).cpu().tolist()

        pre_lp_batch = torch.stack([pre_controls[k]["nb_logp"][j] for k, j, _, _ in meta_chunk], dim=0).to(
            device=device, dtype=torch.float32
        )
        kls = (pre_lp_batch.exp() * (pre_lp_batch - post_logp)).sum(dim=-1).cpu().tolist()
        for offset, (k, j, tid, nid) in enumerate(meta_chunk):
            pre_gt = bool(pre_controls[k]["nb_true_gt_new"][j])
            pre_t1 = bool(pre_controls[k]["nb_argmax_true"][j])
            if pre_gt:
                nb_pre += 1
                nb_pres += int(float(logits[offset, tid]) > float(logits[offset, nid]))
            if pre_t1:
                nb_t1_pre += 1
                nb_t1_pres += int(argmax[offset] == tid)
            case_kl_sums[k] += float(kls[offset])
        del logits, post_logp, pre_lp_batch

    kl_sum = sum(case_kl_sums[k] / max(1, case_nb_counts[k]) for k in range(step_num))

    return {
        "edited_top1_retention": ed_top1 / max(1, step_num),
        "edited_gt_retention": ed_gt / max(1, step_num),
        "paraphrase_gt_retention": para_ok / max(1, para_tot),
        "paraphrase_top1_retention": para_t1 / max(1, para_tot),
        "nb_gt_preservation": nb_pres / max(1, nb_pre),
        "nb_top1_preservation": nb_t1_pres / max(1, nb_t1_pre),
        "nb_pre_gt_count": nb_pre,
        "nb_pre_top1_count": nb_t1_pre,
        "nb_mean_kl": kl_sum / max(1, step_num),
    }


def _cumulative_delta_norm(model: nn.Module, originals: dict[int, Tensor]) -> tuple[float, dict[str, float]]:
    per_layer = {}
    sq_sum = 0.0
    for l, orig in originals.items():
        n = float((model.model.layers[l].mlp.down_proj.weight.detach() - orig).float().norm())
        per_layer[str(l)] = round(n, 4)
        sq_sum += n * n
    return math.sqrt(sq_sum), per_layer


def run_sequential_cf_multi(
    model: nn.Module,
    seq_cases: list[dict],
    layer_indices: tuple[int, ...],
    projectors: dict[int, Tensor] | None,
    val_chunks: Tensor,
    eval_ppl_fn: Callable[[nn.Module, Tensor, torch.device], float],
    pad_id: int,
    max_total_norm: float,
    step_size: float,
    edit_steps: int,
    device: torch.device,
    checkpoints: tuple[int, ...] = (1, 16, 32, 64, 128, 200),
    ppl_checkpoints: tuple[int, ...] = (16, 32, 64, 128, 200),
) -> dict:
    """Run up to 200 consecutive CounterFact edits without reset on single or multiple layers."""
    layers = tuple(int(l) for l in layer_indices)
    for p in model.parameters():
        p.requires_grad_(False)
    originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in layers}
    pre_controls = eval_controls_batched(model, seq_cases, pad_id, device)
    base_ppl = eval_ppl_fn(model, val_chunks, device)
    ckpt_rows: list[dict] = []
    started = time.perf_counter()
    edit_steps_total = 0
    edit_success_count = 0

    try:
        for step_num, case in enumerate(seq_cases, start=1):
            res = edit_qwen_mlp_nullspace_multi(
                model,
                layers,
                case["prompt_ids"],
                case["new_id"],
                pad_id,
                device,
                projectors=projectors,
                max_total_norm=max_total_norm,
                step_size=step_size,
                max_steps=edit_steps,
                target_probability=0.8,
                rank_one=True,
            )
            edit_steps_total += int(res["steps"])
            edit_success_count += int(res["success"])

            if step_num in checkpoints or step_num == len(seq_cases):
                metrics = _aggregate_checkpoint_metrics(model, seq_cases[:step_num], pre_controls, pad_id, device)
                ppl = eval_ppl_fn(model, val_chunks, device) if (step_num in ppl_checkpoints or step_num == len(seq_cases)) else None
                cum_norm, per_layer_norms = _cumulative_delta_norm(model, originals)
                ckpt_rows.append(
                    {
                        "step": step_num,
                        "last_edit_success": bool(res["success"]),
                        "cumulative_immediate_success_rate": edit_success_count / step_num,
                        "mean_pgd_steps": edit_steps_total / step_num,
                        **metrics,
                        "wikitext2_val_ppl": ppl,
                        "delta_ppl": (ppl - base_ppl) if ppl is not None else None,
                        "cumulative_weight_delta_norm": cum_norm,
                        "per_layer_delta_norms": per_layer_norms,
                    }
                )
    finally:
        with torch.no_grad():
            for l, orig in originals.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(orig)

    return {
        "layers": list(layers),
        "max_total_norm": max_total_norm,
        "base_ppl": base_ppl,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoints": ckpt_rows,
    }


def _collate_replay_batch(replay_cases: list[dict], pad_id: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """Collate edited ``(prompt_ids + [new_id])`` sequences for gentle sleep replay."""
    seqs = [c["prompt_ids"] + [c["new_id"]] for c in replay_cases]
    max_len = max(len(s) for s in seqs)
    full = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for idx, s in enumerate(seqs):
        full[idx, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    inp = full[:, :-1]
    tgt = full[:, 1:]
    mask = (inp != pad_id).long()
    return inp, tgt, mask


def run_sleep_consolidation_pass(
    model: nn.Module,
    train_chunks: Tensor,
    replay_cases: list[dict],
    use_drega: bool,
    pad_id: int,
    device: torch.device,
    steps: int = 60,
    lr: float = 8e-6,
    batch_size: int = 8,
    replay_batch_size: int = 8,
    key_layers: tuple[int, ...] = MULTI_KEY_LAYERS,
    drega_layers: tuple[int, ...] = MULTI_DREGA_LAYERS,
    sleep_trainable_layers: tuple[int, ...] | None = None,
    num_groups: int | None = None,
    queue_size: int = 256,
    seed: int = 0,
) -> dict:
    """Short between-wave consolidation pass (unlabeled WT2 + optional DREGA + optional tiny replay).

    Uses ``weight_decay = 0.0`` so consolidation never shrinks edited ``down_proj`` deltas,
    while allowing ``sleep_trainable_layers`` to re-orthogonalize drifted MLP keys and restore fluency.
    """
    trainable_layers = sleep_trainable_layers if sleep_trainable_layers is not None else SLEEP_TRAINABLE_LAYERS
    for p in model.parameters():
        p.requires_grad_(False)
    for idx in trainable_layers:
        for p in model.model.layers[idx].parameters():
            p.requires_grad_(True)

    torch.manual_seed(seed)
    adapter = DirectKeyDREGAAdapter(
        model,
        mode="direct_key_drega" if use_drega else "vanilla",
        drega_layers=drega_layers,
        key_layers=key_layers,
        queue_size=queue_size,
        direct_weight=0.08,
        readout_interf_weight=0.10,
        key_interf_weight=1.5,
        key_top_k=8,
        num_groups=num_groups,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad] + list(adapter.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.1)
    dtype = amp_dtype_safe(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    wt_gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    rep_gen = torch.Generator(device="cpu").manual_seed(seed + 202)
    pos_gen = torch.Generator(device="cpu").manual_seed(seed + 303)

    started = time.perf_counter()
    model.train()
    adapter.train()
    last_wt_ce = 0.0
    last_rep_ce = 0.0
    last_aux = 0.0

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        wt_idx = torch.randint(0, len(train_chunks), (batch_size,), generator=wt_gen)
        wt_batch = train_chunks[wt_idx].to(device)
        wt_inp, wt_tgt = wt_batch[:, :-1], wt_batch[:, 1:]
        wt_mask = torch.ones_like(wt_inp)
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            wt_logits = model(input_ids=wt_inp, attention_mask=wt_mask, use_cache=False).logits
            wt_ce = F.cross_entropy(wt_logits.reshape(-1, wt_logits.shape[-1]), wt_tgt.reshape(-1))
        rows, cols, docs = sample_content_positions(wt_mask, tokens_per_seq=2, generator=pos_gen)
        wt_aux, _ = adapter.compute_loss(rows, cols, docs, ramp=1.0, update_queues=True)
        wt_weight = 0.5 if replay_cases else 1.0
        wt_loss = wt_weight * (wt_ce.float() + wt_aux)
        scaler.scale(wt_loss).backward()
        last_wt_ce = float(wt_ce.detach())
        last_aux = float(wt_aux.detach())

        if replay_cases:
            k_rep = min(replay_batch_size, len(replay_cases))
            rep_idx = torch.randint(0, len(replay_cases), (k_rep,), generator=rep_gen).tolist()
            rep_batch = [replay_cases[i] for i in rep_idx]
            r_inp, r_tgt, r_mask = _collate_replay_batch(rep_batch, pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                r_logits = model(input_ids=r_inp, attention_mask=r_mask, use_cache=False).logits
                r_ce = F.cross_entropy(
                    r_logits.reshape(-1, r_logits.shape[-1]),
                    r_tgt.reshape(-1),
                    ignore_index=pad_id,
                )
            # Apply cross-doc key repulsion at readout positions of replayed facts (never pulling distinct facts together).
            r_rows = torch.arange(len(rep_batch), device=device)
            r_cols = torch.tensor([len(c["prompt_ids"]) - 1 for c in rep_batch], dtype=torch.long, device=device)
            r_aux, _ = adapter.compute_loss(r_rows, r_cols, r_rows, ramp=1.0, update_queues=True)
            r_loss = 0.5 * (r_ce.float() + r_aux)
            scaler.scale(r_loss).backward()
            last_rep_ce = float(r_ce.detach())
            last_aux = 0.5 * (last_aux + float(r_aux.detach()))

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            schedule.step()

    adapter.remove()
    del adapter, optimizer, schedule
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "sleep_seconds": time.perf_counter() - started,
        "steps": steps,
        "use_drega": use_drega,
        "replay_buffer_size": len(replay_cases),
        "final_wt_ce": last_wt_ce,
        "final_replay_ce": last_rep_ce,
        "final_aux": last_aux,
    }


def _evaluate_wave_breakdown(
    model: nn.Module,
    waves: list[list[dict]],
    completed_waves: int,
    wave1_replayed_count: int,
    pad_id: int,
    device: torch.device,
) -> dict:
    """Measure per-wave edit retention plus Wave-1 replayed vs. unreplayed split."""
    out: dict[str, dict[str, float]] = {}
    for w_idx in range(completed_waves):
        w_cases = waves[w_idx]
        t1, gt = _score_prompt_targets_batched(model, w_cases, pad_id, device)
        entry = {
            "top1": t1 / len(w_cases),
            "gt": gt / len(w_cases),
        }
        if w_idx == 0 and 0 < wave1_replayed_count < len(w_cases):
            rep_t1, _ = _score_prompt_targets_batched(model, w_cases[:wave1_replayed_count], pad_id, device)
            unrep_t1, unrep_gt = _score_prompt_targets_batched(model, w_cases[wave1_replayed_count:], pad_id, device)
            entry["replayed_top1"] = rep_t1 / wave1_replayed_count
            entry["unreplayed_top1"] = unrep_t1 / (len(w_cases) - wave1_replayed_count)
            entry["unreplayed_gt"] = unrep_gt / (len(w_cases) - wave1_replayed_count)
        out[f"wave_{w_idx + 1}"] = entry
    return out


def run_multiwave_sleep_loop(
    model: nn.Module,
    waves: list[list[dict]],
    train_chunks: Tensor,
    val_chunks: Tensor,
    eval_ppl_fn: Callable[[nn.Module, Tensor, torch.device], float],
    pad_id: int,
    condition: str,
    layer_indices: tuple[int, ...] = MULTI_KEY_LAYERS,
    drega_layers: tuple[int, ...] = MULTI_DREGA_LAYERS,
    sleep_trainable_layers: tuple[int, ...] | None = None,
    num_groups: int | None = None,
    projector_dtype: torch.dtype | None = None,
    ridge_scale: float = 0.05,
    edited_cov_weight: float = 0.5,
    max_total_norm: float = 0.7,
    step_size: float = 0.15,
    edit_steps: int = 25,
    sleep_steps: int = 60,
    sleep_lr: float = 8e-6,
    replay_fraction: float = 0.25,
    device: torch.device = torch.device("cuda"),
    seed: int = 0,
) -> dict:
    """Run a 4-wave x 64-edit lifelong continual loop under a specified sleep/consolidation policy.

    Supported ``condition`` values:
    - ``no_sleep``: fixed initial WikiText-2 projectors ``P_l^(0)``, no between-wave passes.
    - ``cov_refresh_only``: refresh ``C_l = C_WT2 + edited_cov_weight * C_edited`` between waves.
    - ``drega_sleep_zero_replay``: 60 steps unlabeled WT2 + multi-layer DREGA + covariance refresh.
    - ``vanilla_sleep_light_replay``: 60 steps WT2 + 25% distilled replay (NO DREGA) + cov refresh.
    - ``drega_sleep_light_replay``: 60 steps WT2 + 25% distilled replay + multi-layer DREGA + cov refresh.
    """
    valid_conditions = (
        "no_sleep",
        "cov_refresh_only",
        "drega_sleep_zero_replay",
        "vanilla_sleep_light_replay",
        "drega_sleep_light_replay",
    )
    if condition not in valid_conditions:
        raise ValueError(f"Unknown sleep condition: {condition!r}")

    layers = tuple(int(l) for l in layer_indices)
    for p in model.parameters():
        p.requires_grad_(False)
    all_cases = [c for w in waves for c in w]
    pre_controls = eval_controls_batched(model, all_cases, pad_id, device)
    base_ppl = eval_ppl_fn(model, val_chunks, device)
    wave_size = len(waves[0])
    replay_per_wave = max(1, int(round(wave_size * replay_fraction)))

    covs_wt = estimate_key_covariances_multi(model, train_chunks, layers, device, batch_size=8, max_chunks=24)
    projectors, _ = build_nullspace_projectors_multi(
        covs_wt, ridge_scale=ridge_scale, projector_dtype=projector_dtype, free_covs=True
    )
    del covs_wt

    started = time.perf_counter()
    wave_reports: list[dict] = []
    replay_buffer: list[dict] = []
    seen_cases: list[dict] = []

    for w_idx, w_cases in enumerate(waves, start=1):
        w_succ = 0
        for case in w_cases:
            res = edit_qwen_mlp_nullspace_multi(
                model,
                layers,
                case["prompt_ids"],
                case["new_id"],
                pad_id,
                device,
                projectors=projectors,
                max_total_norm=max_total_norm,
                step_size=step_size,
                max_steps=edit_steps,
                target_probability=0.8,
                rank_one=True,
            )
            w_succ += int(res["success"])
            seen_cases.append(case)

        cum_metrics = _aggregate_checkpoint_metrics(model, seen_cases, pre_controls, pad_id, device)
        wave_bd = _evaluate_wave_breakdown(model, waves, w_idx, replay_per_wave, pad_id, device)
        ppl = eval_ppl_fn(model, val_chunks, device)
        row = {
            "stage": f"wave_{w_idx}_post_edit",
            "wave": w_idx,
            "cumulative_edits": len(seen_cases),
            "wave_immediate_success_rate": w_succ / len(w_cases),
            **cum_metrics,
            "per_wave_retention": wave_bd,
            "wikitext2_val_ppl": ppl,
            "delta_ppl": ppl - base_ppl,
        }
        wave_reports.append(row)

        if w_idx < len(waves) and condition != "no_sleep":
            if condition in ("vanilla_sleep_light_replay", "drega_sleep_light_replay"):
                replay_buffer.extend(w_cases[:replay_per_wave])

            sleep_diag = None
            if condition in ("drega_sleep_zero_replay", "vanilla_sleep_light_replay", "drega_sleep_light_replay"):
                use_drega = condition != "vanilla_sleep_light_replay"
                sleep_diag = run_sleep_consolidation_pass(
                    model,
                    train_chunks,
                    replay_buffer if condition != "drega_sleep_zero_replay" else [],
                    use_drega=use_drega,
                    pad_id=pad_id,
                    device=device,
                    steps=sleep_steps,
                    lr=sleep_lr,
                    key_layers=layers,
                    drega_layers=drega_layers,
                    sleep_trainable_layers=sleep_trainable_layers,
                    num_groups=num_groups,
                    seed=seed + 1000 * w_idx,
                )

            # Refresh null-space projectors on updated WT2 + protected edited-fact key covariance (in-place to save VRAM).
            del projectors
            if device.type == "cuda":
                torch.cuda.empty_cache()
            covs_wt = estimate_key_covariances_multi(model, train_chunks, layers, device, batch_size=8, max_chunks=24)
            covs_ed = estimate_prompt_key_covariances_multi(
                model, [c["prompt_ids"] for c in seen_cases], layers, pad_id, device, batch_size=32
            )
            for l in layers:
                covs_wt[l].add_(covs_ed[l], alpha=edited_cov_weight)
            del covs_ed
            projectors, ns_stats = build_nullspace_projectors_multi(
                covs_wt, ridge_scale=ridge_scale, projector_dtype=projector_dtype, free_covs=True
            )
            del covs_wt

            post_sleep_metrics = _aggregate_checkpoint_metrics(model, seen_cases, pre_controls, pad_id, device)
            post_sleep_bd = _evaluate_wave_breakdown(model, waves, w_idx, replay_per_wave, pad_id, device)
            post_sleep_ppl = eval_ppl_fn(model, val_chunks, device)
            wave_reports.append(
                {
                    "stage": f"wave_{w_idx}_post_sleep",
                    "wave": w_idx,
                    "cumulative_edits": len(seen_cases),
                    **post_sleep_metrics,
                    "per_wave_retention": post_sleep_bd,
                    "wikitext2_val_ppl": post_sleep_ppl,
                    "delta_ppl": post_sleep_ppl - base_ppl,
                    "mean_null_fraction": sum(ns_stats[l]["null_fraction"] for l in layers) / len(layers),
                    "sleep_diag": sleep_diag,
                }
            )

    del projectors
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "condition": condition,
        "layers": list(layers),
        "num_waves": len(waves),
        "wave_size": wave_size,
        "total_edits": len(all_cases),
        "replay_per_wave": replay_per_wave,
        "base_ppl": base_ppl,
        "elapsed_seconds": time.perf_counter() - started,
        "stages": wave_reports,
    }
