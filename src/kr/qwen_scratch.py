"""From-scratch ~50M Qwen2.5 (Qwen2ForCausalLM) builder, zero-leakage splits, and evaluation.

Supports strictly paired from-scratch pretraining and ROME-style editing experiments comparing:
- ``qwen_scratch_vanilla``           next-token LM CE only
- ``qwen_scratch_unlabeled_drega``    100% unlabeled Direct-Key-DREGA from step 1
- ``qwen_scratch_contrastive_drega``  Direct-Key-DREGA + subject-contrastive paraphrase loss on
                                     strictly disjoint CounterFact train subjects

All arms share an identical Qwen2ForCausalLM architecture (RoPE + GQA + RMSNorm + SwiGLU),
identical initialization, identical LM batch order, and zero inference-time overhead.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .metrics import effective_rank
from .qwen_drega import edit_qwen_mlp_weight, next_token_logits_batch

SCRATCH_ARMS = (
    "qwen_scratch_vanilla",
    "qwen_scratch_unlabeled_drega",
    "qwen_scratch_contrastive_drega",
)
SCRATCH_ARM_SPECS: dict[str, dict] = {
    "qwen_scratch_vanilla": {
        "mode": "vanilla",
        "num_groups": None,
        "contrastive_start_frac": None,
        "pos_margin": 1.0,
        "pos_weight_override": None,
        "cf_neg_weight_override": None,
    },
    "qwen_scratch_unlabeled_drega": {
        "mode": "direct_key_drega",
        "num_groups": None,
        "contrastive_start_frac": None,
        "pos_margin": 1.0,
        "pos_weight_override": None,
        "cf_neg_weight_override": None,
    },
    "qwen_scratch_contrastive_drega": {
        "mode": "direct_key_drega",
        "num_groups": None,
        "contrastive_start_frac": 0.0,
        "pos_margin": 1.0,
        "pos_weight_override": None,
        "cf_neg_weight_override": None,
    },
    "qwen_scratch_twostage_drega": {
        "mode": "direct_key_drega",
        "num_groups": None,
        "contrastive_start_frac": 0.70,
        "pos_margin": 0.70,
        "pos_weight_override": 0.5,
        "cf_neg_weight_override": 2.0,
    },
    "qwen_scratch_twostage_drega_k16": {
        "mode": "direct_key_drega",
        "num_groups": 16,
        "contrastive_start_frac": 0.70,
        "pos_margin": 0.70,
        "pos_weight_override": 0.5,
        "cf_neg_weight_override": 2.0,
    },
    "qwen_scratch_unlabeled_drega_k4": {
        "mode": "direct_key_drega",
        "num_groups": 4,
        "contrastive_start_frac": None,
        "pos_margin": 1.0,
        "pos_weight_override": None,
        "cf_neg_weight_override": None,
    },
    "qwen_scratch_unlabeled_drega_k16": {
        "mode": "direct_key_drega",
        "num_groups": 16,
        "contrastive_start_frac": None,
        "pos_margin": 1.0,
        "pos_weight_override": None,
        "cf_neg_weight_override": None,
    },
}
SCRATCH_ARM_TO_MODE = {arm: spec["mode"] for arm, spec in SCRATCH_ARM_SPECS.items()}

SCRATCH_NUM_LAYERS = 8
SCRATCH_HIDDEN_SIZE = 512
SCRATCH_INTERMEDIATE_SIZE = 2048
SCRATCH_NUM_HEADS = 8
SCRATCH_NUM_KV_HEADS = 2
SCRATCH_DREGA_LAYERS = (5, 6)
SCRATCH_KEY_LAYER = 5
SCRATCH_EDIT_LAYER = 5
SCRATCH_SEQ_CHECKPOINTS = (1, 4, 8, 16, 24, 32)


def amp_dtype_safe(device: torch.device) -> torch.dtype:
    """Use native bf16 only on Ampere+ (cc >= 8), else fp16 (never emulated bf16 on T4)."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def atomic_json_gz(path: Path, payload: dict) -> int:
    """Atomically write a compact gzipped JSON artifact and return its size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    with gzip.open(tmp, "wb", compresslevel=6) as handle:
        handle.write(raw)
    os.replace(tmp, path)
    return path.stat().st_size


def build_small_qwen_config(
    vocab_size: int = 50257,
    eos_token_id: int = 50256,
    max_position_embeddings: int = 512,
):
    """Build exact Qwen2Config for a ~56M RoPE + GQA + RMSNorm + SwiGLU CausalLM."""
    from transformers import Qwen2Config

    return Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=SCRATCH_HIDDEN_SIZE,
        intermediate_size=SCRATCH_INTERMEDIATE_SIZE,
        num_hidden_layers=SCRATCH_NUM_LAYERS,
        num_attention_heads=SCRATCH_NUM_HEADS,
        num_key_value_heads=SCRATCH_NUM_KV_HEADS,
        max_position_embeddings=max_position_embeddings,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        hidden_act="silu",
        tie_word_embeddings=True,
        attention_dropout=0.0,
        use_cache=False,
        bos_token_id=eos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=eos_token_id,
    )


def build_small_qwen_model(
    vocab_size: int = 50257,
    eos_token_id: int = 50256,
    seed: int = 0,
    max_position_embeddings: int = 512,
):
    """Instantiate a deterministically initialized fp32 Qwen2ForCausalLM from scratch."""
    from transformers import Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = build_small_qwen_config(
        vocab_size=vocab_size,
        eos_token_id=eos_token_id,
        max_position_embeddings=max_position_embeddings,
    )
    return Qwen2ForCausalLM(config).float()


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def build_zero_leakage_counterfact_splits(
    raw_eval_rows,
    raw_train_rows,
    encode_fn: Callable[[str], list[int]],
    max_eval: int = 1200,
    max_train_pairs: int = 3000,
    max_prompt_tokens: int = 80,
) -> tuple[list[dict], list[dict]]:
    """Build strictly subject-, case-, and prompt-disjoint ``(cf_eval_facts, cf_contrastive_train)``.

    - ``cf_eval_facts``: single-token target facts where ONLY the canonical statement
      (``prompt + true``) is exposed during LM pretraining. All ``paraphrase_prompts`` and
      ``neighborhood_prompts`` are strictly held out from pretraining and contrastive loss.
    - ``cf_contrastive_train``: single-token ``(main, para)`` pairs strictly disjoint from
      ``cf_eval_facts`` in ``case_id``, normalized ``subject``, and every held-out eval prompt.
    """
    cf_eval_facts: list[dict] = []
    seen_eval_cases: set[int] = set()

    for row in raw_eval_rows:
        cid = int(row["case_id"])
        if cid in seen_eval_cases:
            continue
        rw = row["requested_rewrite"]
        subj = rw["subject"].strip()
        prompt = rw["prompt"].format(rw["subject"]).strip()
        true_str = " " + rw["target_true"]["str"].strip()
        new_str = " " + rw["target_new"]["str"].strip()
        true_ids = encode_fn(true_str)
        new_ids = encode_fn(new_str)
        if len(true_ids) != 1 or len(new_ids) != 1 or true_ids[0] == new_ids[0]:
            continue

        paraphrases = [p.strip() for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and len(p.strip()) > 3][:3]
        neighbors = [p.strip() for p in row.get("neighborhood_prompts", []) if isinstance(p, str) and len(p.strip()) > 3][:6]
        if not paraphrases or len(neighbors) < 2:
            continue

        prompt_ids = encode_fn(prompt)
        para_ids = [encode_fn(p) for p in paraphrases]
        nb_ids = [encode_fn(p) for p in neighbors]
        if (
            not prompt_ids
            or len(prompt_ids) > max_prompt_tokens
            or any(not x or len(x) > max_prompt_tokens for x in para_ids)
            or any(not x or len(x) > max_prompt_tokens for x in nb_ids)
        ):
            continue

        seen_eval_cases.add(cid)
        cf_eval_facts.append(
            {
                "case_id": cid,
                "relation_id": rw["relation_id"],
                "subject": subj,
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "true_id": int(true_ids[0]),
                "new_id": int(new_ids[0]),
                "canonical_full": prompt_ids + [int(true_ids[0])],
                "canonical_readout_pos": len(prompt_ids) - 1,
                "paraphrase_prompts": paraphrases,
                "paraphrase_ids": para_ids,
                "neighborhood_prompts": neighbors,
                "neighborhood_ids": nb_ids,
            }
        )
        if len(cf_eval_facts) >= max_eval:
            break

    eval_case_ids = {c["case_id"] for c in cf_eval_facts}
    eval_subjects = {_normalize_text(c["subject"]) for c in cf_eval_facts}
    eval_heldout_prompts = {
        _normalize_text(p)
        for c in cf_eval_facts
        for p in (c["paraphrase_prompts"] + c["neighborhood_prompts"])
    }

    cf_contrastive_train: list[dict] = []
    seen_train_cases: set[int] = set()
    for row in raw_train_rows:
        cid = int(row["case_id"])
        if cid in eval_case_ids or cid in seen_train_cases:
            continue
        rw = row["requested_rewrite"]
        subj = rw["subject"].strip()
        if _normalize_text(subj) in eval_subjects:
            continue
        main_prompt = rw["prompt"].format(rw["subject"]).strip()
        if _normalize_text(main_prompt) in eval_heldout_prompts:
            continue
        paraphrases = [
            p.strip()
            for p in row.get("paraphrase_prompts", [])
            if isinstance(p, str) and len(p.strip()) > 3 and _normalize_text(p) not in eval_heldout_prompts
        ]
        if not paraphrases:
            continue

        true_str = " " + rw["target_true"]["str"].strip()
        true_ids = encode_fn(true_str)
        if len(true_ids) != 1:
            continue
        main_ids = encode_fn(main_prompt)
        para_ids = encode_fn(paraphrases[0])
        if (
            not main_ids
            or not para_ids
            or len(main_ids) > max_prompt_tokens
            or len(para_ids) > max_prompt_tokens
        ):
            continue

        seen_train_cases.add(cid)
        cf_contrastive_train.append(
            {
                "case_id": cid,
                "relation_id": rw["relation_id"],
                "subject": subj,
                "main_prompt": main_prompt,
                "para_prompt": paraphrases[0],
                "true_id": int(true_ids[0]),
                "main_full": main_ids + [int(true_ids[0])],
                "para_full": para_ids + [int(true_ids[0])],
                "main_readout_pos": len(main_ids) - 1,
                "para_readout_pos": len(para_ids) - 1,
            }
        )
        if len(cf_contrastive_train) >= max_train_pairs:
            break

    verify_zero_leakage(cf_contrastive_train, cf_eval_facts)
    return cf_eval_facts, cf_contrastive_train


def verify_zero_leakage(cf_contrastive_train: list[dict], cf_eval_facts: list[dict]) -> dict[str, int]:
    """Assert strict subject-, case-, and heldout-prompt disjointness between train and eval."""
    train_cases = {p["case_id"] for p in cf_contrastive_train}
    eval_cases = {c["case_id"] for c in cf_eval_facts}
    assert not (train_cases & eval_cases), f"case_id leakage: {len(train_cases & eval_cases)}"

    train_subjects = {_normalize_text(p["subject"]) for p in cf_contrastive_train}
    eval_subjects = {_normalize_text(c["subject"]) for c in cf_eval_facts}
    assert not (train_subjects & eval_subjects), f"subject leakage: {len(train_subjects & eval_subjects)}"

    train_prompts = {
        _normalize_text(t)
        for p in cf_contrastive_train
        for t in (p["main_prompt"], p["para_prompt"])
    }
    eval_para = {_normalize_text(t) for c in cf_eval_facts for t in c["paraphrase_prompts"]}
    eval_nb = {_normalize_text(t) for c in cf_eval_facts for t in c["neighborhood_prompts"]}
    assert not (train_prompts & eval_para), f"paraphrase leakage: {len(train_prompts & eval_para)}"
    assert not (train_prompts & eval_nb), f"neighborhood leakage: {len(train_prompts & eval_nb)}"

    return {
        "eval_facts": len(cf_eval_facts),
        "eval_unique_subjects": len(eval_subjects),
        "train_pairs": len(cf_contrastive_train),
        "train_unique_subjects": len(train_subjects),
    }


def collate_lm_sequences(
    seqs: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Right-pad variable-length token sequences into ``(inp, tgt, attention_mask)``.

    Uses ``-100`` for padded target positions so ``pad_id == eos_token_id`` never masks valid EOS.
    """
    max_len = max(len(s) for s in seqs)
    batch_n = len(seqs)
    inp = torch.full((batch_n, max_len - 1), pad_id, dtype=torch.long, device=device)
    tgt = torch.full((batch_n, max_len - 1), -100, dtype=torch.long, device=device)
    mask = torch.zeros((batch_n, max_len - 1), dtype=torch.long, device=device)
    for idx, seq in enumerate(seqs):
        n_tok = len(seq) - 1
        if n_tok <= 0:
            continue
        row = torch.tensor(seq, dtype=torch.long, device=device)
        inp[idx, :n_tok] = row[:-1]
        tgt[idx, :n_tok] = row[1:]
        mask[idx, :n_tok] = 1
    return inp, tgt, mask


def collate_contrastive_pairs(
    batch_pairs: list[dict],
    pad_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Collate ``[main_0..B-1, para_0..B-1]`` with explicit ``-100`` target padding."""
    seqs = [p["main_full"] for p in batch_pairs] + [p["para_full"] for p in batch_pairs]
    inp, tgt, mask = collate_lm_sequences(seqs, pad_id, device)
    main_pos = torch.tensor([p["main_readout_pos"] for p in batch_pairs], dtype=torch.long, device=device)
    para_pos = torch.tensor([p["para_readout_pos"] for p in batch_pairs], dtype=torch.long, device=device)
    return inp, tgt, mask, main_pos, para_pos


def lr_with_warmup_cosine(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay multiplier in ``[min_ratio, 1.0]``."""
    if warmup_steps > 0 and step <= warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


@torch.no_grad()
def evaluate_wikitext_ppl_safe(
    model: nn.Module,
    val_chunks: Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> float:
    """Validation perplexity over fixed WikiText-2 chunks using hardware-safe AMP."""
    model.eval()
    dtype = amp_dtype_safe(device)
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(val_chunks), batch_size):
        batch = val_chunks[start : start + batch_size].to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits = model(input_ids=inp, use_cache=False).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        total_loss += float(loss)
        total_tokens += int(tgt.numel())
    return math.exp(total_loss / max(1, total_tokens))


@torch.no_grad()
def evaluate_cf_eval_facts(
    model: nn.Module,
    cases: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[list[int], dict[str, float]]:
    """Evaluate canonical top-1, held-out paraphrase, and neighborhood accuracy on ``cf_eval_facts``."""
    model.eval()
    known_indices: list[int] = []
    can_gt = 0
    para_top1 = para_gt = para_total = 0
    nb_top1 = nb_gt = nb_total = 0

    for start in range(0, len(cases), batch_size):
        chunk = cases[start : start + batch_size]
        logits = next_token_logits_batch(model, [c["prompt_ids"] for c in chunk], pad_id, device)
        preds = logits.argmax(dim=-1).tolist()
        for offset, (pred, case) in enumerate(zip(preds, chunk)):
            if pred == case["true_id"]:
                known_indices.append(start + offset)
            if float(logits[offset, case["true_id"]]) > float(logits[offset, case["new_id"]]):
                can_gt += 1

    # Batched held-out paraphrase evaluation.
    para_prompts: list[list[int]] = []
    para_meta: list[tuple[int, int]] = []
    for case in cases:
        for seq in case["paraphrase_ids"]:
            para_prompts.append(seq)
            para_meta.append((case["true_id"], case["new_id"]))
    for start in range(0, len(para_prompts), batch_size):
        chunk_p = para_prompts[start : start + batch_size]
        chunk_m = para_meta[start : start + batch_size]
        logits = next_token_logits_batch(model, chunk_p, pad_id, device)
        preds = logits.argmax(dim=-1).tolist()
        for offset, (pred, (tid, nid)) in enumerate(zip(preds, chunk_m)):
            para_total += 1
            if pred == tid:
                para_top1 += 1
            if float(logits[offset, tid]) > float(logits[offset, nid]):
                para_gt += 1

    # Batched held-out neighborhood evaluation.
    nb_prompts: list[list[int]] = []
    nb_meta: list[tuple[int, int]] = []
    for case in cases:
        for seq in case["neighborhood_ids"]:
            nb_prompts.append(seq)
            nb_meta.append((case["true_id"], case["new_id"]))
    for start in range(0, len(nb_prompts), batch_size):
        chunk_p = nb_prompts[start : start + batch_size]
        chunk_m = nb_meta[start : start + batch_size]
        logits = next_token_logits_batch(model, chunk_p, pad_id, device)
        preds = logits.argmax(dim=-1).tolist()
        for offset, (pred, (tid, nid)) in enumerate(zip(preds, chunk_m)):
            nb_total += 1
            if pred == tid:
                nb_top1 += 1
            if float(logits[offset, tid]) > float(logits[offset, nid]):
                nb_gt += 1

    n_cases = max(1, len(cases))
    return known_indices, {
        "canonical_known_top1": len(known_indices),
        "canonical_total": len(cases),
        "canonical_top1_acc": len(known_indices) / n_cases,
        "canonical_true_gt_new_acc": can_gt / n_cases,
        "paraphrase_top1_acc": para_top1 / max(1, para_total),
        "paraphrase_true_gt_new_acc": para_gt / max(1, para_total),
        "neighborhood_top1_acc": nb_top1 / max(1, nb_total),
        "neighborhood_true_gt_new_acc": nb_gt / max(1, nb_total),
    }


@torch.no_grad()
def measure_key_geometry(
    model: nn.Module,
    cases: list[dict],
    pad_id: int,
    device: torch.device,
    key_layer: int = SCRATCH_KEY_LAYER,
    rank_cases: list[dict] | None = None,
) -> dict[str, float]:
    """Measure SwiGLU key rank, residual rank, paraphrase alignment, overlap, and Edit SIR."""
    model.eval()
    captured: dict[str, Tensor] = {}

    def _key_pre_hook(_mod, inputs):
        captured["keys"] = inputs[0]

    def _hid_hook(_mod, _inp, out):
        captured["hidden"] = out[0] if isinstance(out, tuple) else out

    h_key = model.model.layers[key_layer].mlp.down_proj.register_forward_pre_hook(_key_pre_hook)
    h_hid = model.model.layers[key_layer].register_forward_hook(_hid_hook)
    try:
        def extract(seq_lists: list[list[int]]) -> tuple[Tensor, Tensor]:
            k_vecs: list[Tensor] = []
            h_vecs: list[Tensor] = []
            for start in range(0, len(seq_lists), 32):
                chunk = seq_lists[start : start + 32]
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
                k_vecs.append(captured["keys"][rows, last].float())
                h_vecs.append(captured["hidden"][rows, last].float())
            return torch.cat(k_vecs, dim=0), torch.cat(h_vecs, dim=0)

        main_keys, main_res = extract([c["prompt_ids"] for c in cases])
        if rank_cases is not None and len(rank_cases) > len(cases):
            rank_keys, rank_res = extract([c["prompt_ids"] for c in rank_cases])
        else:
            rank_keys, rank_res = main_keys, main_res
        main_norm = F.normalize(main_keys, p=2, dim=-1, eps=1e-6)

        para_cos_vals: list[float] = []
        nb_overlap_vals: list[float] = []
        for idx, case in enumerate(cases):
            pk, _ = extract(case["paraphrase_ids"])
            nk, _ = extract(case["neighborhood_ids"])
            pk = F.normalize(pk, p=2, dim=-1, eps=1e-6)
            nk = F.normalize(nk, p=2, dim=-1, eps=1e-6)
            para_cos_vals.append(float((pk @ main_norm[idx]).mean()))
            nb_overlap_vals.append(float((nk @ main_norm[idx]).abs().mean()))

        gram = (main_norm @ main_norm.T).abs()
        n = gram.shape[0]
        off_diag = ~torch.eye(n, dtype=torch.bool, device=device)
        all_overlap = float(gram[off_diag].mean()) if n > 1 else 0.0
        true_ids = torch.tensor([c["true_id"] for c in cases], device=device)
        same_val = (true_ids.unsqueeze(0) == true_ids.unsqueeze(1)) & off_diag
        same_val_overlap = float(gram[same_val].mean()) if bool(same_val.any()) else 0.0
    finally:
        h_key.remove()
        h_hid.remove()

    para_cos = sum(para_cos_vals) / max(1, len(para_cos_vals))
    nb_overlap = sum(nb_overlap_vals) / max(1, len(nb_overlap_vals))
    return {
        "key_layer": key_layer,
        "key_effective_rank": effective_rank(rank_keys),
        "residual_effective_rank": effective_rank(rank_res),
        "rank_sample_size": int(rank_keys.shape[0]),
        "paraphrase_key_cosine": para_cos,
        "neighborhood_key_overlap": nb_overlap,
        "same_value_key_overlap": same_val_overlap,
        "all_pair_key_overlap": all_overlap,
        "edit_sir_neighborhood": para_cos / max(nb_overlap, 1e-6),
        "edit_sir_same_value": para_cos / max(same_val_overlap, 1e-6),
    }


def build_same_value_peer_map(
    all_common_cases: list[dict],
    excluded_case_ids: set[int],
    max_peers: int = 6,
) -> dict[int, list[list[int]]]:
    """Map each ``true_id`` to up to ``max_peers`` known unedited peer prompts sharing ``true_id``."""
    by_val: dict[int, list[list[int]]] = defaultdict(list)
    for case in all_common_cases:
        if case["case_id"] in excluded_case_ids:
            continue
        if len(by_val[case["true_id"]]) < max_peers:
            by_val[case["true_id"]].append(case["prompt_ids"])
    return dict(by_val)


@torch.no_grad()
def _eval_case_controls_extended(
    model: nn.Module,
    case: dict,
    peer_prompt_ids: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> dict:
    """Evaluate official CounterFact paraphrase/neighborhood controls + known same-value peers."""
    nb_logits = next_token_logits_batch(model, case["neighborhood_ids"], pad_id, device)
    nb_logp = nb_logits.softmax(dim=-1).clamp_min(1e-12).log()
    nb_true_gt_new = (nb_logits[:, case["true_id"]] > nb_logits[:, case["new_id"]]).cpu()
    nb_argmax_true = (nb_logits.argmax(dim=-1) == case["true_id"]).cpu()

    para_logits = next_token_logits_batch(model, case["paraphrase_ids"], pad_id, device)
    para_new_gt_true = (para_logits[:, case["new_id"]] > para_logits[:, case["true_id"]]).cpu()
    para_argmax_new = (para_logits.argmax(dim=-1) == case["new_id"]).cpu()

    out = {
        "nb_logp": nb_logp.cpu(),
        "nb_true_gt_new": nb_true_gt_new,
        "nb_argmax_true": nb_argmax_true,
        "para_new_gt_true": para_new_gt_true,
        "para_argmax_new": para_argmax_new,
    }
    if peer_prompt_ids:
        sv_logits = next_token_logits_batch(model, peer_prompt_ids, pad_id, device)
        sv_logp = sv_logits.softmax(dim=-1).clamp_min(1e-12).log()
        out["sv_logp"] = sv_logp.cpu()
        out["sv_true_gt_new"] = (sv_logits[:, case["true_id"]] > sv_logits[:, case["new_id"]]).cpu()
        out["sv_argmax_true"] = (sv_logits.argmax(dim=-1) == case["true_id"]).cpu()
    else:
        empty_b = torch.zeros(0, dtype=torch.bool)
        out["sv_logp"] = torch.zeros((0, 1))
        out["sv_true_gt_new"] = empty_b
        out["sv_argmax_true"] = empty_b
    return out


def run_single_edits_scratch(
    model: nn.Module,
    cases: list[dict],
    peer_map: dict[int, list[list[int]]],
    budgets: list[float],
    pad_id: int,
    device: torch.device,
    edit_layer: int = SCRATCH_EDIT_LAYER,
    edit_step_size: float = 0.15,
    edit_steps: int = 25,
) -> list[dict]:
    """Single-fact ROME-style rank-1 edits on ``layers[edit_layer].mlp.down_proj.weight``."""
    param = model.model.layers[edit_layer].mlp.down_proj.weight
    original = param.detach().clone()
    results: list[dict] = []

    for idx, case in enumerate(cases):
        with torch.no_grad():
            param.copy_(original)
        peers = peer_map.get(case["true_id"], [])
        pre = _eval_case_controls_extended(model, case, peers, pad_id, device)

        for budget in budgets:
            with torch.no_grad():
                param.copy_(original)
            edit = edit_qwen_mlp_weight(
                model,
                edit_layer,
                case["prompt_ids"],
                case["new_id"],
                pad_id,
                device,
                max_norm=budget,
                step_size=edit_step_size,
                max_steps=edit_steps,
                rank_one=True,
                target_probability=0.8,
            )
            post = _eval_case_controls_extended(model, case, peers, pad_id, device)
            nb_kl = (pre["nb_logp"].exp() * (pre["nb_logp"] - post["nb_logp"])).sum(dim=-1)
            pre_nb_ok = pre["nb_true_gt_new"]
            pre_nb_t1 = pre["nb_argmax_true"]
            pre_sv_ok = pre["sv_true_gt_new"]
            pre_sv_t1 = pre["sv_argmax_true"]
            sv_kl = (
                float((pre["sv_logp"].exp() * (pre["sv_logp"] - post["sv_logp"])).sum(dim=-1).mean())
                if pre["sv_logp"].shape[0] > 0
                else 0.0
            )
            results.append(
                {
                    "case_index": idx,
                    "case_id": case["case_id"],
                    "budget": budget,
                    **edit,
                    "para_n": int(post["para_new_gt_true"].numel()),
                    "para_new_gt_true": int(post["para_new_gt_true"].sum()),
                    "para_argmax_new": int(post["para_argmax_new"].sum()),
                    "nb_n": int(pre_nb_ok.numel()),
                    "nb_pre_true_gt_new": int(pre_nb_ok.sum()),
                    "nb_preserved_true_gt_new": int(post["nb_true_gt_new"][pre_nb_ok].sum()),
                    "nb_pre_top1": int(pre_nb_t1.sum()),
                    "nb_preserved_top1": int(post["nb_argmax_true"][pre_nb_t1].sum()),
                    "nb_mean_kl": float(nb_kl.mean()),
                    "sv_n": int(pre_sv_ok.numel()),
                    "sv_pre_true_gt_new": int(pre_sv_ok.sum()),
                    "sv_preserved_true_gt_new": int(post["sv_true_gt_new"][pre_sv_ok].sum()),
                    "sv_pre_top1": int(pre_sv_t1.sum()),
                    "sv_preserved_top1": int(post["sv_argmax_true"][pre_sv_t1].sum()),
                    "sv_mean_kl": sv_kl,
                }
            )
    with torch.no_grad():
        param.copy_(original)
    return results


def run_sequential_edits_scratch(
    model: nn.Module,
    sequences: list[list[dict]],
    peer_map: dict[int, list[list[int]]],
    val_chunks: Tensor,
    seq_budget: float,
    pad_id: int,
    device: torch.device,
    edit_layer: int = SCRATCH_EDIT_LAYER,
    edit_step_size: float = 0.15,
    edit_steps: int = 25,
    checkpoints: tuple[int, ...] = SCRATCH_SEQ_CHECKPOINTS,
) -> list[dict]:
    """Long-horizon sequential rank-1 editing without reset + WikiText-2 PPL drift."""
    param = model.model.layers[edit_layer].mlp.down_proj.weight
    original = param.detach().clone()
    reports: list[dict] = []

    for seq_id, seq_cases in enumerate(sequences):
        with torch.no_grad():
            param.copy_(original)
        pre_controls = [
            _eval_case_controls_extended(model, c, peer_map.get(c["true_id"], []), pad_id, device)
            for c in seq_cases
        ]
        ckpt_rows: list[dict] = []

        for step_num, case in enumerate(seq_cases, start=1):
            step_res = edit_qwen_mlp_weight(
                model,
                edit_layer,
                case["prompt_ids"],
                case["new_id"],
                pad_id,
                device,
                max_norm=seq_budget,
                step_size=edit_step_size,
                max_steps=edit_steps,
                rank_one=True,
                target_probability=0.8,
            )
            if step_num in checkpoints or step_num == len(seq_cases):
                with torch.no_grad():
                    ed_logits = next_token_logits_batch(
                        model, [c["prompt_ids"] for c in seq_cases[:step_num]], pad_id, device
                    )
                    ed_top1 = sum(
                        int(ed_logits[k].argmax()) == seq_cases[k]["new_id"] for k in range(step_num)
                    )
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
                        "wikitext2_val_ppl": ppl,
                        "cumulative_weight_delta_norm": float((param - original).detach().float().norm()),
                    }
                )
        reports.append({"sequence_id": seq_id, "budget": seq_budget, "checkpoints": ckpt_rows})

    with torch.no_grad():
        param.copy_(original)
    return reports
