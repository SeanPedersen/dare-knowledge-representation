"""Unit tests for the Option 1 from-scratch FineWeb-Edu + WikiText-103 pilot pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_fineweb_scratch_pilot import (  # noqa: E402
    PILOT_ARMS,
    build_pilot_qwen_model,
    evaluate_pilot_arm,
    hash_model_weights,
    train_pilot_arm,
)
from kr.dare_scale import build_content_token_mask  # noqa: E402


class _TinyTokenizer:
    """Minimal word-level tokenizer matching HuggingFace encode/decode contracts for CPU unit tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 0
        self.pad_token_id = 0
        self.bos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        words = text.strip().split()
        if not words:
            return [1]
        return [1 + (sum(ord(ch) for ch in w) % (self.vocab_size - 1)) for w in words]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(f"tok{int(i)}" for i in ids)


def _make_synthetic_cf_cases(tokenizer: _TinyTokenizer, n: int = 4) -> list[dict]:
    cases: list[dict] = []
    for idx in range(n):
        subj = f"Entity{idx}"
        prompt = f"The birthplace of {subj} is"
        para = f"People know {subj} came from"
        nb1 = f"The birthplace of PeerA{idx} is"
        nb2 = f"The birthplace of PeerB{idx} is"
        cases.append(
            {
                "case_id": idx,
                "relation_id": "P19",
                "subject": subj,
                "prompt": prompt,
                "prompt_ids": tokenizer.encode(prompt),
                "target_true": f"City{idx}",
                "target_new": f"Town{idx}",
                "target_true_ids": tokenizer.encode(f"City{idx}"),
                "target_new_ids": tokenizer.encode(f"Town{idx}"),
                "paraphrase_prompts": [para],
                "paraphrase_ids": [tokenizer.encode(para)],
                "neighborhood_prompts": [nb1, nb2],
                "neighborhood_ids": [tokenizer.encode(nb1), tokenizer.encode(nb2)],
                "generation_prompt": prompt,
            }
        )
    return cases


def _make_synthetic_zsre_cases(tokenizer: _TinyTokenizer, n: int = 4) -> list[dict]:
    cases: list[dict] = []
    for idx in range(n):
        subj = f"Author{idx}"
        prompt = f"Where was {subj} born?"
        rep = f"Which city is the birthplace of {subj}?"
        loc = f"Where was Other{idx} born?"
        cases.append(
            {
                "id": idx,
                "subject": subj,
                "prompt": prompt,
                "prompt_ids": tokenizer.encode(prompt),
                "rephrase_prompt": rep,
                "rephrase_ids": tokenizer.encode(rep),
                "target_new": f"NewPlace {idx}",
                "target_new_ids": tokenizer.encode(f"NewPlace {idx}"),
                "locality_prompt": loc,
                "locality_prompt_ids": tokenizer.encode(loc),
                "locality_target": f"OldPlace {idx}",
                "locality_target_ids": tokenizer.encode(f"OldPlace {idx}"),
            }
        )
    return cases


def test_pilot_model_config_and_reproducible_init() -> None:
    m1 = build_pilot_qwen_model(vocab_size=256, eos_token_id=0, seed=7, num_layers=4, hidden_size=128, intermediate_size=256, num_heads=4, num_kv_heads=2)
    m2 = build_pilot_qwen_model(vocab_size=256, eos_token_id=0, seed=7, num_layers=4, hidden_size=128, intermediate_size=256, num_heads=4, num_kv_heads=2)
    assert hash_model_weights(m1) == hash_model_weights(m2)
    assert m1.model.embed_tokens.weight.data_ptr() == m1.lm_head.weight.data_ptr()


def test_pilot_train_matched_batches_and_hook_cleanup() -> None:
    device = torch.device("cpu")
    rng = np.random.default_rng(0)
    train_chunks = rng.integers(1, 256, size=(24, 33), dtype=np.uint16)
    val_tensor = torch.from_numpy(train_chunks[:4].astype(np.int64))
    val_sets = {"fineweb_val": val_tensor, "wt103_val": val_tensor, "wt2_val": val_tensor}
    content_mask = build_content_token_mask(val_tensor, vocab_size=256, top_stopword_count=8, excluded_ids=(0,))

    base = build_pilot_qwen_model(vocab_size=256, eos_token_id=0, seed=3, num_layers=4, hidden_size=128, intermediate_size=256, num_heads=4, num_kv_heads=2)
    init_state = {k: v.clone() for k, v in base.state_dict().items()}

    m_van = build_pilot_qwen_model(vocab_size=256, eos_token_id=0, seed=3, num_layers=4, hidden_size=128, intermediate_size=256, num_heads=4, num_kv_heads=2)
    m_van.load_state_dict(init_state)
    info_van = train_pilot_arm(
        model=m_van,
        arm=PILOT_ARMS["vanilla"],
        train_chunks=train_chunks,
        val_sets=val_sets,
        content_mask=content_mask,
        target_layers=(1, 2),
        total_steps=4,
        micro_batch_size=4,
        grad_accum=2,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        weight_decay=0.01,
        seed=0,
        device=device,
        log_every=2,
        eval_every=4,
    )

    m_dare = build_pilot_qwen_model(vocab_size=256, eos_token_id=0, seed=3, num_layers=4, hidden_size=128, intermediate_size=256, num_heads=4, num_kv_heads=2)
    m_dare.load_state_dict(init_state)
    info_dare = train_pilot_arm(
        model=m_dare,
        arm=PILOT_ARMS["dare_bal"],
        train_chunks=train_chunks,
        val_sets=val_sets,
        content_mask=content_mask,
        target_layers=(1, 2),
        total_steps=4,
        micro_batch_size=4,
        grad_accum=2,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        weight_decay=0.01,
        seed=0,
        device=device,
        log_every=2,
        eval_every=4,
    )

    assert info_van["batch_hash"] == info_dare["batch_hash"]
    for layer in m_dare.model.layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer.mlp.down_proj._forward_pre_hooks) == 0


def test_pilot_full_eval_pipeline_and_weight_restore() -> None:
    device = torch.device("cpu")
    tokenizer = _TinyTokenizer(vocab_size=256)
    model = build_pilot_qwen_model(
        vocab_size=256,
        eos_token_id=0,
        seed=5,
        num_layers=4,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
    )
    before_hash = hash_model_weights(model)

    rng = np.random.default_rng(1)
    chunks = torch.from_numpy(rng.integers(1, 256, size=(8, 33), dtype=np.int64))
    val_sets = {"fineweb_val": chunks[:4], "wt103_val": chunks[:4], "wt2_val": chunks[:4]}
    cf_cases = _make_synthetic_cf_cases(tokenizer, n=4)
    zsre_cases = _make_synthetic_zsre_cases(tokenizer, n=4)

    res = evaluate_pilot_arm(
        model=model,
        tokenizer=tokenizer,
        val_sets=val_sets,
        cov_chunks=chunks,
        cf_cases=cf_cases,
        zsre_cases=zsre_cases,
        mc_suite={},
        target_layers=(1, 2),
        device=device,
        cf_batch_size=2,
        zsre_batch_size=2,
        encore_norm_cap=0.5,
        skip_mc=True,
    )

    assert hash_model_weights(model) == before_hash
    assert res["ppl"]["fineweb_val"] > 0.0
    assert "w4a8_g128" in res["quantization"]["quant_ppl"]
    assert res["cf_alphaedit"]["final"]["step"] == 4
    assert res["cf_encore"]["final"]["step"] == 4
    assert res["zsre_alphaedit"]["final"]["step"] == 4
