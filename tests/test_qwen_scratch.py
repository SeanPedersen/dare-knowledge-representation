"""Unit tests for from-scratch small Qwen2.5 DREGA pipeline, zero-leakage splits, and editing."""

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_qwen_scratch_drega import train_scratch_arm  # noqa: E402
from kr.qwen_drega import choose_slot_partition  # noqa: E402
from kr.qwen_scratch import (  # noqa: E402
    SCRATCH_ARMS,
    SCRATCH_DREGA_LAYERS,
    SCRATCH_EDIT_LAYER,
    SCRATCH_HIDDEN_SIZE,
    SCRATCH_INTERMEDIATE_SIZE,
    SCRATCH_KEY_LAYER,
    SCRATCH_NUM_HEADS,
    SCRATCH_NUM_KV_HEADS,
    SCRATCH_NUM_LAYERS,
    atomic_json_gz,
    build_same_value_peer_map,
    build_small_qwen_config,
    build_zero_leakage_counterfact_splits,
    collate_contrastive_pairs,
    collate_lm_sequences,
    evaluate_cf_eval_facts,
    lr_with_warmup_cosine,
    measure_key_geometry,
    run_sequential_edits_scratch,
    run_single_edits_scratch,
    verify_zero_leakage,
)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.mlp = _TinySwiGLUMLP(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.ln(x))


class _TinyQwen8L(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64, inter: int = 128, n_layers: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=n_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_TinyLayer(hidden, inter) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))


def _simple_encode(text: str) -> list[int]:
    """Deterministic word-level mock tokenizer (each single word -> 1 token id in 1..120)."""
    return [1 + (abs(hash(tok)) % 120) for tok in text.strip().split() if tok]


def _make_cf_row(case_id: int, subject: str, target_true: str, target_new: str, para: str, nb: list[str]) -> dict:
    return {
        "case_id": case_id,
        "requested_rewrite": {
            "relation_id": "P103",
            "subject": subject,
            "prompt": "The native tongue of {} is",
            "target_true": {"str": target_true},
            "target_new": {"str": target_new},
        },
        "paraphrase_prompts": [para],
        "neighborhood_prompts": nb,
    }


def test_small_qwen_config_matches_spec():
    pytest.importorskip("transformers")
    cfg = build_small_qwen_config(vocab_size=50257, eos_token_id=50256)
    assert cfg.num_hidden_layers == SCRATCH_NUM_LAYERS == 8
    assert cfg.hidden_size == SCRATCH_HIDDEN_SIZE == 512
    assert cfg.intermediate_size == SCRATCH_INTERMEDIATE_SIZE == 2048
    assert cfg.num_attention_heads == SCRATCH_NUM_HEADS == 8
    assert cfg.num_key_value_heads == SCRATCH_NUM_KV_HEADS == 2
    assert cfg.vocab_size == 50257
    assert cfg.pad_token_id == cfg.eos_token_id == 50256
    assert choose_slot_partition(cfg.hidden_size) == (8, 64)


def test_zero_leakage_split_filters_case_subject_para_and_neighbor():
    raw_eval = [
        _make_cf_row(
            1,
            "Alice",
            "French",
            "German",
            "Alice natively speaks",
            ["The native tongue of Bob is", "The native tongue of Carol is"],
        ),
    ]
    raw_train = [
        # Leaks case_id
        _make_cf_row(1, "Zoe", "Spanish", "Italian", "Zoe speaks", ["nb1", "nb2"]),
        # Leaks subject (different casing/whitespace)
        _make_cf_row(2, "  alice ", "French", "Spanish", "Speaking for alice is", ["nb1", "nb2"]),
        # Leaks eval neighborhood prompt
        _make_cf_row(3, "Bob", "French", "Russian", "Bob speaks", ["nb1", "nb2"]),
        # Leaks eval paraphrase prompt
        _make_cf_row(4, "Dave", "French", "Russian", "Alice natively speaks", ["nb1", "nb2"]),
        # Clean disjoint row
        _make_cf_row(5, "Eve", "Japanese", "Polish", "Eve natively speaks", ["nb1", "nb2"]),
        _make_cf_row(6, "Frank", "Korean", "Greek", "Frank natively speaks", ["nb1", "nb2"]),
    ]
    eval_facts, train_pairs = build_zero_leakage_counterfact_splits(
        raw_eval, raw_train, _simple_encode, max_eval=10, max_train_pairs=10
    )
    assert len(eval_facts) == 1
    assert [p["case_id"] for p in train_pairs] == [5, 6]
    stats = verify_zero_leakage(train_pairs, eval_facts)
    assert stats["eval_facts"] == 1 and stats["train_pairs"] == 2

    # Injecting subject leakage must trigger assertion.
    bad_train = list(train_pairs) + [{**train_pairs[0], "case_id": 99, "subject": "ALICE"}]
    with pytest.raises(AssertionError, match="subject leakage"):
        verify_zero_leakage(bad_train, eval_facts)


def test_collate_and_lr_schedule_and_atomic_gz(tmp_path: Path):
    seqs = [[10, 20, 30, 99], [10, 20, 88]]
    inp, tgt, mask = collate_lm_sequences(seqs, pad_id=0, device=torch.device("cpu"))
    assert inp.shape == (2, 3)
    assert int(tgt[0, 2]) == 99 and int(mask[0, 2]) == 1
    assert int(tgt[1, 1]) == 88 and int(tgt[1, 2]) == -100 and int(mask[1, 2]) == 0

    pairs = [
        {"main_full": [10, 20, 30, 99], "para_full": [5, 6, 99], "main_readout_pos": 2, "para_readout_pos": 1},
        {"main_full": [11, 21, 88], "para_full": [7, 8, 9, 88], "main_readout_pos": 1, "para_readout_pos": 2},
    ]
    p_inp, p_tgt, p_mask, m_pos, p_pos = collate_contrastive_pairs(pairs, pad_id=0, device=torch.device("cpu"))
    assert p_inp.shape[0] == 4
    assert int(p_tgt[0, m_pos[0]]) == 99 and int(p_tgt[2, p_pos[0]]) == 99
    assert int(p_tgt[1, m_pos[1]]) == 88 and int(p_tgt[3, p_pos[1]]) == 88
    assert int(p_mask[2, p_pos[0]]) == 1

    assert abs(lr_with_warmup_cosine(1, 100, 10) - 0.1) < 1e-6
    assert abs(lr_with_warmup_cosine(10, 100, 10) - 1.0) < 1e-6
    assert abs(lr_with_warmup_cosine(100, 100, 10, min_ratio=0.1) - 0.1) < 1e-6

    out_path = tmp_path / "sample.json.gz"
    sz = atomic_json_gz(out_path, {"complete": True, "x": 42})
    assert sz == out_path.stat().st_size and sz > 0
    with gzip.open(out_path, "rt") as handle:
        assert json.load(handle)["x"] == 42


def test_paired_scratch_training_and_editing_end_to_end():
    torch.manual_seed(0)
    device = torch.device("cpu")
    model = _TinyQwen8L(vocab=128, hidden=64, inter=128, n_layers=8)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_chunks = torch.randint(1, 120, (16, 16))
    val_chunks = torch.randint(1, 120, (4, 16))
    raw_eval = [
        _make_cf_row(
            100 + i,
            f"EvalSubj{i}",
            f"TrueVal{i % 2}",
            f"NewVal{i % 2}",
            f"Paraphrase EvalSubj{i} tongue",
            [f"NeighborA{i} tongue", f"NeighborB{i} tongue"],
        )
        for i in range(10)
    ]
    raw_train = [
        _make_cf_row(
            200 + i,
            f"TrainSubj{i}",
            f"TrueVal{i % 2}",
            f"NewVal{i % 2}",
            f"Paraphrase TrainSubj{i} tongue",
            [f"TrainNbA{i}", f"TrainNbB{i}"],
        )
        for i in range(12)
    ]
    eval_facts, train_pairs = build_zero_leakage_counterfact_splits(raw_eval, raw_train, _simple_encode)

    args = SimpleNamespace(
        seed=0,
        steps=3,
        warmup_steps=1,
        aux_warmup_steps=2,
        wt_batch_size=4,
        eval_batch_size=4,
        pair_batch_size=4,
        queue_size=32,
        lr=1e-3,
        weight_decay=0.05,
        direct_weight=0.08,
        readout_interf_weight=0.12,
        key_interf_weight=0.8,
        pos_weight=1.0,
        key_top_k=4,
    )

    fingerprints = []
    for arm in SCRATCH_ARMS:
        elapsed, diag, fp, total_tok = train_scratch_arm(
            base_state, model, arm, train_chunks, eval_facts, train_pairs, pad_id=0, args=args, device=device
        )
        assert elapsed >= 0.0 and total_tok > 0
        assert "1" in diag and "3" in diag
        fingerprints.append(fp)
        # Ensure all adapter hooks were cleanly removed.
        for layer_idx in SCRATCH_DREGA_LAYERS:
            assert len(model.model.layers[layer_idx]._forward_hooks) == 0
        assert len(model.model.layers[SCRATCH_KEY_LAYER].mlp.down_proj._forward_pre_hooks) == 0

    assert len(set(fingerprints)) == 1, "All 3 arms must see identical LM batches (matching SHA-256)"

    # Verify evaluation, geometry, single-fact, and sequential editing + clean weight restore.
    known, cf_metrics = evaluate_cf_eval_facts(model, eval_facts, pad_id=0, device=device)
    assert "canonical_top1_acc" in cf_metrics and "paraphrase_top1_acc" in cf_metrics
    geom = measure_key_geometry(model, eval_facts[:6], pad_id=0, device=device, key_layer=SCRATCH_KEY_LAYER)
    assert geom["key_effective_rank"] > 0 and geom["edit_sir_neighborhood"] >= 0

    param = model.model.layers[SCRATCH_EDIT_LAYER].mlp.down_proj.weight
    before_edit = param.detach().clone()
    peer_map = build_same_value_peer_map(eval_facts, excluded_case_ids={c["case_id"] for c in eval_facts[:4]})
    single = run_single_edits_scratch(
        model, eval_facts[:2], peer_map, budgets=[0.2], pad_id=0, device=device,
        edit_layer=SCRATCH_EDIT_LAYER, edit_step_size=0.1, edit_steps=2,
    )
    assert len(single) == 2
    assert torch.allclose(param.detach(), before_edit), "Single-fact edit must restore baseline weight"

    seq = run_sequential_edits_scratch(
        model, [eval_facts[:4]], peer_map, val_chunks, seq_budget=0.2, pad_id=0, device=device,
        edit_layer=SCRATCH_EDIT_LAYER, edit_step_size=0.1, edit_steps=2, checkpoints=(1, 2, 4),
    )
    assert len(seq) == 1 and [c["step"] for c in seq[0]["checkpoints"]] == [1, 2, 4]
    assert torch.allclose(param.detach(), before_edit), "Sequential edit must restore baseline weight"


def test_margin_paraphrase_loss_and_followup_arms_k_and_twostage():
    from kr.qwen_drega import DirectKeyDREGAAdapter, same_subject_paraphrase_loss

    # Margin hinge returns 0 once cosine >= margin, preventing relation-template collapse.
    a = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([[0.8, 0.6], [0.5, 0.8660254]])  # cosines: 0.8 and 0.5
    loss_hinge = same_subject_paraphrase_loss(a, b, margin=0.70)
    assert abs(float(loss_hinge) - 0.10) < 1e-4  # mean(0.0, 0.2) = 0.10

    torch.manual_seed(0)
    device = torch.device("cpu")
    model = _TinyQwen8L(vocab=128, hidden=64, inter=128, n_layers=8)
    for k in (4, 8, 16):
        ad = DirectKeyDREGAAdapter(model, mode="direct_key_drega", drega_layers=(5, 6), key_layer=5, num_groups=k)
        assert ad.num_groups == k and ad.slot_dim == 64 // k
        ad.remove()

    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_chunks = torch.randint(1, 120, (16, 16))
    raw_eval = [
        _make_cf_row(100 + i, f"ES{i}", f"TV{i % 2}", f"NV{i % 2}", f"Para ES{i}", [f"NbA{i}", f"NbB{i}"])
        for i in range(8)
    ]
    raw_train = [
        _make_cf_row(200 + i, f"TS{i}", f"TV{i % 2}", f"NV{i % 2}", f"Para TS{i}", [f"TNbA{i}", f"TNbB{i}"])
        for i in range(8)
    ]
    eval_facts, train_pairs = build_zero_leakage_counterfact_splits(raw_eval, raw_train, _simple_encode)
    args = SimpleNamespace(
        seed=0, steps=4, warmup_steps=1, aux_warmup_steps=2,
        wt_batch_size=4, eval_batch_size=4, pair_batch_size=4, queue_size=32,
        lr=1e-3, weight_decay=0.05, direct_weight=0.08, readout_interf_weight=0.12,
        key_interf_weight=0.8, pos_weight=1.0, key_top_k=4,
    )
    fps = []
    for arm in ("qwen_scratch_twostage_drega", "qwen_scratch_unlabeled_drega_k4", "qwen_scratch_unlabeled_drega_k16"):
        _, _, fp, _ = train_scratch_arm(
            base_state, model, arm, train_chunks, eval_facts, train_pairs, pad_id=0, args=args, device=device
        )
        fps.append(fp)
    assert len(set(fps)) == 1, "Follow-up arms must share identical sampling SHA-256"

