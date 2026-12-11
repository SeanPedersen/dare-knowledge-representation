"""CPU tests for DREGA-Edit v3 arms, exact orthogonal mixing, and key-space geometry."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.bios_editing import alternate_training_ids, profiles_from_corpus  # noqa: E402
from kr.drega_edit import (  # noqa: E402
    KEY_LAYER,
    V3_ARMS,
    build_v3_arm,
    key_signal_to_interference,
    orthogonal_mix_matrix,
    v3_auxiliary_loss,
    vector_interference_loss,
)
from kr.lm import build_factual_lm_corpus  # noqa: E402

DIM = 64
LAYERS = 4
HEADS = 4


@pytest.fixture(scope="module")
def corpus_and_profiles():
    corpus = build_factual_lm_corpus(num_known_people=24, num_unknown_people=8, seed=42)
    return corpus, profiles_from_corpus(corpus)


def test_orthogonal_mix_matrix_is_exact_and_differentiable():
    param = torch.randn(8, 8, requires_grad=True)
    q = orthogonal_mix_matrix(param)
    eye = torch.eye(8)
    assert torch.allclose(q @ q.T, eye, atol=1e-5)
    assert torch.allclose(q.T @ q, eye, atol=1e-5)
    (q * torch.arange(64, dtype=torch.float32).reshape(8, 8)).sum().backward()
    assert param.grad is not None and float(param.grad.abs().sum()) > 0


def test_vector_interference_loss_bounds():
    orth = torch.eye(8)
    same = torch.ones(8, 8)
    assert float(vector_interference_loss(orth)) < 1e-6
    assert abs(float(vector_interference_loss(same)) - 1.0) < 1e-5


def test_key_signal_to_interference_exact_values():
    # Two pairs sharing (attr=0, val=10) are orthogonal; canonical == alternate => SIR huge.
    keys = torch.eye(4)
    stats = key_signal_to_interference(keys, keys, attributes=[0, 0, 1, 1], values=[10, 10, 20, 20])
    assert abs(stats["paraphrase_key_cosine"] - 1.0) < 1e-5
    assert stats["same_value_key_overlap"] < 1e-5
    assert stats["all_pair_key_overlap"] < 1e-5


@pytest.mark.parametrize("name", V3_ARMS)
def test_v3_arms_share_backbone_and_differentiate_into_key_projection(name, corpus_and_profiles):
    corpus, profiles = corpus_and_profiles
    ref = build_v3_arm("vanilla", corpus, DIM, LAYERS, HEADS, None, torch.device("cpu"))
    backbone = {k: v.clone() for k, v in ref.state_dict().items()}
    model = build_v3_arm(name, corpus, DIM, LAYERS, HEADS, backbone, torch.device("cpu"))

    captured = {}
    handle = model.blocks[KEY_LAYER].mlp[1].register_forward_hook(lambda _m, _i, o: captured.setdefault("k", o))
    try:
        rows = alternate_training_ids(corpus, profiles, [0, 1, 2, 3])
        inp = rows[:, :-1]
        logits, _, hidden = model(inp, inp != corpus.pad_id)
        assert torch.isfinite(logits).all()
        aux, _ = v3_auxiliary_loss(name, model, hidden, captured["k"], inp, corpus, 1.0)
        assert torch.isfinite(aux)
        if name != "vanilla":
            assert aux.requires_grad
            aux.backward()
            grad = model.blocks[KEY_LAYER].mlp[0].weight.grad
            assert grad is not None and float(grad.abs().sum()) > 0, f"{name} misses MLP key projection"
    finally:
        handle.remove()
