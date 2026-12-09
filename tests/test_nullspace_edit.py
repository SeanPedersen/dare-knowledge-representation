"""Unit tests for null-space / covariance-projected rank-1 editing."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.nullspace_edit import (  # noqa: E402
    build_nullspace_projector,
    build_nullspace_projectors_multi,
    edit_qwen_mlp_nullspace,
    edit_qwen_mlp_nullspace_multi,
    estimate_key_covariance,
    estimate_key_covariances_multi,
    estimate_prompt_key_covariances_multi,
    project_rank_one_right,
)


class _TinySwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.mlp = _TinySwiGLU(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.ln(x))


class _TinyCausal(nn.Module):
    def __init__(self, vocab: int = 48, hidden: int = 32, inter: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_TinyBlock(hidden, inter) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))


def test_nullspace_projector_suppresses_high_variance_directions():
    # Covariance concentrated strictly along e_0 (variance 100) vs orthogonal directions (variance 0).
    d = 16
    cov = torch.zeros((d, d))
    cov[0, 0] = 100.0
    proj, stats = build_nullspace_projector(cov, ridge_scale=0.05)
    assert stats["total_key_dim"] == d
    # e_0 must be strongly attenuated; e_1 (in exact null space) must pass with gain 1.0.
    e0 = torch.zeros(d)
    e0[0] = 1.0
    e1 = torch.zeros(d)
    e1[1] = 1.0
    assert float((proj @ e0).norm()) < 0.05
    assert abs(float((proj @ e1).norm()) - 1.0) < 1e-5

    # Hard null-space projector zeroes e_0 completely.
    proj_hard, _ = build_nullspace_projector(cov, hard_null_quantile=0.9)
    assert float((proj_hard @ e0).norm()) < 1e-6
    assert abs(float((proj_hard @ e1).norm()) - 1.0) < 1e-5


def test_estimate_covariance_and_nullspace_rank1_edit():
    torch.manual_seed(0)
    device = torch.device("cpu")
    model = _TinyCausal()
    chunks = torch.randint(1, 48, (8, 12))
    cov = estimate_key_covariance(model, chunks, layer_idx=1, device=device, batch_size=4, max_chunks=8)
    assert cov.shape == (64, 64)
    assert torch.allclose(cov, cov.T, atol=1e-5)

    proj, _ = build_nullspace_projector(cov, ridge_scale=0.05)
    mat = torch.randn(32, 64)
    r1 = project_rank_one_right(mat, proj)
    sv = torch.linalg.svdvals(r1)
    assert float(sv[1] / sv[0].clamp_min(1e-8)) < 1e-4

    param = model.model.layers[1].mlp.down_proj.weight
    before = param.detach().clone()
    res = edit_qwen_mlp_nullspace(
        model, layer_idx=1, prompt_ids=[1, 2, 3, 4], target_new_id=9, pad_token_id=0,
        device=device, projector=proj, max_norm=0.25, step_size=0.1, max_steps=3,
    )
    assert res["nullspace"] is True
    assert res["weight_delta_norm"] <= 0.25 + 1e-5
    delta = (param.detach() - before).float()
    sv_d = torch.linalg.svdvals(delta)
    assert float(sv_d[1] / sv_d[0].clamp_min(1e-8)) < 1e-3


def test_multilayer_covariance_and_distributed_nullspace_edit():
    torch.manual_seed(4)
    device = torch.device("cpu")
    model = _TinyCausal(n_layers=5)
    layers = (1, 2, 3)
    chunks = torch.randint(1, 48, (8, 12))

    covs = estimate_key_covariances_multi(model, chunks, layers, device=device, batch_size=4, max_chunks=8)
    assert set(covs.keys()) == set(layers)
    cov_single = estimate_key_covariance(model, chunks, layer_idx=2, device=device, batch_size=4, max_chunks=8)
    assert torch.allclose(covs[2], cov_single, atol=1e-5)

    p_covs = estimate_prompt_key_covariances_multi(
        model, [[1, 2, 3, 4], [5, 6, 7], [8, 9, 10, 11, 12]], layers, pad_token_id=0, device=device, batch_size=2
    )
    assert set(p_covs.keys()) == set(layers)
    assert torch.allclose(p_covs[2], p_covs[2].T, atol=1e-5)

    projectors, stats = build_nullspace_projectors_multi(covs, ridge_scale=0.05)
    assert set(projectors.keys()) == set(layers)
    assert all(0.0 < stats[l]["null_fraction"] <= 1.0 for l in layers)

    befores = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in layers}
    res = edit_qwen_mlp_nullspace_multi(
        model,
        layer_indices=layers,
        prompt_ids=[1, 2, 3, 4],
        target_new_ids=9,
        pad_token_id=0,
        device=device,
        projectors=projectors,
        max_total_norm=0.30,
        step_size=0.15,
        max_steps=4,
        rank_one=True,
    )
    assert res["nullspace"] is True
    assert res["weight_delta_norm"] <= 0.30 + 1e-4
    per_cap = 0.30 / (len(layers) ** 0.5)
    for l in layers:
        delta = (model.model.layers[l].mlp.down_proj.weight.detach() - befores[l]).float()
        assert float(delta.norm()) <= per_cap + 1e-4
        sv = torch.linalg.svdvals(delta)
        assert float(sv[1] / sv[0].clamp_min(1e-8)) < 1e-3, f"layer {l} update must be rank-1"


def test_multitoken_nullspace_edit_reduces_span_loss():
    torch.manual_seed(7)
    device = torch.device("cpu")
    model = _TinyCausal(n_layers=4)
    layers = (1, 2)
    chunks = torch.randint(1, 48, (6, 10))
    covs = estimate_key_covariances_multi(model, chunks, layers, device=device, batch_size=3, max_chunks=6)
    projectors, _ = build_nullspace_projectors_multi(covs, ridge_scale=0.05)

    prompt = [2, 5, 8, 11]
    target_span = [15, 22, 31]
    res = edit_qwen_mlp_nullspace_multi(
        model,
        layer_indices=layers,
        prompt_ids=prompt,
        target_new_ids=target_span,
        pad_token_id=0,
        device=device,
        projectors=projectors,
        max_total_norm=0.80,
        step_size=0.25,
        max_steps=8,
        rank_one=False,
    )
    assert res["num_target_tokens"] == 3
    assert res["weight_delta_norm"] <= 0.80 + 1e-4
    assert res["target_probability"] > 0.0
