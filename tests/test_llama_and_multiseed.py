"""CPU unit tests for Llama-3.2-1B utilities, Cholesky null-space projectors, BOS handling, and cap selection."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.continual_eval import run_multiwave_sleep_loop  # noqa: E402
from kr.llama_utils import (  # noqa: E402
    MODEL_PRESETS,
    load_trainable_slice,
    resolve_candidate_model_ids,
    save_trainable_slice,
    select_calibrated_cap,
    verify_model_architecture,
)
from kr.nullspace_edit import (  # noqa: E402
    build_nullspace_projector,
    build_nullspace_projectors_multi,
    edit_qwen_mlp_nullspace_multi,
    estimate_key_covariances_multi,
)
from kr.qwen_drega import DirectKeyDREGAAdapter  # noqa: E402


class _MockSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockLlamaBlock(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.mlp = _MockSwiGLU(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Newer transformers return bare hidden tensor rather than a tuple.
        return x + self.mlp(self.ln(x))


class _MockLlamaLM(nn.Module):
    def __init__(self, vocab: int = 40, hidden: int = 64, inter: int = 128, n_layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="llama",
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=n_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_MockLlamaBlock(hidden, inter) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))


def test_cholesky_projector_matches_eigh_and_supports_low_precision_and_free_covs():
    torch.manual_seed(7)
    x = torch.randn(48, 32)
    cov = (x.T @ x) / 48.0

    # Reference via eigh
    c_sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = torch.linalg.eigh(c_sym)
    eigvals = eigvals.clamp_min(0.0)
    lam = max(1e-6, 0.05 * float(eigvals.mean()))
    ref_p = (eigvecs * (lam / (eigvals + lam)).unsqueeze(0)) @ eigvecs.T

    p_chol, st = build_nullspace_projector(cov, ridge_scale=0.05)
    assert torch.allclose(p_chol, ref_p, atol=1e-4, rtol=1e-4)
    assert abs(st["effective_null_dim"] - float((lam / (eigvals + lam)).sum())) < 1e-3

    covs = {0: cov.clone(), 1: cov.clone()}
    projs, _ = build_nullspace_projectors_multi(covs, ridge_scale=0.05, projector_dtype=torch.bfloat16, free_covs=True)
    assert len(covs) == 0
    assert projs[0].dtype == torch.bfloat16
    assert projs[1].dtype == torch.bfloat16


def test_llama_preset_validation_and_gated_fallback():
    preset = MODEL_PRESETS["llama32_1b"]
    assert resolve_candidate_model_ids(preset, hf_token="") == [
        "unsloth/Llama-3.2-1B",
        "meta-llama/Llama-3.2-1B",
    ]
    assert resolve_candidate_model_ids(preset, hf_token="hf_dummy") == [
        "meta-llama/Llama-3.2-1B",
        "unsloth/Llama-3.2-1B",
    ]
    good_cfg = SimpleNamespace(model_type="llama", num_hidden_layers=16, hidden_size=2048, intermediate_size=8192)
    verify_model_architecture(good_cfg, preset)

    bad_cfg = SimpleNamespace(model_type="qwen2", num_hidden_layers=16, hidden_size=2048, intermediate_size=8192)
    with pytest.raises(ValueError):
        verify_model_architecture(bad_cfg, preset)


def test_select_calibrated_cap_prefers_cleanest_non_over_editing_cap():
    cal = {
        "0.3": {"success_rate": 0.625, "para_gt": 0.65, "nb_top1": 0.94, "nb_kl": 0.04},
        "0.5": {"success_rate": 0.875, "para_gt": 0.95, "nb_top1": 0.89, "nb_kl": 0.11},
        "0.7": {"success_rate": 0.938, "para_gt": 0.88, "nb_top1": 0.81, "nb_kl": 0.26},
    }
    assert select_calibrated_cap(cal, caps=(0.3, 0.5, 0.7)) == 0.5

    cal_tight = {
        "0.3": {"success_rate": 0.938, "para_gt": 0.88, "nb_top1": 0.93, "nb_kl": 0.05},
        "0.5": {"success_rate": 1.0, "para_gt": 0.92, "nb_top1": 0.82, "nb_kl": 0.19},
        "0.7": {"success_rate": 1.0, "para_gt": 0.90, "nb_top1": 0.70, "nb_kl": 0.40},
    }
    assert select_calibrated_cap(cal_tight, caps=(0.3, 0.5, 0.7)) == 0.3


def test_llama_adapter_slice_checkpointing_and_cov_refresh_with_bf16_projectors(tmp_path):
    torch.manual_seed(11)
    device = torch.device("cpu")
    model = _MockLlamaLM(vocab=40, hidden=64, inter=128, n_layers=6)
    adapter = DirectKeyDREGAAdapter(
        model,
        mode="direct_key_drega",
        drega_layers=(3, 4),
        key_layers=(2, 3, 4),
        queue_size=16,
        num_groups=16,
    )
    assert adapter.num_groups == 16 and adapter.slot_dim == 4

    # Verify trainable-slice checkpoint round-trip preserves frozen layers and restores adapted ones.
    slice_path = tmp_path / "base_slice.pt"
    save_trainable_slice(model, slice_path, trainable_start_layer=2)
    orig_l3 = model.model.layers[3].mlp.down_proj.weight.detach().clone()
    with torch.no_grad():
        model.model.layers[3].mlp.down_proj.weight.add_(1.0)
    load_trainable_slice(model, slice_path)
    assert torch.allclose(model.model.layers[3].mlp.down_proj.weight, orig_l3)
    adapter.remove()

    # Verify multi-wave cov_refresh_only works end-to-end with bfloat16 projectors & bare-tensor blocks.
    chunks = torch.randint(3, 35, (6, 10))
    covs = estimate_key_covariances_multi(model, chunks, (2, 3, 4), device, batch_size=3, max_chunks=6)
    projs, _ = build_nullspace_projectors_multi(covs, ridge_scale=0.05, projector_dtype=torch.bfloat16, free_covs=True)
    res_edit = edit_qwen_mlp_nullspace_multi(
        model, (2, 3, 4), [4, 6, 8], [15, 16], pad_token_id=0, device=device,
        projectors=projs, max_total_norm=0.4, step_size=0.15, max_steps=2, rank_one=False,
    )
    assert res_edit["weight_delta_norm"] <= 0.4 + 1e-4

    waves = [
        [
            {
                "case_id": w * 2 + i,
                "prompt_ids": [4 + i, 7 + w, 9],
                "true_id": 12 + i,
                "new_id": 22 + i,
                "paraphrase_ids": [[5 + i, 7 + w, 9]],
                "neighborhood_ids": [[10 + i, 12, 14]],
            }
            for i in range(2)
        ]
        for w in range(2)
    ]
    loop_res = run_multiwave_sleep_loop(
        model,
        waves,
        chunks,
        chunks[:2],
        eval_ppl_fn=lambda _m, _c, _d: 12.0,
        pad_id=0,
        condition="cov_refresh_only",
        layer_indices=(2, 3, 4),
        drega_layers=(3, 4),
        num_groups=16,
        projector_dtype=torch.bfloat16,
        max_total_norm=0.4,
        edit_steps=2,
        device=device,
    )
    assert loop_res["total_edits"] == 4
    assert len(loop_res["stages"]) == 3  # wave1_post_edit, wave1_post_sleep(cov_refresh), wave2_post_edit
