"""Unit tests for RTN weight/activation quantization, outlier stats, and MC scoring."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.quant_eval import (  # noqa: E402
    evaluate_quantization_suite,
    quantize_activation_per_token,
    quantize_weight_symmetric,
    quantized_model_context,
)


def _tiny_qwen(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        use_cache=False,
    )
    return Qwen2ForCausalLM(cfg).float()


def test_symmetric_quantization_preserves_shape_and_bounds():
    w = torch.randn(32, 64)
    w8 = quantize_weight_symmetric(w, bits=8)
    w4 = quantize_weight_symmetric(w, bits=4, group_size=16)
    assert w8.shape == w.shape and w4.shape == w.shape
    assert float((w8 - w).abs().max()) < float((w4 - w).abs().max())

    x = torch.randn(2, 10, 64)
    x8 = quantize_activation_per_token(x, bits=8)
    assert x8.shape == x.shape and torch.isfinite(x8).all()


def test_quantized_model_context_restores_exact_weights():
    model = _tiny_qwen(seed=1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    chunks = torch.randint(0, 128, (4, 17))
    res = evaluate_quantization_suite(model, chunks, layer_indices=(1, 2), device=torch.device("cpu"), batch_size=2)
    assert set(res["quant_ppl"].keys()) == {"fp", "w8a8", "w4a16_g128", "w4a16_perch", "w4a8_g128"}
    assert "1" in res["outliers"] and res["outliers"]["1"]["key_max_to_rms"] > 0

    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), f"Weight {k} was not restored cleanly!"
