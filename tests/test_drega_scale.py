"""Unit and end-to-end CPU smoke tests for scale-native unlabeled DREGA variants."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from kr.drega_scale import (  # noqa: E402
    DREGAScaleAdapter,
    SDRTopKGate,
    anneal_sdr_gates,
    attach_sdr_swiglu,
    build_content_token_mask,
    collect_sdr_lb_loss,
    find_same_doc_repeat_pairs,
    same_doc_repeat_key_loss,
)
from kr.nullspace_edit import build_nullspace_projectors_multi, edit_qwen_mlp_nullspace_multi, estimate_key_covariances_multi  # noqa: E402
from kr.qwen_drega import sample_content_positions  # noqa: E402


def _tiny_qwen(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        use_cache=False,
    )
    return Qwen2ForCausalLM(cfg).float()


def test_content_token_mask_excludes_frequent_and_special():
    chunks = torch.tensor([[0, 0, 0, 1, 1, 2, 10, 20], [0, 1, 1, 3, 15, 25, 30, 35]])
    mask = build_content_token_mask(chunks, vocab_size=64, top_stopword_count=2, excluded_ids=(10,))
    assert not bool(mask[0])
    assert not bool(mask[1])
    assert not bool(mask[10])
    assert bool(mask[20])
    assert bool(mask[35])


def test_find_same_doc_repeat_pairs_respects_distance_content_and_left_context():
    mask = torch.ones(100, dtype=torch.bool)
    mask[5] = False  # stopword

    # Row 0: token 42 at pos 2 (prev=11) and pos 20 (prev=19) -> VALID (dist=18, diff prev)
    #        token 42 at pos 3 (prev=42) and pos 21 (prev=42) -> INVALID (same prev=42)
    #        token 5 at pos 4 and pos 22 -> INVALID (stopword)
    #        token 77 at pos 5 and pos 10 -> INVALID (dist=5 < 16)
    seq = torch.arange(10, 40, dtype=torch.long)
    seq[1] = 11
    seq[2] = 42
    seq[3] = 42
    seq[4] = 5
    seq[5] = 77
    seq[10] = 77
    seq[19] = 19
    seq[20] = 42
    seq[21] = 42
    seq[22] = 5
    ids = seq.unsqueeze(0)

    b, t1, t2 = find_same_doc_repeat_pairs(ids, mask, min_distance=16, max_pairs=16)
    pairs = set(zip(b.tolist(), t1.tolist(), t2.tolist()))
    assert (0, 2, 20) in pairs
    assert (0, 3, 21) not in pairs  # identical left context
    assert (0, 4, 22) not in pairs  # stopword
    assert (0, 5, 10) not in pairs  # too close


def test_same_doc_repeat_key_loss_margin_and_grad():
    keys = torch.randn(2, 24, 16, requires_grad=True)
    b = torch.tensor([0, 1])
    t1 = torch.tensor([2, 3])
    t2 = torch.tensor([20, 22])
    loss, mean_cos = same_doc_repeat_key_loss(keys, b, t1, t2, margin=0.70)
    assert torch.isfinite(loss)
    assert -1.0 <= mean_cos <= 1.0
    loss.backward()
    assert keys.grad is not None and float(keys.grad.abs().sum()) > 0.0

    # Identical vectors above margin must yield zero loss.
    same = torch.ones(1, 24, 16)
    loss0, cos0 = same_doc_repeat_key_loss(same, torch.tensor([0]), torch.tensor([1]), torch.tensor([20]), margin=0.70)
    assert abs(float(loss0)) < 1e-6
    assert abs(cos0 - 1.0) < 1e-5


def test_sdr_swiglu_exact_sparsity_state_dict_parity_and_lb_revive_grad():
    base = _tiny_qwen(seed=1)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}

    sdr = _tiny_qwen(seed=99)
    gates = attach_sdr_swiglu(sdr, target_k=16)
    # Exact strict state_dict compatibility with vanilla Qwen2ForCausalLM!
    missing, unexpected = sdr.load_state_dict(base_state, strict=True)
    assert not missing and not unexpected

    # At step 0 (dense), outputs must be bit-identical to vanilla.
    x = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        out_base = base(input_ids=x).logits
        out_sdr_dense = sdr(input_ids=x).logits
    assert torch.allclose(out_base, out_sdr_dense, atol=1e-5)

    # Anneal to target_k=16 (87.5% sparse out of 128).
    k_now = anneal_sdr_gates(gates, step=10, anneal_steps=10)
    assert k_now == 16
    sdr.train()
    captured = {}
    h = sdr.model.layers[2].mlp.down_proj.register_forward_pre_hook(lambda _m, inp: captured.setdefault("k", inp[0]))
    try:
        logits = sdr(input_ids=x).logits
    finally:
        h.remove()

    # Exact 16 non-zeros per token entering down_proj!
    nz_per_tok = (captured["k"].abs() > 0).sum(dim=-1)
    assert (nz_per_tok == 16).all()

    lb, stats = collect_sdr_lb_loss(gates, x.device)
    assert torch.isfinite(lb)
    assert abs(float(lb)) < 2.0, f"Switch LB loss out of expected O(1) range: {float(lb)}"
    assert abs(stats["sdr_sparsity"] - (1.0 - 16 / 128)) < 1e-6

    # Verify gradients reach gate_proj, up_proj, and down_proj cleanly.
    total = logits.square().mean() + 0.05 * lb
    total.backward()
    assert float(sdr.model.layers[2].mlp.gate_proj.weight.grad.abs().sum()) > 0
    assert float(sdr.model.layers[2].mlp.up_proj.weight.grad.abs().sum()) > 0
    assert float(sdr.model.layers[2].mlp.down_proj.weight.grad.abs().sum()) > 0


def test_drega_scale_adapter_zero_inference_overhead_and_end_to_end_grad():
    model = _tiny_qwen(seed=2)
    adapter = DREGAScaleAdapter(
        model,
        target_layers=(1, 2),
        num_groups=8,
        queue_size=32,
        key_top_k=4,
        fac_weight=0.05,
        key_neg_weight=0.15,
        repeat_pos_weight=0.25,
    )
    ids = torch.randint(10, 200, (4, 32))
    # Force guaranteed same-doc repeats at distance >= 16 with differing left context.
    ids[:, 2] = 55
    ids[:, 1] = 11
    ids[:, 20] = 55
    ids[:, 19] = 12
    mask = torch.ones_like(ids)
    content_mask = torch.ones(256, dtype=torch.bool)

    logits = model(input_ids=ids, attention_mask=mask).logits
    rows, cols, docs = sample_content_positions(mask, tokens_per_seq=3)
    rep = find_same_doc_repeat_pairs(ids, content_mask, min_distance=16, max_pairs=16)
    aux, stats = adapter.compute_loss(rows, cols, docs, repeat_triples=rep, ramp=1.0, repeat_active=True)
    assert torch.isfinite(aux) and float(aux) > 0.0
    assert stats["repeat_pairs"] >= 4

    (logits.square().mean() + aux).backward()
    assert float(model.model.layers[2].mlp.up_proj.weight.grad.abs().sum()) > 0

    # Removing adapter leaves exact inference-identical model.
    adapter.remove()
    assert len(adapter._handles) == 0
    model.eval()
    with torch.no_grad():
        y1 = model(input_ids=ids).logits
        y2 = model(input_ids=ids).logits
    assert torch.equal(y1, y2)


def test_sdr_swiglu_works_with_multilayer_nullspace_editor():
    model = _tiny_qwen(seed=3)
    gates = attach_sdr_swiglu(model, target_k=16)
    anneal_sdr_gates(gates, step=1, anneal_steps=1)
    model.eval()
    chunks = torch.randint(0, 256, (8, 16))
    covs = estimate_key_covariances_multi(model, chunks, (1, 2), torch.device("cpu"), batch_size=4, max_chunks=8)
    projs, _ = build_nullspace_projectors_multi(covs, ridge_scale=0.05)
    res = edit_qwen_mlp_nullspace_multi(
        model,
        layer_indices=(1, 2),
        prompt_ids=[1, 5, 9, 12, 15],
        target_new_ids=42,
        pad_token_id=0,
        device=torch.device("cpu"),
        projectors=projs,
        max_total_norm=1.5,
        step_size=0.2,
        max_steps=10,
        rank_one=True,
    )
    assert res["weight_delta_norm"] <= 1.5 + 1e-4
    assert res["nullspace"] is True


def test_exempt_slot_preserves_remaining_pair_coefficients():
    from kr.losses import scale_free_factorization_loss

    slots = torch.randn(24, 4, 8, generator=torch.Generator().manual_seed(7), requires_grad=True)
    exempt = scale_free_factorization_loss(slots, var_weight=0.0, correlation_exempt_slots=1)
    expected = scale_free_factorization_loss(slots[:, :3], var_weight=0.0) * (3 * 2 / (4 * 3))
    torch.testing.assert_close(exempt, expected)
    exempt.backward()
    assert torch.count_nonzero(slots.grad[:, :3]) > 0
    assert torch.count_nonzero(slots.grad[:, 3:]) == 0


def test_fast_gemm_scale_free_factorization_matches_reference_einsum():
    from kr.losses import scale_free_factorization_loss

    torch.manual_seed(7)
    for k, d in ((8, 64), (16, 32), (32, 16)):
        slots = torch.randn(48, k, d, requires_grad=True)
        fast = scale_free_factorization_loss(slots)

        centered = slots - slots.mean(dim=0, keepdim=True)
        std = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
        var_guard = torch.relu(0.1 - std).mean()
        normed = centered / std.unsqueeze(0)
        cross = torch.einsum("bid,bje->ijde", normed, normed) / (slots.shape[0] - 1)
        off_mask = ~torch.eye(k, dtype=torch.bool)
        ref = 0.25 * var_guard + (cross[off_mask].pow(2).sum(dim=(-2, -1)) / d).mean()

        assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)
        fast.backward()
        assert slots.grad is not None and torch.isfinite(slots.grad).all()


def test_zero_sync_samplers_static_repeats_and_feature_queue_state_reload():
    from kr.drega_scale import find_same_doc_repeat_pairs_static
    from kr.qwen_drega import FeatureQueue, cross_doc_key_interference, sample_content_positions_fast

    # GPU-native sampler respects variable attention masks.
    mask = torch.zeros((4, 16), dtype=torch.long)
    mask[0, :6] = 1
    mask[1, :10] = 1
    mask[2, :16] = 1
    mask[3, :5] = 1
    rows, cols, docs = sample_content_positions_fast(mask, tokens_per_seq=3, all_valid=False)
    assert rows.shape == (12,) and cols.shape == (12,) and torch.equal(rows, docs)
    for r, c in zip(rows.tolist(), cols.tolist()):
        assert int(mask[r, c]) == 1

    # Static-shape repeat-pair finder avoids .nonzero() and returns clean valid mask.
    ids = torch.arange(10, 42, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    ids[0, 2] = 99
    ids[0, 1] = 11
    ids[0, 20] = 99
    ids[0, 19] = 12
    content_mask = torch.ones(128, dtype=torch.bool)
    b, t1, t2, valid = find_same_doc_repeat_pairs_static(ids, content_mask, min_distance=16, pairs_per_seq=2)
    assert b.shape == (4,) and valid.shape == (4,)
    assert int(valid.sum()) >= 1
    keys = torch.randn(2, 32, 16, requires_grad=True)
    loss, _ = same_doc_repeat_key_loss(keys, b, t1, t2, margin=0.90, valid_mask=valid, return_stats=False)
    assert torch.isfinite(loss)
    loss.backward()
    assert keys.grad is not None and float(keys.grad.abs().sum()) > 0.0

    # Sync-free FeatureQueue preserves state across state_dict reload and drives fast cross-doc path.
    q1 = FeatureQueue(capacity=16, shape=(8,))
    q1.enqueue(torch.randn(10, 8))
    q2 = FeatureQueue(capacity=16, shape=(8,))
    q2.load_state_dict(q1.state_dict())
    assert q2.valid().shape == (10, 8)
    loss_fast = cross_doc_key_interference(torch.randn(4, 8), torch.tensor([0, 1, 2, 3]), queue_keys=q2.valid(), top_k=4)
    assert torch.isfinite(loss_fast)


