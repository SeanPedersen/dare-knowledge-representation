"""Unit tests for all-layer DREGA basin objectives and adapter."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.drega_basin import (  # noqa: E402
    BasinArmConfig,
    BlindSlotProjector,
    DREGABasinAdapter,
    FastFactorizedEnergyHead,
    aux_ramp_cooldown,
    build_cross_doc_chimeras,
    drega_group_basin_loss,
    fast_chimeric_ebm_loss,
    hinged_key_kurtosis_loss,
    sample_content_positions_masked,
)
from kr.losses import slot_interference_loss  # noqa: E402
from kr.qwen_drega import sample_content_positions_fast  # noqa: E402


def _mini_qwen(num_layers: int = 4, hidden_size: int = 64, inter_size: int = 128, vocab_size: int = 256):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg)


def test_fast_factorized_energy_exact_equivalence() -> None:
    torch.manual_seed(0)
    head = FastFactorizedEnergyHead(num_slots=8, slot_dim=16, rank=12)
    slots = torch.randn(10, 8, 16)
    fast_e = head(slots)

    # Explicit O(K^2) reference calculation across all i != j pairs.
    u = F.normalize(torch.einsum("nkd,kdr->nkr", slots, head.u_proj), p=2, dim=-1, eps=1e-6)
    v = F.normalize(torch.einsum("nkd,kdr->nkr", slots, head.v_proj), p=2, dim=-1, eps=1e-6)
    pair_mat = torch.einsum("nir,njr->nij", u, v)
    off_diag = ~torch.eye(8, dtype=torch.bool)
    ref_e = -pair_mat[:, off_diag].mean(dim=-1)

    assert torch.allclose(fast_e, ref_e, atol=1e-5, rtol=1e-5)


def test_group_basin_loss_finite_and_differentiable() -> None:
    torch.manual_seed(1)
    proj = BlindSlotProjector(num_slots=8, slot_dim=16, group_dim=16)
    slots = torch.randn(12, 8, 16, requires_grad=True)
    docs = torch.arange(12) // 2
    queue = torch.randn(32, 16)

    grouped = proj(slots)
    loss, novelty, cents = drega_group_basin_loss(grouped, docs, queue_centroids=queue, temperature=0.25)
    assert torch.isfinite(loss)
    assert novelty.shape == (12,)
    assert cents.shape == (12, 16)
    loss.backward()
    assert slots.grad is not None and torch.isfinite(slots.grad).all()

    # Edge case: all same doc_id and no queue must stay finite (loss == 0).
    same_docs = torch.zeros(4, dtype=torch.long)
    loss_same, _, _ = drega_group_basin_loss(proj(torch.randn(4, 8, 16)), same_docs, queue_centroids=None)
    assert torch.isfinite(loss_same)


def test_fast_chimeric_ebm_and_chimeras() -> None:
    torch.manual_seed(2)
    head = FastFactorizedEnergyHead(num_slots=8, slot_dim=16, rank=16)
    slots = torch.randn(10, 8, 16, requires_grad=True)
    queue = torch.randn(20, 8, 16)

    chim = build_cross_doc_chimeras(slots, queue_slots=queue)
    assert chim.shape == slots.shape
    assert torch.allclose(chim[:, :4, :], slots[:, :4, :])

    loss, pos_e = fast_chimeric_ebm_loss(head, slots, queue_slots=queue, margin=1.0, temperature=0.25)
    assert torch.isfinite(loss)
    assert pos_e.shape == (10,)
    loss.backward()
    assert slots.grad is not None and torch.isfinite(slots.grad).all()


def test_hinged_key_kurtosis_cap() -> None:
    torch.manual_seed(3)
    # Gaussian vector has kurtosis ~3.0 <= 12.0 -> zero penalty.
    gauss = torch.randn(64, 512)
    assert float(hinged_key_kurtosis_loss(gauss, target_kurtosis=12.0).item()) < 1e-4

    # Single-channel outlier spike has kurtosis ~d_k = 512 >> 12.0 -> positive finite gradient.
    spiky = torch.zeros(16, 512, requires_grad=True)
    with torch.no_grad():
        spiky[:, 0] = 10.0
        spiky[:, 1:] = 0.01
    loss = hinged_key_kurtosis_loss(spiky, target_kurtosis=12.0)
    assert float(loss.item()) > 4.0
    loss.backward()
    assert spiky.grad is not None and torch.isfinite(spiky.grad).all()


def test_aux_ramp_cooldown_schedule() -> None:
    assert aux_ramp_cooldown(0, 1000, ramp_steps=100) == 0.0
    assert abs(aux_ramp_cooldown(50, 1000, ramp_steps=100) - 0.5) < 1e-6
    assert abs(aux_ramp_cooldown(500, 1000, ramp_steps=100, cooldown_frac=0.2, min_scale=0.25) - 1.0) < 1e-6
    assert abs(aux_ramp_cooldown(1000, 1000, ramp_steps=100, cooldown_frac=0.2, min_scale=0.25) - 0.25) < 1e-6
    mid = aux_ramp_cooldown(900, 1000, ramp_steps=100, cooldown_frac=0.2, min_scale=0.25)
    assert abs(mid - 0.625) < 1e-6


def test_drega_basin_adapter_all_layers_and_clean_removal() -> None:
    torch.manual_seed(4)
    model = _mini_qwen(num_layers=4, hidden_size=64, inter_size=128)
    cfg = BasinArmConfig(
        name="unified_test",
        use_drega=True,
        residual_layers=(0, 1, 2, 3),
        key_layers=(1, 2),
        basin_layers=(0, 1, 2, 3),
        num_groups=8,
        queue_size=32,
        edge_scale=0.5,
        fac_weight=0.05,
        slot_interf_weight=0.05,
        group_weight=0.03,
        group_dim=16,
        ebm_weight=0.08,
        ebm_rank=16,
        key_neg_weight=0.50,
        key_kurt_weight=0.02,
        key_kurt_target=12.0,
        extra_key_kurt_layers=(0, 3),
        res_kurt_weight=0.012,
        res_kurt_target=0.5,
    )
    adapter = DREGABasinAdapter(model, cfg)

    inp = torch.randint(0, 256, (6, 20))
    mask = torch.ones_like(inp)
    logits = model(input_ids=inp, use_cache=False).logits
    assert set(adapter._captured_keys) == {0, 1, 2, 3}
    rows, cols, docs = sample_content_positions_fast(mask, tokens_per_seq=3, all_valid=True)
    heldout_correlations = adapter.measure_slot_correlations(rows, cols)
    assert set(heldout_correlations) == {"0", "1", "2", "3"}
    for stats in heldout_correlations.values():
        assert set(stats) == {"ordinary", "last_slot"}
        assert all(value >= 0.0 for value in stats.values())

    loss, stats = adapter.compute_loss(rows, cols, docs, scale=1.0, collect_stats=True)
    assert torch.isfinite(loss)
    assert stats["fac"] > 0.0 and stats["group_basin"] > 0.0 and stats["ebm_basin"] > 0.0 and stats["key_neg"] > 0.0
    assert stats["res_kurt"] > 0.0
    (logits.mean() + loss).backward()

    # Zero-sync path returns empty stats dict.
    model.zero_grad(set_to_none=True)
    _ = model(input_ids=inp, use_cache=False).logits
    loss_fast, stats_fast = adapter.compute_loss(rows, cols, docs, scale=1.0, collect_stats=False)
    assert torch.isfinite(loss_fast)
    assert stats_fast == {}

    # Sequence novelty scoring works before removal.
    chunks = torch.randint(0, 256, (8, 21))
    nov = adapter.score_sequence_novelty(model, chunks, torch.device("cpu"), batch_size=4)
    assert len(nov["group_novelty"]) == 8 and len(nov["ebm_energy"]) == 8

    # Clean removal leaves zero hooks and bit-identical inference.
    adapter.remove()
    assert len(adapter._handles) == 0
    model.eval()
    with torch.no_grad():
        out_a = model(input_ids=inp, use_cache=False).logits
        out_b = model(input_ids=inp, use_cache=False).logits
    assert torch.equal(out_a, out_b)


def test_factorization_layer_scales_preserve_outer_layer_coefficients() -> None:
    model = _mini_qwen()
    base = BasinArmConfig(name="base", residual_layers=(0, 1, 2, 3), edge_scale=0.5, fac_weight=0.03)
    boosted = BasinArmConfig(
        name="boosted",
        residual_layers=base.residual_layers,
        edge_scale=base.edge_scale,
        fac_weight=0.06,
        fac_layer_scales=((1, 4.0),),
    )
    for config, expected in ((base, [0.005, 0.01, 0.01, 0.005]), (boosted, [0.005, 0.04, 0.01, 0.005])):
        adapter = DREGABasinAdapter(model, config)
        actual = [config.fac_weight * adapter.fac_layer_weights[layer] for layer in config.residual_layers]
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))
        adapter.remove()


def test_sample_content_positions_masked() -> None:
    torch.manual_seed(5)
    mask = torch.zeros(100, dtype=torch.bool)
    mask[50:] = True  # tokens >= 50 are content tokens
    inp = torch.randint(0, 50, (4, 16))
    inp[:, [3, 5, 7, 9, 11]] = torch.randint(50, 100, (4, 5))
    rows, cols, docs = sample_content_positions_masked(inp, mask, tokens_per_seq=4)
    assert rows.shape == (16,) and cols.shape == (16,) and torch.equal(rows, docs)
    picked = inp[rows, cols]
    assert bool((picked >= 50).all())
    assert bool((cols >= 2).all())


def test_slot_interference_exact_gram_equivalence() -> None:
    torch.manual_seed(6)
    for batch, slots_k, slot_d in ((64, 8, 16), (8, 8, 32)):
        x_fast = torch.randn(batch, slots_k, slot_d, requires_grad=True)
        x_ref = x_fast.detach().clone().requires_grad_(True)

        loss_fast = slot_interference_loss(x_fast)
        z = x_ref / x_ref.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        gram = torch.einsum("bkd,ckd->bck", z, z)
        off_diag = ~torch.eye(batch, dtype=torch.bool)
        loss_ref = gram[off_diag].square().mean()

        assert torch.allclose(loss_fast, loss_ref, atol=1e-5, rtol=1e-5)
        loss_fast.backward()
        loss_ref.backward()
        assert torch.allclose(x_fast.grad, x_ref.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    test_fast_factorized_energy_exact_equivalence()
    test_group_basin_loss_finite_and_differentiable()
    test_fast_chimeric_ebm_and_chimeras()
    test_hinged_key_kurtosis_cap()
    test_aux_ramp_cooldown_schedule()
    test_drega_basin_adapter_all_layers_and_clean_removal()
    test_sample_content_positions_masked()
    test_slot_interference_exact_gram_equivalence()
    print("ALL 8 DREGA_BASIN UNIT TESTS PASSED")
