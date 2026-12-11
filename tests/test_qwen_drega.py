"""CPU unit tests for general-text DirectKeyDREGAAdapter and Qwen-style rank-1 MLP editing."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.qwen_drega import (  # noqa: E402
    QWEN_MODES,
    DirectKeyDREGAAdapter,
    FeatureQueue,
    choose_slot_partition,
    cross_doc_key_interference,
    edit_qwen_mlp_weight,
    same_subject_paraphrase_loss,
    sample_content_positions,
)


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockLayer(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.mlp = _MockSwiGLUMLP(hidden, inter)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + self.mlp(self.ln(x)),)


class _MockQwen(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 64, inter: int = 128, n_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, intermediate_size=inter, num_hidden_layers=n_layers)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_MockLayer(hidden, inter) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)[0]
        logits = self.lm_head(self.model.norm(x))
        return SimpleNamespace(logits=logits)


def test_choose_slot_partition_qwen_hidden_size():
    assert choose_slot_partition(896) == (14, 64)
    assert choose_slot_partition(512) == (8, 64)
    assert choose_slot_partition(64) == (16, 4)


def test_feature_queue_wraps_and_detaches():
    q = FeatureQueue(capacity=5, shape=(4,))
    x = torch.randn(3, 4, requires_grad=True)
    q.enqueue(x)
    assert q.valid().shape == (3, 4)
    assert not q.valid().requires_grad
    q.enqueue(torch.randn(4, 4))
    assert q.valid().shape == (5, 4)


def test_cross_doc_key_interference_ignores_same_document_pairs():
    # Two identical keys from the SAME doc (doc 0) must yield 0 loss when no other doc exists.
    same_doc = torch.ones(2, 8)
    loss = cross_doc_key_interference(same_doc, torch.tensor([0, 0]))
    assert float(loss) == 0.0
    # Two identical keys from DIFFERENT docs must yield 1.0.
    diff_doc = torch.ones(2, 8)
    loss_diff = cross_doc_key_interference(diff_doc, torch.tensor([0, 1]), top_k=8)
    assert abs(float(loss_diff) - 1.0) < 1e-5
    # Hard-collision top_k=1 must focus on the colliding neighbor (cos=1) over orthogonal ones (cos=0).
    keys = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    docs = torch.tensor([0, 1, 2, 3])
    loss_all = float(cross_doc_key_interference(keys, docs, top_k=0))
    loss_top1 = float(cross_doc_key_interference(keys, docs, top_k=1))
    assert loss_top1 > loss_all * 2.0


@pytest.mark.parametrize("mode", QWEN_MODES)
def test_direct_key_drega_adapter_hooks_differentiate_and_clean_up(mode):
    torch.manual_seed(0)
    model = _MockQwen()
    adapter = DirectKeyDREGAAdapter(model, mode=mode, drega_layers=(2, 3), key_layer=2, queue_size=16)

    ids = torch.randint(1, 64, (4, 10))
    mask = torch.ones_like(ids)
    out = model(input_ids=ids, attention_mask=mask)
    assert torch.isfinite(out.logits).all()

    rows, cols, docs = sample_content_positions(mask, tokens_per_seq=2)
    loss, _ = adapter.compute_loss(rows, cols, docs, ramp=1.0, update_queues=True)
    assert torch.isfinite(loss)
    if mode != "vanilla":
        assert loss.requires_grad
        loss.backward()
        grad_gate = model.model.layers[2].mlp.gate_proj.weight.grad
        assert grad_gate is not None and float(grad_gate.abs().sum()) > 0, f"{mode} missed gate_proj"

    adapter.remove()
    assert len(adapter._handles) == 0


def test_edit_qwen_mlp_weight_enforces_cap_and_rank_one():
    torch.manual_seed(1)
    model = _MockQwen()
    param = model.model.layers[2].mlp.down_proj.weight
    before = param.detach().clone()
    res = edit_qwen_mlp_weight(
        model, layer_idx=2, prompt_ids=[1, 2, 3, 4, 5], target_new_id=7, pad_token_id=0,
        device=torch.device("cpu"), max_norm=0.25, step_size=0.1, max_steps=3, rank_one=True,
    )
    assert res["weight_delta_norm"] <= 0.25 + 1e-5
    delta = (param.detach() - before).float()
    sv = torch.linalg.svdvals(delta)
    assert float(sv[1] / sv[0].clamp_min(1e-8)) < 1e-3, "rank-1 update must be rank 1"


def test_same_subject_paraphrase_loss_and_contrastive_pair_step():
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    b = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    loss = same_subject_paraphrase_loss(a, b)
    assert abs(float(loss) - 0.5) < 1e-5
    loss.backward()
    assert a.grad is not None and float(a.grad.abs().sum()) > 0

    torch.manual_seed(2)
    model = _MockQwen()
    adapter = DirectKeyDREGAAdapter(model, mode="direct_key_drega", drega_layers=(2, 3), key_layer=2, queue_size=16)
    ids = torch.randint(1, 64, (8, 9))
    mask = torch.ones_like(ids)
    model(input_ids=ids, attention_mask=mask)
    main_pos = torch.tensor([5, 6, 7, 8])
    para_pos = torch.tensor([4, 5, 6, 7])
    c_loss, stats = adapter.compute_contrastive_pair_loss(main_pos, para_pos, ramp=1.0, pos_weight=1.0)
    assert torch.isfinite(c_loss) and c_loss.requires_grad
    assert "cf_pos_loss" in stats and "cf_neg_loss" in stats and "cf_direct_term" in stats
    c_loss.backward()
    assert float(model.model.layers[2].mlp.gate_proj.weight.grad.abs().sum()) > 0
    adapter.remove()


def test_multilayer_key_layers_and_drega_energy():
    torch.manual_seed(3)
    model = _MockQwen(n_layers=5)
    adapter = DirectKeyDREGAAdapter(
        model,
        mode="direct_key_drega",
        drega_layers=(2, 3, 4),
        key_layers=(1, 2, 3, 4),
        queue_size=16,
    )
    assert adapter.key_layers == (1, 2, 3, 4)
    assert set(adapter.key_queues.keys()) == {"1", "2", "3", "4"}

    ids = torch.randint(1, 64, (8, 9))
    mask = torch.ones_like(ids)
    model(input_ids=ids, attention_mask=mask)
    main_pos = torch.tensor([5, 6, 7, 8])
    para_pos = torch.tensor([4, 5, 6, 7])
    c_loss, stats = adapter.compute_contrastive_pair_loss(
        main_pos, para_pos, ramp=1.0, pos_weight=1.0, pos_margin=0.85, update_queues=True
    )
    assert torch.isfinite(c_loss) and c_loss.requires_grad
    assert "cf_pos_loss" in stats and "cf_neg_loss" in stats
    c_loss.backward()
    for layer_idx in (1, 2, 3, 4):
        g = model.model.layers[layer_idx].mlp.gate_proj.weight.grad
        assert g is not None and float(g.abs().sum()) > 0, f"missing grad at key layer {layer_idx}"
        assert adapter.key_queues[str(layer_idx)].valid().shape[0] == 4

    # Verify E(Z) energy readout without mutating queues.
    with torch.no_grad():
        model(input_ids=ids[:4], attention_mask=mask[:4])
        rows = torch.arange(4)
        energies = adapter.compute_drega_energy(rows, main_pos)
        assert energies.shape == (4,)
        assert torch.isfinite(energies).all()
        assert adapter.slot_queues["2"].valid().shape[0] == 4

    adapter.remove()
    assert len(adapter._handles) == 0
