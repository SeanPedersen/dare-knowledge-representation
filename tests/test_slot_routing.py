"""CPU tests for the on-path keyed SlotMemoryFFN and the v2 experiment arms."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from kr.bios_arms import (  # noqa: E402
    ALL_ARMS,
    BALANCE_WEIGHT,
    HARD_ROUTING_ARMS,
    MEMORY_ARMS,
    SHARED_TARGET,
    answer_positions,
    arm_auxiliary,
    arm_slot_route,
    arm_targets,
    build_arm,
    readout_feature,
    readout_position_index,
    slot_target_name,
)
from kr.bios_editing import alternate_training_ids, profiles_from_corpus, question_prefix  # noqa: E402
from kr.lm import build_factual_lm_corpus  # noqa: E402
from kr.losses import routing_balance_loss  # noqa: E402
from kr.slot_routing import RoutedSlotGPT, top_one_straight_through  # noqa: E402

DIM = 64
LAYERS = 4
HEADS = 4
SLOTS = 16
SLOT_DIM = 8


@pytest.fixture(scope="module")
def corpus_and_profiles():
    corpus = build_factual_lm_corpus(num_known_people=24, num_unknown_people=8, seed=42)
    return corpus, profiles_from_corpus(corpus)


def test_hard_gate_is_one_hot_but_differentiable():
    logits = torch.randn(5, SLOTS, requires_grad=True)
    gate, route = top_one_straight_through(logits)
    assert torch.allclose(gate.sum(-1), torch.ones(5))
    assert torch.equal(gate, torch.nn.functional.one_hot(route, SLOTS).float())
    (gate * torch.arange(SLOTS, dtype=torch.float32)).sum().backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0


def test_dense_gate_is_a_distribution():
    model = RoutedSlotGPT(
        vocab_size=50, max_seq_len=32, d_model=DIM, n_layer=2, n_head=2, num_slots=SLOTS, slot_dim=SLOT_DIM, hard=False
    )
    ids = torch.randint(1, 50, (3, 10))
    with torch.no_grad():
        _, aux, _ = model(ids, ids != 0)
    gate = aux["memory"].gate
    assert torch.allclose(gate.sum(-1), torch.ones(3), atol=1e-5)
    assert float(gate.min()) >= 0.0


def test_balance_loss_prefers_a_spread_router_over_a_collapsed_one():
    collapsed = torch.zeros(64, SLOTS)
    collapsed[:, 0] = 1.0
    uniform = torch.full((64, SLOTS), 1.0 / SLOTS)
    assert float(routing_balance_loss(collapsed)) > float(routing_balance_loss(uniform))


def test_memory_path_reaches_the_logits():
    model = RoutedSlotGPT(
        vocab_size=50, max_seq_len=32, d_model=DIM, n_layer=2, n_head=2, num_slots=SLOTS, slot_dim=SLOT_DIM, hard=True
    )
    ids = torch.randint(1, 50, (2, 10))
    with torch.no_grad():
        base, _, _ = model(ids, ids != 0)
        for weight in model.memory.up_w:
            weight.mul_(1.5)
        scaled, _, _ = model(ids, ids != 0)
    assert float((base - scaled).abs().max()) > 0, "slot memory FFN must contribute to the logits"


def test_keyed_slot_edit_only_touches_the_routed_slot():
    """Under top-1 routing in blocks[-1].mlp, unrouted slots cannot affect readout logits."""
    torch.manual_seed(3)
    model = RoutedSlotGPT(
        vocab_size=50, max_seq_len=32, d_model=DIM, n_layer=2, n_head=2, num_slots=SLOTS, slot_dim=SLOT_DIM, hard=True
    )
    model.eval()
    ids = torch.randint(1, 50, (2, 10))
    mask = ids != 0
    with torch.no_grad():
        base, aux, _ = model(ids, mask)
        route = arm_slot_route("onpath_top1", aux)
        for slot in range(SLOTS):
            if slot not in route.tolist():
                model.memory.up_w[slot].add_(torch.randn_like(model.memory.up_w[slot]) * 5.0)
                model.memory.proj_w[slot].add_(torch.randn_like(model.memory.proj_w[slot]) * 5.0)
        untouched, _, _ = model(ids, mask)
    assert torch.equal(base[:, -1], untouched[:, -1]), "editing unrouted slots must not change readout logits"


def test_answer_positions_find_the_colon(corpus_and_profiles):
    corpus, profiles = corpus_and_profiles
    rows = alternate_training_ids(corpus, profiles, [0, 1]).to("cpu")
    inp = rows[:, :-1]
    usable, colon = answer_positions(inp, corpus)
    seen = inp.gather(1, colon.unsqueeze(1)).squeeze(1)
    assert bool(usable.all()), (usable.tolist(), colon.tolist(), inp[0].tolist())
    assert torch.equal(seen, torch.full_like(seen, corpus.vocab[":"]))
    assert torch.equal(readout_position_index(inp, corpus), colon)


def test_attribution_control_keeps_balance_and_drops_drega_terms(corpus_and_profiles):
    """Without this, a localisation win cannot be credited to DREGA rather than addressing/balance."""
    corpus, profiles = corpus_and_profiles
    with torch.no_grad():
        reference = build_arm("vanilla", corpus, DIM, LAYERS, HEADS, None, torch.device("cpu"))
    backbone = {key: value.clone() for key, value in reference.state_dict().items()}
    rows = alternate_training_ids(corpus, profiles, [0, 1, 2, 3])
    inp, tgt = rows[:, :-1], rows[:, 1:]
    valid = inp.ne(corpus.pad_id)
    qa_rows, _ = answer_positions(inp, corpus)

    totals = {}
    for name in ("onpath_top1", "onpath_top1_nodrega"):
        torch.manual_seed(11)
        model = build_arm(name, corpus, DIM, LAYERS, HEADS, backbone, torch.device("cpu"))
        _, aux, hidden = model(inp, valid)
        total, stats = arm_auxiliary(name, model, aux, hidden, inp, tgt, corpus, 1.0)
        mem = aux["memory"]
        balance = 0.5 * float(routing_balance_loss(mem.all_gate[valid])) + 0.5 * float(
            routing_balance_loss(mem.gate[qa_rows])
        )
        assert stats["rows"] == int(qa_rows.sum()) > 0, name
        totals[name] = (float(total), balance, stats)

    nodrega_total, nodrega_balance, nodrega_stats = totals["onpath_top1_nodrega"]
    drega_total, drega_balance, drega_stats = totals["onpath_top1"]

    assert nodrega_stats["drega_terms"] is False
    assert drega_stats["drega_terms"] is True
    assert abs(nodrega_total - BALANCE_WEIGHT * nodrega_balance) < 1e-5
    assert abs(drega_balance - nodrega_balance) < 1e-5
    assert drega_total > nodrega_total
    assert arm_targets("onpath_top1") == arm_targets("onpath_top1_nodrega")


@pytest.mark.parametrize("hard", (False, True))
def test_memory_is_strictly_causal_and_matches_eval_prefix(hard, corpus_and_profiles):
    """Corrupting tokens after ``Answer :`` must not affect slot values, routing, or readout logits."""
    corpus, profiles = corpus_and_profiles
    torch.manual_seed(7)
    model = RoutedSlotGPT(
        vocab_size=len(corpus.vocab),
        max_seq_len=corpus.seq_len,
        d_model=DIM,
        n_layer=2,
        n_head=2,
        num_slots=SLOTS,
        slot_dim=SLOT_DIM,
        hard=hard,
        pad_token_id=corpus.pad_id,
        answer_token_id=corpus.vocab["Answer"],
        colon_token_id=corpus.vocab[":"],
    )
    model.eval()
    rows = alternate_training_ids(corpus, profiles, [0, 1, 2])
    inp = rows[:, :-1]
    usable, colon = answer_positions(inp, corpus)
    assert bool(usable.all())

    corrupted = inp.clone()
    steps = torch.arange(inp.shape[1]).unsqueeze(0)
    future = steps > colon.unsqueeze(1)
    corrupted = torch.where(future & (inp != corpus.pad_id), torch.full_like(inp, corpus.vocab["."]), corrupted)
    assert not torch.equal(inp, corrupted), "future tokens must differ to test non-leakage"

    with torch.no_grad():
        orig_logits, orig_aux, _ = model(inp, inp != corpus.pad_id)
        corr_logits, corr_aux, _ = model(corrupted, corrupted != corpus.pad_id)

    row_idx = torch.arange(inp.shape[0])
    assert torch.equal(orig_aux["memory"].route, corr_aux["memory"].route)
    assert torch.allclose(orig_aux["memory"].values, corr_aux["memory"].values, atol=1e-6)
    assert torch.allclose(orig_aux["memory"].delta, corr_aux["memory"].delta, atol=1e-6)
    assert torch.allclose(orig_logits[row_idx, colon], corr_logits[row_idx, colon], atol=1e-6)

    prefix = question_prefix(profiles[0], 0, corpus.vocab, variant=1)
    prefix_ids = torch.tensor([prefix], dtype=torch.long)
    with torch.no_grad():
        pref_logits, pref_aux, _ = model(prefix_ids, prefix_ids != corpus.pad_id)
    assert int(pref_aux["memory"].route[0]) == int(orig_aux["memory"].route[0])
    assert torch.allclose(pref_aux["memory"].delta[0], orig_aux["memory"].delta[0], atol=1e-6)
    assert torch.allclose(pref_logits[0, -1], orig_logits[0, int(colon[0])], atol=1e-6)


@pytest.mark.parametrize("name", ALL_ARMS)
def test_every_arm_builds_and_has_finite_differentiable_auxiliary(name, corpus_and_profiles):
    corpus, profiles = corpus_and_profiles
    with torch.no_grad():
        reference = build_arm("vanilla", corpus, DIM, LAYERS, HEADS, None, torch.device("cpu"))
    backbone = {key: value.clone() for key, value in reference.state_dict().items()}
    model = build_arm(name, corpus, DIM, LAYERS, HEADS, backbone, torch.device("cpu"))

    rows = alternate_training_ids(corpus, profiles, [0, 1, 2, 3])
    inp, tgt = rows[:, :-1], rows[:, 1:]
    logits, aux, hidden = model(inp, inp != corpus.pad_id)
    assert torch.isfinite(logits).all()
    loss, stats = arm_auxiliary(name, model, aux, hidden, inp, tgt, corpus, 1.0)
    assert torch.isfinite(loss), name
    if name != "vanilla":
        assert loss.requires_grad, name
        loss.backward()
        assert float(model.blocks[2].mlp[2].weight.grad.abs().sum()) > 0, f"{name} misses the backbone"
    if name in MEMORY_ARMS:
        assert stats["rows"] > 0
        assert model.memory.hard == (name in HARD_ROUTING_ARMS)


def test_shared_and_keyed_targets_are_named_parameters(corpus_and_profiles):
    corpus, _ = corpus_and_profiles
    with torch.no_grad():
        reference = build_arm("vanilla", corpus, DIM, LAYERS, HEADS, None, torch.device("cpu"))
    backbone = {key: value.clone() for key, value in reference.state_dict().items()}
    model = build_arm("onpath_top1", corpus, DIM, LAYERS, HEADS, backbone, torch.device("cpu"))
    names = set(dict(model.named_parameters()))
    assert SHARED_TARGET in names
    for slot in range(SLOTS):
        assert slot_target_name(slot, model.memory_layer) in names
    assert arm_targets("vanilla") == ("shared",)
    assert arm_targets("onpath_dense") == ("shared", "slot")


def test_readout_feature_shapes(corpus_and_profiles):
    corpus, profiles = corpus_and_profiles
    with torch.no_grad():
        reference = build_arm("vanilla", corpus, DIM, LAYERS, HEADS, None, torch.device("cpu"))
    backbone = {key: value.clone() for key, value in reference.state_dict().items()}
    probes = [question_prefix(profiles[0], attribute, corpus.vocab) for attribute in range(5)]
    from exp_bios_editing import batch_prefixes

    for name in ("vanilla", "onpath_top1"):
        model = build_arm(name, corpus, DIM, LAYERS, HEADS, backbone, torch.device("cpu"))
        ids, _ = batch_prefixes(probes, corpus.pad_id, torch.device("cpu"))
        with torch.no_grad():
            _, aux, hidden = model(ids, ids != corpus.pad_id)
        feature = readout_feature(name, aux, hidden, readout_position_index(ids, corpus))
        assert feature.shape == (5, DIM)
        assert torch.isfinite(feature).all()
