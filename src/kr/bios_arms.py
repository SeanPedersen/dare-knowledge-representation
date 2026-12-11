"""Arm definitions for the BioS on-path slot-memory comparison.

Arms are separable from the runner so the auxiliary objective, readout feature, and edit
target of each arm live in one readable place:

``vanilla``       backbone only, no auxiliary objective
``side_drega``     existing off-path slot taps (kept for continuity with the v1 sweep)
``onpath_dense``  on-path SlotMemoryFFN (blocks[-1].mlp), softmax routing + DREGA objectives
``onpath_top1``   on-path SlotMemoryFFN (blocks[-1].mlp), straight-through top-1 + DREGA
``direct_fixed``  partition-then-mix decorrelation at readout position, low weight

Two attribution controls share the exact ``SlotMemoryFFN`` architecture, routing, load
balancing, and primary next-token objective, but drop all DREGA geometric losses
(factorization, EBM, interference): ``onpath_dense_nodrega`` and ``onpath_top1_nodrega``.
They answer "do DREGA's objectives improve locality beyond keyed addressing + load balance?"

Every keyed-memory arm exposes a per-slot edit target (``blocks.<last>.mlp.up_w.<slot>``);
all arms also expose the shared ``blocks.2.mlp.2.weight`` target on identical facts.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .lm import SequenceDREGAGPT
from .losses import (
    drega_ebm_loss,
    projection_orthogonality_loss,
    routing_balance_loss,
    scale_free_factorization_loss,
    slot_interference_loss,
)
from .modules import BilinearEnergyHead
from .slot_routing import RoutedSlotGPT

ARM_NAMES = ("vanilla", "side_drega", "onpath_dense", "onpath_top1", "direct_fixed")

# Arms whose keyed slot-memory FFN replaces blocks[-1].mlp on the inference path.
# The ``*_nodrega`` controls keep identical architecture, routing, and load-balancing
# hygiene while dropping all DREGA geometric losses (factorization, EBM, interference).
MEMORY_ARMS = ("onpath_dense", "onpath_top1", "onpath_dense_nodrega", "onpath_top1_nodrega")
HARD_ROUTING_ARMS = ("onpath_top1", "onpath_top1_nodrega")
NO_DREGA_ARMS = ("onpath_dense_nodrega", "onpath_top1_nodrega")
ATTRIBUTION_ARMS = NO_DREGA_ARMS
ALL_ARMS = ARM_NAMES + ATTRIBUTION_ARMS

SIDE_LAYERS = (2, 3)
NUM_SLOTS = 16
DIRECT_GROUPS = 8
SHARED_TARGET = "blocks.2.mlp.2.weight"

# Auxiliary weights, kept balanced relative to next-token CE.
FACTORIZATION_WEIGHT = 0.2
ENERGY_WEIGHT = 0.15
ORTHOGONALITY_WEIGHT = 0.05
MEMORY_FAC_WEIGHT = 0.1
MEMORY_ENERGY_WEIGHT = 0.1
INTERFERENCE_WEIGHT = 0.1
BALANCE_WEIGHT = 0.05
DIRECT_WEIGHT = 0.05
MAX_DREGA_TOKENS = 512


def memory_slot_dim(dim: int) -> int:
    """Wide per-slot dimension (64 at d_model=512; scales cleanly down for tiny CPU tests)."""
    return max(4, min(64, dim // 8))


def arm_targets(name: str) -> tuple[str, ...]:
    """Edit regimes available to an arm: the shared matrix and, if keyed, one slot."""
    return ("shared", "slot") if name in MEMORY_ARMS else ("shared",)


def build_arm(
    name: str,
    corpus,
    dim: int,
    layers: int,
    heads: int,
    backbone: dict[str, Tensor] | None,
    device: torch.device,
) -> nn.Module:
    """Instantiate one arm, optionally loading a shared backbone state dict."""
    if name in ("vanilla", "side_drega", "direct_fixed"):
        drega_layers = SIDE_LAYERS if name == "side_drega" else ()
        model: nn.Module = SequenceDREGAGPT(
            vocab_size=len(corpus.vocab),
            max_seq_len=corpus.seq_len,
            d_model=dim,
            n_layer=layers,
            n_head=heads,
            num_slots=8,
            drega_layers=drega_layers,
            use_ebm=name == "side_drega",
            ebm_normalize=True,
        )
    elif name in MEMORY_ARMS:
        slot_dim = memory_slot_dim(dim)
        model = RoutedSlotGPT(
            vocab_size=len(corpus.vocab),
            max_seq_len=corpus.seq_len,
            d_model=dim,
            n_layer=layers,
            n_head=heads,
            num_slots=NUM_SLOTS,
            slot_dim=slot_dim,
            hard=name in HARD_ROUTING_ARMS,
            pad_token_id=corpus.pad_id,
            answer_token_id=corpus.vocab["Answer"],
            colon_token_id=corpus.vocab[":"],
        )
        if name not in NO_DREGA_ARMS:
            model.memory_ebm = BilinearEnergyHead(NUM_SLOTS, slot_dim, normalize=True)
    else:
        raise ValueError(f"Unknown arm {name}")

    if backbone is not None:
        replaced_prefix = f"blocks.{layers - 1}.mlp." if name in MEMORY_ARMS else None
        filtered = {
            key: value
            for key, value in backbone.items()
            if replaced_prefix is None or not key.startswith(replaced_prefix)
        }
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        allowed = _allowed_missing(name, layers)
        if unexpected or any(not any(key.startswith(prefix) for prefix in allowed) for key in missing):
            raise RuntimeError(f"Unmatched backbone keys for {name}: missing={sorted(missing)} unexpected={sorted(unexpected)}")
        if not all(torch.equal(value, model.state_dict()[key]) for key, value in filtered.items()):
            raise RuntimeError("Backbone differs after loading")

    if name == "direct_fixed":
        slot_dim = dim // DIRECT_GROUPS
        model.direct_mix = nn.ParameterList(
            [nn.Parameter(torch.eye(DIRECT_GROUPS) + 0.01 * torch.randn(DIRECT_GROUPS, DIRECT_GROUPS)) for _ in SIDE_LAYERS]
        )
        model.direct_energies = nn.ModuleDict(
            {str(layer): BilinearEnergyHead(DIRECT_GROUPS, slot_dim, normalize=True) for layer in SIDE_LAYERS}
        )
    if any(getattr(module, "dropout", 0) for module in model.modules() if isinstance(getattr(module, "dropout", 0), (int, float))):
        raise RuntimeError("Dropout must stay disabled for every arm")
    return model.to(device)


def _allowed_missing(name: str, layers: int) -> tuple[str, ...]:
    if name == "side_drega":
        return ("drega_taps.",)
    if name in MEMORY_ARMS:
        return (f"blocks.{layers - 1}.mlp.", "memory_ebm.")
    if name == "direct_fixed":
        return ("direct_mix.", "direct_energies.")
    return ()


def answer_positions(inp: Tensor, corpus) -> tuple[Tensor, Tensor]:
    """Rows containing an ``Answer:`` probe, and the colon index that predicts the value."""
    valid = inp.ne(corpus.pad_id)
    answer = inp.eq(corpus.vocab["Answer"]) & valid
    has_answer = answer.any(dim=1)
    last_index = inp.shape[1] - 1
    colon = (answer.long().argmax(dim=1) + 1).clamp(max=last_index)
    colon_token = inp.gather(1, colon.unsqueeze(1)).squeeze(1)
    usable = has_answer & valid.gather(1, colon.unsqueeze(1)).squeeze(1)
    usable &= colon_token.eq(corpus.vocab[":"])
    return usable, colon


def _sample_valid_slots(all_values: Tensor, valid_mask: Tensor, max_tokens: int = MAX_DREGA_TOKENS) -> Tensor:
    """Deterministically subsample valid token slots [N, K, D] for well-conditioned DREGA stats."""
    flat = all_values[valid_mask]
    if flat.shape[0] <= max_tokens:
        return flat.float()
    stride = max(1, flat.shape[0] // max_tokens)
    return flat[::stride][:max_tokens].float()


def arm_auxiliary(
    name: str,
    model: nn.Module,
    out,
    hidden: list[Tensor],
    inp: Tensor,
    tgt: Tensor,
    corpus,
    ramp: float,
) -> tuple[Tensor, dict]:
    """Arm-specific auxiliary objective; primary next-token CE is identical for all arms."""
    zero = next(model.parameters()).new_zeros((), dtype=torch.float32)
    if name == "vanilla":
        return zero, {}

    if name == "side_drega":
        total = zero
        for layer in SIDE_LAYERS:
            values = out[layer].float()
            tap = model.drega_taps[str(layer)]
            total = total + (
                FACTORIZATION_WEIGHT * scale_free_factorization_loss(values)
                + ORTHOGONALITY_WEIGHT * projection_orthogonality_loss(tap.proj_w.float())
                + ENERGY_WEIGHT * drega_ebm_loss(tap.ebm, values, margin=1.0)[0]
            ) / len(SIDE_LAYERS)
        return ramp * total, {}

    if name in MEMORY_ARMS:
        memory = out["memory"]
        valid = inp.ne(corpus.pad_id)
        qa_rows, _ = answer_positions(inp, corpus)
        qa_count = int(qa_rows.sum())

        total = zero
        if name not in NO_DREGA_ARMS:
            sampled = _sample_valid_slots(memory.all_values, valid)
            readout_vals = memory.values[qa_rows].float() if qa_count >= 2 else memory.values.float()
            total = total + (
                MEMORY_FAC_WEIGHT * scale_free_factorization_loss(sampled)
                + MEMORY_ENERGY_WEIGHT * drega_ebm_loss(model.memory_ebm, sampled, margin=1.0)[0]
                + INTERFERENCE_WEIGHT * slot_interference_loss(readout_vals)
            )

        if memory.gate.shape[1] > 1:
            all_balance = routing_balance_loss(memory.all_gate[valid])
            if qa_count >= 2:
                qa_balance = routing_balance_loss(memory.gate[qa_rows])
                balance = 0.5 * all_balance + 0.5 * qa_balance
            else:
                balance = all_balance
            total = total + BALANCE_WEIGHT * balance

        route_ref = memory.route[qa_rows] if qa_count >= 2 else memory.route
        occupancy = route_ref.long().bincount(minlength=memory.gate.shape[1]).float() / max(1, route_ref.numel())
        stats = {
            "rows": qa_count,
            "route_entropy": float(-(occupancy * occupancy.clamp_min(1e-8).log()).sum()),
            "drega_terms": name not in NO_DREGA_ARMS,
        }
        return ramp * total, stats

    if name == "direct_fixed":
        total = zero
        rows = torch.arange(inp.shape[0], device=inp.device)
        positions = readout_position_index(inp, corpus)
        for index, layer in enumerate(SIDE_LAYERS):
            z = hidden[layer][rows, positions].float().reshape(-1, DIRECT_GROUPS, model.d_model // DIRECT_GROUPS)
            mixed = torch.einsum("bkd,kj->bjd", z, model.direct_mix[index].float())
            total = total + (
                FACTORIZATION_WEIGHT * scale_free_factorization_loss(mixed)
                + ENERGY_WEIGHT * drega_ebm_loss(model.direct_energies[str(layer)], mixed, margin=1.0)[0]
            ) / len(SIDE_LAYERS)
        return ramp * DIRECT_WEIGHT * total, {}

    raise ValueError(f"Unknown arm {name}")


def readout_position_index(inp: Tensor, corpus) -> Tensor:
    """Last prompt position when no ``Answer:`` probe is present, else the colon."""
    usable, colon = answer_positions(inp, corpus)
    last = (inp.ne(corpus.pad_id).sum(dim=1) - 1).clamp_min(0)
    return torch.where(usable, colon, last)


def readout_feature(name: str, out, hidden: list[Tensor], positions: Tensor) -> Tensor:
    """The feature an edit has to move: the slot FFN delta, or the residual at readout.

    Both are in d_model space so overlap and rank are comparable across arms.
    """
    if name in MEMORY_ARMS:
        return out["memory"].delta.float()
    rows = torch.arange(hidden[-1].shape[0], device=hidden[-1].device)
    return hidden[-1][rows, positions].float()


def arm_slot_route(name: str, out) -> Tensor | None:
    """Routing decision at readout position for a keyed-memory arm, else ``None``."""
    if name not in MEMORY_ARMS:
        return None
    return out["memory"].route


def slot_target_name(slot: int, layer: int = 3) -> str:
    """Named parameter for slot ``slot``'s expert output matrix in ``blocks.<layer>.mlp``."""
    return f"blocks.{int(layer)}.mlp.up_w.{int(slot)}"
