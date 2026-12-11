"""On-path keyed slot memory FFN (DREGA-MoE) for the BioS editing comparison.

Motivation (see ``results/exp_bios_ufo_analysis.md``):
1. The DREGA taps in :mod:`kr.lm` are off the inference path, so a slot cannot carry an
   answer and every edit must target a globally shared MLP matrix.
2. An earlier on-path prototype used sequence-wide attention pooling injected only at the
   ``Answer :`` colon through a single shared 32-dim bottleneck. That caused causal
   future-token leakage, starved biographies of memory gradients, and hard-capped output
   rank at 32.

This module replaces the final Transformer block's MLP (``blocks[-1].mlp``) with a
strictly token-wise keyed slot-memory FFN:

    h_t -> router gate g_{t,k}
    h_t -> per-slot projections v_{t,k} = h_t @ proj_w[k]^T + proj_b[k]  (D = 64)
    delta_t = sum_k g_{t,k} * (GELU(v_{t,k}) @ up_w[k]^T)                (full d_model)

Key properties:
- **Strictly causal by construction:** token ``t`` depends only on ``h_t`` (zero future
  token leakage, works identically for biographies, QA probes, and general LM text).
- **Exact slot isolation at readout:** because ``blocks[-1].mlp`` is followed only by
  token-wise ``ln_f`` and ``lm_head``, under straight-through top-1 routing an edit to
  ``blocks[-1].mlp.up_w[j]`` leaves the logits of every prompt routed to ``k != j``
  bit-for-bit unchanged.
- **Full-rank per-slot readout:** each slot has its own ``GELU`` + ``up_w[k]`` expert
  mapping ``D = 64`` back to full ``d_model``, avoiding any shared low-rank bottleneck.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lm import SequenceDREGAGPT


@dataclass
class MemoryOutput:
    """Slot-memory activations captured for losses, geometry, and routing diagnostics."""

    all_values: Tensor  # [B, T, K, D] per-token slot values
    all_gate: Tensor  # [B, T, K] per-token routing weights
    all_route: Tensor  # [B, T] per-token selected slot index
    values: Tensor  # [B, K, D] slot values at readout position
    gate: Tensor  # [B, K] routing weights at readout position (exact one-hot when hard)
    readout: Tensor  # [B, D] gated slot value at readout position
    delta: Tensor  # [B, d_model] residual contribution at readout position
    route: Tensor  # [B] selected slot index at readout position


def top_one_straight_through(weights: Tensor) -> tuple[Tensor, Tensor]:
    """Hard one-hot forward with a soft gradient, so routing stays trainable.

    Grouped as ``hard + (soft - soft.detach())`` so the residual cancels bit-for-bit in
    forward and preserves the exact single-slot isolation guarantee.
    """
    soft = weights.softmax(dim=-1)
    route = soft.argmax(dim=-1)
    hard = F.one_hot(route, soft.shape[-1]).to(soft.dtype)
    return hard + (soft - soft.detach()), route


def readout_positions(input_ids: Tensor, pad_token_id: int, answer_token_id: int, colon_token_id: int) -> Tensor:
    """Per-row readout position (the ``Answer :`` colon when present, else last valid token).

    Used only for diagnostics, geometry logging, and QA-scoped routing balance — never to
    alter the strictly token-wise forward computation of ``SlotMemoryFFN``.
    """
    valid = input_ids.ne(pad_token_id)
    last_valid = (valid.sum(dim=1) - 1).clamp_min(0)
    if answer_token_id < 0:
        return last_valid
    answer = input_ids.eq(answer_token_id) & valid
    has_answer = answer.any(dim=1)
    last_index = input_ids.shape[1] - 1
    colon = (answer.long().argmax(dim=1) + 1).clamp(max=last_index)
    usable = has_answer & valid.gather(1, colon.unsqueeze(1)).squeeze(1)
    usable &= input_ids.gather(1, colon.unsqueeze(1)).squeeze(1).eq(colon_token_id)
    return torch.where(usable, colon, last_valid)


class SlotMemoryFFN(nn.Module):
    """Token-wise keyed slot-memory FFN with independently addressable per-slot matrices.

    Both ``proj_w`` and ``up_w`` are ``ParameterList``s so each slot's expert weights can
    be targeted by name (e.g., ``blocks.3.mlp.up_w.<slot>``).
    """

    def __init__(
        self,
        d_model: int,
        num_slots: int = 16,
        slot_dim: int = 64,
        hard: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.hard = hard

        self.router_norm = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, num_slots)
        self.proj_w = nn.ParameterList(
            [nn.Parameter(torch.empty(slot_dim, d_model)) for _ in range(num_slots)]
        )
        self.proj_b = nn.Parameter(torch.zeros(num_slots, slot_dim))
        self.up_w = nn.ParameterList(
            [nn.Parameter(torch.empty(d_model, slot_dim)) for _ in range(num_slots)]
        )
        self.last_output: tuple[Tensor, Tensor, Tensor, Tensor] | None = None

        for weight in self.proj_w:
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
        for weight in self.up_w:
            nn.init.normal_(weight, std=(slot_dim**-0.5) * 0.5)
        nn.init.normal_(self.router.weight, std=d_model**-0.5)
        nn.init.zeros_(self.router.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        proj = torch.stack(list(self.proj_w))  # [K, D, H]
        up = torch.stack(list(self.up_w))  # [K, H, D]

        gate_logits = self.router(self.router_norm(hidden))  # [B, T, K]
        if self.hard:
            gate, route = top_one_straight_through(gate_logits)
        else:
            gate = gate_logits.softmax(dim=-1)
            route = gate.argmax(dim=-1)

        values = torch.einsum("bth,kdh->btkd", hidden, proj) + self.proj_b
        activated = F.gelu(values)
        # Contract gate before up-projection to avoid materializing [B, T, K, H].
        gated = activated * gate.unsqueeze(-1)
        delta = torch.einsum("btkd,khd->bth", gated, up)

        self.last_output = (values, gate, route, delta)
        return delta


class RoutedSlotGPT(SequenceDREGAGPT):
    """Causal GPT whose final block MLP is a token-wise keyed ``SlotMemoryFFN``."""

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int = 512,
        n_layer: int = 4,
        n_head: int = 8,
        num_slots: int = 16,
        slot_dim: int = 64,
        hard: bool = False,
        pad_token_id: int = 0,
        answer_token_id: int = -1,
        colon_token_id: int = -1,
    ) -> None:
        super().__init__(
            vocab_size,
            max_seq_len,
            d_model=d_model,
            n_layer=n_layer,
            n_head=n_head,
            num_slots=num_slots,
            drega_layers=(),
            use_ebm=False,
        )
        self.pad_token_id = pad_token_id
        self.answer_token_id = answer_token_id
        self.colon_token_id = colon_token_id
        self.memory_layer = n_layer - 1
        self.blocks[self.memory_layer].mlp = SlotMemoryFFN(
            d_model=d_model,
            num_slots=num_slots,
            slot_dim=slot_dim,
            hard=hard,
        )

    @property
    def memory(self) -> SlotMemoryFFN:
        return self.blocks[self.memory_layer].mlp  # type: ignore[return-value]

    def forward(self, input_ids: Tensor, valid_mask: Tensor):
        logits, _, hidden = self.forward_from_embeddings(self.embed_inputs(input_ids), valid_mask)
        assert self.memory.last_output is not None
        all_values, all_gate, all_route, all_delta = self.memory.last_output
        self.memory.last_output = None

        positions = readout_positions(
            input_ids, self.pad_token_id, self.answer_token_id, self.colon_token_id
        )
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        values = all_values[rows, positions]  # [B, K, D]
        gate = all_gate[rows, positions]  # [B, K]
        route = all_route[rows, positions]  # [B]
        delta = all_delta[rows, positions]  # [B, d_model]
        readout = torch.einsum("bk,bkd->bd", gate, values)

        memory = MemoryOutput(
            all_values=all_values,
            all_gate=all_gate,
            all_route=all_route,
            values=values,
            gate=gate,
            readout=readout,
            delta=delta,
            route=route,
        )
        return logits, {"memory": memory}, hidden

    def memory_answer_logits(self, memory: MemoryOutput) -> Tensor:
        """Diagnostic-only standalone readout of the slot delta (not used as a training loss)."""
        with torch.amp.autocast(device_type=memory.delta.device.type, enabled=False):
            return self.lm_head(self.ln_f(memory.delta.float()))
