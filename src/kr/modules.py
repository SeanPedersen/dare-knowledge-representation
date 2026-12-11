"""Neural network modules for factorized latent representations and DREGA heads."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FactorizedLatent(nn.Module):
    """Project a backbone hidden vector [B, H] into K dense subvectors [B, K, D]."""

    def __init__(self, hidden_dim: int, num_slots: int, slot_dim: int, mode: str = "learned") -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.mode = mode

        if mode == "learned":
            self.weight = nn.Parameter(torch.empty(num_slots, slot_dim, hidden_dim))
            self.bias = nn.Parameter(torch.zeros(num_slots, slot_dim))
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        elif mode == "reshape":
            if hidden_dim != num_slots * slot_dim:
                raise ValueError(f"Reshape mode requires hidden_dim == K*D ({num_slots * slot_dim}), got {hidden_dim}")
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        else:
            raise ValueError(f"Unknown partitioning mode: {mode!r}")

    def forward(self, hidden: Tensor) -> Tensor:
        if self.mode == "reshape":
            return hidden.view(hidden.shape[0], self.num_slots, self.slot_dim)
        return torch.einsum("bh,kdh->bkd", hidden, self.weight) + self.bias


class BlindSlotGroupingHead(nn.Module):
    """K strictly independent per-slot 2-layer MLPs mapping Z [B, K, D] -> U [B, K, D_u].

    Implemented with batched einsum contractions for GPU cache locality and zero
    cross-slot information leakage.
    """

    def __init__(self, num_slots: int, slot_dim: int, hidden_dim: int, group_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(num_slots, slot_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_slots, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_slots, hidden_dim, group_dim))
        self.b2 = nn.Parameter(torch.zeros(num_slots, group_dim))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for slot_idx in range(self.w1.shape[0]):
            nn.init.kaiming_uniform_(self.w1[slot_idx].T, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[slot_idx].T, a=math.sqrt(5))

    def forward(self, slots: Tensor) -> Tensor:
        hidden = F.gelu(torch.einsum("bkd,kdh->bkh", slots, self.w1) + self.b1)
        return torch.einsum("bkh,khu->bku", hidden, self.w2) + self.b2


class MaskedSlotPredictor(nn.Module):
    """Predict each slot z_i solely from the remaining K-1 slots Z_{-i}.

    Uses a per-slot masked linear-MLP over concatenated slots with the self-slot
    zeroed out, preventing trivial identity copying.
    """

    def __init__(self, num_slots: int, slot_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.w1 = nn.Parameter(torch.empty(num_slots, num_slots * slot_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_slots, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_slots, hidden_dim, slot_dim))
        self.b2 = nn.Parameter(torch.zeros(num_slots, slot_dim))

        # Fixed binary mask zeroing each slot's own slice in its predictor input.
        mask = torch.ones(num_slots, num_slots, slot_dim)
        for slot_idx in range(num_slots):
            mask[slot_idx, slot_idx, :] = 0.0
        self.register_buffer("self_mask", mask.view(num_slots, num_slots * slot_dim))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for slot_idx in range(self.w1.shape[0]):
            nn.init.kaiming_uniform_(self.w1[slot_idx].T, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[slot_idx].T, a=math.sqrt(5))

    def forward(self, slots: Tensor) -> Tensor:
        flat = slots.reshape(slots.shape[0], self.num_slots * self.slot_dim)
        masked_w1 = self.w1 * self.self_mask.unsqueeze(-1)
        hidden = F.gelu(torch.einsum("bm,kmh->bkh", flat, masked_w1) + self.b1)
        return torch.einsum("bkh,khd->bkd", hidden, self.w2) + self.b2


class BilinearEnergyHead(nn.Module):
    """Pairwise bilinear compatibility energy E(Z) = -mean_{i<j} (z_i^T M_{ij} z_j)."""

    def __init__(self, num_slots: int, slot_dim: int, normalize: bool = False) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.normalize = normalize
        self.interactions = nn.Parameter(torch.empty(num_slots, num_slots, slot_dim, slot_dim))
        nn.init.normal_(self.interactions, std=1.0 / math.sqrt(slot_dim))
        pair_mask = torch.triu(torch.ones(num_slots, num_slots, dtype=torch.bool), diagonal=1)
        self.register_buffer("pair_mask", pair_mask)

    def forward(self, slots: Tensor) -> Tensor:
        if self.normalize:
            slots = F.normalize(slots, p=2, dim=-1, eps=1e-6)
            scale = math.sqrt(self.slot_dim)
        else:
            scale = 1.0 / math.sqrt(self.slot_dim)
        # Unit-variance pairwise scores [B, K, K] at init for both raw and cosine modes.
        pair_scores = torch.einsum("bid,ijde,bje->bij", slots, self.interactions, slots) * scale
        return -pair_scores[:, self.pair_mask].mean(dim=-1)


class StructuredMLPClassifier(nn.Module):
    """Compact MLP backbone with factorized K x D latent space and optional DREGA head."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        num_slots: int = 4,
        slot_dim: int = 16,
        drega_variant: str = "none",
        group_dim: int = 16,
        partition_mode: str = "learned",
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.drega_variant = drega_variant

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.latent = FactorizedLatent(hidden_dim, num_slots, slot_dim, mode=partition_mode)
        self.classifier = nn.Linear(num_slots * slot_dim, num_classes)

        self.group_head: BlindSlotGroupingHead | None = None
        self.pred_head: MaskedSlotPredictor | None = None
        self.ebm_head: BilinearEnergyHead | None = None

        if drega_variant == "group":
            self.group_head = BlindSlotGroupingHead(num_slots, slot_dim, hidden_dim=slot_dim * 2, group_dim=group_dim)
        elif drega_variant == "pred":
            self.pred_head = MaskedSlotPredictor(num_slots, slot_dim, hidden_dim=slot_dim * 2)
        elif drega_variant == "ebm":
            self.ebm_head = BilinearEnergyHead(num_slots, slot_dim)
        elif drega_variant != "none":
            raise ValueError(f"Unknown drega_variant: {drega_variant!r}")

    def encode_slots(self, x: Tensor) -> Tensor:
        return self.latent(self.encoder(x))

    def classify_slots(self, slots: Tensor) -> Tensor:
        return self.classifier(slots.reshape(slots.shape[0], -1))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        slots = self.encode_slots(x)
        logits = self.classify_slots(slots)
        return logits, slots
