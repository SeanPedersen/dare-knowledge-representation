"""Experimental direct residual-stream DREGA for causal language models.

Each block output is passed unchanged to the following block. The auxiliary
loss observes a sampled subset of those very activations, partitioned by channel;
there is no learned projection, attention pooling, or future-token input.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from kr.llm import ModernDREGALLM
from kr.losses import drega_ebm_loss, scale_free_factorization_loss
from kr.modules import BilinearEnergyHead


class DirectDREGALLM(ModernDREGALLM):
    """ModernLLM with direct K-by-D partitions of its residual stream."""

    def __init__(self, *args, direct_layers: tuple[int, ...], num_slots: int = 12,
                 slot_dim: int = 64, sample_positions: int = 4, use_ebm: bool = True,
                 **kwargs) -> None:
        super().__init__(*args, num_slots=num_slots, slot_dim=slot_dim,
                         drega_layers=(), use_ebm=False, **kwargs)
        if self.d_model != num_slots * slot_dim:
            raise ValueError('Direct slots must exactly partition d_model')
        if not direct_layers or any(i < 0 or i >= self.n_layer for i in direct_layers):
            raise ValueError('direct_layers must select valid blocks')
        if sample_positions < 1:
            raise ValueError('sample_positions must be positive')
        self.direct_layers = tuple(sorted(set(direct_layers)))
        self.sample_positions = sample_positions
        # Independent from energy-negative and dropout RNG consumption.
        self.position_generator = torch.Generator(device="cpu").manual_seed(9173)
        self.direct_use_ebm = use_ebm
        self.direct_energies = nn.ModuleDict({
            str(i): BilinearEnergyHead(num_slots, slot_dim, normalize=True)
            for i in self.direct_layers
        }) if use_ebm else nn.ModuleDict()

    def forward_from_embeddings(self, emb: Tensor) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor], Tensor]:
        x = self.emb_drop(emb)
        slots: dict[int, Tensor] = {}
        # Shared sampled positions across examples allow position-matched negatives.
        positions = None
        if self.training:
            positions = torch.randperm(x.shape[1], generator=self.position_generator)[:self.sample_positions].to(x.device)
        for idx, block in enumerate(self.blocks):
            x = block(x, self.rope_cos, self.rope_sin)
            if positions is not None and idx in self.direct_layers:
                slots[idx] = x.index_select(1, positions).reshape(
                    x.shape[0], positions.numel(), self.num_slots, self.slot_dim).float()
        hidden = self.norm_f(x)
        return self.lm_head(hidden), slots, {}, hidden

    def direct_losses(self, slots: dict[int, Tensor]) -> tuple[Tensor, Tensor]:
        """Mean losses over layers; negatives share position but differ in example.

        Decorrelation uses batch x position samples. The energy comparison is
        averaged over positions and uses the existing shuffled-slot objective.
        Per-slot cosine normalization is supplied by BilinearEnergyHead.
        """
        if not slots:
            raise ValueError('direct_losses requires a training-mode forward pass')
        fac, rel = [], []
        for layer, values in slots.items():
            b, p, k, d = values.shape
            if b < 2:
                raise ValueError('at least two sequences are required for negatives')
            fac.append(scale_free_factorization_loss(values.reshape(b * p, k, d)))
            if self.direct_use_ebm:
                energy = self.direct_energies[str(layer)]
                rel.append(torch.stack([drega_ebm_loss(energy, values[:, j], margin=1.)[0]
                                        for j in range(p)]).mean())
        factorization = torch.stack(fac).mean()
        relational = torch.stack(rel).mean() if rel else factorization.new_zeros(())
        return factorization, relational
