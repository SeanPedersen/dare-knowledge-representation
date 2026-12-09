"""Synthetic multi-factor benchmarks for Experiment 0 (0A Clustered & 0B Grid)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class SyntheticBenchmark:
    """In-distribution, compositional OOD, and far-OOD splits with factor labels."""

    name: str
    input_dim: int
    num_classes: int
    x_train: Tensor
    y_train: Tensor
    f_train: Tensor
    x_id_val: Tensor
    y_id_val: Tensor
    f_id_val: Tensor
    x_comp_ood: Tensor
    f_comp_ood: Tensor
    x_far_ood: Tensor


def _make_nonlinear_mixer(
    raw_dim: int,
    out_dim: int,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Fixed random orthogonal-ish two-layer mixing weights so factors are entangled in X."""
    w1 = torch.randn(raw_dim, out_dim, generator=generator) / (raw_dim**0.5)
    w2 = torch.randn(out_dim, out_dim, generator=generator) / (out_dim**0.5)
    return w1, w2


def _encode_factors(
    factor_indices: Tensor,
    prototypes: Tensor,
    w1: Tensor,
    w2: Tensor,
    noise_std: float,
    generator: torch.Generator,
) -> Tensor:
    """Map discrete factor tuples [N, F] -> entangled continuous observations [N, out_dim]."""
    num_samples, num_factors = factor_indices.shape
    chunks = [prototypes[f_idx, factor_indices[:, f_idx]] for f_idx in range(num_factors)]
    raw = torch.cat(chunks, dim=-1)  # [N, F * proto_dim]
    mixed = F.tanh(raw @ w1) @ w2 + 0.5 * raw[:, : w2.shape[1]]
    if noise_std > 0.0:
        mixed = mixed + noise_std * torch.randn(mixed.shape, generator=generator)
    return mixed


def build_clustered_clique_benchmark(
    seed: int = 0,
    num_cliques: int = 6,
    values_per_clique: int = 2,
    proto_dim: int = 16,
    samples_per_train_tuple: int = 25,
    samples_per_val_tuple: int = 20,
    noise_std: float = 0.08,
) -> SyntheticBenchmark:
    """Experiment 0A: Clustered / Sparse-Clique Regime.

    F=4 factors, each with num_cliques * values_per_clique known values (+ extra unseen values
    for Far OOD). Each clique defines a localized cluster of 2^4 = 16 valid factor tuples.
    Compositional OOD combines 2 factors from clique c1 and 2 from clique c2 != c1, so 100%
    of individual factor values were seen during training while the combination is novel.
    """
    gen = torch.Generator().manual_seed(seed)
    num_factors = 4
    known_values = num_cliques * values_per_clique
    far_values = 4
    total_values = known_values + far_values

    prototypes = F.normalize(torch.randn(num_factors, total_values, proto_dim, generator=gen), dim=-1)
    raw_dim = num_factors * proto_dim
    out_dim = raw_dim
    w1, w2 = _make_nonlinear_mixer(raw_dim, out_dim, gen)

    train_tuples, train_labels = [], []
    val_tuples, val_labels = [], []

    for clique in range(num_cliques):
        base = clique * values_per_clique
        vals = list(range(base, base + values_per_clique))
        clique_grid = torch.cartesian_prod(*([torch.tensor(vals)] * num_factors))
        perm = torch.randperm(clique_grid.shape[0], generator=gen)
        # Hold out 4 of 16 valid intra-clique combinations for ID generalization test.
        val_part = clique_grid[perm[:4]]
        train_part = clique_grid[perm[4:]]

        train_tuples.append(train_part.repeat_interleave(samples_per_train_tuple, dim=0))
        train_labels.append(torch.full((train_part.shape[0] * samples_per_train_tuple,), clique, dtype=torch.long))
        val_tuples.append(val_part.repeat_interleave(samples_per_val_tuple, dim=0))
        val_labels.append(torch.full((val_part.shape[0] * samples_per_val_tuple,), clique, dtype=torch.long))

    f_train = torch.cat(train_tuples, dim=0)
    y_train = torch.cat(train_labels, dim=0)
    f_id_val = torch.cat(val_tuples, dim=0)
    y_id_val = torch.cat(val_labels, dim=0)

    # Compositional OOD: 2 factors from clique c1, 2 factors from clique c2 != c1.
    num_ood = f_id_val.shape[0]
    c1 = torch.randint(0, num_cliques, (num_ood,), generator=gen)
    c2 = (c1 + torch.randint(1, num_cliques, (num_ood,), generator=gen)) % num_cliques
    offsets = torch.randint(0, values_per_clique, (num_ood, num_factors), generator=gen)
    f_comp_ood = torch.stack(
        [
            c1 * values_per_clique + offsets[:, 0],
            c1 * values_per_clique + offsets[:, 1],
            c2 * values_per_clique + offsets[:, 2],
            c2 * values_per_clique + offsets[:, 3],
        ],
        dim=-1,
    )

    # Far OOD: unseen prototype values for all factors.
    f_far_ood = torch.randint(known_values, total_values, (num_ood, num_factors), generator=gen)

    return SyntheticBenchmark(
        name="0A_clustered_cliques",
        input_dim=out_dim,
        num_classes=num_cliques,
        x_train=_encode_factors(f_train, prototypes, w1, w2, noise_std, gen),
        y_train=y_train,
        f_train=f_train,
        x_id_val=_encode_factors(f_id_val, prototypes, w1, w2, noise_std, gen),
        y_id_val=y_id_val,
        f_id_val=f_id_val,
        x_comp_ood=_encode_factors(f_comp_ood, prototypes, w1, w2, noise_std, gen),
        f_comp_ood=f_comp_ood,
        x_far_ood=_encode_factors(f_far_ood, prototypes, w1, w2, noise_std, gen),
    )


def build_many_to_many_grid_benchmark(
    seed: int = 0,
    num_values: int = 4,
    proto_dim: int = 16,
    samples_per_train_tuple: int = 12,
    samples_per_val_tuple: int = 8,
    noise_std: float = 0.08,
) -> SyntheticBenchmark:
    """Experiment 0B: Dense Many-to-Many Grid Regime (Triangle-Inequality Stress Test).

    F=4 factors, each with 4 values (256 combinations). The 4 diagonal-complement pairs
    (f0 + f1 == 3) are systematically held out as compositional OOD (64 tuples), while
    every individual value appears densely with 3 of the 4 values of every other factor.
    Label depends on all 4 factors so the encoder must preserve all 4 factors.
    """
    gen = torch.Generator().manual_seed(seed)
    num_factors = 4
    far_values = 4
    total_values = num_values + far_values

    prototypes = F.normalize(torch.randn(num_factors, total_values, proto_dim, generator=gen), dim=-1)
    raw_dim = num_factors * proto_dim
    out_dim = raw_dim
    w1, w2 = _make_nonlinear_mixer(raw_dim, out_dim, gen)

    all_grid = torch.cartesian_prod(*([torch.arange(num_values)] * num_factors))
    is_comp_ood = (all_grid[:, 0] + all_grid[:, 1]) == (num_values - 1)
    id_grid = all_grid[~is_comp_ood]
    comp_ood_grid = all_grid[is_comp_ood]

    def label_fn(factors: Tensor) -> Tensor:
        return (factors[:, 0] + 2 * factors[:, 1] + factors[:, 2] + 2 * factors[:, 3]) % 8

    # Train/Val share the valid ID tuples with fresh observation noise to isolate OOD geometry.
    f_train = id_grid.repeat_interleave(samples_per_train_tuple, dim=0)
    y_train = label_fn(f_train)
    f_id_val = id_grid.repeat_interleave(samples_per_val_tuple, dim=0)
    y_id_val = label_fn(f_id_val)

    f_comp_ood = comp_ood_grid.repeat_interleave(samples_per_val_tuple * 3, dim=0)[: f_id_val.shape[0]]
    f_far_ood = torch.randint(num_values, total_values, (f_id_val.shape[0], num_factors), generator=gen)

    return SyntheticBenchmark(
        name="0B_many_to_many_grid",
        input_dim=out_dim,
        num_classes=8,
        x_train=_encode_factors(f_train, prototypes, w1, w2, noise_std, gen),
        y_train=y_train,
        f_train=f_train,
        x_id_val=_encode_factors(f_id_val, prototypes, w1, w2, noise_std, gen),
        y_id_val=y_id_val,
        f_id_val=f_id_val,
        x_comp_ood=_encode_factors(f_comp_ood, prototypes, w1, w2, noise_std, gen),
        f_comp_ood=f_comp_ood,
        x_far_ood=_encode_factors(f_far_ood, prototypes, w1, w2, noise_std, gen),
    )
