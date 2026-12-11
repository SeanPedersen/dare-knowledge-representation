"""Pure, vectorized loss functions for ANNA and DREGA representation objectives."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor


def anna_loss(
    activations: Tensor,
    k_neighbors: int = 4,
    eps: float = 1e-6,
) -> Tensor:
    """Inter-sample Activation Nearest-Neighbour Alignment (ANNA) loss.

    Batch-normalizes activations per feature, projects to the unit hypersphere,
    and pulls each sample toward its top-k cosine nearest neighbors in the batch.
    Supports both [B, D] dense latents and [B, K, D] factorized latents via a single
    vectorized batched matmul (no Python loop over slots).
    """
    if activations.ndim == 3:
        batch_size, num_slots, _ = activations.shape
        if batch_size <= k_neighbors:
            return activations.new_tensor(0.0)
        mean = activations.mean(dim=0, keepdim=True)
        std = activations.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
        unit = F.normalize((activations - mean) / std, p=2, dim=-1, eps=eps)
        # [K, B, D] @ [K, D, B] -> [K, B, B]
        unit_kbd = unit.transpose(0, 1)
        sim = torch.bmm(unit_kbd, unit_kbd.transpose(1, 2))
        self_mask = torch.eye(batch_size, dtype=torch.bool, device=activations.device).unsqueeze(0)
        sim = sim.masked_fill(self_mask, float("-inf"))
        topk_sim, _ = sim.topk(k=k_neighbors, dim=-1)
        return (1.0 - topk_sim).mean()

    batch_size = activations.shape[0]
    if batch_size <= k_neighbors:
        return activations.new_tensor(0.0)

    mean = activations.mean(dim=0, keepdim=True)
    std = activations.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
    standardized = (activations - mean) / std
    unit_vectors = F.normalize(standardized, p=2, dim=-1, eps=eps)

    similarity = unit_vectors @ unit_vectors.T
    self_mask = torch.eye(batch_size, dtype=torch.bool, device=activations.device)
    similarity = similarity.masked_fill(self_mask, float("-inf"))

    topk_sim, _ = similarity.topk(k=k_neighbors, dim=-1)
    return (1.0 - topk_sim).mean()


def scale_free_factorization_loss(
    slots: Tensor,
    min_std: float = 0.1,
    var_weight: float = 0.25,
    corr_weight: float = 1.0,
    eps: float = 1e-4,
    correlation_exempt_slots: int = 0,
) -> Tensor:
    """Scale-free cross-slot decorrelation using standardized correlation blocks.

    Unlike raw VICReg variance floors (std >= 1.0) that fight weight decay and slow
    early learning, this penalizes cross-slot *correlation* while allowing weight decay
    to naturally compress feature magnitudes (with only a light dead-slot guard).
    Trailing exempt slots keep the variance guard. The original pair denominator
    preserves the coefficient of every remaining cross-slot correlation block.
    """
    batch_size, num_slots, slot_dim = slots.shape
    correlated_slots = num_slots - correlation_exempt_slots
    if correlation_exempt_slots < 0 or (correlation_exempt_slots and correlated_slots < 2):
        raise ValueError("Correlation exemptions must leave at least two slots")
    if batch_size < 2:
        return slots.new_tensor(0.0)

    centered = slots - slots.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + eps)
    var_guard = F.relu(min_std - std).mean()

    normed = (centered / std.unsqueeze(0))[:, :correlated_slots]
    # Exact mathematical equivalent of off-diagonal block Frobenius norm of einsum("bid,bje->ijde")
    # via a single [K*D, K*D] GEMM minus the K diagonal [D, D] blocks (cache-friendly, no 4D tensor).
    denom = float(batch_size - 1)
    flat = normed.reshape(batch_size, correlated_slots * slot_dim)
    full_corr = (flat.T @ flat) / denom
    total_sq = full_corr.pow(2).sum()

    slots_kbd = normed.transpose(0, 1)  # [K, B, D]
    diag_corr = torch.bmm(slots_kbd.transpose(1, 2), slots_kbd) / denom  # [K, D, D]
    diag_sq = diag_corr.pow(2).sum()

    off_pairs = float(num_slots * (num_slots - 1))
    corr_loss = (total_sq - diag_sq).clamp_min(0.0) / (off_pairs * float(slot_dim))
    return var_weight * var_guard + corr_weight * corr_loss


def factorization_loss(
    slots: Tensor,
    var_target: float = 1.0,
    var_weight: float = 1.0,
    cov_weight: float = 1.0,
    eps: float = 1e-4,
) -> Tensor:
    """Prevent slot collapse via per-slot variance floor and cross-slot decorrelation.

    Args:
        slots: Factorized latent tensor of shape [B, K, D].
    """
    batch_size, num_slots, slot_dim = slots.shape
    if batch_size < 2:
        return slots.new_tensor(0.0)

    # Variance floor keeps every feature dimension of every slot alive.
    std = torch.sqrt(slots.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(var_target - std).mean()

    # Penalize cross-slot covariance blocks (i != j) while leaving within-slot dense structure free.
    centered = slots - slots.mean(dim=0, keepdim=True)
    cross_cov = torch.einsum("bid,bje->ijde", centered, centered) / (batch_size - 1)
    off_slot_mask = ~torch.eye(num_slots, dtype=torch.bool, device=slots.device)
    off_slot_blocks = cross_cov[off_slot_mask]  # [K*(K-1), D, D]
    cov_loss = (off_slot_blocks.pow(2).sum(dim=(-2, -1)) / slot_dim).mean()

    return var_weight * var_loss + cov_weight * cov_loss


def projection_orthogonality_loss(weights: Tensor, eps: float = 1e-6) -> Tensor:
    """Soft orthogonality penalty across learned per-slot projection matrices [K, D, H]."""
    num_slots, slot_dim, _ = weights.shape
    if num_slots < 2:
        return weights.new_tensor(0.0)

    normalized = F.normalize(weights, p=2, dim=-1, eps=eps)
    gram = torch.einsum("idh,jeh->ijde", normalized, normalized)
    off_slot_mask = ~torch.eye(num_slots, dtype=torch.bool, device=weights.device)
    return (gram[off_slot_mask].pow(2).sum(dim=(-2, -1)) / slot_dim).mean()


def drega_group_loss(
    grouped: Tensor,
    anti_collapse: str = "infonce",
    temperature: float = 0.2,
    var_target: float = 1.0,
    var_weight: float = 1.0,
    cov_weight: float = 1.0,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """DREGA-Group objective over blind per-slot projections U of shape [B, K, D_u].

    Minimizes intra-sample dispersion across the K projected points while enforcing
    inter-sample anti-collapse across the batch.

    Returns:
        (scalar_loss, per_sample_novelty_score[B])
    """
    batch_size, num_slots, group_dim = grouped.shape

    if anti_collapse == "infonce":
        unit = F.normalize(grouped, p=2, dim=-1, eps=eps)
        # Intrinsic novelty: mean pairwise cosine distance among the K points of each sample.
        intra_sim = torch.einsum("bid,bjd->bij", unit, unit)
        off_slot = ~torch.eye(num_slots, dtype=torch.bool, device=grouped.device)
        novelty = (1.0 - intra_sim[:, off_slot]).mean(dim=-1)

        if batch_size < 2:
            return novelty.mean(), novelty

        flat = unit.reshape(batch_size * num_slots, group_dim)
        logits = (flat @ flat.T) / temperature
        total = batch_size * num_slots
        self_mask = torch.eye(total, dtype=torch.bool, device=grouped.device)
        logits = logits.masked_fill(self_mask, float("-inf"))

        # Positives: other slots belonging to the same sample.
        sample_ids = torch.arange(batch_size, device=grouped.device).repeat_interleave(num_slots)
        pos_mask = (sample_ids.unsqueeze(0) == sample_ids.unsqueeze(1)) & (~self_mask)

        log_probs = F.log_softmax(logits, dim=-1)
        pos_log_probs = log_probs.masked_fill(~pos_mask, 0.0).sum(dim=-1) / (num_slots - 1)
        return -pos_log_probs.mean(), novelty

    if anti_collapse == "vicreg":
        centroid = grouped.mean(dim=1, keepdim=True)
        novelty = (grouped - centroid).pow(2).mean(dim=(1, 2))
        dispersion_loss = novelty.mean()

        if batch_size < 2:
            return dispersion_loss, novelty

        # Variance floor on every slot projection prevents trivial constant collapse.
        slot_std = torch.sqrt(grouped.var(dim=0, unbiased=False) + eps)
        var_loss = F.relu(var_target - slot_std).mean()

        # Decorrelate dimensions of the sample centroid so U-space spans all D_u dims.
        bar = centroid.squeeze(1)
        bar_centered = bar - bar.mean(dim=0, keepdim=True)
        cov = (bar_centered.T @ bar_centered) / (batch_size - 1)
        off_diag = ~torch.eye(group_dim, dtype=torch.bool, device=grouped.device)
        cov_loss = cov[off_diag].pow(2).sum() / group_dim

        return dispersion_loss + var_weight * var_loss + cov_weight * cov_loss, novelty

    raise ValueError(f"Unknown anti_collapse mode: {anti_collapse!r}")


def drega_pred_loss(slots: Tensor, predicted_slots: Tensor) -> tuple[Tensor, Tensor]:
    """DREGA-Pred objective: cross-slot masked prediction with stop-grad on targets.

    Returns:
        (scalar_loss, per_sample_novelty_score[B])
    """
    targets = slots.detach()
    novelty = (predicted_slots - targets).pow(2).mean(dim=(1, 2))
    return novelty.mean(), novelty


def _make_slot_shuffled_negatives(slots: Tensor) -> Tensor:
    """Create chimeric negatives by deranging half of the slots across the batch."""
    batch_size, num_slots, _ = slots.shape
    negatives = slots.clone()
    base_indices = torch.arange(batch_size, device=slots.device)
    # Shuffle slots k >= num_slots // 2 with non-zero cyclic shift + random permutation
    # so every negative mixes real factors from at least two distinct training samples.
    half = max(1, num_slots // 2)
    for slot_idx in range(half, num_slots):
        shift = torch.randint(1, batch_size, (batch_size,), device=slots.device)
        perm = (base_indices + shift) % batch_size
        negatives[:, slot_idx, :] = slots[perm, slot_idx, :]
    return negatives


def drega_ebm_loss(
    energy_fn: Callable[[Tensor], Tensor],
    slots: Tensor,
    margin: float = 1.0,
    energy_reg: float = 1e-2,
) -> tuple[Tensor, Tensor]:
    """DREGA-EBM objective: contrastive margin over bilinear relational energy.

    Returns:
        (scalar_loss, per_sample_novelty_score[B])
    """
    pos_energy = energy_fn(slots)
    if slots.shape[0] < 2:
        return pos_energy.mean(), pos_energy

    neg_slots = _make_slot_shuffled_negatives(slots)
    neg_energy = energy_fn(neg_slots)
    margin_loss = F.softplus(pos_energy - neg_energy + margin).mean()
    reg_loss = energy_reg * (pos_energy.pow(2).mean() + neg_energy.pow(2).mean())
    return margin_loss + reg_loss, pos_energy


def slot_interference_loss(slots: Tensor, eps: float = 1e-6) -> Tensor:
    """Mean squared cosine overlap between different samples inside each slot.

    ``scale_free_factorization_loss`` is a second-order cross-slot statistic: it can be
    driven to zero while two items still occupy the same slot. Editing leakage is a
    function of per-item overlap, so it is penalised directly here.
    """
    z = slots.float()
    batch, num_slots, slot_dim = z.shape
    if batch < 2:
        return z.new_zeros(())
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(eps)
    z_kbd = z.transpose(0, 1)  # [K, B, D]
    # ||Z_k Z_k^T||_F^2 == ||Z_k^T Z_k||_F^2; pick the smaller Gram matrix for cache locality.
    if slot_dim < batch:
        gram = torch.bmm(z_kbd.transpose(1, 2), z_kbd)  # [K, D, D]
    else:
        gram = torch.bmm(z_kbd, z_kbd.transpose(1, 2))  # [K, B, B]
    diag_sq = z.square().sum(dim=-1).square().sum()
    denom = float(batch * (batch - 1) * num_slots)
    return (gram.square().sum() - diag_sq).clamp_min(0.0) / denom


def routing_balance_loss(gate: Tensor) -> Tensor:
    """Switch-style load balance: discourages all items from selecting one slot."""
    fraction = gate.float().mean(dim=0)
    return gate.shape[1] * fraction.square().sum()
