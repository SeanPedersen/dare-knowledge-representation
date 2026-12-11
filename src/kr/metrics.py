"""Pure evaluation metrics for OOD detection, representation geometry, and robustness."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def auroc(scores_id: Tensor, scores_ood: Tensor) -> float:
    """Exact rank-based AUROC where higher scores indicate OOD/novelty."""
    scores_id = scores_id.detach().float().cpu().flatten()
    scores_ood = scores_ood.detach().float().cpu().flatten()
    n_id = scores_id.numel()
    n_ood = scores_ood.numel()
    if n_id == 0 or n_ood == 0:
        return float("nan")

    all_scores = torch.cat([scores_id, scores_ood])
    labels = torch.cat([torch.zeros(n_id), torch.ones(n_ood)])
    order = torch.argsort(all_scores)
    sorted_scores = all_scores[order]
    sorted_labels = labels[order]

    # Average ranks for ties so constant/degenerate scores return exactly 0.5.
    ranks = torch.arange(1, sorted_scores.numel() + 1, dtype=torch.float64)
    unique_vals, inverse, counts = torch.unique_consecutive(sorted_scores, return_inverse=True, return_counts=True)
    if unique_vals.numel() < sorted_scores.numel():
        sum_ranks = torch.zeros(unique_vals.numel(), dtype=torch.float64)
        sum_ranks.scatter_add_(0, inverse, ranks)
        avg_ranks = sum_ranks / counts.to(torch.float64)
        ranks = avg_ranks[inverse]

    ood_rank_sum = ranks[sorted_labels == 1].sum().item()
    return float((ood_rank_sum - n_ood * (n_ood + 1) / 2.0) / (n_id * n_ood))


def fpr_at_95_tpr(scores_id: Tensor, scores_ood: Tensor) -> float:
    """False positive rate on ID samples at the threshold achieving 95% OOD TPR."""
    scores_id = scores_id.detach().float().cpu().flatten()
    scores_ood = scores_ood.detach().float().cpu().flatten()
    threshold = torch.quantile(scores_ood, 0.05)
    return float((scores_id >= threshold).float().mean().item())


def msp_ood_scores(logits: Tensor) -> Tensor:
    """Negative maximum softmax probability (higher = more uncertain/OOD)."""
    probs = F.softmax(logits, dim=-1)
    return -probs.max(dim=-1).values


def energy_ood_scores(logits: Tensor, temperature: float = 1.0) -> Tensor:
    """Free energy score -T * logsumexp(logits / T) (higher = more OOD)."""
    return -temperature * torch.logsumexp(logits / temperature, dim=-1)


def mahalanobis_ood_scores(
    train_latents: Tensor,
    eval_latents: Tensor,
    ridge: float = 1e-3,
) -> Tensor:
    """Global Mahalanobis distance in latent space (strong non-DREGA baseline)."""
    train_flat = train_latents.detach().float().reshape(train_latents.shape[0], -1)
    eval_flat = eval_latents.detach().float().reshape(eval_latents.shape[0], -1)
    mean = train_flat.mean(dim=0, keepdim=True)
    centered = train_flat - mean
    cov = (centered.T @ centered) / max(1, train_flat.shape[0] - 1)
    eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    precision = torch.linalg.pinv(cov + ridge * eye)
    diff = eval_flat - mean
    return torch.einsum("bd,de,be->b", diff, precision, diff)


def knn_ood_scores(train_latents: Tensor, eval_latents: Tensor, k: int = 10) -> Tensor:
    """Mean Euclidean distance to k nearest training latents (L2-normalized)."""
    train_flat = F.normalize(train_latents.detach().float().reshape(train_latents.shape[0], -1), dim=-1)
    eval_flat = F.normalize(eval_latents.detach().float().reshape(eval_latents.shape[0], -1), dim=-1)
    dists = torch.cdist(eval_flat, train_flat)
    k_eff = min(k, train_flat.shape[0])
    return dists.topk(k=k_eff, dim=-1, largest=False).values.mean(dim=-1)


def effective_rank(matrix: Tensor, eps: float = 1e-12) -> float:
    """Effective rank = exp(Shannon entropy of normalized singular values)."""
    mat = matrix.detach().float()
    mat = mat - mat.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(mat)
    probs = singular_values / singular_values.sum().clamp_min(eps)
    probs = probs.clamp_min(eps)
    entropy = -(probs * probs.log()).sum()
    return float(torch.exp(entropy).item())


def linear_cka(x: Tensor, y: Tensor, eps: float = 1e-12) -> float:
    """Linear Centered Kernel Alignment between two representations [N, D1], [N, D2]."""
    x_c = x.detach().float() - x.detach().float().mean(dim=0, keepdim=True)
    y_c = y.detach().float() - y.detach().float().mean(dim=0, keepdim=True)
    hsic_xy = (x_c.T @ y_c).pow(2).sum()
    hsic_xx = (x_c.T @ x_c).pow(2).sum()
    hsic_yy = (y_c.T @ y_c).pow(2).sum()
    return float((hsic_xy / (torch.sqrt(hsic_xx * hsic_yy).clamp_min(eps))).item())


def representation_diagnostics(slots: Tensor) -> dict[str, float]:
    """Compute non-collapse diagnostics across K subvectors [N, K, D]."""
    num_slots = slots.shape[1]
    slot_ranks = [effective_rank(slots[:, k, :]) for k in range(num_slots)]
    full_rank = effective_rank(slots.reshape(slots.shape[0], -1))
    pair_ckas = [
        linear_cka(slots[:, i, :], slots[:, j, :])
        for i in range(num_slots)
        for j in range(i + 1, num_slots)
    ]
    return {
        "mean_slot_erank": sum(slot_ranks) / len(slot_ranks),
        "min_slot_erank": min(slot_ranks),
        "full_erank": full_rank,
        "mean_inter_slot_cka": sum(pair_ckas) / max(1, len(pair_ckas)),
    }
