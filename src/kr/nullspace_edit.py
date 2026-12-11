"""Null-space / covariance-projected rank-1 MLP editing (MEMIT / AlphaEdit style).

Estimates the uncentered SwiGLU key covariance ``C = (1/N) K^T K`` on unlabeled
general-domain prose (e.g. WikiText-2) and constructs a smooth Tikhonov null-space
projector ``P = lambda * (C + lambda * I)^{-1}`` (or hard null-space projector
dropping eigenvectors with variance above ``null_threshold``).

Right-multiplying each rank-1 weight update ``ΔW = u v^T`` by ``P`` (``v -> P v``)
concentrates edits into the null space of preserved general-domain keys while
preserving exact Frobenius norm caps for apples-to-apples comparison against ROME rank-1.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bios_editing import rank_one_component
from .qwen_drega import next_token_logits_batch


@torch.no_grad()
def estimate_key_covariances_multi(
    model: nn.Module,
    token_chunks: Tensor,
    layer_indices: tuple[int, ...],
    device: torch.device,
    batch_size: int = 8,
    max_chunks: int = 32,
) -> dict[int, Tensor]:
    """Estimate uncentered second-moment matrices ``C_l = E[k_l k_l^T]`` in a single pass."""
    layers = tuple(int(l) for l in layer_indices)
    if not layers:
        raise ValueError("layer_indices must be non-empty")
    model.eval()
    captured: dict[int, Tensor] = {}
    handles = []

    for layer_idx in layers:
        def _pre_hook(_mod, inputs, idx=layer_idx):
            captured[idx] = inputs[0]
        handles.append(model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_pre_hook))

    covs: dict[int, Tensor] = {}
    total_tokens = 0
    try:
        n_chunks = min(len(token_chunks), max_chunks)
        for start in range(0, n_chunks, batch_size):
            batch = token_chunks[start : start + batch_size].to(device)
            inp = batch[:, :-1]
            model(input_ids=inp, use_cache=False)
            batch_tokens = 0
            for layer_idx in layers:
                keys = captured[layer_idx].detach().float().reshape(-1, captured[layer_idx].shape[-1])
                if layer_idx not in covs:
                    covs[layer_idx] = torch.zeros(
                        (keys.shape[-1], keys.shape[-1]), dtype=torch.float32, device=device
                    )
                covs[layer_idx].addmm_(keys.T, keys)
                batch_tokens = int(keys.shape[0])
            total_tokens += batch_tokens
            captured.clear()
    finally:
        for h in handles:
            h.remove()

    if not covs or total_tokens == 0:
        raise ValueError("No tokens processed while estimating key covariances")
    for layer_idx in layers:
        covs[layer_idx].div_(float(total_tokens))
    return covs


@torch.no_grad()
def estimate_prompt_key_covariances_multi(
    model: nn.Module,
    prompt_id_lists: list[list[int]],
    layer_indices: tuple[int, ...],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> dict[int, Tensor]:
    """Estimate readout-position key covariances ``C_l = (1/N) sum k_{l,i} k_{l,i}^T`` over prompts."""
    layers = tuple(int(l) for l in layer_indices)
    if not layers or not prompt_id_lists:
        raise ValueError("layer_indices and prompt_id_lists must be non-empty")
    model.eval()
    captured: dict[int, Tensor] = {}
    handles = []

    for layer_idx in layers:
        def _pre_hook(_mod, inputs, idx=layer_idx):
            captured[idx] = inputs[0]
        handles.append(model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_pre_hook))

    covs: dict[int, Tensor] = {}
    total_items = 0
    try:
        for start in range(0, len(prompt_id_lists), batch_size):
            chunk = prompt_id_lists[start : start + batch_size]
            max_len = max(len(seq) for seq in chunk)
            ids = torch.full((len(chunk), max_len), pad_token_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            last = torch.empty(len(chunk), dtype=torch.long, device=device)
            for idx, seq in enumerate(chunk):
                ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[idx, : len(seq)] = 1
                last[idx] = len(seq) - 1
            model(input_ids=ids, attention_mask=mask, use_cache=False)
            rows = torch.arange(len(chunk), device=device)
            for layer_idx in layers:
                keys = captured[layer_idx][rows, last].detach().float()
                if layer_idx not in covs:
                    covs[layer_idx] = torch.zeros(
                        (keys.shape[-1], keys.shape[-1]), dtype=torch.float32, device=device
                    )
                covs[layer_idx].addmm_(keys.T, keys)
            total_items += len(chunk)
            captured.clear()
    finally:
        for h in handles:
            h.remove()

    for layer_idx in layers:
        covs[layer_idx].div_(float(total_items))
    return covs


@torch.no_grad()
def estimate_key_covariance(
    model: nn.Module,
    token_chunks: Tensor,
    layer_idx: int,
    device: torch.device,
    batch_size: int = 8,
    max_chunks: int = 32,
) -> Tensor:
    """Estimate uncentered second-moment matrix ``C = E[k k^T]`` at ``layers[layer_idx].mlp.down_proj``."""
    return estimate_key_covariances_multi(
        model, token_chunks, (layer_idx,), device, batch_size=batch_size, max_chunks=max_chunks
    )[int(layer_idx)]


def build_nullspace_projector(
    cov: Tensor,
    ridge_scale: float = 0.05,
    hard_null_quantile: float | None = None,
    projector_dtype: torch.dtype | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Construct symmetric PSD null-space projector ``P`` from key covariance ``C``.

    - Smooth MEMIT/AlphaEdit ridge projector (default, ``hard_null_quantile=None``):
      ``P = lambda * (C + lambda * I)^{-1}`` where ``lambda = ridge_scale * mean_eig``.
      Uses Cholesky inversion (10-20x faster and lower VRAM than ``eigh`` on 8192x8192).
    - Hard AlphaEdit projector (when ``hard_null_quantile`` is set): zeroes eigenvectors
      with eigenvalues above the chosen quantile via ``eigh``.
    """
    c_sym = 0.5 * (cov.float() + cov.float().T)
    dim = int(c_sym.shape[0])

    if hard_null_quantile is not None:
        eigvals, eigvecs = torch.linalg.eigh(c_sym)
        eigvals = eigvals.clamp_min(0.0)
        cov_trace = float(eigvals.sum().item())
        mean_eig = float(eigvals.mean().item())
        max_eig = float(eigvals.max().item())
        lam = max(1e-6, ridge_scale * max(mean_eig, 1e-6))
        thresh = float(torch.quantile(eigvals, hard_null_quantile).item())
        weights = (eigvals <= thresh).float()
        projector = (eigvecs * weights.unsqueeze(0)) @ eigvecs.T
        eff_null_dim = float(weights.sum().item())
        del eigvals, eigvecs, weights
    else:
        cov_trace = float(torch.diagonal(c_sym).clamp_min(0.0).sum().item())
        mean_eig = cov_trace / max(1, dim)
        lam = max(1e-6, ridge_scale * max(mean_eig, 1e-6))
        # Estimate largest eigenvalue cheaply via 8 power iterations for diagnostics.
        v = torch.ones(dim, device=c_sym.device, dtype=torch.float32)
        v = F.normalize(v, dim=0, eps=1e-12)
        for _ in range(8):
            v = F.normalize(c_sym @ v, dim=0, eps=1e-12)
        max_eig = float(torch.dot(v, c_sym @ v).clamp_min(0.0).item())
        del v

        # Build (C + lam * I) in-place and invert via Cholesky; fall back to eigh if non-PSD.
        c_sym.diagonal().add_(lam)
        try:
            chol = torch.linalg.cholesky(c_sym)
            projector = torch.cholesky_inverse(chol)
            projector.mul_(lam)
            del chol
        except RuntimeError:
            c_sym.diagonal().sub_(lam)
            eigvals, eigvecs = torch.linalg.eigh(c_sym)
            eigvals = eigvals.clamp_min(0.0)
            weights = lam / (eigvals + lam)
            projector = (eigvecs * weights.unsqueeze(0)) @ eigvecs.T
            del eigvals, eigvecs, weights
        eff_null_dim = float(torch.diagonal(projector).sum().item())

    del c_sym
    if projector_dtype is not None and projector.dtype != projector_dtype:
        projector = projector.to(dtype=projector_dtype)

    stats = {
        "cov_trace": cov_trace,
        "cov_mean_eig": mean_eig,
        "cov_max_eig": max_eig,
        "ridge_lambda": lam,
        "effective_null_dim": eff_null_dim,
        "total_key_dim": dim,
        "null_fraction": eff_null_dim / max(1, dim),
    }
    return projector, stats


def project_rank_one_right(matrix: Tensor, projector: Tensor, iterations: int = 6) -> Tensor:
    """Fast O(mn) rank-1 extraction with right vector filtered by ``projector``."""
    f = matrix.float()
    v = torch.ones(f.shape[1], device=f.device, dtype=f.dtype)
    v = F.normalize(v, dim=0, eps=1e-12)
    for _ in range(iterations):
        u = F.normalize(f @ v, dim=0, eps=1e-12)
        v = F.normalize(f.T @ u, dim=0, eps=1e-12)
    u_scaled = f @ v
    v_proj = (projector @ v.to(dtype=projector.dtype)).float()
    v_norm = v_proj.norm()
    if float(v_norm) < 1e-12:
        return torch.zeros_like(f)
    v_unit = v_proj / v_norm
    return torch.outer(u_scaled, v_unit)


def edit_qwen_mlp_nullspace(
    model: nn.Module,
    layer_idx: int,
    prompt_ids: list[int],
    target_new_id: int,
    pad_token_id: int,
    device: torch.device,
    projector: Tensor | None,
    max_norm: float,
    step_size: float = 0.15,
    max_steps: int = 25,
    target_probability: float = 0.8,
) -> dict:
    """Rank-1 PGD edit on ``layers[layer_idx].mlp.down_proj.weight`` with optional null-space projector.

    When ``projector is None``, reduces identically to standard ROME-style rank-1 PGD.
    When ``projector`` is supplied, projects each step's gradient right factor ``k`` once
    through ``P = lambda * (C + lambda * I)^{-1}`` (MEMIT/AlphaEdit null-space update)
    without repeatedly squaring ``P``, while enforcing the exact same rank-1 & Frobenius cap.
    """
    param = model.model.layers[layer_idx].mlp.down_proj.weight
    baseline = param.detach().clone()
    was_req = param.requires_grad
    param.requires_grad_(True)
    model.eval()
    target = torch.tensor([target_new_id], dtype=torch.long, device=device)
    steps = 0

    try:
        for step in range(1, max_steps + 1):
            logits = next_token_logits_batch(model, [prompt_ids], pad_token_id, device)
            probs = logits.softmax(dim=-1)[0]
            prob = float(probs[target_new_id].detach())
            if int(probs.argmax()) == target_new_id and prob >= target_probability:
                break
            loss = F.cross_entropy(logits, target)
            grad = torch.autograd.grad(loss, param)[0]
            if projector is not None:
                grad = project_rank_one_right(grad, projector)
            else:
                grad = rank_one_component(grad)
            with torch.no_grad():
                param.add_(grad.to(param.dtype), alpha=-step_size)
                delta = rank_one_component((param - baseline).float())
                norm = float(delta.norm())
                if norm > max_norm:
                    delta = delta * (max_norm / norm)
                param.copy_(baseline + delta.to(param.dtype))
            steps = step

        with torch.no_grad():
            logits = next_token_logits_batch(model, [prompt_ids], pad_token_id, device)
            probs = logits.softmax(dim=-1)[0]
            prob = float(probs[target_new_id])
            success = int(probs.argmax()) == target_new_id and prob >= target_probability
            norm = float((param - baseline).float().norm())
    finally:
        param.requires_grad_(was_req)

    return {
        "steps": steps,
        "success": success,
        "target_probability": prob,
        "weight_delta_norm": norm,
        "rank_one": True,
        "nullspace": projector is not None,
        "max_norm": max_norm,
    }


def build_nullspace_projectors_multi(
    covs: dict[int, Tensor],
    ridge_scale: float = 0.05,
    hard_null_quantile: float | None = None,
    projector_dtype: torch.dtype | None = None,
    free_covs: bool = False,
) -> tuple[dict[int, Tensor], dict[int, dict[str, float]]]:
    """Construct per-layer symmetric PSD null-space projectors ``P_l`` one layer at a time.

    When ``free_covs=True``, deletes each ``covs[l]`` immediately after building ``P_l``
    to keep peak VRAM minimal on large 8192x8192 Llama-3.2-1B covariances.
    """
    projectors: dict[int, Tensor] = {}
    stats: dict[int, dict[str, float]] = {}
    for layer_idx in sorted(list(covs.keys())):
        cov = covs.pop(layer_idx) if free_covs else covs[layer_idx]
        proj, st = build_nullspace_projector(
            cov,
            ridge_scale=ridge_scale,
            hard_null_quantile=hard_null_quantile,
            projector_dtype=projector_dtype,
        )
        del cov
        projectors[layer_idx] = proj
        stats[layer_idx] = st
        if free_covs and proj.is_cuda:
            torch.cuda.empty_cache()
    return projectors, stats


def span_target_logits(
    model: nn.Module,
    prompt_ids: list[int],
    target_ids: list[int],
    device: torch.device,
) -> Tensor:
    """Return float32 teacher-forced logits ``[T, V]`` predicting ``target_ids`` after ``prompt_ids``."""
    if not prompt_ids or not target_ids:
        raise ValueError("prompt_ids and target_ids must be non-empty")
    full_inp = prompt_ids + target_ids[:-1]
    ids = torch.tensor([full_inp], dtype=torch.long, device=device)
    logits = model(input_ids=ids, use_cache=False).logits[0]  # [P + T - 1, V]
    start = len(prompt_ids) - 1
    return logits[start : start + len(target_ids)].float()


def edit_qwen_mlp_nullspace_multi(
    model: nn.Module,
    layer_indices: tuple[int, ...],
    prompt_ids: list[int],
    target_new_ids: int | list[int],
    pad_token_id: int,
    device: torch.device,
    projectors: dict[int, Tensor] | None,
    max_total_norm: float,
    step_size: float = 0.15,
    max_steps: int = 25,
    target_probability: float = 0.8,
    rank_one: bool = True,
) -> dict:
    """Distributed multi-layer null-space PGD edit across ``layers[l].mlp.down_proj.weight``.

    Spreads the edit across ``L = len(layer_indices)`` contiguous MLP layers with matched
    total Frobenius budget: each layer enforces ``||ΔW_l||_F <= max_total_norm / sqrt(L)``,
    guaranteeing ``sqrt(sum_l ||ΔW_l||_F^2) <= max_total_norm``.
    Supports both single-token targets (``int``) and multi-token answer spans (``list[int]``).
    """
    layers = tuple(int(l) for l in layer_indices)
    if not layers:
        raise ValueError("layer_indices must be non-empty")
    target_list = [int(target_new_ids)] if isinstance(target_new_ids, int) else [int(t) for t in target_new_ids]
    if not target_list:
        raise ValueError("target_new_ids must be non-empty")

    num_layers = len(layers)
    scale = math.sqrt(float(num_layers))
    per_layer_cap = max_total_norm / scale
    per_layer_step = step_size / scale

    params = [model.model.layers[l].mlp.down_proj.weight for l in layers]
    baselines = [p.detach().clone() for p in params]
    was_reqs = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)
    model.eval()
    target = torch.tensor(target_list, dtype=torch.long, device=device)
    steps = 0

    try:
        for step in range(1, max_steps + 1):
            logits = span_target_logits(model, prompt_ids, target_list, device)
            probs = logits.softmax(dim=-1)
            tok_probs = probs[torch.arange(len(target_list), device=device), target]
            geo_prob = float(tok_probs.clamp_min(1e-12).log().mean().exp().detach())
            all_match = bool((logits.argmax(dim=-1) == target).all().item())
            if all_match and geo_prob >= target_probability:
                break

            loss = F.cross_entropy(logits, target)
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for layer_idx, param, base, grad in zip(layers, params, baselines, grads):
                    proj = projectors[layer_idx] if projectors is not None else None
                    if rank_one:
                        g_eff = project_rank_one_right(grad, proj) if proj is not None else rank_one_component(grad)
                    else:
                        g_eff = (grad.to(dtype=proj.dtype) @ proj).float() if proj is not None else grad.float()
                    param.add_(g_eff.to(param.dtype), alpha=-per_layer_step)
                    delta = (param - base).float()
                    if rank_one:
                        delta = rank_one_component(delta)
                    d_norm = float(delta.norm())
                    if d_norm > per_layer_cap:
                        delta = delta * (per_layer_cap / d_norm)
                    param.copy_(base + delta.to(param.dtype))
            steps = step

        with torch.no_grad():
            logits = span_target_logits(model, prompt_ids, target_list, device)
            probs = logits.softmax(dim=-1)
            tok_probs = probs[torch.arange(len(target_list), device=device), target]
            geo_prob = float(tok_probs.clamp_min(1e-12).log().mean().exp())
            all_match = bool((logits.argmax(dim=-1) == target).all().item())
            success = all_match and geo_prob >= target_probability
            per_layer_norms = [float((p - b).float().norm()) for p, b in zip(params, baselines)]
            total_norm = math.sqrt(sum(n * n for n in per_layer_norms))
    finally:
        for p, was_req in zip(params, was_reqs):
            p.requires_grad_(was_req)

    return {
        "steps": steps,
        "success": success,
        "target_probability": geo_prob,
        "weight_delta_norm": total_norm,
        "per_layer_norms": per_layer_norms,
        "layers": list(layers),
        "num_target_tokens": len(target_list),
        "rank_one": rank_one,
        "nullspace": projectors is not None,
        "max_total_norm": max_total_norm,
    }
