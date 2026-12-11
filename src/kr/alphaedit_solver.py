"""Exact closed-form AlphaEdit (ICLR 2025) and ENCORE (EMNLP 2025) solver + evaluators.

Provides:
- ``BF16MasterAdamW``: memory-lean AdamW storing exact 32-bit master weights for ``bf16``
  parameters via bit-exact ``(bf16, int16_low)`` splitting (~50% optimizer VRAM savings,
  zero precision stall at ``lr = 2e-5`` on A100-40GB for full-rank ``Llama-3-8B`` layers).
- ``build_alphaedit_projectors``: exact SVD/eigendecomposition null-space projector
  ``P_l = U_null U_null^T`` (zeroing eigenvalues ``>= nullspace_threshold``) or smooth
  Tikhonov ridge projector, computed one layer at a time to bound peak VRAM.
- ``AlphaEditSolver``: exact closed-form batch-100 sequential null-space editor using the
  push-through / Woodbury identity
  ``R_l K_1^T P_l (K_p K_p^T P_l + K_1 K_1^T P_l + lam I)^{-1}``
  ``== R_l E_1^T (lam I_N + K_all^T P_l K_all)^{-1} K_all^T P_l``
  (mathematically identical to ``14336x14336`` inversion, O(N^3) with N <= 2000, <5 ms/solve),
  with optional ENCORE Most-Probable Early Stopping (MPES) and Frobenius batch norm caps.
- Disjoint CounterFact/ZsRE loaders, subject-last-token locator, subject-position SwiGLU
  key geometry, and standard AlphaEdit CounterFact / ZsRE / weighted n-gram entropy (GE)
  evaluators.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .metrics import effective_rank
from .multihop_eval import _extract_zsre_rows, answer_exact_match, answer_token_f1, greedy_generate_batch
from .nullspace_edit import estimate_key_covariances_multi

CONTEXT_TEMPLATES: tuple[str, ...] = ("", "The ", "Therefore, ")
_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class LoRALinear(nn.Module):
    """Zero-dependency mergeable LoRA wrapper around ``nn.Linear`` (zero inference overhead after merge)."""

    def __init__(self, base: nn.Linear, rank: int = 64, alpha: float = 128.0) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), dtype=torch.float32, device=dev))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(dtype=out.dtype)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.data.copy_((self.base.weight.data.float() + delta).to(dtype=self.base.weight.dtype))
        return self.base


def attach_lora_to_llama_layers(
    model: nn.Module,
    layer_indices: tuple[int, ...],
    rank: int = 64,
    alpha: float = 128.0,
) -> list[nn.Parameter]:
    """Wrap all attention and MLP linear projections in ``layer_indices`` with mergeable ``LoRALinear``."""
    params: list[nn.Parameter] = []
    for idx in layer_indices:
        layer = model.model.layers[idx]
        for parent_name, proj_names in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            parent = getattr(layer, parent_name, None)
            if parent is None:
                continue
            for name in proj_names:
                mod = getattr(parent, name, None)
                if isinstance(mod, nn.Linear):
                    wrapped = LoRALinear(mod, rank=rank, alpha=alpha)
                    setattr(parent, name, wrapped)
                    params.extend((wrapped.lora_a, wrapped.lora_b))
    return params


def merge_and_remove_lora(model: nn.Module, layer_indices: tuple[int, ...]) -> int:
    """Permanently fold ``W += (alpha/r) B A`` into base ``nn.Linear`` layers and unwrap all LoRA modules."""
    merged = 0
    for idx in layer_indices:
        layer = model.model.layers[idx]
        for parent_name, proj_names in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            parent = getattr(layer, parent_name, None)
            if parent is None:
                continue
            for name in proj_names:
                mod = getattr(parent, name, None)
                if isinstance(mod, LoRALinear):
                    setattr(parent, name, mod.merge_into_base())
                    merged += 1
    return merged


class BF16MasterAdamW(torch.optim.Optimizer):
    """Exact FP32-master AdamW for mixed ``bf16`` and ``fp32`` parameters with BF16 moments.

    For ``bfloat16`` parameters, the upper 16 bits live in ``param.data`` and the exact
    lower 16 bits are stored in ``state['low16']`` (``int16``), reconstructing the exact
    IEEE-754 ``float32`` master weight per tensor during ``step()`` with zero bit loss.
    For ``float32`` parameters (e.g. DREGA heads), performs standard ``float32`` AdamW.
    """

    def __init__(
        self,
        params,
        lr: float = 2e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach().float()
                state = self.state[p]

                if p.dtype == torch.bfloat16:
                    if not state:
                        state["step"] = 0
                        state["low16"] = torch.zeros_like(p, dtype=torch.int16)
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)

                    state["step"] += 1
                    step_t = state["step"]

                    hi = p.data.view(torch.int16).to(torch.int32)
                    lo = state["low16"].to(torch.int32) & 0xFFFF
                    p_fp32 = ((hi << 16) | lo).view(torch.float32)

                    if wd != 0.0:
                        p_fp32.mul_(1.0 - lr * wd)

                    m = state["exp_avg"].float()
                    v = state["exp_avg_sq"].float()
                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_t
                    bc2 = 1.0 - beta2**step_t
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p_fp32.addcdiv_(m, denom, value=-step_size)

                    bits = p_fp32.view(torch.int32)
                    p.data.copy_((bits >> 16).to(torch.int16).view(torch.bfloat16))
                    state["low16"].copy_((bits & 0xFFFF).to(torch.int16))
                    state["exp_avg"].copy_(m.to(torch.bfloat16))
                    state["exp_avg_sq"].copy_(v.to(torch.bfloat16))
                else:
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    step_t = state["step"]
                    p_fp32 = p.data.float()
                    if wd != 0.0:
                        p_fp32.mul_(1.0 - lr * wd)
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_t
                    bc2 = 1.0 - beta2**step_t
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p_fp32.addcdiv_(m, denom, value=-step_size)
                    p.data.copy_(p_fp32.to(p.dtype))
        return loss


@dataclass(frozen=True)
class AlphaEditConfig:
    edit_layers: tuple[int, ...] = (4, 5, 6, 7, 8)
    nullspace_threshold: float = 2e-2
    projector_mode: str = "hard_threshold"  # "hard_threshold" (official AlphaEdit) or "smooth_ridge"
    ridge_scale: float = 0.05
    min_null_fraction: float = 0.05
    alphaedit_lambda: float = 10.0  # L2 ridge on (K_p K_p^T P + K_1 K_1^T P + lam I)
    v_num_grad_steps: int = 25
    v_lr: float = 0.5
    v_weight_decay: float = 0.5
    kl_factor: float = 0.0625
    clamp_norm_factor: float = 0.75
    z_batch_size: int = 20
    context_templates: tuple[str, ...] = CONTEXT_TEMPLATES
    # ENCORE (EMNLP 2025) controls:
    encore_mpes: bool = False
    encore_target_prob: float = 0.0  # 0.0 = pure Most-Probable Early Stopping (argmax match)
    encore_max_batch_norm: float | None = None


def find_subject_last_token_idx(
    tokenizer,
    prompt: str,
    subject: str,
    prompt_ids: list[int],
    prepend_bos: bool = True,
) -> int:
    """Locate the exact last token index of ``subject`` inside ``prompt_ids``."""
    subj = subject.strip()
    if not prompt_ids:
        return 0
    if not subj:
        return len(prompt_ids) - 1

    pos = prompt.rfind(subj)
    if pos == -1:
        pos = prompt.lower().rfind(subj.lower())
    if pos == -1:
        return len(prompt_ids) - 1

    prefix_with_subj = prompt[: pos + len(subj)]
    bos_offset = 1 if (prepend_bos and tokenizer.bos_token_id is not None) else 0
    pref_ids = tokenizer.encode(prefix_with_subj, add_special_tokens=False)
    idx = bos_offset + len(pref_ids) - 1
    if 0 <= idx < len(prompt_ids):
        return idx
    return len(prompt_ids) - 1


@torch.no_grad()
def _estimate_key_covariances_streaming_cpu(
    model: nn.Module,
    token_chunks: Tensor,
    layer_indices: tuple[int, ...],
    device: torch.device,
    batch_size: int = 4,
    max_chunks: int = 400,
) -> dict[int, Tensor]:
    """Low-VRAM single-pass covariance estimator accumulating ``C_l`` in CPU RAM (~0.9 GB peak GPU)."""
    layers = tuple(int(l) for l in layer_indices)
    model.eval()
    captured: dict[int, Tensor] = {}
    handles = []
    for layer_idx in layers:
        def _pre_hook(_mod, inputs, idx=layer_idx):
            captured[idx] = inputs[0]
        handles.append(model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_pre_hook))

    covs_cpu: dict[int, Tensor] = {}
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
                gram = (keys.T @ keys).cpu()
                if layer_idx not in covs_cpu:
                    covs_cpu[layer_idx] = gram
                else:
                    covs_cpu[layer_idx].add_(gram)
                batch_tokens = int(keys.shape[0])
                del keys, gram
            total_tokens += batch_tokens
            captured.clear()
            del batch, inp
    finally:
        for h in handles:
            h.remove()

    if not covs_cpu or total_tokens == 0:
        raise ValueError("No tokens processed while estimating key covariances")
    for layer_idx in layers:
        covs_cpu[layer_idx].div_(float(total_tokens))
    return covs_cpu


def build_alphaedit_projectors(
    model: nn.Module,
    token_chunks: Tensor,
    layer_indices: tuple[int, ...],
    device: torch.device,
    nullspace_threshold: float = 2e-2,
    projector_mode: str = "hard_threshold",
    ridge_scale: float = 0.05,
    min_null_fraction: float = 0.05,
    batch_size: int = 8,
    max_chunks: int = 400,
    store_on_cpu: bool = True,
    stream_cov_to_cpu: bool = False,
) -> tuple[dict[int, Tensor], dict[int, dict[str, float]]]:
    """Estimate uncentered SwiGLU key covariances and build exact AlphaEdit null-space projectors ``P_l``."""
    layers = tuple(int(l) for l in layer_indices)
    if stream_cov_to_cpu:
        covs = _estimate_key_covariances_streaming_cpu(
            model,
            token_chunks,
            layers,
            device=device,
            batch_size=min(batch_size, 4),
            max_chunks=max_chunks,
        )
    else:
        covs = estimate_key_covariances_multi(
            model,
            token_chunks,
            layers,
            device=device,
            batch_size=batch_size,
            max_chunks=max_chunks,
        )
    projectors: dict[int, Tensor] = {}
    stats: dict[int, dict[str, float]] = {}

    for layer_idx in layers:
        cov = covs.pop(layer_idx)
        c_sym = 0.5 * (cov.float() + cov.float().T)
        del cov
        dim = int(c_sym.shape[0])
        if device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            c_dev = c_sym.to(device=device)
            eigvals, eigvecs = torch.linalg.eigh(c_dev)
            del c_dev
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            eigvals, eigvecs = torch.linalg.eigh(c_sym.cpu())
        del c_sym
        eigvals = eigvals.clamp_min(0.0)

        cov_trace = float(eigvals.sum().item())
        mean_eig = cov_trace / max(1, dim)
        max_eig = float(eigvals[-1].item())
        q10, q50, q90 = [float(x) for x in torch.quantile(eigvals, torch.tensor([0.1, 0.5, 0.9], device=eigvals.device))]

        if projector_mode == "hard_threshold":
            mask = eigvals < nullspace_threshold
            null_count = int(mask.sum().item())
            used_fallback = 0.0
            if null_count < max(1, int(math.ceil(min_null_fraction * dim))):
                k_keep = max(1, int(math.ceil(min_null_fraction * dim)))
                mask = torch.zeros(dim, dtype=torch.bool, device=eigvals.device)
                mask[:k_keep] = True
                null_count = k_keep
                used_fallback = 1.0
            u_null = eigvecs[:, mask]
            proj = u_null @ u_null.T
            eff_null_dim = float(null_count)
            del u_null
        elif projector_mode == "smooth_ridge":
            lam = max(1e-6, ridge_scale * max(mean_eig, 1e-6))
            weights = lam / (eigvals + lam)
            proj = (eigvecs * weights.unsqueeze(0)) @ eigvecs.T
            eff_null_dim = float(weights.sum().item())
            used_fallback = 0.0
            del weights
        else:
            raise ValueError(f"Unknown projector_mode={projector_mode!r}")

        del eigvals, eigvecs
        projectors[layer_idx] = proj.cpu() if store_on_cpu else proj
        del proj
        if device.type == "cuda":
            torch.cuda.empty_cache()

        stats[layer_idx] = {
            "cov_trace": cov_trace,
            "cov_mean_eig": mean_eig,
            "cov_p10": q10,
            "cov_p50": q50,
            "cov_p90": q90,
            "cov_max_eig": max_eig,
            "nullspace_threshold": float(nullspace_threshold),
            "effective_null_dim": eff_null_dim,
            "total_key_dim": float(dim),
            "null_fraction": eff_null_dim / max(1, dim),
            "used_min_fraction_fallback": used_fallback,
        }
    return projectors, stats


def compute_alphaedit_layer_delta(
    residual: Tensor,
    k1: Tensor,
    projector: Tensor,
    lam: float,
    prev_k_all: Tensor | None = None,
    prev_q_all: Tensor | None = None,
    prev_gram: Tensor | None = None,
    max_batch_norm: float | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, float]]:
    """Exact closed-form AlphaEdit layer update via Woodbury / push-through identity.

    Computes the exact matrix:
      ``Delta = R K_1^T P (K_p K_p^T P + K_1 K_1^T P + lam I)^{-1}``
              ``== R E_1^T (lam I_N + K_all^T P K_all)^{-1} K_all^T P``
    for any symmetric PSD projector ``P`` (hard SVD or smooth ridge) in O(N^3) time
    with ``N = cols(K_p) + cols(K_1) << d_k``.
    """
    device = residual.device
    r_f = residual.float()  # [d_h, b]
    k1_f = k1.float()  # [d_k, b]
    b = int(k1_f.shape[1])
    if b == 0:
        raise ValueError("Batch keys k1 must have at least one column")

    p_dev = projector.to(device=device, dtype=torch.float32, non_blocking=True)
    q1_f = p_dev @ k1_f  # [d_k, b]
    del p_dev

    k_sq_med = float(k1_f.pow(2).sum(dim=0).median().item())
    pk_sq_med = float((k1_f * q1_f).sum(dim=0).clamp_min(0.0).median().item())

    if prev_k_all is None or prev_k_all.shape[1] == 0:
        k_all = k1_f
        q_all = q1_f
        gram = k1_f.T @ q1_f
        n_prev = 0
    else:
        n_prev = int(prev_k_all.shape[1])
        pk = prev_k_all.to(device=device, dtype=torch.float32, non_blocking=True)
        pq = prev_q_all.to(device=device, dtype=torch.float32, non_blocking=True)
        pg = prev_gram.to(device=device, dtype=torch.float32, non_blocking=True)

        cross = pk.T @ q1_f  # [n_prev, b]
        g11 = k1_f.T @ q1_f  # [b, b]
        n_tot = n_prev + b
        gram = torch.empty((n_tot, n_tot), dtype=torch.float32, device=device)
        gram[:n_prev, :n_prev] = pg
        gram[:n_prev, n_prev:] = cross
        gram[n_prev:, :n_prev] = cross.T
        gram[n_prev:, n_prev:] = g11

        k_all = torch.cat((pk, k1_f), dim=1)
        q_all = torch.cat((pq, q1_f), dim=1)
        del pk, pq, pg, cross, g11

    gram = 0.5 * (gram + gram.T)
    n_tot = int(gram.shape[0])

    lhs = gram.clone()
    lhs.diagonal().add_(float(lam))
    rhs = torch.zeros((n_tot, b), dtype=torch.float32, device=device)
    rhs[n_prev:, :] = torch.eye(b, dtype=torch.float32, device=device)

    try:
        chol = torch.linalg.cholesky(lhs)
        sol = torch.cholesky_solve(rhs, chol)  # [N, b]
        del chol
    except RuntimeError:
        sol = torch.linalg.solve(lhs, rhs)
    del lhs, rhs

    delta = (r_f @ sol.T) @ q_all.T  # [d_h, d_k]
    del sol

    raw_norm = float(delta.norm().item())
    clipped = False
    if max_batch_norm is not None and raw_norm > max_batch_norm > 0.0:
        delta.mul_(max_batch_norm / raw_norm)
        clipped = True
    applied_norm = float(delta.norm().item())

    diag = {
        "batch_delta_norm_raw": raw_norm,
        "batch_delta_norm": applied_norm,
        "clipped": float(clipped),
        "median_key_norm_sq": k_sq_med,
        "median_proj_key_norm_sq": pk_sq_med,
        "cum_keys": float(n_tot),
    }
    return delta, k_all.cpu(), q_all.cpu(), gram.cpu(), diag


def _extract_layer_tensor(output) -> Tensor:
    return output[0] if isinstance(output, tuple) else output


def _replace_layer_tensor(output, new_tensor: Tensor):
    if isinstance(output, tuple):
        return (new_tensor,) + output[1:]
    return new_tensor


class AlphaEditSolver:
    """Stateful sequential batch-100 AlphaEdit / ENCORE solver across ``edit_layers``."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        projectors: dict[int, Tensor],
        config: AlphaEditConfig,
        device: torch.device,
        prepend_bos: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.projectors = projectors
        self.config = config
        self.device = device
        self.prepend_bos = prepend_bos
        self.pad_id = int(tokenizer.pad_token_id)
        self.bos_prefix = [int(tokenizer.bos_token_id)] if (prepend_bos and tokenizer.bos_token_id is not None) else []

        self.k_all: dict[int, Tensor | None] = {l: None for l in config.edit_layers}
        self.q_all: dict[int, Tensor | None] = {l: None for l in config.edit_layers}
        self.gram: dict[int, Tensor | None] = {l: None for l in config.edit_layers}

    def reset_state(self) -> None:
        for l in self.config.edit_layers:
            self.k_all[l] = None
            self.q_all[l] = None
            self.gram[l] = None

    def _build_prompt_ids_and_subj_pos(self, prompt: str, subject: str) -> tuple[list[int], int]:
        ids = self.bos_prefix + self.tokenizer.encode(prompt, add_special_tokens=False)
        pos = find_subject_last_token_idx(self.tokenizer, prompt, subject, ids, prepend_bos=self.prepend_bos)
        return ids, pos

    def compute_batch_zs(self, batch_cases: list[dict]) -> tuple[Tensor, dict[str, float]]:
        """Optimize layer-``l*`` target vectors ``Z [d_h, B]`` in exact micro-batches."""
        cfg = self.config
        l_star = cfg.edit_layers[-1]
        d_h = int(self.model.config.hidden_size)
        n_cases = len(batch_cases)
        z_out = torch.empty((d_h, n_cases), dtype=torch.float32, device=self.device)
        steps_used: list[int] = []
        early_stopped = 0
        final_losses: list[float] = []

        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        # Build adaptive chunks so rare long ZsRE prompts never pad an 8-fact micro-batch past 22 GB VRAM.
        chunks_ranges: list[tuple[int, int]] = []
        cursor = 0
        while cursor < n_cases:
            end = min(n_cases, cursor + cfg.z_batch_size)
            max_prompt_tok = max(
                len(c.get("prompt_ids") or c["prompt"].split()) + len(c["target_new_ids"])
                for c in batch_cases[cursor:end]
            )
            if end - cursor > 2 and max_prompt_tok > 42:
                end = min(n_cases, cursor + 2)
            elif end - cursor > 4 and max_prompt_tok > 26:
                end = min(n_cases, cursor + 4)
            chunks_ranges.append((cursor, end))
            cursor = end

        for start, end in chunks_ranges:
            chunk = batch_cases[start:end]
            bsz = len(chunk)
            seqs: list[list[int]] = []
            owner_idx: list[int] = []
            lookup_pos: list[int] = []
            is_kl: list[bool] = []
            is_primary: list[bool] = []
            target_spans: list[tuple[int, list[int]]] = []  # (prompt_len, target_ids)

            for i, case in enumerate(chunk):
                subj = case["subject"]
                base_prompt = case["prompt"]
                t_ids = list(case["target_new_ids"])
                for t_idx, tmpl in enumerate(cfg.context_templates):
                    p_str = f"{tmpl}{base_prompt}"
                    p_ids, s_pos = self._build_prompt_ids_and_subj_pos(p_str, subj)
                    full_ids = p_ids + t_ids[:-1]
                    seqs.append(full_ids)
                    owner_idx.append(i)
                    lookup_pos.append(s_pos)
                    is_kl.append(False)
                    is_primary.append(t_idx == 0)
                    target_spans.append((len(p_ids), t_ids))

                kl_prompt = f"{subj} is a"
                kl_ids, kl_s_pos = self._build_prompt_ids_and_subj_pos(kl_prompt, subj)
                seqs.append(kl_ids)
                owner_idx.append(i)
                lookup_pos.append(kl_s_pos)
                is_kl.append(True)
                is_primary.append(False)
                target_spans.append((len(kl_ids), []))

            max_len = max(len(s) for s in seqs)
            n_rows = len(seqs)
            input_ids = torch.full((n_rows, max_len), self.pad_id, dtype=torch.long, device=self.device)
            attn_mask = torch.zeros((n_rows, max_len), dtype=torch.long, device=self.device)
            for r, s in enumerate(seqs):
                input_ids[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                attn_mask[r, : len(s)] = 1

            row_arange = torch.arange(n_rows, device=self.device)
            owner_t = torch.tensor(owner_idx, dtype=torch.long, device=self.device)
            lookup_t = torch.tensor(lookup_pos, dtype=torch.long, device=self.device)
            primary_rows = [r for r, flag in enumerate(is_primary) if flag]
            kl_rows = [r for r, flag in enumerate(is_kl) if flag]
            kl_last_pos = torch.tensor([len(seqs[r]) - 1 for r in kl_rows], dtype=torch.long, device=self.device)

            use_sliced_head = (
                hasattr(self.model, "model")
                and hasattr(self.model, "lm_head")
                and type(self.model.model) is not nn.Module
            )

            # Precompute gather indices for target tokens and KL positions (avoids [B, T, V] lm_head OOM on L4).
            span_slices: list[tuple[int, int, int, bool, list[int]]] = []  # (owner, start_idx, end_idx, is_primary, t_ids)
            sel_rows: list[int] = []
            sel_cols: list[int] = []
            for r in range(n_rows):
                if is_kl[r]:
                    continue
                p_len, t_ids = target_spans[r]
                s0 = len(sel_rows)
                for offset in range(len(t_ids)):
                    sel_rows.append(r)
                    sel_cols.append(p_len - 1 + offset)
                span_slices.append((owner_idx[r], s0, len(sel_rows), is_primary[r], t_ids))
            kl_sel_start = len(sel_rows)
            for r, lp in zip(kl_rows, kl_last_pos.tolist()):
                sel_rows.append(r)
                sel_cols.append(int(lp))
            sel_rows_t = torch.tensor(sel_rows, dtype=torch.long, device=self.device)
            sel_cols_t = torch.tensor(sel_cols, dtype=torch.long, device=self.device)

            def _forward_selected_logits() -> Tensor:
                if use_sliced_head:
                    hidden = self.model.model(
                        input_ids=input_ids, attention_mask=attn_mask, use_cache=False
                    ).last_hidden_state
                    return self.model.lm_head(hidden[sel_rows_t, sel_cols_t]).float()
                full_logits = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
                return full_logits[sel_rows_t, sel_cols_t].float()

            # Capture initial layer-l* hidden states and baseline KL log-probs (no grad).
            captured_init: dict[str, Tensor] = {}

            def _capture_hook(_mod, _inp, out):
                h = _extract_layer_tensor(out)
                captured_init["h"] = h[primary_rows, lookup_t[primary_rows]].detach().float()

            handle_init = self.model.model.layers[l_star].register_forward_hook(_capture_hook)
            try:
                with torch.no_grad():
                    init_sel_logits = _forward_selected_logits()
                    kl_orig_logp = F.log_softmax(init_sel_logits[kl_sel_start:], dim=-1).detach()
                    kl_orig_prob = kl_orig_logp.exp()
                    del init_sel_logits
            finally:
                handle_init.remove()

            target_init = captured_init["h"]  # [bsz, d_h]
            init_norms = target_init.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # [bsz, 1]
            delta = torch.zeros((bsz, d_h), dtype=torch.float32, device=self.device, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=cfg.v_lr)
            active = torch.ones(bsz, dtype=torch.bool, device=self.device)
            per_fact_steps = [cfg.v_num_grad_steps] * bsz

            def _inject_hook(_mod, _inp, out):
                h = _extract_layer_tensor(out)
                h_mod = h.clone()
                h_mod[row_arange, lookup_t] = h_mod[row_arange, lookup_t] + delta[owner_t].to(h.dtype)
                return _replace_layer_tensor(out, h_mod)

            handle_inj = self.model.model.layers[l_star].register_forward_hook(_inject_hook)
            try:
                for step in range(1, cfg.v_num_grad_steps + 1):
                    opt.zero_grad(set_to_none=True)
                    sel_logits = _forward_selected_logits()

                    nll_per_fact = torch.zeros(bsz, dtype=torch.float32, device=self.device)
                    nll_counts = torch.zeros(bsz, dtype=torch.float32, device=self.device)
                    primary_ok = [False] * bsz

                    for owner, s0, s1, prim_flag, t_ids in span_slices:
                        span_logits = sel_logits[s0:s1]
                        tgt = torch.tensor(t_ids, dtype=torch.long, device=self.device)
                        nll_per_fact[owner] = nll_per_fact[owner] + F.cross_entropy(span_logits, tgt)
                        nll_counts[owner] = nll_counts[owner] + 1.0
                        if prim_flag and cfg.encore_mpes:
                            with torch.no_grad():
                                preds = span_logits.argmax(dim=-1)
                                matched = bool((preds == tgt).all().item())
                                if matched and cfg.encore_target_prob > 0.0:
                                    probs = span_logits.softmax(dim=-1)
                                    t_probs = probs[torch.arange(len(t_ids), device=self.device), tgt]
                                    geo_p = float(t_probs.clamp_min(1e-12).log().mean().exp().item())
                                    matched = geo_p >= cfg.encore_target_prob
                                primary_ok[owner] = matched

                    nll_per_fact = nll_per_fact / nll_counts.clamp_min(1.0)
                    kl_cur_logp = F.log_softmax(sel_logits[kl_sel_start:], dim=-1)
                    kl_per_fact = (kl_orig_prob * (kl_orig_logp - kl_cur_logp)).sum(dim=-1)
                    wd_per_fact = cfg.v_weight_decay * (delta.norm(dim=-1) / init_norms.squeeze(-1)).square()

                    # Check ENCORE MPES before stepping so converged facts freeze cleanly.
                    if cfg.encore_mpes:
                        for i in range(bsz):
                            if bool(active[i]) and primary_ok[i]:
                                active[i] = False
                                per_fact_steps[i] = step - 1
                                early_stopped += 1
                        if not bool(active.any()):
                            final_losses.extend(nll_per_fact.detach().cpu().tolist())
                            break

                    total_loss = (nll_per_fact + cfg.kl_factor * kl_per_fact + wd_per_fact)
                    active_loss = (total_loss * active.float()).sum()
                    active_loss.backward()

                    if cfg.encore_mpes and delta.grad is not None:
                        delta.grad.mul_(active.float().unsqueeze(-1))
                        prev_delta = delta.detach().clone()
                    else:
                        prev_delta = None

                    opt.step()
                    with torch.no_grad():
                        if prev_delta is not None:
                            delta.copy_(torch.where(active.unsqueeze(-1), delta, prev_delta))
                        max_delta = cfg.clamp_norm_factor * init_norms
                        cur_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        scale = torch.clamp(max_delta / cur_norm, max=1.0)
                        delta.mul_(scale)

                    if step == cfg.v_num_grad_steps:
                        final_losses.extend(nll_per_fact.detach().cpu().tolist())
                    del sel_logits
            finally:
                handle_inj.remove()

            z_chunk = (target_init + delta.detach()).T  # [d_h, bsz]
            z_out[:, start : start + bsz] = z_chunk
            steps_used.extend(per_fact_steps)
            del input_ids, attn_mask, kl_orig_logp, kl_orig_prob, target_init, delta, opt
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        stats = {
            "mean_z_steps": sum(steps_used) / max(1, len(steps_used)),
            "mpes_early_stopped_frac": early_stopped / max(1, n_cases),
            "mean_final_nll": sum(final_losses) / max(1, len(final_losses)),
        }
        return z_out, stats

    @torch.no_grad()
    def _collect_layer_keys_and_lstar_hidden(
        self,
        batch_cases: list[dict],
        layer_idx: int,
    ) -> tuple[Tensor, Tensor]:
        """Collect mean context-template SwiGLU keys ``K_1 [d_k, B]`` at ``layer_idx`` and ``H_{l*} [d_h, B]``."""
        cfg = self.config
        l_star = cfg.edit_layers[-1]
        d_k = int(self.model.config.intermediate_size)
        d_h = int(self.model.config.hidden_size)
        n_cases = len(batch_cases)
        n_tmpls = len(cfg.context_templates)

        k_accum = torch.zeros((d_k, n_cases), dtype=torch.float32, device=self.device)
        h_lstar = torch.empty((d_h, n_cases), dtype=torch.float32, device=self.device)

        captured: dict[str, Tensor] = {}

        def _k_hook(_mod, inputs):
            captured["k"] = inputs[0]

        def _h_hook(_mod, _inp, out):
            captured["h"] = _extract_layer_tensor(out)

        h_k = self.model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_k_hook)
        h_h = self.model.model.layers[l_star].register_forward_hook(_h_hook)
        try:
            for start in range(0, n_cases, cfg.z_batch_size):
                chunk = batch_cases[start : start + cfg.z_batch_size]
                seqs: list[list[int]] = []
                lookup_pos: list[int] = []
                owners: list[int] = []
                primaries: list[bool] = []
                for local_i, case in enumerate(chunk):
                    for t_idx, tmpl in enumerate(cfg.context_templates):
                        p_ids, s_pos = self._build_prompt_ids_and_subj_pos(f"{tmpl}{case['prompt']}", case["subject"])
                        seqs.append(p_ids)
                        lookup_pos.append(s_pos)
                        owners.append(start + local_i)
                        primaries.append(t_idx == 0)

                max_len = max(len(s) for s in seqs)
                ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long, device=self.device)
                mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
                for r, s in enumerate(seqs):
                    ids[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                    mask[r, : len(s)] = 1

                self.model(input_ids=ids, attention_mask=mask, use_cache=False)
                rows = torch.arange(len(seqs), device=self.device)
                l_pos = torch.tensor(lookup_pos, dtype=torch.long, device=self.device)
                k_sel = captured["k"][rows, l_pos].detach().float()  # [R, d_k]
                h_sel = captured["h"][rows, l_pos].detach().float()  # [R, d_h]
                captured.clear()

                for r, (owner, is_prim) in enumerate(zip(owners, primaries)):
                    k_accum[:, owner] += k_sel[r] / float(n_tmpls)
                    if is_prim:
                        h_lstar[:, owner] = h_sel[r]
                del ids, mask, k_sel, h_sel
        finally:
            h_k.remove()
            h_h.remove()

        return k_accum, h_lstar

    def apply_batch_edit(self, batch_cases: list[dict]) -> dict:
        """Execute one full AlphaEdit / ENCORE batch update across ``edit_layers``."""
        started = time.perf_counter()
        cfg = self.config
        z_targets, z_stats = self.compute_batch_zs(batch_cases)
        layer_diags: dict[str, dict[str, float]] = {}

        for idx, layer_idx in enumerate(cfg.edit_layers):
            k1, h_lstar = self._collect_layer_keys_and_lstar_hidden(batch_cases, layer_idx)
            remaining_layers = float(len(cfg.edit_layers) - idx)
            residual = (z_targets - h_lstar) / remaining_layers

            delta, k_new, q_new, gram_new, diag = compute_alphaedit_layer_delta(
                residual=residual,
                k1=k1,
                projector=self.projectors[layer_idx],
                lam=cfg.alphaedit_lambda,
                prev_k_all=self.k_all[layer_idx],
                prev_q_all=self.q_all[layer_idx],
                prev_gram=self.gram[layer_idx],
                max_batch_norm=cfg.encore_max_batch_norm,
            )
            self.k_all[layer_idx] = k_new
            self.q_all[layer_idx] = q_new
            self.gram[layer_idx] = gram_new

            with torch.no_grad():
                w = self.model.model.layers[layer_idx].mlp.down_proj.weight
                w.add_(delta.to(device=w.device, dtype=w.dtype))

            layer_diags[str(layer_idx)] = diag
            del k1, h_lstar, residual, delta

        del z_targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "batch_size": len(batch_cases),
            "elapsed_seconds": time.perf_counter() - started,
            **z_stats,
            "layers": layer_diags,
        }


def compute_ngram_entropy(text: str) -> float:
    """ROME / MEMIT / AlphaEdit weighted bi-/tri-gram Shannon entropy (bits)."""
    tokens = _WORD_RE.findall(text.lower())
    if len(tokens) < 3:
        return 0.0
    entropies = []
    for n in (2, 3):
        ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        counts = Counter(ngrams)
        total = float(len(ngrams))
        ent = -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
        entropies.append(ent)
    # Standard ROME/MEMIT weights [2/3, 4/3] normalized by sum (2.0) -> (1/3)*H2 + (2/3)*H3.
    return (2.0 / 3.0 * entropies[0] + 4.0 / 3.0 * entropies[1]) / 2.0


@torch.no_grad()
def evaluate_generation_entropy(
    model: nn.Module,
    gen_prompts: list[str],
    tokenizer,
    pad_id: int,
    device: torch.device,
    prepend_bos: bool = True,
    max_new_tokens: int = 64,
    batch_size: int = 32,
) -> dict[str, float]:
    """Generate continuations for ``gen_prompts`` and compute mean weighted bi-/tri-gram entropy."""
    if not gen_prompts:
        return {"ge_bits": 0.0, "ge_100": 0.0, "n_prompts": 0}
    model.eval()
    bos = [int(tokenizer.bos_token_id)] if (prepend_bos and tokenizer.bos_token_id is not None) else []
    prompt_ids_list = [bos + tokenizer.encode(p, add_special_tokens=False) for p in gen_prompts]

    texts: list[str] = []
    for start in range(0, len(prompt_ids_list), batch_size):
        chunk = prompt_ids_list[start : start + batch_size]
        max_len = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(chunk):
            off = max_len - len(seq)
            ids[i, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[i, off:] = 1
        gen = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        for row_idx in range(len(chunk)):
            full_text = tokenizer.decode(gen[row_idx, max_len - len(chunk[row_idx]) :].cpu().tolist(), skip_special_tokens=True)
            texts.append(full_text)
        del ids, mask, gen

    ents = [compute_ngram_entropy(t) for t in texts]
    mean_bits = sum(ents) / max(1, len(ents))
    return {"ge_bits": mean_bits, "ge_100": 100.0 * mean_bits, "n_prompts": len(texts)}


@torch.no_grad()
def _score_prompt_target_pair_batch(
    model: nn.Module,
    items: list[tuple[list[int], list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
    return_first_logp: bool = False,
) -> tuple[list[float], list[float], list[bool], list[bool], list[Tensor] | None]:
    """Batched evaluation of ``(avg_nll_new, avg_nll_true, top1_new_first, top1_true_first)``."""
    model.eval()
    n_items = len(items)
    nll_new: list[float] = [0.0] * n_items
    nll_true: list[float] = [0.0] * n_items
    top1_new: list[bool] = [False] * n_items
    top1_true: list[bool] = [False] * n_items
    first_logp_out: list[Tensor] | None = [] if return_first_logp else None

    for start in range(0, n_items, batch_size):
        chunk = items[start : start + batch_size]
        # Deduplicate single-token pairs into one forward row; use two rows only when target spans > 1 token.
        seqs: list[list[int]] = []
        meta: list[tuple[int, int, list[int], list[int] | None]] = []  # (local_idx, prompt_len, primary_ids, shared_true_ids)
        is_new_row: list[bool] = []
        for loc_i, (p_ids, new_ids, true_ids) in enumerate(chunk):
            if len(new_ids) == 1 and len(true_ids) == 1:
                seqs.append(p_ids)
                meta.append((loc_i, len(p_ids), new_ids, true_ids))
                is_new_row.append(True)
            else:
                seqs.append(p_ids + new_ids[:-1])
                meta.append((loc_i, len(p_ids), new_ids, None))
                is_new_row.append(True)
                seqs.append(p_ids + true_ids[:-1])
                meta.append((loc_i, len(p_ids), true_ids, None))
                is_new_row.append(False)

        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[r, : len(s)] = 1

        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        chunk_first_lp: list[Tensor | None] = [None] * len(chunk)

        for r, ((loc_i, p_len, t_ids, shared_true), is_new) in enumerate(zip(meta, is_new_row)):
            g_idx = start + loc_i
            if shared_true is not None:
                row_logits = logits[r, p_len - 1].float()
                logp = F.log_softmax(row_logits, dim=-1)
                first_pred = int(row_logits.argmax().item())
                nll_new[g_idx] = float(-logp[int(t_ids[0])].item())
                nll_true[g_idx] = float(-logp[int(shared_true[0])].item())
                top1_new[g_idx] = (first_pred == int(t_ids[0]))
                top1_true[g_idx] = (first_pred == int(shared_true[0]))
                if return_first_logp:
                    chunk_first_lp[loc_i] = logp.to(dtype=torch.float16).cpu()
                continue

            span_logits = logits[r, p_len - 1 : p_len - 1 + len(t_ids)].float()
            tgt = torch.tensor(t_ids, dtype=torch.long, device=device)
            loss_val = float(F.cross_entropy(span_logits, tgt).item())
            first_pred = int(span_logits[0].argmax().item())
            if is_new:
                nll_new[g_idx] = loss_val
                top1_new[g_idx] = (first_pred == int(t_ids[0]))
                if return_first_logp:
                    chunk_first_lp[loc_i] = F.log_softmax(span_logits[0], dim=-1).to(dtype=torch.float16).cpu()
            else:
                nll_true[g_idx] = loss_val
                top1_true[g_idx] = (first_pred == int(t_ids[0]))

        if first_logp_out is not None:
            first_logp_out.extend(lp for lp in chunk_first_lp if lp is not None)
        del ids, mask, logits

    return nll_new, nll_true, top1_new, top1_true, first_logp_out


@torch.no_grad()
def precompute_cf_neighborhood_baseline(
    model: nn.Module,
    cases: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
    kl_subset: int = 500,
) -> dict:
    """Precompute pre-edit neighborhood correctness and fp16 logp on a fixed KL subset (<=500 cases)."""
    nb_items: list[tuple[list[int], list[int], list[int]]] = []
    nb_case_idx: list[int] = []
    for c_idx, c in enumerate(cases):
        for n_ids in c["neighborhood_ids"]:
            nb_items.append((n_ids, c["target_new_ids"], c["target_true_ids"]))
            nb_case_idx.append(c_idx)

    # Stream KL log-probs only on the first ``kl_subset`` cases (~1500 prompts * 128k * 2B = ~384 MB CPU RAM).
    kl_limit = min(len(cases), kl_subset)
    kl_items = [
        (n_ids, c["target_new_ids"], c["target_true_ids"])
        for c in cases[:kl_limit]
        for n_ids in c["neighborhood_ids"]
    ]
    nll_n, nll_t, _t1_n, t1_t, _ = _score_prompt_target_pair_batch(
        model, nb_items, pad_id, device, batch_size=batch_size, return_first_logp=False
    )
    _, _, _, _, kl_logps = _score_prompt_target_pair_batch(
        model, kl_items, pad_id, device, batch_size=batch_size, return_first_logp=True
    )
    return {
        "nb_pre_gt": [nt < nn for nn, nt in zip(nll_n, nll_t)],
        "nb_pre_t1": t1_t,
        "kl_limit": kl_limit,
        "kl_pre_logps": kl_logps or [],
    }


@torch.no_grad()
def evaluate_counterfact_checkpoint(
    model: nn.Module,
    cases_so_far: list[dict],
    pre_nb: dict,
    val_chunks: Tensor,
    eval_ppl_fn: Callable[[nn.Module, Tensor, torch.device], float],
    base_ppl: float,
    tokenizer,
    pad_id: int,
    device: torch.device,
    prepend_bos: bool = True,
    batch_size: int = 32,
    wave_size: int = 500,
    gen_n: int = 100,
    compute_fluency: bool = True,
) -> dict:
    """Standard AlphaEdit / CounterFact evaluation at a cumulative sequential checkpoint."""
    n = len(cases_so_far)
    # 1. Efficacy on all edited cases so far
    eff_items = [(c["prompt_ids"], c["target_new_ids"], c["target_true_ids"]) for c in cases_so_far]
    e_nn, e_nt, e_t1, _, _ = _score_prompt_target_pair_batch(model, eff_items, pad_id, device, batch_size=batch_size)
    eff_gt_flags = [nn < nt for nn, nt in zip(e_nn, e_nt)]
    efficacy_gt = sum(eff_gt_flags) / max(1, n)
    efficacy_top1 = sum(e_t1) / max(1, n)

    # Wave breakdown (every 500 edits, including Batch 1..5 survival)
    wave_ret: dict[str, dict[str, float]] = {}
    for w_start in range(0, n, wave_size):
        w_end = min(n, w_start + wave_size)
        w_idx = (w_start // wave_size) + 1
        wave_ret[f"wave_{w_idx}"] = {
            "efficacy_gt": sum(eff_gt_flags[w_start:w_end]) / max(1, w_end - w_start),
            "efficacy_top1": sum(e_t1[w_start:w_end]) / max(1, w_end - w_start),
        }

    # 2. Generalization (unseen paraphrases)
    para_items = [
        (p_ids, c["target_new_ids"], c["target_true_ids"])
        for c in cases_so_far
        for p_ids in c["paraphrase_ids"]
    ]
    p_nn, p_nt, p_t1, _, _ = _score_prompt_target_pair_batch(model, para_items, pad_id, device, batch_size=batch_size)
    gen_gt = sum(nn < nt for nn, nt in zip(p_nn, p_nt)) / max(1, len(para_items))
    gen_top1 = sum(p_t1) / max(1, len(para_items))

    # 3. Specificity (neighborhood prompts + streaming full-vocab KL on fixed subset)
    nb_items = [
        (n_ids, c["target_new_ids"], c["target_true_ids"])
        for c in cases_so_far
        for n_ids in c["neighborhood_ids"]
    ]
    nb_nn, nb_nt, _, nb_t1, _ = _score_prompt_target_pair_batch(model, nb_items, pad_id, device, batch_size=batch_size)
    spec_gt_all = sum(nt < nn for nn, nt in zip(nb_nn, nb_nt)) / max(1, len(nb_items))
    spec_t1_all = sum(nb_t1) / max(1, len(nb_items))

    pre_gt_flags = pre_nb["nb_pre_gt"][: len(nb_items)]
    pre_t1_flags = pre_nb["nb_pre_t1"][: len(nb_items)]
    pre_gt_den = sum(pre_gt_flags)
    pre_t1_den = sum(pre_t1_flags)
    spec_gt_pre = sum((nt < nn) and ok for nn, nt, ok in zip(nb_nn, nb_nt, pre_gt_flags)) / max(1, pre_gt_den)
    spec_t1_pre = sum(t1 and ok for t1, ok in zip(nb_t1, pre_t1_flags)) / max(1, pre_t1_den)

    # Streaming KL on the precomputed KL subset
    kl_limit = min(n, int(pre_nb["kl_limit"]))
    kl_pre_logps = pre_nb["kl_pre_logps"]
    kl_items = [
        (n_ids, c["target_new_ids"], c["target_true_ids"])
        for c in cases_so_far[:kl_limit]
        for n_ids in c["neighborhood_ids"]
    ]
    kl_sum = 0.0
    kl_cnt = 0
    for start in range(0, len(kl_items), batch_size):
        chunk = kl_items[start : start + batch_size]
        seqs = [p_ids for p_ids, _, _ in chunk]
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        last = torch.empty(len(seqs), dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[r, : len(s)] = 1
            last[r] = len(s) - 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        rows = torch.arange(len(seqs), device=device)
        post_lp = F.log_softmax(logits[rows, last].float(), dim=-1)
        pre_lp = torch.stack(kl_pre_logps[start : start + len(chunk)], dim=0).to(device=device, dtype=torch.float32)
        kls = (pre_lp.exp() * (pre_lp - post_lp)).sum(dim=-1)
        kl_sum += float(kls.sum().item())
        kl_cnt += len(chunk)
        del ids, mask, logits, post_lp, pre_lp, kls
    nb_mean_kl = kl_sum / max(1, kl_cnt)

    # 4. Fluency (WikiText-2 PPL + Generation Weighted Bi-/Tri-gram Entropy)
    wt2_ppl = eval_ppl_fn(model, val_chunks, device) if compute_fluency else None
    ge = (
        evaluate_generation_entropy(
            model,
            [c["generation_prompt"] for c in cases_so_far[:gen_n] if c.get("generation_prompt")],
            tokenizer,
            pad_id,
            device,
            prepend_bos=prepend_bos,
            max_new_tokens=64,
            batch_size=32,
        )
        if compute_fluency
        else None
    )

    return {
        "step": n,
        "efficacy_gt": efficacy_gt,
        "efficacy_top1": efficacy_top1,
        "generalization_gt": gen_gt,
        "generalization_top1": gen_top1,
        "specificity_gt_all": spec_gt_all,
        "specificity_top1_all": spec_t1_all,
        "specificity_gt_pre": spec_gt_pre,
        "specificity_top1_pre": spec_t1_pre,
        "nb_mean_kl": nb_mean_kl,
        "wave_retention": wave_ret,
        "wikitext2_val_ppl": wt2_ppl,
        "delta_ppl": (wt2_ppl - base_ppl) if wt2_ppl is not None else None,
        "fluency_ge_bits": ge["ge_bits"] if ge is not None else None,
        "fluency_ge_100": ge["ge_100"] if ge is not None else None,
    }


@torch.no_grad()
def _teacher_forced_span_accuracy_batch(
    model: nn.Module,
    items: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float]:
    """Return ``(mean_token_acc, exact_span_match_rate)`` for multi-token targets."""
    model.eval()
    tok_accs: list[float] = []
    exact_hits = 0
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        seqs = [p_ids + t_ids[:-1] for p_ids, t_ids in chunk]
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[r, : len(s)] = 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        for r, (p_ids, t_ids) in enumerate(chunk):
            p_len = len(p_ids)
            span_logits = logits[r, p_len - 1 : p_len - 1 + len(t_ids)]
            tgt = torch.tensor(t_ids, dtype=torch.long, device=device)
            matches = (span_logits.argmax(dim=-1) == tgt)
            tok_accs.append(float(matches.float().mean().item()))
            exact_hits += int(bool(matches.all().item()))
        del ids, mask, logits
    n = max(1, len(items))
    return sum(tok_accs) / n, exact_hits / n


@torch.no_grad()
def precompute_zsre_locality_targets(
    model: nn.Module,
    cases: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> list[list[int]]:
    """Record pre-edit greedy/teacher-forced next-token predictions on ZsRE locality prompts."""
    model.eval()
    pre_preds: list[list[int]] = []
    for start in range(0, len(cases), batch_size):
        chunk = cases[start : start + batch_size]
        seqs = [c["locality_prompt_ids"] + c["locality_target_ids"][:-1] for c in chunk]
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[r, : len(s)] = 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        for r, c in enumerate(chunk):
            p_len = len(c["locality_prompt_ids"])
            t_len = len(c["locality_target_ids"])
            preds = logits[r, p_len - 1 : p_len - 1 + t_len].argmax(dim=-1).cpu().tolist()
            pre_preds.append([int(x) for x in preds])
        del ids, mask, logits
    return pre_preds


@torch.no_grad()
def evaluate_zsre_checkpoint(
    model: nn.Module,
    cases_so_far: list[dict],
    pre_loc_preds: list[list[int]],
    tokenizer,
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
    gen_subset: int = 128,
) -> dict:
    """Standard AlphaEdit ZsRE evaluation: Efficacy, Generalization, Specificity (token + EM/F1)."""
    eff_tok, eff_exact = _teacher_forced_span_accuracy_batch(
        model, [(c["prompt_ids"], c["target_new_ids"]) for c in cases_so_far], pad_id, device, batch_size=batch_size
    )
    gen_tok, gen_exact = _teacher_forced_span_accuracy_batch(
        model, [(c["rephrase_ids"], c["target_new_ids"]) for c in cases_so_far], pad_id, device, batch_size=batch_size
    )
    # Locality unchanged accuracy: match pre-edit token predictions (exact AlphaEdit ZsRE Specificity).
    loc_tok, loc_exact = _teacher_forced_span_accuracy_batch(
        model,
        [(c["locality_prompt_ids"], pre_loc_preds[i]) for i, c in enumerate(cases_so_far)],
        pad_id,
        device,
        batch_size=batch_size,
    )

    sub = cases_so_far[: min(len(cases_so_far), gen_subset)]
    ed_gens = greedy_generate_batch(
        model, [c["prompt_ids"] for c in sub], tokenizer, pad_id, device, max_new_tokens=12, batch_size=batch_size
    )
    rep_gens = greedy_generate_batch(
        model, [c["rephrase_ids"] for c in sub], tokenizer, pad_id, device, max_new_tokens=12, batch_size=batch_size
    )
    ed_em = sum(answer_exact_match(g, [c["target_new"]]) for g, c in zip(ed_gens, sub)) / max(1, len(sub))
    ed_f1 = sum(answer_token_f1(g, [c["target_new"]]) for g, c in zip(ed_gens, sub)) / max(1, len(sub))
    rep_em = sum(answer_exact_match(g, [c["target_new"]]) for g, c in zip(rep_gens, sub)) / max(1, len(sub))
    rep_f1 = sum(answer_token_f1(g, [c["target_new"]]) for g, c in zip(rep_gens, sub)) / max(1, len(sub))

    return {
        "step": len(cases_so_far),
        "efficacy_tok": eff_tok,
        "efficacy_exact": eff_exact,
        "generalization_tok": gen_tok,
        "generalization_exact": gen_exact,
        "specificity_tok": loc_tok,
        "specificity_exact": loc_exact,
        "gen_edit_em": ed_em,
        "gen_edit_f1": ed_f1,
        "gen_rephrase_em": rep_em,
        "gen_rephrase_f1": rep_f1,
    }


@torch.no_grad()
def measure_subject_key_geometry(
    model: nn.Module,
    cases: list[dict],
    layer_indices: tuple[int, ...],
    tokenizer,
    pad_id: int,
    device: torch.device,
    prepend_bos: bool = True,
    batch_size: int = 32,
) -> dict:
    """Measure SwiGLU key rank, paraphrase cosine, overlap, and Edit SIR at exact subject-last-token."""
    layers = tuple(int(l) for l in layer_indices)
    model.eval()
    captured: dict[int, Tensor] = {}
    handles = []
    for layer_idx in layers:
        def _pre_hook(_mod, inputs, idx=layer_idx):
            captured[idx] = inputs[0]
        handles.append(model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_pre_hook))

    def extract_at_pos(seq_pos_list: list[tuple[list[int], int]]) -> dict[int, Tensor]:
        per_layer: dict[int, list[Tensor]] = {l: [] for l in layers}
        for start in range(0, len(seq_pos_list), batch_size):
            chunk = seq_pos_list[start : start + batch_size]
            max_len = max(len(s) for s, _ in chunk)
            ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            pos_t = torch.empty(len(chunk), dtype=torch.long, device=device)
            for idx, (seq, pos) in enumerate(chunk):
                ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[idx, : len(seq)] = 1
                pos_t[idx] = min(pos, len(seq) - 1)
            model(input_ids=ids, attention_mask=mask, use_cache=False)
            rows = torch.arange(len(chunk), device=device)
            for l in layers:
                per_layer[l].append(captured[l][rows, pos_t].detach().float().cpu())
            captured.clear()
            del ids, mask
        return {l: torch.cat(per_layer[l], dim=0) for l in layers}

    try:
        main_items = [
            (c["prompt_ids"], find_subject_last_token_idx(tokenizer, c["prompt"], c["subject"], c["prompt_ids"], prepend_bos))
            for c in cases
        ]
        para_items: list[tuple[list[int], int]] = []
        para_slices: list[tuple[int, int]] = []
        nb_items: list[tuple[list[int], int]] = []
        nb_slices: list[tuple[int, int]] = []
        for c in cases:
            p0 = len(para_items)
            for p_str, p_ids in zip(c["paraphrase_prompts"], c["paraphrase_ids"]):
                s_pos = find_subject_last_token_idx(tokenizer, p_str, c["subject"], p_ids, prepend_bos)
                para_items.append((p_ids, s_pos))
            para_slices.append((p0, len(para_items)))

            n0 = len(nb_items)
            for n_str, n_ids in zip(c["neighborhood_prompts"], c["neighborhood_ids"]):
                # Neighborhood prompts share the relation with a different subject; locate the subject
                # token by taking the span preceding the relation suffix (or last non-relation token).
                nb_pos = _estimate_nb_subject_pos(n_ids, c["prompt_ids"], main_items[len(nb_slices)][1])
                nb_items.append((n_ids, nb_pos))
            nb_slices.append((n0, len(nb_items)))

        main_keys = extract_at_pos(main_items)
        para_keys = extract_at_pos(para_items)
        nb_keys = extract_at_pos(nb_items)
    finally:
        for h in handles:
            h.remove()

    per_layer_stats: dict[str, dict[str, float]] = {}
    true_keys = [tuple(c["target_true_ids"]) for c in cases]
    n = len(cases)
    off_diag = ~torch.eye(n, dtype=torch.bool)
    same_val = torch.tensor([[true_keys[i] == true_keys[j] for j in range(n)] for i in range(n)], dtype=torch.bool) & off_diag

    for l in layers:
        mk = main_keys[l]
        mk_n = F.normalize(mk, p=2, dim=-1, eps=1e-6)
        pk_n = F.normalize(para_keys[l], p=2, dim=-1, eps=1e-6)
        nk_n = F.normalize(nb_keys[l], p=2, dim=-1, eps=1e-6)

        para_vals = [float((pk_n[p0:p1] @ mk_n[idx]).mean()) for idx, (p0, p1) in enumerate(para_slices) if p1 > p0]
        nb_vals = [float((nk_n[n0:n1] @ mk_n[idx]).abs().mean()) for idx, (n0, n1) in enumerate(nb_slices) if n1 > n0]
        gram = (mk_n @ mk_n.T).abs()
        all_ov = float(gram[off_diag].mean()) if n > 1 else 0.0
        sv_ov = float(gram[same_val].mean()) if bool(same_val.any()) else 0.0

        para_cos = sum(para_vals) / max(1, len(para_vals))
        nb_ov = sum(nb_vals) / max(1, len(nb_vals))
        per_layer_stats[str(l)] = {
            "key_effective_rank": effective_rank(mk),
            "paraphrase_key_cosine": para_cos,
            "neighborhood_key_overlap": nb_ov,
            "same_value_key_overlap": sv_ov,
            "all_pair_key_overlap": all_ov,
            "edit_sir_neighborhood": para_cos / max(nb_ov, 1e-6),
            "edit_sir_same_value": para_cos / max(sv_ov, 1e-6),
        }

    def _mean(field: str) -> float:
        return sum(per_layer_stats[str(l)][field] for l in layers) / len(layers)

    return {
        "layers": list(layers),
        "per_layer": per_layer_stats,
        "mean_rank": _mean("key_effective_rank"),
        "mean_para_cos": _mean("paraphrase_key_cosine"),
        "mean_nb_overlap": _mean("neighborhood_key_overlap"),
        "mean_sv_overlap": _mean("same_value_key_overlap"),
        "mean_sir_neighborhood": _mean("edit_sir_neighborhood"),
        "mean_sir_same_value": _mean("edit_sir_same_value"),
    }


def _estimate_nb_subject_pos(nb_ids: list[int], main_ids: list[int], main_subj_pos: int) -> int:
    """Align neighborhood subject-last-token position by matching trailing relation suffix length."""
    suffix_len = max(0, len(main_ids) - 1 - main_subj_pos)
    pos = len(nb_ids) - 1 - suffix_len
    return max(0, min(pos, len(nb_ids) - 1))


def load_alphaedit_counterfact_splits(
    tokenizer,
    n_eval: int = 2000,
    max_train_pairs: int = 8000,
    prepend_bos: bool = True,
    extra_excluded_subjects: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Build strictly disjoint ``(train_pairs, eval_cases)`` for 2,000-edit AlphaEdit CounterFact.

    Supports multi-token targets cleanly and asserts zero overlap in ``case_id``,
    normalized ``subject``, and normalized ``prompt`` across CF-train, CF-eval, and ZsRE.
    """
    import datasets

    bos = [int(tokenizer.bos_token_id)] if (prepend_bos and tokenizer.bos_token_id is not None) else []
    raw_test = datasets.load_dataset("azhx/counterfact", split="test")
    raw_train = datasets.load_dataset("azhx/counterfact", split="train")

    def parse_eval_row(row: dict) -> dict | None:
        rw = row["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        prompt = rw["prompt"].format(subj).strip()
        t_true = str(rw["target_true"]["str"]).strip()
        t_new = str(rw["target_new"]["str"]).strip()
        if not subj or not prompt or not t_true or not t_new or t_true.lower() == t_new.lower():
            return None
        true_ids = tokenizer.encode(" " + t_true, add_special_tokens=False)
        new_ids = tokenizer.encode(" " + t_new, add_special_tokens=False)
        if not true_ids or not new_ids or len(true_ids) > 6 or len(new_ids) > 6 or true_ids == new_ids:
            return None
        paras = [p.strip() for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and len(p.strip()) > 3][:2]
        nbs = [p.strip() for p in row.get("neighborhood_prompts", []) if isinstance(p, str) and len(p.strip()) > 3][:3]
        gens = [p.strip() for p in row.get("generation_prompts", []) if isinstance(p, str) and len(p.strip()) > 3]
        if not paras or len(nbs) < 2:
            return None
        prompt_ids = bos + tokenizer.encode(prompt, add_special_tokens=False)
        para_ids = [bos + tokenizer.encode(p, add_special_tokens=False) for p in paras]
        nb_ids = [bos + tokenizer.encode(p, add_special_tokens=False) for p in nbs]
        if len(prompt_ids) > 96 or max(len(x) for x in para_ids) > 96 or max(len(x) for x in nb_ids) > 96:
            return None
        return {
            "case_id": int(row["case_id"]),
            "relation_id": str(rw["relation_id"]),
            "subject": subj,
            "prompt": prompt,
            "prompt_ids": prompt_ids,
            "target_true": t_true,
            "target_new": t_new,
            "target_true_ids": [int(x) for x in true_ids],
            "target_new_ids": [int(x) for x in new_ids],
            "paraphrase_prompts": paras,
            "paraphrase_ids": para_ids,
            "neighborhood_prompts": nbs,
            "neighborhood_ids": nb_ids,
            "generation_prompt": gens[0] if gens else prompt,
        }

    eval_cases: list[dict] = []
    seen_cids: set[int] = set()
    for row in raw_test:
        parsed = parse_eval_row(row)
        if parsed is not None and parsed["case_id"] not in seen_cids:
            seen_cids.add(parsed["case_id"])
            eval_cases.append(parsed)
        if len(eval_cases) >= n_eval:
            break

    n_train = len(raw_train)
    tail_start = max(0, n_train - 4000)
    if len(eval_cases) < n_eval:
        for idx in range(tail_start, n_train):
            parsed = parse_eval_row(raw_train[idx])
            if parsed is not None and parsed["case_id"] not in seen_cids:
                seen_cids.add(parsed["case_id"])
                eval_cases.append(parsed)
            if len(eval_cases) >= n_eval:
                break

    if len(eval_cases) < n_eval:
        raise RuntimeError(f"Only found {len(eval_cases)} CounterFact eval cases (needed {n_eval})")

    eval_cids = {c["case_id"] for c in eval_cases}
    eval_subjs = {c["subject"].strip().lower() for c in eval_cases}
    eval_prompts = {c["prompt"].strip().lower() for c in eval_cases}
    extra_subjs = {s.strip().lower() for s in (extra_excluded_subjects or set())}

    train_pairs: list[dict] = []
    for idx in range(tail_start):
        row = raw_train[idx]
        cid = int(row["case_id"])
        rw = row["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        if not subj or cid in eval_cids or subj.lower() in eval_subjs or subj.lower() in extra_subjs:
            continue
        main_prompt = rw["prompt"].format(subj).strip()
        if main_prompt.lower() in eval_prompts:
            continue
        # Select a paraphrase that explicitly mentions the subject so subject-last-token keys align cleanly.
        paras = [
            p.strip()
            for p in row.get("paraphrase_prompts", [])
            if isinstance(p, str) and len(p.strip()) > 3 and subj.lower() in p.lower()
        ]
        if not paras:
            continue
        true_ids = tokenizer.encode(" " + str(rw["target_true"]["str"]).strip(), add_special_tokens=False)
        if not true_ids or len(true_ids) > 6:
            continue
        main_ids = bos + tokenizer.encode(main_prompt, add_special_tokens=False)
        para_ids = bos + tokenizer.encode(paras[0], add_special_tokens=False)
        if len(main_ids) > 80 or len(para_ids) > 80:
            continue
        main_subj_pos = find_subject_last_token_idx(tokenizer, main_prompt, subj, main_ids, prepend_bos=prepend_bos)
        para_subj_pos = find_subject_last_token_idx(tokenizer, paras[0], subj, para_ids, prepend_bos=prepend_bos)
        train_pairs.append(
            {
                "case_id": cid,
                "subject": subj,
                "prompt": main_prompt,
                "main_full": main_ids + [int(x) for x in true_ids],
                "para_full": para_ids + [int(x) for x in true_ids],
                "main_subj_pos": main_subj_pos,
                "para_subj_pos": para_subj_pos,
                "main_readout_pos": len(main_ids) - 1,
                "para_readout_pos": len(para_ids) - 1,
            }
        )
        if len(train_pairs) >= max_train_pairs:
            break

    train_cids = {p["case_id"] for p in train_pairs}
    train_subjs = {p["subject"].strip().lower() for p in train_pairs}
    train_prompts = {p["prompt"].strip().lower() for p in train_pairs}
    assert not (train_cids & eval_cids), "CounterFact case_id leakage detected"
    assert not (train_subjs & eval_subjs), "CounterFact subject leakage detected"
    assert not (train_prompts & eval_prompts), "CounterFact prompt leakage detected"
    assert not (train_subjs & extra_subjs), "ZsRE subject leakage detected in CF-train"
    return train_pairs, eval_cases


def load_alphaedit_zsre_eval(
    tokenizer,
    n_eval: int = 1000,
    prepend_bos: bool = True,
) -> list[dict]:
    """Load ``n_eval`` clean ZsRE sequential editing cases in standard AlphaEdit format."""
    raw = _extract_zsre_rows()
    bos = [int(tokenizer.bos_token_id)] if (prepend_bos and tokenizer.bos_token_id is not None) else []
    cases: list[dict] = []
    seen: set[str] = set()

    for idx, row in enumerate(raw):
        prompt = (row.get("prompt") or row.get("src") or "").strip()
        rephrase = (row.get("rephrase") or row.get("rephrase_prompt") or "").strip()
        subject = str(row.get("subject", "")).strip()
        new_raw = row.get("target_new") or row.get("alt") or ""
        if isinstance(new_raw, list):
            new_raw = new_raw[0] if new_raw else ""
        target_new = str(new_raw).strip()

        loc_prompt = str(row.get("loc") or row.get("locality_prompt") or "").strip()
        loc_ans_raw = row.get("loc_ans") or row.get("locality_ground_truth") or ""
        if not loc_prompt and isinstance(row.get("locality"), dict):
            for vals in row["locality"].values():
                if isinstance(vals, list) and vals and isinstance(vals[0], dict):
                    loc_prompt = str(vals[0].get("prompt", "")).strip()
                    loc_ans_raw = vals[0].get("ground_truth", "")
                    break
        if isinstance(loc_ans_raw, list):
            loc_ans_raw = loc_ans_raw[0] if loc_ans_raw else ""
        loc_ans = str(loc_ans_raw).strip()
        if loc_prompt.lower().startswith("nq question:"):
            loc_prompt = loc_prompt[len("nq question:") :].strip()

        if not prompt or not rephrase or not target_new or not loc_prompt or not loc_ans:
            continue
        if prompt.lower() in seen:
            continue
        new_ids = tokenizer.encode(" " + target_new, add_special_tokens=False)
        loc_t_ids = tokenizer.encode(" " + loc_ans, add_special_tokens=False)
        if not new_ids or len(new_ids) > 8 or not loc_t_ids or len(loc_t_ids) > 8:
            continue

        p_ids = bos + tokenizer.encode(prompt, add_special_tokens=False)
        r_ids = bos + tokenizer.encode(rephrase, add_special_tokens=False)
        lp_ids = bos + tokenizer.encode(loc_prompt, add_special_tokens=False)
        if len(p_ids) > 96 or len(r_ids) > 96 or len(lp_ids) > 96:
            continue

        seen.add(prompt.lower())
        cases.append(
            {
                "id": idx,
                "subject": subject if subject else prompt.split("?")[0][-24:],
                "prompt": prompt,
                "prompt_ids": p_ids,
                "rephrase_prompt": rephrase,
                "rephrase_ids": r_ids,
                "target_new": target_new,
                "target_new_ids": [int(x) for x in new_ids],
                "locality_prompt": loc_prompt,
                "locality_prompt_ids": lp_ids,
                "locality_target": loc_ans,
                "locality_target_ids": [int(x) for x in loc_t_ids],
            }
        )
        if len(cases) >= n_eval:
            break

    if len(cases) < n_eval:
        raise RuntimeError(f"Only found {len(cases)} ZsRE eval cases (needed {n_eval})")
    return cases
