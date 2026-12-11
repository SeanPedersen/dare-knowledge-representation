"""All-layer DREGA basin objectives and zero-inference-overhead adapter.

Extends ``DREGAScaleAdapter`` with two fast, cache-local associative basin
mechanisms plus scale-free SwiGLU key outlier control, all removable via
``remove()`` after training for a 100% standard Transformer checkpoint:

1. **DREGA-Group InfoNCE Basin** (``BlindSlotProjector`` + ``drega_group_basin_loss``):
   Maps each orthogonal residual slot ``z_k`` blindly (no cross-slot leakage)
   onto a shared unit hypersphere ``u_k``. Pulls every slot toward the
   leave-one-out consensus centroid of the other ``K - 1`` slots of the same
   token while repelling consensus basins of other documents (live + FIFO queue).

2. **Fast Asymmetric Factorized Chimeric EBM** (``FastFactorizedEnergyHead`` +
   ``fast_chimeric_ebm_loss``):
   Computes exact all-pairs bilinear relational energy
   ``E(Z) = -mean_{i != j} <u_i(z_i), v_j(z_j)>`` in ``O(B * K * r)`` via the
   sum-minus-diagonal algebraic identity (no ``K^2 * D^2`` 4D einsum), trained
   with softplus margin against cross-document slot-spliced chimeric negatives.

3. **Hinged Key-Kurtosis Cap** (``hinged_key_kurtosis_loss``):
   Scale-free per-token excess kurtosis regularizer on SwiGLU MLP keys that
   permits healthy distributed sparsity (``kurt <= target``) while suppressing
   toxic single-channel super-activations that hurt W4A8 quantization and editing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .drega_edit import orthogonal_mix_matrix
from .drega_scale import same_doc_repeat_key_loss
from .losses import scale_free_factorization_loss, slot_interference_loss
from .qwen_drega import FeatureQueue, choose_slot_partition, cross_doc_key_interference


def aux_ramp_cooldown(
    step: int,
    total_steps: int,
    ramp_steps: int = 200,
    cooldown_frac: float = 0.15,
    min_scale: float = 0.25,
) -> float:
    """Linear warmup ramp followed by optional cosine cooldown in the final fraction."""
    if step <= 0 or total_steps <= 0:
        return 0.0
    if ramp_steps > 0 and step < ramp_steps:
        return float(step) / float(ramp_steps)
    if cooldown_frac <= 0.0 or min_scale >= 1.0:
        return 1.0
    cooldown_start = int(round(total_steps * (1.0 - cooldown_frac)))
    if step <= cooldown_start:
        return 1.0
    denom = max(1, total_steps - cooldown_start)
    frac = min(1.0, max(0.0, float(step - cooldown_start) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(min_scale + (1.0 - min_scale) * cosine)


def sample_content_positions_masked(
    input_ids: Tensor,
    content_token_mask: Tensor,
    tokens_per_seq: int = 4,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Zero-sync GPU sampler prioritizing unlabeled content (non-stopword) tokens.

    Assigns random priority in ``(1.0, 2.0)`` to interior content tokens and
    ``(0.0, 1.0)`` to valid non-content interior tokens (fallback if a short
    sequence has fewer than ``tokens_per_seq`` content tokens), selecting exact
    fixed-shape ``tokens_per_seq`` positions per row via ``topk`` with zero syncs.
    """
    device = input_ids.device
    batch_size, seq_len = input_ids.shape
    if batch_size == 0 or seq_len < 4 or tokens_per_seq <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty

    mask_dev = content_token_mask.to(device=device)
    is_content = mask_dev[input_ids.clamp(0, mask_dev.shape[0] - 1)]  # [B, T]
    valid = torch.ones_like(is_content, dtype=torch.bool)
    valid[:, :2] = False  # skip BOS/first token
    if attention_mask is not None:
        valid = valid & attention_mask.bool()

    k = min(int(tokens_per_seq), seq_len - 2)
    rand_u = torch.rand((batch_size, seq_len), device=device, dtype=torch.float32)
    scores = torch.where(
        valid & is_content,
        rand_u + 1.0,
        torch.where(valid, rand_u, torch.full_like(rand_u, -1.0)),
    )
    cols = scores.topk(k=k, dim=-1, sorted=False).indices  # [B, k]
    rows = torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, k)
    flat_rows = rows.reshape(-1)
    return flat_rows, cols.reshape(-1), flat_rows


def hinged_key_kurtosis_loss(
    keys: Tensor,
    target_kurtosis: float = 12.0,
    eps: float = 1e-6,
) -> Tensor:
    """Scale-free hinged log-excess kurtosis cap over SwiGLU keys ``[..., d_k]``.

    Penalizes keys whose 4th-moment concentration exceeds ``target_kurtosis``
    while leaving healthy sparse distributed keys (``kurt <= target_kurtosis``)
    untouched. Uses ``log1p`` damping for bounded gradients in mixed precision.
    """
    if keys.numel() == 0:
        return keys.new_zeros((), dtype=torch.float32)
    kf = keys.float()
    m2 = kf.square().mean(dim=-1).clamp_min(eps)
    m4 = kf.pow(4).mean(dim=-1)
    kurt = m4 / (m2 * m2)
    return torch.log1p(F.relu(kurt - float(target_kurtosis))).mean()


class BlindSlotProjector(nn.Module):
    """K strictly independent per-slot 2-layer MLPs mapping ``[N, K, D] -> [N, K, D_u]``."""

    def __init__(self, num_slots: int, slot_dim: int, group_dim: int = 32) -> None:
        super().__init__()
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.group_dim = int(group_dim)
        hidden = max(self.group_dim, self.slot_dim)

        self.w1 = nn.Parameter(torch.empty(self.num_slots, self.slot_dim, hidden))
        self.b1 = nn.Parameter(torch.zeros(self.num_slots, hidden))
        self.w2 = nn.Parameter(torch.empty(self.num_slots, hidden, self.group_dim))
        self.b2 = nn.Parameter(torch.zeros(self.num_slots, self.group_dim))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for k in range(self.num_slots):
            nn.init.kaiming_uniform_(self.w1[k].T, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[k].T, a=math.sqrt(5))

    def forward(self, slots: Tensor) -> Tensor:
        x = slots.float()
        h = F.gelu(torch.einsum("nkd,kdh->nkh", x, self.w1) + self.b1)
        return torch.einsum("nkh,khu->nku", h, self.w2) + self.b2


def drega_group_basin_loss(
    grouped: Tensor,
    doc_ids: Tensor,
    queue_centroids: Tensor | None = None,
    temperature: float = 0.25,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Leave-one-out multi-slot consensus InfoNCE basin loss with cross-doc negatives.

    Each slot projection ``u_{n, k}`` is pulled toward the normalized consensus
    centroid ``c_{n, -k}`` of the other ``K - 1`` slots of the same token and
    repelled from full-token centroids ``c_m`` of other documents (live + FIFO queue).

    Returns:
        ``(scalar_loss, per_token_novelty[N], token_centroids[N, D_u])``
    """
    n_live, num_slots, group_dim = grouped.shape
    if n_live == 0 or num_slots < 2:
        zero = grouped.new_zeros((), dtype=torch.float32)
        return zero, grouped.new_zeros((n_live,), dtype=torch.float32), grouped.new_zeros((n_live, group_dim), dtype=torch.float32)

    u = F.normalize(grouped.float(), p=2, dim=-1, eps=eps)  # [N, K, D_u]
    slot_sum = u.sum(dim=1, keepdim=True)  # [N, 1, D_u]
    token_centroids = F.normalize(slot_sum.squeeze(1), p=2, dim=-1, eps=eps)  # [N, D_u]

    # Leave-one-out consensus target (detached on the other K-1 slots' mean? No: keep end-to-end
    # so all K slots co-converge cleanly to a shared consensus basin).
    loo_centroid = F.normalize(slot_sum - u, p=2, dim=-1, eps=eps)  # [N, K, D_u]
    pos_cos = (u * loo_centroid).sum(dim=-1)  # [N, K]
    novelty = (1.0 - pos_cos).mean(dim=-1)  # [N]

    queue_n = int(queue_centroids.shape[0]) if queue_centroids is not None else 0
    if queue_n > 0:
        ref = torch.cat((token_centroids, F.normalize(queue_centroids.detach().float(), p=2, dim=-1, eps=eps)), dim=0)
        q_docs = torch.full((queue_n,), -1, dtype=doc_ids.dtype, device=doc_ids.device)
        ref_docs = torch.cat((doc_ids, q_docs), dim=0)
    else:
        ref = token_centroids
        ref_docs = doc_ids

    # [N*K, D_u] @ [D_u, N+Q] -> [N, K, N+Q]
    neg_cos = torch.matmul(u.reshape(n_live * num_slots, group_dim), ref.T).reshape(n_live, num_slots, -1)
    valid_neg = (doc_ids.unsqueeze(1) != ref_docs.unsqueeze(0)).unsqueeze(1)  # [N, 1, N+Q]
    inv_temp = 1.0 / max(1e-4, float(temperature))

    pos_logits = (pos_cos * inv_temp).unsqueeze(-1)  # [N, K, 1]
    neg_logits = (neg_cos * inv_temp).masked_fill(~valid_neg, float("-inf"))  # [N, K, N+Q]
    all_logits = torch.cat((pos_logits, neg_logits), dim=-1)  # [N, K, 1 + N + Q]
    loss = -(pos_logits.squeeze(-1) - torch.logsumexp(all_logits, dim=-1)).mean()
    return loss, novelty, token_centroids.detach()


class FastFactorizedEnergyHead(nn.Module):
    """O(B * K * r) exact all-pairs asymmetric bilinear slot compatibility energy.

    Computes ``E(Z) = -mean_{i != j} <norm(U_i z_i), norm(V_j z_j)>`` across all
    ``K * (K - 1)`` ordered slot pairs via ``<sum_i u_i, sum_j v_j> - sum_k <u_k, v_k>``.
    Zero 4D tensors and >100x fewer parameters than full ``K^2 D^2`` bilinear EBM.
    """

    def __init__(self, num_slots: int, slot_dim: int, rank: int = 32) -> None:
        super().__init__()
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.rank = int(rank)
        self.u_proj = nn.Parameter(torch.empty(self.num_slots, self.slot_dim, self.rank))
        self.v_proj = nn.Parameter(torch.empty(self.num_slots, self.slot_dim, self.rank))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for k in range(self.num_slots):
            nn.init.kaiming_uniform_(self.u_proj[k].T, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.v_proj[k].T, a=math.sqrt(5))

    def forward(self, slots: Tensor, eps: float = 1e-6) -> Tensor:
        x = slots.float()
        u = F.normalize(torch.einsum("nkd,kdr->nkr", x, self.u_proj), p=2, dim=-1, eps=eps)
        v = F.normalize(torch.einsum("nkd,kdr->nkr", x, self.v_proj), p=2, dim=-1, eps=eps)
        total_pair = (u.sum(dim=1) * v.sum(dim=1)).sum(dim=-1)
        diag_pair = (u * v).sum(dim=(1, 2))
        denom = float(max(1, self.num_slots * (self.num_slots - 1)))
        mean_compat = (total_pair - diag_pair) / denom
        return -mean_compat  # Low energy = strong pairwise slot compatibility


def build_cross_doc_chimeras(
    slots: Tensor,
    queue_slots: Tensor | None = None,
) -> Tensor:
    """Create cross-document chimeric slot negatives with zero GPU->CPU syncs.

    Splices the first half of slots from each live token with the second half
    from a random entry in ``queue_slots`` (guaranteed different document once
    populated), falling back to a guaranteed non-zero cyclic batch shift on step 1.
    """
    n_live, num_slots, _ = slots.shape
    half = max(1, num_slots // 2)
    queue_n = int(queue_slots.shape[0]) if queue_slots is not None else 0

    if queue_n >= 1:
        donor_idx = torch.randint(0, queue_n, (n_live,), device=slots.device)
        donor = queue_slots.detach()[donor_idx]
        return torch.cat((slots[:, :half, :], donor[:, half:, :]), dim=1)

    if n_live < 2:
        return slots
    shift = torch.randint(1, n_live, (n_live,), device=slots.device)
    perm = (torch.arange(n_live, device=slots.device) + shift) % n_live
    return torch.cat((slots[:, :half, :], slots.detach()[perm, half:, :]), dim=1)


def fast_chimeric_ebm_loss(
    energy_head: FastFactorizedEnergyHead,
    slots: Tensor,
    queue_slots: Tensor | None = None,
    margin: float = 1.0,
    temperature: float = 0.25,
    energy_reg: float = 1e-2,
) -> tuple[Tensor, Tensor]:
    """Contrastive softplus margin energy loss carving low-energy slot basins.

    Returns:
        ``(scalar_loss, pos_energy[N])``
    """
    pos_e = energy_head(slots)
    if slots.shape[0] < 2 and (queue_slots is None or queue_slots.shape[0] == 0):
        return pos_e.mean(), pos_e

    neg_slots = build_cross_doc_chimeras(slots, queue_slots=queue_slots)
    neg_e = energy_head(neg_slots)
    inv_temp = 1.0 / max(1e-4, float(temperature))
    margin_loss = F.softplus((pos_e - neg_e) * inv_temp + float(margin)).mean()
    reg_loss = float(energy_reg) * (pos_e.square().mean() + neg_e.square().mean())
    return margin_loss + reg_loss, pos_e


@dataclass(frozen=True)
class BasinArmConfig:
    """Complete declarative configuration for an all-layer / basin DREGA arm."""

    name: str
    use_drega: bool = False
    residual_layers: tuple[int, ...] = ()
    key_layers: tuple[int, ...] = ()
    basin_layers: tuple[int, ...] = ()
    num_groups: int = 16
    queue_size: int = 256
    key_top_k: int = 8
    edge_scale: float = 1.0
    fac_weight: float = 0.0
    slot_interf_weight: float = 0.0
    group_weight: float = 0.0
    group_dim: int = 32
    group_temp: float = 0.25
    ebm_weight: float = 0.0
    ebm_rank: int = 32
    ebm_margin: float = 1.0
    ebm_temp: float = 0.25
    key_neg_weight: float = 0.0
    key_kurt_weight: float = 0.0
    key_kurt_target: float = 12.0
    repeat_pos_weight: float = 0.0
    repeat_margin: float = 0.78
    cooldown_frac: float = 0.15
    cooldown_min_scale: float = 0.25
    ramp_steps: int = 200
    repeat_start_frac: float = 0.20
    every_n_steps: int = 1
    fac_layer_scales: tuple[tuple[int, float], ...] = ()
    extra_key_kurt_layers: tuple[int, ...] = ()
    res_kurt_weight: float = 0.0
    res_kurt_target: float = 3.5
    fac_corr_weight: float = 1.0
    fac_exempt_slots: int = 0


class DREGABasinAdapter(nn.Module):
    """All-layer zero-sync DREGA Basin adapter (100% removable after training)."""

    def __init__(self, model: nn.Module, config: BasinArmConfig) -> None:
        super().__init__()
        self.config = config
        self.num_model_layers = len(model.model.layers)
        self.residual_layers = tuple(int(l) for l in config.residual_layers)
        self.key_layers = tuple(int(l) for l in config.key_layers)
        self.extra_key_kurt_layers = tuple(
            l for l in config.extra_key_kurt_layers if l not in self.key_layers
        )
        self.basin_layers = tuple(int(l) for l in config.basin_layers)

        hidden_size = int(model.config.hidden_size)
        inter_size = int(model.config.intermediate_size)
        if hidden_size % config.num_groups == 0:
            self.num_groups = int(config.num_groups)
            self.slot_dim = hidden_size // self.num_groups
        else:
            self.num_groups, self.slot_dim = choose_slot_partition(hidden_size)

        all_res_set = sorted(set(self.residual_layers) | set(self.basin_layers))
        self.all_res_layers = tuple(all_res_set)

        # Layer weights: optional gentler weighting on L0 and L_last so raw embeddings
        # and output logits stay sharp while still suppressing outliers network-wide.
        self.layer_scales: dict[int, float] = {}
        for l in self.all_res_layers:
            is_edge = (l == 0) or (l == self.num_model_layers - 1)
            self.layer_scales[l] = float(config.edge_scale if is_edge else 1.0)

        fac_overrides = dict(config.fac_layer_scales)
        fac_scales = {l: fac_overrides.get(l, self.layer_scales[l]) for l in self.residual_layers}
        fac_scale_sum = max(1e-6, sum(fac_scales.values()))
        self.fac_layer_weights = {l: weight / fac_scale_sum for l, weight in fac_scales.items()}

        self.direct_skew = nn.ParameterDict(
            {
                str(l): nn.Parameter(0.01 * torch.randn(self.num_groups, self.num_groups))
                for l in self.all_res_layers
            }
        )
        self.slot_queues = nn.ModuleDict(
            {
                str(l): FeatureQueue(config.queue_size, (self.num_groups, self.slot_dim))
                for l in self.all_res_layers
            }
        )
        self.key_queues = nn.ModuleDict(
            {
                str(l): FeatureQueue(config.queue_size, (inter_size,))
                for l in self.key_layers
            }
        )

        self.group_heads = nn.ModuleDict()
        self.group_queues = nn.ModuleDict()
        if config.group_weight > 0.0:
            for l in self.basin_layers:
                self.group_heads[str(l)] = BlindSlotProjector(self.num_groups, self.slot_dim, group_dim=config.group_dim)
                self.group_queues[str(l)] = FeatureQueue(config.queue_size, (config.group_dim,))

        self.ebm_heads = nn.ModuleDict()
        if config.ebm_weight > 0.0:
            for l in self.basin_layers:
                self.ebm_heads[str(l)] = FastFactorizedEnergyHead(self.num_groups, self.slot_dim, rank=config.ebm_rank)

        self._captured_hidden: dict[int, Tensor] = {}
        self._captured_keys: dict[int, Tensor] = {}
        self._handles: list = []
        self.capture_enabled: bool = True

        for layer_idx in self.all_res_layers:
            def _hid_hook(_mod, _inp, out, idx=layer_idx):
                if self.capture_enabled:
                    self._captured_hidden[idx] = out[0] if isinstance(out, tuple) else out

            self._handles.append(model.model.layers[layer_idx].register_forward_hook(_hid_hook))

        for layer_idx in (*self.key_layers, *self.extra_key_kurt_layers):
            def _key_hook(_mod, inputs, idx=layer_idx):
                if self.capture_enabled:
                    self._captured_keys[idx] = inputs[0]

            self._handles.append(model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_key_hook))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._captured_hidden.clear()
        self._captured_keys.clear()

    def clear_captures(self) -> None:
        self._captured_hidden.clear()
        self._captured_keys.clear()

    def _mixed_slots(self, layer_idx: int, rows: Tensor, cols: Tensor, mix: Tensor | None = None) -> Tensor:
        h = self._captured_hidden[layer_idx][rows, cols].float()
        slots = h.reshape(-1, self.num_groups, self.slot_dim)
        if mix is None:
            mix = orthogonal_mix_matrix(self.direct_skew[str(layer_idx)])
        return torch.einsum("nkd,kj->njd", slots, mix)

    def _batched_orthogonal_mixes(self, layer_indices: list[int]) -> dict[int, Tensor]:
        if not layer_indices:
            return {}
        stacked = torch.stack([self.direct_skew[str(l)].float() for l in layer_indices], dim=0)
        mixes = torch.linalg.matrix_exp(stacked - stacked.transpose(-1, -2))
        return {l: mixes[i] for i, l in enumerate(layer_indices)}

    @torch.no_grad()
    def measure_slot_correlations(self, rows: Tensor, cols: Tensor) -> dict[str, dict[str, float]]:
        """Measure cross-slot correlation on positions captured from a held-out batch."""
        results = {}
        pair_count = self.num_groups * (self.num_groups - 1)
        remaining_pairs = (self.num_groups - 1) * (self.num_groups - 2)
        for layer in self.residual_layers:
            slots = self._mixed_slots(layer, rows, cols)
            full = scale_free_factorization_loss(slots, var_weight=0.0)
            remaining = scale_free_factorization_loss(slots, var_weight=0.0, correlation_exempt_slots=1)
            results[str(layer)] = {
                "ordinary": float(remaining * pair_count / remaining_pairs),
                "last_slot": float(((full - remaining) * pair_count / (pair_count - remaining_pairs)).clamp_min(0.0)),
            }
        return results

    def compute_loss(
        self,
        rows: Tensor,
        cols: Tensor,
        docs: Tensor,
        repeat_triples: tuple[Tensor, ...] | None = None,
        scale: float = 1.0,
        repeat_active: bool = False,
        update_queues: bool = True,
        collect_stats: bool = True,
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute all active residual, basin, and SwiGLU key losses (zero-sync when ``collect_stats=False``)."""
        cfg = self.config
        device = next(self.parameters()).device
        zero = torch.zeros((), dtype=torch.float32, device=device)

        fac_sum = zero
        slot_sum = zero
        group_sum = zero
        ebm_sum = zero
        neg_sum = zero
        kurt_sum = zero
        pos_sum = zero
        res_kurt_sum = zero

        res_weight_denom = max(1e-6, sum(self.layer_scales[l] for l in self.residual_layers)) if self.residual_layers else 1.0
        basin_weight_denom = max(1e-6, sum(self.layer_scales[l] for l in self.basin_layers)) if self.basin_layers else 1.0
        n_key_layers = float(max(1, len(self.key_layers)))

        mixed_cache: dict[int, Tensor] = {}
        if rows.numel() >= 2:
            active_res = [l for l in self.all_res_layers if l in self._captured_hidden]
            mixes_by_layer = self._batched_orthogonal_mixes(active_res)
            for layer_idx in active_res:
                lkey = str(layer_idx)
                mixed = self._mixed_slots(layer_idx, rows, cols, mix=mixes_by_layer[layer_idx])
                mixed_cache[layer_idx] = mixed
                q_slots = self.slot_queues[lkey].valid()
                w_l = self.layer_scales[layer_idx]

                if layer_idx in self.residual_layers:
                    if cfg.res_kurt_weight > 0.0:
                        residual = self._captured_hidden[layer_idx][rows, cols]
                        res_kurt_sum = res_kurt_sum + (w_l / res_weight_denom) * hinged_key_kurtosis_loss(
                            residual, target_kurtosis=cfg.res_kurt_target
                        )
                    if cfg.fac_weight > 0.0:
                        combined = torch.cat((mixed, q_slots.detach()), dim=0) if q_slots.shape[0] > 0 else mixed
                        fac_sum = fac_sum + self.fac_layer_weights[layer_idx] * scale_free_factorization_loss(
                            combined, corr_weight=cfg.fac_corr_weight, correlation_exempt_slots=cfg.fac_exempt_slots
                        )
                    if cfg.slot_interf_weight > 0.0:
                        slot_sum = slot_sum + (w_l / res_weight_denom) * slot_interference_loss(mixed)

                if layer_idx in self.basin_layers:
                    if cfg.group_weight > 0.0 and lkey in self.group_heads:
                        grouped = self.group_heads[lkey](mixed)
                        q_cent = self.group_queues[lkey].valid()
                        g_loss, _, cents = drega_group_basin_loss(
                            grouped,
                            docs,
                            queue_centroids=q_cent if q_cent.shape[0] > 0 else None,
                            temperature=cfg.group_temp,
                        )
                        group_sum = group_sum + (w_l / basin_weight_denom) * g_loss
                        if update_queues:
                            self.group_queues[lkey].enqueue(cents)

                    if cfg.ebm_weight > 0.0 and lkey in self.ebm_heads:
                        e_loss, _ = fast_chimeric_ebm_loss(
                            self.ebm_heads[lkey],
                            mixed,
                            queue_slots=q_slots if q_slots.shape[0] > 0 else None,
                            margin=cfg.ebm_margin,
                            temperature=cfg.ebm_temp,
                        )
                        ebm_sum = ebm_sum + (w_l / basin_weight_denom) * e_loss

                if update_queues:
                    self.slot_queues[lkey].enqueue(mixed)

        pos_cos_vals: list[float] = []
        for layer_idx in self.key_layers:
            if layer_idx not in self._captured_keys:
                continue
            lkey = str(layer_idx)
            if rows.numel() >= 2:
                k_live = self._captured_keys[layer_idx][rows, cols].float()
                if cfg.key_neg_weight > 0.0:
                    q_keys = self.key_queues[lkey].valid()
                    neg_l = cross_doc_key_interference(
                        k_live,
                        docs,
                        queue_keys=q_keys if q_keys.shape[0] > 0 else None,
                        top_k=cfg.key_top_k,
                    )
                    neg_sum = neg_sum + neg_l / n_key_layers
                    if update_queues:
                        self.key_queues[lkey].enqueue(k_live)
                if cfg.key_kurt_weight > 0.0:
                    kurt_sum = kurt_sum + hinged_key_kurtosis_loss(k_live, target_kurtosis=cfg.key_kurt_target) / n_key_layers

            if (
                repeat_active
                and cfg.repeat_pos_weight > 0.0
                and repeat_triples is not None
                and repeat_triples[0].numel() > 0
            ):
                rb, rt1, rt2 = repeat_triples[0], repeat_triples[1], repeat_triples[2]
                rmask = repeat_triples[3] if len(repeat_triples) == 4 else None
                pos_l, mean_cos = same_doc_repeat_key_loss(
                    self._captured_keys[layer_idx],
                    rb,
                    rt1,
                    rt2,
                    margin=cfg.repeat_margin,
                    valid_mask=rmask,
                    return_stats=collect_stats,
                )
                pos_sum = pos_sum + pos_l / n_key_layers
                if collect_stats:
                    pos_cos_vals.append(mean_cos)

        if cfg.key_kurt_weight > 0.0 and rows.numel() >= 2:
            for layer_idx in self.extra_key_kurt_layers:
                if layer_idx in self._captured_keys:
                    keys = self._captured_keys[layer_idx][rows, cols]
                    kurt_sum = kurt_sum + hinged_key_kurtosis_loss(keys, target_kurtosis=cfg.key_kurt_target) / n_key_layers

        self.clear_captures()
        total = float(scale) * (
            cfg.fac_weight * fac_sum
            + cfg.slot_interf_weight * slot_sum
            + cfg.group_weight * group_sum
            + cfg.ebm_weight * ebm_sum
            + cfg.key_neg_weight * neg_sum
            + cfg.key_kurt_weight * kurt_sum
            + cfg.res_kurt_weight * res_kurt_sum
            + cfg.repeat_pos_weight * pos_sum
        )
        if not collect_stats:
            return total, {}
        stats = {
            "aux_total": float(total.detach().item()),
            "res_kurt": float(res_kurt_sum.detach().item()) if cfg.res_kurt_weight > 0.0 else 0.0,
            "fac": float(fac_sum.detach().item()),
            "slot_interf": float(slot_sum.detach().item()),
            "group_basin": float(group_sum.detach().item()),
            "ebm_basin": float(ebm_sum.detach().item()),
            "key_neg": float(neg_sum.detach().item()),
            "key_kurt": float(kurt_sum.detach().item()),
            "repeat_pos": float(pos_sum.detach().item()),
            "repeat_cos": sum(pos_cos_vals) / len(pos_cos_vals) if pos_cos_vals else 0.0,
        }
        return total, stats

    @torch.no_grad()
    def score_sequence_novelty(
        self,
        model: nn.Module,
        chunks: Tensor,
        device: torch.device,
        batch_size: int = 16,
        amp_dtype: torch.dtype = torch.float16,
    ) -> dict[str, list[float]]:
        """Compute per-sequence intrinsic novelty scores from active Group/EBM heads.

        Scores the second half of each sequence (where article-splice boundaries occur)
        and averages across all active basin layers.
        """
        if not self.group_heads and not self.ebm_heads:
            return {}
        model.eval()
        self.eval()
        self.capture_enabled = True
        group_scores: list[float] = []
        ebm_scores: list[float] = []

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size].to(device)
            inp = batch[:, :-1]
            seq_len = inp.shape[1]
            half_start = seq_len // 2
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                model(input_ids=inp, use_cache=False)

            bsz = inp.shape[0]
            g_acc = torch.zeros(bsz, device=device, dtype=torch.float32)
            e_acc = torch.zeros(bsz, device=device, dtype=torch.float32)
            n_g = 0
            n_e = 0

            for l in self.basin_layers:
                if l not in self._captured_hidden:
                    continue
                lkey = str(l)
                # Score second-half interior positions (every 4th token for fast, dense coverage).
                h = self._captured_hidden[l][:, half_start::4, :].float()  # [B, T', H]
                t_sub = h.shape[1]
                slots = h.reshape(bsz * t_sub, self.num_groups, self.slot_dim)
                mix = orthogonal_mix_matrix(self.direct_skew[lkey])
                mixed = torch.einsum("nkd,kj->njd", slots, mix)

                if lkey in self.group_heads:
                    u = F.normalize(self.group_heads[lkey](mixed), p=2, dim=-1, eps=1e-6)
                    loo = F.normalize(u.sum(dim=1, keepdim=True) - u, p=2, dim=-1, eps=1e-6)
                    nov = (1.0 - (u * loo).sum(dim=-1)).mean(dim=-1).reshape(bsz, t_sub).mean(dim=1)
                    g_acc = g_acc + nov
                    n_g += 1
                if lkey in self.ebm_heads:
                    en = self.ebm_heads[lkey](mixed).reshape(bsz, t_sub).mean(dim=1)
                    e_acc = e_acc + en
                    n_e += 1

            self.clear_captures()
            if n_g > 0:
                group_scores.extend((g_acc / float(n_g)).cpu().tolist())
            if n_e > 0:
                ebm_scores.extend((e_acc / float(n_e)).cpu().tolist())

        out: dict[str, list[float]] = {}
        if group_scores:
            out["group_novelty"] = group_scores
        if ebm_scores:
            out["ebm_energy"] = ebm_scores
        return out
