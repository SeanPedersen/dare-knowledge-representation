"""Scale-native, 100% unlabeled DREGA variants for from-scratch LLM pretraining.

Implements two lean, zero-label mechanisms designed to profit directly from
larger batches, longer contexts, and wider MLPs:

1. ``DREGAScaleAdapter`` (100% standard dense Transformer at inference):
   - Exact-orthogonal residual slot decorrelation (``scale_free_factorization_loss``;
     no Bilinear EBM head, keeping overhead minimal).
   - Cross-document top-k hard-collision SwiGLU key repulsion.
   - Same-document distant repeated-token alignment (100% unlabeled positive
     anchor: aligns keys of non-stopword tokens recurring >= min_distance apart
     in genuinely different local contexts within the same document).

2. ``SDRSwiGLU`` (native Sparse Distributed Representation MLP keys):
   - Magnitude Top-k sparsity on post-gating SwiGLU keys with smooth dense->sparse
     annealing and Switch-style differentiable load balancing (zero dead neurons).
   - Feeds exact sparse keys into ``mlp.down_proj`` so ROME / MEMIT / AlphaEdit
     hooks and closed-form solvers work identically out of the box.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .drega_edit import orthogonal_mix_matrix
from .losses import scale_free_factorization_loss
from .qwen_drega import FeatureQueue, choose_slot_partition, cross_doc_key_interference

SCALE_ARMS = (
    "vanilla",
    "drega_scale",
    "sdr_swiglu",
    "sdr_drega_hybrid",
    "drega_k8_neg050_m90",
    "drega_k16_neg050_m90",
    "drega_k32_neg050_m90",
    "drega_k16_neg100_m90",
)

SCALE_ARM_OVERRIDES: dict[str, dict] = {
    "drega_k8_neg050_m90": {
        "num_groups": 8,
        "fac_weight": 0.05,
        "key_neg_weight": 0.50,
        "repeat_pos_weight": 0.40,
        "repeat_margin": 0.90,
    },
    "drega_k16_neg050_m90": {
        "num_groups": 16,
        "fac_weight": 0.05,
        "key_neg_weight": 0.50,
        "repeat_pos_weight": 0.40,
        "repeat_margin": 0.90,
    },
    "drega_k32_neg050_m90": {
        "num_groups": 32,
        "fac_weight": 0.05,
        "key_neg_weight": 0.50,
        "repeat_pos_weight": 0.40,
        "repeat_margin": 0.90,
    },
    "drega_k16_neg100_m90": {
        "num_groups": 16,
        "fac_weight": 0.08,
        "key_neg_weight": 1.00,
        "repeat_pos_weight": 0.50,
        "repeat_margin": 0.90,
    },
}

SCALE_TARGET_LAYERS = (4, 5, 6)


def build_content_token_mask(
    token_chunks: Tensor,
    vocab_size: int,
    top_stopword_count: int = 512,
    excluded_ids: tuple[int, ...] = (),
) -> Tensor:
    """Build a boolean mask ``[vocab_size]`` marking content (non-stopword) tokens.

    Computes exact empirical token frequencies on the unlabeled training corpus
    and excludes the ``top_stopword_count`` most frequent tokens plus any special IDs.
    """
    counts = torch.bincount(token_chunks.reshape(-1).long().cpu(), minlength=vocab_size)
    mask = torch.ones(vocab_size, dtype=torch.bool)
    k = min(max(0, int(top_stopword_count)), vocab_size)
    if k > 0:
        top_ids = torch.topk(counts, k=k).indices
        mask[top_ids] = False
    for tid in excluded_ids:
        if 0 <= int(tid) < vocab_size:
            mask[int(tid)] = False
    return mask


def find_same_doc_repeat_pairs(
    input_ids: Tensor,
    content_token_mask: Tensor,
    min_distance: int = 16,
    max_pairs: int = 64,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Find unlabeled ``(batch_idx, pos1, pos2)`` pairs of repeated content tokens in the same doc.

    Requires ``pos2 - pos1 >= min_distance``, ``input_ids[b, pos1] == input_ids[b, pos2]``,
    both tokens marked as content tokens, and distinct immediate left context
    (``input_ids[b, pos1 - 1] != input_ids[b, pos2 - 1]``) so pairs represent the same
    word/entity occurring in genuinely different syntactic contexts.
    """
    device = input_ids.device
    batch_size, seq_len = input_ids.shape
    if seq_len <= min_distance + 1 or max_pairs <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty

    mask_dev = content_token_mask.to(device=device)
    is_content = mask_dev[input_ids.clamp(0, mask_dev.shape[0] - 1)]  # [B, T]
    if attention_mask is not None:
        is_content = is_content & attention_mask.bool()

    # Require pos >= 1 so left-context comparison is well-defined.
    valid_pos = is_content.clone()
    valid_pos[:, 0] = False

    same_tok = input_ids.unsqueeze(2) == input_ids.unsqueeze(1)  # [B, T, T]
    prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=-1)
    diff_left = prev_ids.unsqueeze(2) != prev_ids.unsqueeze(1)  # [B, T, T]

    dist_mask = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
        diagonal=min_distance,
    )
    pair_mask = (
        same_tok
        & diff_left
        & dist_mask.unsqueeze(0)
        & valid_pos.unsqueeze(2)
        & valid_pos.unsqueeze(1)
    )
    coords = pair_mask.nonzero(as_tuple=False)  # [M, 3]: (b, t1, t2)
    if coords.shape[0] == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty

    if coords.shape[0] > max_pairs:
        stride = max(1, coords.shape[0] // max_pairs)
        coords = coords[::stride][:max_pairs]

    return coords[:, 0], coords[:, 1], coords[:, 2]


def find_same_doc_repeat_pairs_static(
    input_ids: Tensor,
    content_token_mask: Tensor,
    min_distance: int = 16,
    pairs_per_seq: int = 2,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Zero-sync static-shape repeat-pair miner returning ``(batch_idx, pos1, pos2, valid_mask)``.

    Avoids ``.nonzero()`` GPU->CPU synchronizations by selecting up to ``pairs_per_seq``
    uniformly sampled valid ``(t1, t2)`` pairs per row via fixed-shape ``topk``.
    """
    device = input_ids.device
    batch_size, seq_len = input_ids.shape
    if seq_len <= min_distance + 1 or pairs_per_seq <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty, torch.empty(0, dtype=torch.bool, device=device)

    mask_dev = content_token_mask.to(device=device)
    is_content = mask_dev[input_ids.clamp(0, mask_dev.shape[0] - 1)]  # [B, T]
    if attention_mask is not None:
        is_content = is_content & attention_mask.bool()
    valid_pos = is_content.clone()
    valid_pos[:, 0] = False

    same_tok = input_ids.unsqueeze(2) == input_ids.unsqueeze(1)
    prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=-1)
    diff_left = prev_ids.unsqueeze(2) != prev_ids.unsqueeze(1)
    dist_mask = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
        diagonal=min_distance,
    )
    pair_mask = (
        same_tok
        & diff_left
        & dist_mask.unsqueeze(0)
        & valid_pos.unsqueeze(2)
        & valid_pos.unsqueeze(1)
    )
    # Random priority in (0.5, 1.5) for valid entries, 0.0 for invalid -> uniform sampling via topk.
    flat_mask = pair_mask.reshape(batch_size, seq_len * seq_len)
    scores = torch.where(
        flat_mask,
        torch.rand((batch_size, seq_len * seq_len), device=device, dtype=torch.float32) + 0.5,
        torch.zeros((batch_size, seq_len * seq_len), device=device, dtype=torch.float32),
    )
    k = min(int(pairs_per_seq), seq_len * seq_len)
    vals, flat_idx = scores.topk(k=k, dim=-1, sorted=False)  # [B, k]
    valid_out = (vals > 0.0).reshape(-1)
    pos1 = (flat_idx // seq_len).reshape(-1)
    pos2 = (flat_idx % seq_len).reshape(-1)
    batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, k).reshape(-1)
    return batch_idx, pos1, pos2, valid_out


def same_doc_repeat_key_loss(
    keys: Tensor,
    batch_idx: Tensor,
    pos1: Tensor,
    pos2: Tensor,
    margin: float = 0.70,
    valid_mask: Tensor | None = None,
    eps: float = 1e-6,
    return_stats: bool = True,
) -> tuple[Tensor, float]:
    """Margin-capped cosine alignment on same-document distant repeated-token SwiGLU keys."""
    if batch_idx.numel() == 0:
        return keys.new_zeros((), dtype=torch.float32), 0.0
    k1 = F.normalize(keys[batch_idx, pos1].float(), p=2, dim=-1, eps=eps)
    k2 = F.normalize(keys[batch_idx, pos2].float(), p=2, dim=-1, eps=eps)
    cos = (k1 * k2).sum(dim=-1)
    hinge = F.relu(margin - cos)
    if valid_mask is not None:
        w = valid_mask.float()
        denom = w.sum().clamp_min(1.0)
        loss = (hinge * w).sum() / denom
        mean_cos = float(((cos.detach() * w).sum() / denom).item()) if return_stats else 0.0
        return loss, mean_cos
    loss = hinge.mean()
    mean_cos = float(cos.detach().mean().item()) if return_stats else 0.0
    return loss, mean_cos


class SDRTopKGate(nn.Module):
    """Magnitude Top-k sparse gate with Switch-style differentiable load balancing."""

    def __init__(self, intermediate_size: int, target_k: int) -> None:
        super().__init__()
        if target_k <= 0 or target_k > intermediate_size:
            raise ValueError(f"target_k={target_k} must be in (0, {intermediate_size}]")
        self.intermediate_size = int(intermediate_size)
        self.target_k = int(target_k)
        self.active_k = int(intermediate_size)
        self.last_lb_loss: Tensor | None = None
        self.last_sparsity: float = 0.0
        self.last_active_frac: float = 1.0

    def set_active_k(self, k: int) -> None:
        self.active_k = max(self.target_k, min(self.intermediate_size, int(k)))

    def forward(self, keys: Tensor) -> Tensor:
        k = self.active_k
        d_k = keys.shape[-1]
        if k >= d_k:
            self.last_lb_loss = keys.new_zeros((), dtype=torch.float32)
            self.last_sparsity = 0.0
            self.last_active_frac = 1.0
            return keys

        abs_k = keys.abs()
        # Top-k magnitude mask (exact straight-through gradients on selected entries).
        topk_idx = abs_k.topk(k=k, dim=-1, sorted=False).indices
        mask = torch.zeros_like(keys, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)
        sparse_keys = keys.masked_fill(~mask, 0.0)

        self.last_sparsity = float(1.0 - (k / float(d_k)))
        if self.training:
            # Differentiable Switch-style load-balance loss: (d_k / k) * sum_j (f_j * p_j) >= 1.0
            # since sum(f_j) = k / d_k and sum(p_j) = 1.0 (minimum 0.0 when uniform).
            # Smooth L2-eps magnitude guarantees non-zero reviving gradient even near zero.
            abs_fp32 = torch.sqrt(keys.float().square() + 1e-12)
            prob = abs_fp32 / abs_fp32.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            p_mean = prob.mean(dim=tuple(range(prob.ndim - 1)))
            f_mean = mask.float().mean(dim=tuple(range(mask.ndim - 1)))
            lb_loss = ((float(d_k) / float(k)) * (f_mean * p_mean).sum()) - 1.0
            self.last_lb_loss = lb_loss
            self.last_active_frac = float((f_mean > 0).float().mean().item())
        else:
            self.last_lb_loss = None
        return sparse_keys


class SDRSwiGLUMLP(nn.Module):
    """Drop-in wrapper around Qwen2MLP applying SDRTopKGate directly before ``down_proj``.

    Preserves the exact ``gate_proj``, ``up_proj``, ``down_proj`` parameter names and
    ``down_proj`` forward pre-hook contract used by ROME / MEMIT / AlphaEdit solvers.
    """

    def __init__(self, orig_mlp: nn.Module, target_k: int) -> None:
        super().__init__()
        self.gate_proj = orig_mlp.gate_proj
        self.up_proj = orig_mlp.up_proj
        self.down_proj = orig_mlp.down_proj
        self.act_fn = orig_mlp.act_fn
        self.sdr_gate = SDRTopKGate(self.down_proj.in_features, target_k=target_k)

    def forward(self, x: Tensor) -> Tensor:
        keys = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        sparse_keys = self.sdr_gate(keys)
        return self.down_proj(sparse_keys)


def attach_sdr_swiglu(model: nn.Module, target_k: int, layer_indices: tuple[int, ...] | None = None) -> list[SDRTopKGate]:
    """Replace target MLP blocks in a Qwen2/Llama model with ``SDRSwiGLUMLP`` (zero extra params)."""
    layers = model.model.layers
    indices = tuple(range(len(layers))) if layer_indices is None else tuple(int(i) for i in layer_indices)
    gates: list[SDRTopKGate] = []
    for idx in indices:
        wrapped = SDRSwiGLUMLP(layers[idx].mlp, target_k=target_k)
        layers[idx].mlp = wrapped
        gates.append(wrapped.sdr_gate)
    return gates


def anneal_sdr_gates(gates: list[SDRTopKGate], step: int, anneal_steps: int) -> int:
    """Cosine-anneal active ``k`` from dense ``d_k`` down to ``target_k`` over ``anneal_steps``."""
    if not gates:
        return 0
    if anneal_steps <= 0 or step >= anneal_steps:
        for gate in gates:
            gate.set_active_k(gate.target_k)
        return gates[0].target_k
    frac = min(1.0, max(0.0, step / float(anneal_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
    d_k = gates[0].intermediate_size
    t_k = gates[0].target_k
    cur_k = int(round(t_k + (d_k - t_k) * cosine))
    for gate in gates:
        gate.set_active_k(cur_k)
    return cur_k


def collect_sdr_lb_loss(gates: list[SDRTopKGate], device: torch.device) -> tuple[Tensor, dict[str, float]]:
    """Aggregate Switch-style load-balance loss and sparsity diagnostics across SDR gates."""
    if not gates:
        return torch.zeros((), dtype=torch.float32, device=device), {}
    losses = [g.last_lb_loss for g in gates if g.last_lb_loss is not None]
    if not losses:
        return torch.zeros((), dtype=torch.float32, device=device), {}
    mean_lb = torch.stack(losses).mean()
    mean_sp = sum(g.last_sparsity for g in gates) / len(gates)
    mean_alive = sum(g.last_active_frac for g in gates) / len(gates)
    return mean_lb, {"sdr_lb": float(mean_lb.detach().item()), "sdr_sparsity": mean_sp, "sdr_alive_frac": mean_alive}


class DREGAScaleAdapter(nn.Module):
    """Lean, zero-EBM, 100% unlabeled multi-layer Direct-DREGA + Key Geometry adapter.

    Training-only module removed cleanly via ``remove()`` after training (zero inference overhead).
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: tuple[int, ...] = SCALE_TARGET_LAYERS,
        num_groups: int = 16,
        queue_size: int = 256,
        key_top_k: int = 8,
        fac_weight: float = 0.03,
        key_neg_weight: float = 0.15,
        repeat_pos_weight: float = 0.25,
        repeat_margin: float = 0.70,
    ) -> None:
        super().__init__()
        self.target_layers = tuple(int(l) for l in target_layers)
        self.key_top_k = int(key_top_k)
        self.fac_weight = float(fac_weight)
        self.key_neg_weight = float(key_neg_weight)
        self.repeat_pos_weight = float(repeat_pos_weight)
        self.repeat_margin = float(repeat_margin)

        hidden_size = int(model.config.hidden_size)
        inter_size = int(model.config.intermediate_size)
        if hidden_size % num_groups == 0:
            self.num_groups = int(num_groups)
            self.slot_dim = hidden_size // self.num_groups
        else:
            self.num_groups, self.slot_dim = choose_slot_partition(hidden_size)

        self.direct_skew = nn.ParameterDict(
            {
                str(l): nn.Parameter(0.01 * torch.randn(self.num_groups, self.num_groups))
                for l in self.target_layers
            }
        )
        self.slot_queues = nn.ModuleDict(
            {str(l): FeatureQueue(queue_size, (self.num_groups, self.slot_dim)) for l in self.target_layers}
        )
        self.key_queues = nn.ModuleDict(
            {str(l): FeatureQueue(queue_size, (inter_size,)) for l in self.target_layers}
        )

        self._captured_hidden: dict[int, Tensor] = {}
        self._captured_keys: dict[int, Tensor] = {}
        self._handles: list = []
        self.capture_enabled: bool = True

        for layer_idx in self.target_layers:
            def _hid_hook(_mod, _inp, out, idx=layer_idx):
                if self.capture_enabled:
                    self._captured_hidden[idx] = out[0] if isinstance(out, tuple) else out

            def _key_hook(_mod, inputs, idx=layer_idx):
                if self.capture_enabled:
                    self._captured_keys[idx] = inputs[0]

            self._handles.append(model.model.layers[layer_idx].register_forward_hook(_hid_hook))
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

    def compute_loss(
        self,
        rows: Tensor,
        cols: Tensor,
        docs: Tensor,
        repeat_triples: tuple[Tensor, ...] | None = None,
        ramp: float = 1.0,
        repeat_active: bool = False,
        update_queues: bool = True,
        collect_stats: bool = True,
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute lean 100% unlabeled Fac + Cross-Doc Key Repulsion + Same-Doc Repeat Alignment.

        Set ``collect_stats=False`` on non-logging training steps to avoid all GPU->CPU
        ``.item()`` pipeline synchronizations.
        """
        device = next(self.parameters()).device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        n_layers = float(len(self.target_layers))
        fac_sum = zero
        neg_sum = zero
        pos_sum = zero
        pos_cos_vals: list[float] = []
        n_pos_pairs = 0

        for layer_idx in self.target_layers:
            lkey = str(layer_idx)
            # 1. Exact-orthogonal residual slot decorrelation (no EBM head).
            if self.fac_weight > 0.0 and rows.numel() >= 2 and layer_idx in self._captured_hidden:
                h = self._captured_hidden[layer_idx][rows, cols].float()
                slots = h.reshape(-1, self.num_groups, self.slot_dim)
                mix = orthogonal_mix_matrix(self.direct_skew[lkey])
                mixed = torch.einsum("bkd,kj->bjd", slots, mix)
                q_slots = self.slot_queues[lkey].valid()
                combined = torch.cat((mixed, q_slots.detach()), dim=0) if q_slots.shape[0] > 0 else mixed
                fac_sum = fac_sum + scale_free_factorization_loss(combined) / n_layers
                if update_queues:
                    self.slot_queues[lkey].enqueue(mixed)

            # 2. Cross-document top-k SwiGLU key repulsion.
            if self.key_neg_weight > 0.0 and rows.numel() >= 2 and layer_idx in self._captured_keys:
                k_live = self._captured_keys[layer_idx][rows, cols].float()
                q_keys = self.key_queues[lkey].valid()
                neg_l = cross_doc_key_interference(
                    k_live,
                    docs,
                    queue_keys=q_keys if q_keys.shape[0] > 0 else None,
                    top_k=self.key_top_k,
                )
                neg_sum = neg_sum + neg_l / n_layers
                if update_queues:
                    self.key_queues[lkey].enqueue(k_live)

            # 3. Same-document distant repeated-token positive alignment (100% unlabeled).
            if (
                repeat_active
                and self.repeat_pos_weight > 0.0
                and repeat_triples is not None
                and repeat_triples[0].numel() > 0
                and layer_idx in self._captured_keys
            ):
                rb, rt1, rt2 = repeat_triples[0], repeat_triples[1], repeat_triples[2]
                rmask = repeat_triples[3] if len(repeat_triples) == 4 else None
                pos_l, mean_cos = same_doc_repeat_key_loss(
                    self._captured_keys[layer_idx],
                    rb,
                    rt1,
                    rt2,
                    margin=self.repeat_margin,
                    valid_mask=rmask,
                    return_stats=collect_stats,
                )
                pos_sum = pos_sum + pos_l / n_layers
                if collect_stats:
                    n_pos_pairs = int(rmask.sum().item()) if rmask is not None else int(rb.numel())
                    pos_cos_vals.append(mean_cos)

        self.clear_captures()
        total = ramp * (
            self.fac_weight * fac_sum
            + self.key_neg_weight * neg_sum
            + self.repeat_pos_weight * pos_sum
        )
        if not collect_stats:
            return total, {}
        stats: dict[str, float] = {
            "fac": float(fac_sum.detach().item()),
            "key_neg": float(neg_sum.detach().item()),
            "repeat_pos": float(pos_sum.detach().item()),
            "repeat_cos": sum(pos_cos_vals) / len(pos_cos_vals) if pos_cos_vals else 0.0,
            "repeat_pairs": float(n_pos_pairs),
        }
        return total, stats
