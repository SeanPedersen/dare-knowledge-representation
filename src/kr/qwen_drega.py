"""General-text DirectKeyDREGA adapter and rank-1 MLP editor for HuggingFace CausalLMs.

Adapts ``direct_key_drega`` from BioS to real pretrained LLMs (e.g. ``Qwen/Qwen2.5-0.5B``)
with zero inference-architecture changes and zero task-specific prompt markers:

- Captures residual hidden states at ``drega_layers`` via forward hooks and applies
  exact-orthogonal partition-then-mix DREGA (``scale_free_factorization_loss`` +
  cosine ``drega_ebm_loss`` + per-slot ``slot_interference_loss``).
- Captures the exact SwiGLU/GELU key vector entering ``mlp.down_proj`` at ``key_layer``
  via a forward pre-hook, and minimizes cross-document squared cosine overlap
  ``E_{doc(i) != doc(j)}[cos(k_i, k_j)^2]`` using a detached FIFO queue for
  well-conditioned statistics under small micro-batches.
- Removing hooks leaves a 100% standard HuggingFace checkpoint at inference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bios_editing import rank_one_component
from .drega_edit import orthogonal_mix_matrix
from .losses import drega_ebm_loss, scale_free_factorization_loss, slot_interference_loss
from .modules import BilinearEnergyHead

QWEN_MODES = ("vanilla", "key_interf_only", "direct_orth_interf", "direct_key_drega")

FACTORIZATION_WEIGHT = 0.2
ENERGY_WEIGHT = 0.15
DIRECT_WEIGHT = 0.05
READOUT_INTERF_WEIGHT = 0.10
KEY_INTERF_WEIGHT = 0.15


def choose_slot_partition(hidden_size: int, preferred_slot_dim: int = 64) -> tuple[int, int]:
    """Choose ``(num_groups, slot_dim)`` dividing ``hidden_size`` cleanly (896 -> 14x64)."""
    if hidden_size % preferred_slot_dim == 0 and hidden_size // preferred_slot_dim >= 4:
        return hidden_size // preferred_slot_dim, preferred_slot_dim
    for groups in (16, 14, 12, 8, 4):
        if hidden_size % groups == 0:
            return groups, hidden_size // groups
    raise ValueError(f"Cannot partition hidden_size={hidden_size} into DREGA groups")


class FeatureQueue(nn.Module):
    """Detached FIFO ring buffer for cross-document DREGA/key statistics.

    Mirrors ``count`` and ``ptr`` as plain Python ints so ``valid()`` and ``enqueue()``
    never trigger GPU->CPU ``.item()`` pipeline synchronizations during training.
    """

    def __init__(self, capacity: int, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.capacity = int(capacity)
        self._count = 0
        self._ptr = 0
        self.register_buffer("buffer", torch.zeros((self.capacity, *shape), dtype=torch.float32))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("ptr", torch.tensor(0, dtype=torch.long))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._count = int(self.count.item())
        self._ptr = int(self.ptr.item())

    def valid(self) -> Tensor:
        return self.buffer[: self._count]

    @torch.no_grad()
    def enqueue(self, items: Tensor) -> None:
        x = items.detach().float()
        n = int(x.shape[0])
        if n == 0 or self.capacity <= 0:
            return
        if n >= self.capacity:
            self.buffer.copy_(x[-self.capacity :])
            self._ptr = 0
            self._count = self.capacity
        else:
            ptr = self._ptr
            end = ptr + n
            if end <= self.capacity:
                self.buffer[ptr:end].copy_(x)
            else:
                first = self.capacity - ptr
                self.buffer[ptr:].copy_(x[:first])
                self.buffer[: end - self.capacity].copy_(x[first:])
            self._ptr = end % self.capacity
            self._count = min(self.capacity, self._count + n)
        self.ptr.fill_(self._ptr)
        self.count.fill_(self._count)


def cross_doc_key_interference(
    cur_keys: Tensor,
    doc_ids: Tensor,
    queue_keys: Tensor | None = None,
    top_k: int = 8,
    eps: float = 1e-6,
) -> Tensor:
    """Mean squared cosine similarity on the top-k hardest cross-document key collisions.

    Averaging ``cos^2`` uniformly over all random tokens in general text dilutes same-
    predicate collisions (``|cos| ~ 0.6``) by 50-100x because most random token pairs are
    already near-orthogonal. Mining the ``top_k`` highest-``|cos|`` cross-document pairs
    per token automatically targets colliding context/predicate keys using unlabeled text.
    """
    live = F.normalize(cur_keys.float(), p=2, dim=-1, eps=eps)
    n_live = live.shape[0]
    if n_live == 0:
        return live.new_zeros(())

    queue_n = int(queue_keys.shape[0]) if queue_keys is not None else 0
    if queue_n > 0:
        ref = torch.cat((live, F.normalize(queue_keys.detach().float(), p=2, dim=-1, eps=eps)), dim=0)
        q_docs = torch.full((queue_n,), -1, dtype=doc_ids.dtype, device=doc_ids.device)
        ref_docs = torch.cat((doc_ids, q_docs), dim=0)
    else:
        ref = live
        ref_docs = doc_ids

    sim = live @ ref.T  # [N_live, N_live + Q]
    valid_pairs = doc_ids.unsqueeze(1) != ref_docs.unsqueeze(0)
    self_mask = torch.zeros_like(valid_pairs)
    self_mask[:, :n_live] = torch.eye(n_live, dtype=torch.bool, device=live.device)
    valid_pairs = valid_pairs & (~self_mask)

    # Sync-free fast path: every queue entry has doc_id=-1 != doc_ids (>=0), so
    # queue_n >= top_k guarantees at least top_k valid cross-doc pairs per row.
    if top_k > 0 and queue_n >= top_k:
        masked_abs = sim.abs().masked_fill(~valid_pairs, -1.0)
        hardest = masked_abs.topk(k=top_k, dim=-1, sorted=False).values
        return hardest.square().mean()

    if not bool(valid_pairs.any()):
        return live.new_zeros(())
    if top_k <= 0:
        return sim[valid_pairs].square().mean()

    valid_counts = valid_pairs.sum(dim=-1)
    min_valid = int(valid_counts.min().item())
    if min_valid < 1:
        return sim[valid_pairs].square().mean()
    k = min(top_k, min_valid)
    masked_abs = sim.abs().masked_fill(~valid_pairs, -1.0)
    hardest = masked_abs.topk(k=k, dim=-1, sorted=False).values
    return hardest.square().mean()


def same_subject_paraphrase_loss(
    keys_a: Tensor,
    keys_b: Tensor,
    margin: float = 1.0,
    eps: float = 1e-6,
) -> Tensor:
    """Pull SwiGLU keys of two phrasings of the same subject/fact together.

    When ``margin >= 1.0``, minimizes ``mean(1 - cos)``; when ``margin < 1.0``,
    minimizes hinge ``mean(relu(margin - cos))`` to prevent relation-template collapse.
    """
    if keys_a.shape[0] == 0:
        return keys_a.new_zeros((), dtype=torch.float32)
    a = F.normalize(keys_a.float(), p=2, dim=-1, eps=eps)
    b = F.normalize(keys_b.float(), p=2, dim=-1, eps=eps)
    cos = (a * b).sum(dim=-1)
    if margin < 1.0:
        return F.relu(margin - cos).mean()
    return (1.0 - cos).mean()


def sample_content_positions_fast(
    attention_mask: Tensor,
    tokens_per_seq: int = 2,
    all_valid: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """GPU-native, zero-sync interior token sampler returning ``(rows, cols, docs)``."""
    device = attention_mask.device
    batch_size, seq_len = attention_mask.shape
    if batch_size == 0 or seq_len < 4 or tokens_per_seq <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty

    lo = min(2, seq_len - 1)
    k = min(int(tokens_per_seq), seq_len - lo)
    rows = torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, k)

    if all_valid:
        cols = torch.randint(lo, seq_len, (batch_size, k), device=device)
    else:
        lengths = attention_mask.long().sum(dim=1).clamp_min(lo + 1)  # [B]
        spans = (lengths - lo).unsqueeze(1).float()  # [B, 1]
        cols = lo + torch.floor(torch.rand((batch_size, k), device=device) * spans).long()
        cols = cols.clamp(lo, seq_len - 1)

    flat_rows = rows.reshape(-1)
    return flat_rows, cols.reshape(-1), flat_rows


def sample_content_positions(
    attention_mask: Tensor,
    tokens_per_seq: int = 2,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample ``tokens_per_seq`` interior non-pad positions per sequence for cross-doc stats.

    Returns ``(row_indices, col_indices, doc_ids)`` of shape ``[N]``.
    """
    device = attention_mask.device
    lengths = attention_mask.long().sum(dim=1)  # [B]
    rows_out: list[int] = []
    cols_out: list[int] = []
    docs_out: list[int] = []
    for b in range(attention_mask.shape[0]):
        length = int(lengths[b].item())
        if length < 4:
            continue
        # Skip the very first token (often BOS) and sample interior/late content tokens.
        lo = min(2, length - 1)
        span = length - lo
        k = min(tokens_per_seq, span)
        perm = torch.randperm(span, generator=generator, device="cpu")[:k].tolist()
        for offset in perm:
            rows_out.append(b)
            cols_out.append(lo + offset)
            docs_out.append(b)
    if not rows_out:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty
    return (
        torch.tensor(rows_out, dtype=torch.long, device=device),
        torch.tensor(cols_out, dtype=torch.long, device=device),
        torch.tensor(docs_out, dtype=torch.long, device=device),
    )


class DirectKeyDREGAAdapter(nn.Module):
    """Attachable Direct-DREGA + multi-layer MLP-key interference module for any Qwen/Llama CausalLM."""

    def __init__(
        self,
        model: nn.Module,
        mode: str,
        drega_layers: tuple[int, ...] = (15, 16),
        key_layer: int = 15,
        key_layers: tuple[int, ...] | None = None,
        queue_size: int = 256,
        direct_weight: float = DIRECT_WEIGHT,
        readout_interf_weight: float = READOUT_INTERF_WEIGHT,
        key_interf_weight: float = KEY_INTERF_WEIGHT,
        key_top_k: int = 8,
        num_groups: int | None = None,
    ) -> None:
        super().__init__()
        if mode not in QWEN_MODES:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.drega_layers = tuple(drega_layers)
        self.key_layers = tuple(key_layers) if key_layers is not None else (int(key_layer),)
        if not self.key_layers:
            raise ValueError("key_layers must be non-empty")
        self.key_layer = self.key_layers[0]
        self.direct_weight = direct_weight
        self.readout_interf_weight = readout_interf_weight
        self.key_interf_weight = key_interf_weight
        self.key_top_k = key_top_k

        hidden_size = int(model.config.hidden_size)
        intermediate_size = int(model.config.intermediate_size)
        if num_groups is not None:
            if num_groups < 2 or hidden_size % num_groups != 0:
                raise ValueError(f"num_groups={num_groups} must divide hidden_size={hidden_size}")
            self.num_groups, self.slot_dim = num_groups, hidden_size // num_groups
        else:
            self.num_groups, self.slot_dim = choose_slot_partition(hidden_size)

        self._captured_hidden: dict[int, Tensor] = {}
        self._captured_keys: dict[int, Tensor] = {}
        self._handles: list = []

        if mode in ("direct_orth_interf", "direct_key_drega"):
            self.direct_skew = nn.ParameterList(
                [nn.Parameter(0.01 * torch.randn(self.num_groups, self.num_groups)) for _ in self.drega_layers]
            )
            self.direct_energies = nn.ModuleDict(
                {str(layer): BilinearEnergyHead(self.num_groups, self.slot_dim, normalize=True) for layer in self.drega_layers}
            )
            self.slot_queues = nn.ModuleDict(
                {str(layer): FeatureQueue(queue_size, (self.num_groups, self.slot_dim)) for layer in self.drega_layers}
            )
            self.statement_queues = nn.ModuleDict(
                {str(layer): FeatureQueue(queue_size, (self.num_groups, self.slot_dim)) for layer in self.drega_layers}
            )

        if mode in ("key_interf_only", "direct_key_drega"):
            self.key_queues = nn.ModuleDict(
                {str(layer): FeatureQueue(queue_size, (intermediate_size,)) for layer in self.key_layers}
            )
            self.key_queue = self.key_queues[str(self.key_layers[0])]

        self._attach(model)

    def _attach(self, model: nn.Module) -> None:
        layers = model.model.layers
        if self.mode in ("direct_orth_interf", "direct_key_drega"):
            for layer_idx in self.drega_layers:
                def _hid_hook(_mod, _inp, out, idx=layer_idx):
                    tensor = out[0] if isinstance(out, tuple) else out
                    self._captured_hidden[idx] = tensor
                self._handles.append(layers[layer_idx].register_forward_hook(_hid_hook))

        if self.mode in ("key_interf_only", "direct_key_drega"):
            for layer_idx in self.key_layers:
                def _key_pre_hook(_mod, inputs, idx=layer_idx):
                    self._captured_keys[idx] = inputs[0]
                self._handles.append(layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_key_pre_hook))

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._captured_hidden.clear()
        self._captured_keys.clear()

    def compute_drega_energy(self, rows: Tensor, cols: Tensor, clear_captures: bool = True) -> Tensor:
        """Return per-position mean cosine bilinear energy ``E(Z)`` across ``drega_layers``.

        Higher ``E(Z)`` indicates unfamiliar / out-of-distribution / conflicting slot combinations.
        Does not mutate FIFO queues and is safe to call inside ``torch.no_grad()``.
        """
        if self.mode not in ("direct_orth_interf", "direct_key_drega"):
            raise RuntimeError(f"compute_drega_energy requires DREGA heads, got mode={self.mode!r}")
        energies = []
        for idx, layer in enumerate(self.drega_layers):
            hidden = self._captured_hidden[layer][rows, cols].float()
            z = hidden.reshape(-1, self.num_groups, self.slot_dim)
            mix = orthogonal_mix_matrix(self.direct_skew[idx])
            mixed = torch.einsum("bkd,kj->bjd", z, mix)
            energies.append(self.direct_energies[str(layer)](mixed))
        if clear_captures:
            self._captured_hidden.clear()
            self._captured_keys.clear()
        return torch.stack(energies, dim=0).mean(dim=0)

    def compute_statement_ebm_loss(
        self,
        rows: Tensor,
        cols: Tensor,
        update_queues: bool = True,
        clear_captures: bool = False,
    ) -> Tensor:
        """Unsupervised slot-permuted cosine bilinear EBM loss at statement completion positions.

        Uses ``statement_queues`` (separate from pre-answer readout queues) so ``direct_energies``
        learns pure cross-fact chimeric incompatibility at post-answer statement positions.
        """
        if self.mode not in ("direct_orth_interf", "direct_key_drega") or rows.numel() < 2:
            if clear_captures:
                self._captured_hidden.clear()
                self._captured_keys.clear()
            return torch.zeros((), dtype=torch.float32, device=rows.device)

        ebm_sum = torch.zeros((), dtype=torch.float32, device=rows.device)
        to_enqueue: list[tuple[str, Tensor]] = []
        for idx, layer in enumerate(self.drega_layers):
            hidden = self._captured_hidden[layer][rows, cols].float()
            z = hidden.reshape(-1, self.num_groups, self.slot_dim)
            mix = orthogonal_mix_matrix(self.direct_skew[idx])
            mixed = torch.einsum("bkd,kj->bjd", z, mix)
            queue = self.statement_queues[str(layer)]
            queued = queue.valid()
            combined = torch.cat((mixed, queued.detach()), dim=0) if queued.shape[0] > 0 else mixed
            ebm_sum = ebm_sum + drega_ebm_loss(self.direct_energies[str(layer)], combined, margin=1.0)[0] / len(self.drega_layers)
            to_enqueue.append((str(layer), mixed))
        if update_queues:
            for key_str, slots in to_enqueue:
                self.statement_queues[key_str].enqueue(slots)
        if clear_captures:
            self._captured_hidden.clear()
            self._captured_keys.clear()
        return ebm_sum

    def compute_loss(
        self,
        rows: Tensor,
        cols: Tensor,
        doc_ids: Tensor,
        ramp: float = 1.0,
        update_queues: bool = True,
    ) -> tuple[Tensor, dict[str, float]]:
        device = rows.device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        if self.mode == "vanilla" or rows.numel() < 2:
            self._captured_hidden.clear()
            self._captured_keys.clear()
            return zero, {}

        total = zero
        stats: dict[str, float] = {}

        if self.mode in ("direct_orth_interf", "direct_key_drega"):
            direct_term = zero
            interf_term = zero
            to_enqueue: list[tuple[str, Tensor]] = []
            for idx, layer in enumerate(self.drega_layers):
                hidden = self._captured_hidden[layer][rows, cols].float()
                z = hidden.reshape(-1, self.num_groups, self.slot_dim)
                mix = orthogonal_mix_matrix(self.direct_skew[idx])
                mixed = torch.einsum("bkd,kj->bjd", z, mix)

                queue = self.slot_queues[str(layer)]
                queued = queue.valid()
                combined = torch.cat((mixed, queued.detach()), dim=0) if queued.shape[0] > 0 else mixed
                direct_term = direct_term + (
                    FACTORIZATION_WEIGHT * scale_free_factorization_loss(combined)
                    + ENERGY_WEIGHT * drega_ebm_loss(self.direct_energies[str(layer)], combined, margin=1.0)[0]
                ) / len(self.drega_layers)
                interf_term = interf_term + slot_interference_loss(mixed) / len(self.drega_layers)
                to_enqueue.append((str(layer), mixed))

            total = total + self.direct_weight * direct_term + self.readout_interf_weight * interf_term
            stats["direct_term"] = float(direct_term.detach())
            stats["readout_interf"] = float(interf_term.detach())
            if update_queues:
                for key_str, slots in to_enqueue:
                    self.slot_queues[key_str].enqueue(slots)

        if self.mode in ("key_interf_only", "direct_key_drega"):
            key_loss_sum = zero
            keys_to_enqueue: list[tuple[str, Tensor]] = []
            for layer in self.key_layers:
                assert layer in self._captured_keys, f"MLP down_proj pre-hook did not fire for layer {layer}"
                cur_keys = self._captured_keys[layer][rows, cols].float()
                queue = self.key_queues[str(layer)]
                queued_keys = queue.valid()
                layer_key_loss = cross_doc_key_interference(
                    cur_keys, doc_ids, queued_keys if queued_keys.shape[0] > 0 else None, top_k=self.key_top_k
                )
                key_loss_sum = key_loss_sum + layer_key_loss / len(self.key_layers)
                keys_to_enqueue.append((str(layer), cur_keys))
            total = total + self.key_interf_weight * key_loss_sum
            stats["key_interf"] = float(key_loss_sum.detach())
            if update_queues:
                for key_str, cur_keys in keys_to_enqueue:
                    self.key_queues[key_str].enqueue(cur_keys)

        self._captured_hidden.clear()
        self._captured_keys.clear()
        return ramp * total, stats

    def compute_contrastive_pair_loss(
        self,
        main_pos: Tensor,
        para_pos: Tensor,
        ramp: float = 1.0,
        pos_weight: float = 1.0,
        pos_margin: float = 1.0,
        neg_weight: float | None = None,
        update_queues: bool = True,
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute subject-contrastive key + DREGA loss on a concatenated ``[main; para]`` batch.

        Expects the forward pass to have run on ``2*B`` sequences where indices ``0..B-1`` are
        canonical prompts and ``B..2B-1`` are paraphrases of the exact same ``B`` facts.
        - Pulls ``(i, i + B)`` MLP keys together across ``key_layers`` (raising ``paraphrase_key_cosine``).
        - Pushes ``i`` away from colliding *other-subject* keys in the batch + FIFO queue
          (lowering ``neighborhood_key_overlap`` and ``same_value_key_overlap``).
        - Optionally applies orthogonal Direct DREGA to the residual states of ``drega_layers``.
        """
        device = main_pos.device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        batch_b = main_pos.shape[0]
        if self.mode == "vanilla" or batch_b < 2:
            self._captured_hidden.clear()
            self._captured_keys.clear()
            return zero, {}

        rows_main = torch.arange(batch_b, device=device)
        rows_para = torch.arange(batch_b, 2 * batch_b, device=device)
        rows_all = torch.cat((rows_main, rows_para), dim=0)
        cols_all = torch.cat((main_pos, para_pos), dim=0)
        # Same doc_id for (i, i + B) so negative mining NEVER pushes paraphrases apart!
        subj_ids = torch.cat((rows_main, rows_main), dim=0)

        total = zero
        stats: dict[str, float] = {}

        if self.mode in ("direct_orth_interf", "direct_key_drega"):
            direct_term = zero
            interf_term = zero
            to_enqueue: list[tuple[str, Tensor]] = []
            for idx, layer in enumerate(self.drega_layers):
                hidden = self._captured_hidden[layer][rows_all, cols_all].float()
                z = hidden.reshape(-1, self.num_groups, self.slot_dim)
                mix = orthogonal_mix_matrix(self.direct_skew[idx])
                mixed = torch.einsum("bkd,kj->bjd", z, mix)

                queue = self.slot_queues[str(layer)]
                queued = queue.valid()
                combined = torch.cat((mixed, queued.detach()), dim=0) if queued.shape[0] > 0 else mixed
                direct_term = direct_term + (
                    FACTORIZATION_WEIGHT * scale_free_factorization_loss(combined)
                    + ENERGY_WEIGHT * drega_ebm_loss(self.direct_energies[str(layer)], combined, margin=1.0)[0]
                ) / len(self.drega_layers)
                # Compute readout interference only on the B distinct main facts (never pushing paraphrases apart).
                interf_term = interf_term + slot_interference_loss(mixed[:batch_b]) / len(self.drega_layers)
                to_enqueue.append((str(layer), mixed[:batch_b]))

            total = total + self.direct_weight * direct_term + self.readout_interf_weight * interf_term
            stats["cf_direct_term"] = float(direct_term.detach())
            stats["cf_readout_interf"] = float(interf_term.detach())
            if update_queues:
                for key_str, slots in to_enqueue:
                    self.slot_queues[key_str].enqueue(slots)

        if self.mode in ("key_interf_only", "direct_key_drega"):
            pos_sum = zero
            neg_sum = zero
            keys_to_enqueue: list[tuple[str, Tensor]] = []
            for layer in self.key_layers:
                assert layer in self._captured_keys, f"MLP down_proj pre-hook did not fire for layer {layer}"
                k_main = self._captured_keys[layer][rows_main, main_pos].float()
                k_para = self._captured_keys[layer][rows_para, para_pos].float()
                k_all = torch.cat((k_main, k_para), dim=0)
                pos_sum = pos_sum + same_subject_paraphrase_loss(k_main, k_para, margin=pos_margin) / len(self.key_layers)
                queue = self.key_queues[str(layer)]
                queued_keys = queue.valid()
                neg_sum = neg_sum + cross_doc_key_interference(
                    k_all, subj_ids, queued_keys if queued_keys.shape[0] > 0 else None, top_k=self.key_top_k
                ) / len(self.key_layers)
                keys_to_enqueue.append((str(layer), k_main))
            eff_neg_w = self.key_interf_weight if neg_weight is None else neg_weight
            total = total + pos_weight * pos_sum + eff_neg_w * neg_sum
            stats["cf_pos_loss"] = float(pos_sum.detach())
            stats["cf_neg_loss"] = float(neg_sum.detach())
            if update_queues:
                for key_str, k_main in keys_to_enqueue:
                    self.key_queues[key_str].enqueue(k_main)

        self._captured_hidden.clear()
        self._captured_keys.clear()
        return ramp * total, stats


def next_token_logits_batch(
    model: nn.Module,
    token_id_lists: list[list[int]],
    pad_token_id: int,
    device: torch.device,
) -> Tensor:
    """Return final-position next-token logits [B, V] in float32 for right-padded prompts."""
    max_len = max(len(seq) for seq in token_id_lists)
    ids = torch.full((len(token_id_lists), max_len), pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(token_id_lists), max_len), dtype=torch.long, device=device)
    last = torch.empty(len(token_id_lists), dtype=torch.long, device=device)
    for idx, seq in enumerate(token_id_lists):
        ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[idx, : len(seq)] = 1
        last[idx] = len(seq) - 1
    out = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    rows = torch.arange(len(token_id_lists), device=device)
    return out[rows, last].float()


def edit_qwen_mlp_weight(
    model: nn.Module,
    layer_idx: int,
    prompt_ids: list[int],
    target_new_id: int,
    pad_token_id: int,
    device: torch.device,
    max_norm: float,
    step_size: float = 0.2,
    max_steps: int = 25,
    rank_one: bool = True,
    target_probability: float = 0.8,
) -> dict:
    """Edit ``model.model.layers[layer_idx].mlp.down_proj.weight`` via projected GD / rank-1."""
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
            if rank_one:
                grad = rank_one_component(grad)
            with torch.no_grad():
                param.add_(grad.to(param.dtype), alpha=-step_size)
                delta = (param - baseline).float()
                if rank_one:
                    delta = rank_one_component(delta)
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
        "rank_one": rank_one,
        "max_norm": max_norm,
    }
