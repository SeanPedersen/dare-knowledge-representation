"""Modern RoPE + SwiGLU Causal LLM (~81M params) with Residual-Preserving Sequence-Slot DREGA."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kr.modules import BilinearEnergyHead


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA/Gemma style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [B, H, T, head_dim]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[:, :, : x.shape[2], :].to(x.dtype)
    s = sin[:, :, : x.shape[2], :].to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RoPECausalAttention(nn.Module):
    """Multi-head causal attention with Rotary Position Embeddings and Flash SDPA."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.attn_dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = _apply_rope(q.view(b, t, self.n_head, self.head_dim).transpose(1, 2), rope_cos, rope_sin)
        k = _apply_rope(k.view(b, t, self.n_head, self.head_dim).transpose(1, 2), rope_cos, rope_sin)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        dropout_p = self.attn_dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
        return self.proj(out.transpose(1, 2).contiguous().view(b, t, c))


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward block (hidden_dim rounded to multiple of 64)."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class ModernLLMBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE attention and SwiGLU MLP."""

    def __init__(self, d_model: int, n_head: int, mlp_hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = RoPECausalAttention(d_model, n_head, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, mlp_hidden)
        # GPT-2-style residual dropout (identity when dropout == 0).
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        x = x + self.resid_drop(self.attn(self.norm1(x), rope_cos, rope_sin))
        x = x + self.resid_drop(self.mlp(self.norm2(x)))
        return x


class BottleneckSequenceDREGATap(nn.Module):
    """Residual-preserving K x D diverse sequence-attention DREGA tap for long-context LLMs.

    Uses RMSNorm + temperature-scaled slot attention + explicit attention-map diversity
    (preventing uniform 1/T pooling collapse on long sequences) and a detached FIFO slot
    queue so cross-slot correlation is well-conditioned (B_eff >= 4*D) at zero extra VRAM.
    """

    def __init__(
        self,
        d_model: int,
        num_slots: int = 8,
        slot_dim: int = 64,
        ebm_normalize: bool = True,
        attn_temperature: float = 0.5,
        queue_size: int = 192,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.attn_temperature = attn_temperature
        self.queue_size = queue_size

        self.in_norm = RMSNorm(d_model)
        self.slot_attn = nn.Linear(d_model, num_slots, bias=False)
        self.proj_w = nn.Parameter(torch.empty(num_slots, slot_dim, d_model))
        self.proj_b = nn.Parameter(torch.zeros(num_slots, slot_dim))
        for k in range(num_slots):
            nn.init.kaiming_uniform_(self.proj_w[k], a=math.sqrt(5))
        self.ebm = BilinearEnergyHead(num_slots, slot_dim, normalize=ebm_normalize)

        # Detached FIFO memory bank for well-conditioned correlation & richer EBM negatives.
        self.register_buffer("slot_queue", torch.zeros(queue_size, num_slots, slot_dim), persistent=False)
        self.register_buffer("queue_filled", torch.tensor(0, dtype=torch.long), persistent=False)
        self.register_buffer("queue_ptr", torch.tensor(0, dtype=torch.long), persistent=False)

    def reset_attn_init(self) -> None:
        """Initialize slot_attn with orthogonal unit-scale rows so slots start distinct."""
        nn.init.orthogonal_(self.slot_attn.weight)

    @torch.no_grad()
    def enqueue(self, slots: Tensor) -> None:
        """Push detached batch slots [B, K, D] into circular FIFO buffer."""
        if self.queue_size <= 0:
            return
        detached = slots.detach().float()
        b = detached.shape[0]
        if b >= self.queue_size:
            self.slot_queue.copy_(detached[: self.queue_size])
            self.queue_ptr.zero_()
            self.queue_filled.fill_(self.queue_size)
            return
        ptr = int(self.queue_ptr.item())
        end = ptr + b
        if end <= self.queue_size:
            self.slot_queue[ptr:end].copy_(detached)
        else:
            first = self.queue_size - ptr
            self.slot_queue[ptr:].copy_(detached[:first])
            self.slot_queue[: b - first].copy_(detached[first:])
        self.queue_ptr.fill_(end % self.queue_size)
        self.queue_filled.fill_(min(self.queue_size, int(self.queue_filled.item()) + b))

    def slots_with_queue(self, live_slots: Tensor) -> Tensor:
        """Concatenate live slots (with grad) with detached FIFO bank for B_eff >= 4*D."""
        filled = int(self.queue_filled.item())
        if filled == 0:
            return live_slots
        return torch.cat([live_slots, self.slot_queue[:filled].to(live_slots.dtype)], dim=0)

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Map [B, T, d_model] -> (slots[B, K, slot_dim], attn_weights[B, T, K])."""
        with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
            normed = self.in_norm(hidden.float())
            attn_logits = self.slot_attn(normed) / self.attn_temperature
            attn = F.softmax(attn_logits, dim=1)  # [B, T, K]
            pooled = torch.einsum("btk,btd->bkd", attn, normed)  # [B, K, d_model]
            slots = torch.einsum("bkd,ksd->bks", pooled, self.proj_w) + self.proj_b
        return slots, attn


def attention_diversity_loss(attn: Tensor, eps: float = 1e-6) -> Tensor:
    """Penalize overlap between the K sequence-attention maps A [B, T, K].

    Computes mean_{i != j} cos(A_i, A_j)^2 across the sequence axis T so the K slots
    attend to distinct non-overlapping spans/tokens instead of collapsing to uniform 1/T.
    """
    num_slots = attn.shape[-1]
    if num_slots < 2:
        return attn.new_tensor(0.0)
    unit = F.normalize(attn.float(), p=2, dim=1, eps=eps)  # normalize across T
    gram = torch.einsum("bti,btj->bij", unit, unit)  # [B, K, K]
    off_mask = ~torch.eye(num_slots, dtype=torch.bool, device=attn.device)
    return gram[:, off_mask].pow(2).mean()


class ModernDREGALLM(nn.Module):
    """Modern ~81M-param RoPE + SwiGLU Causal LLM with optional side-tap DREGA layers."""

    def __init__(
        self,
        vocab_size: int = 50257,
        max_seq_len: int = 256,
        d_model: int = 768,
        n_layer: int = 6,
        n_head: int = 12,
        mlp_hidden: int = 2048,
        num_slots: int = 8,
        slot_dim: int = 64,
        drega_layers: tuple[int, ...] = (),
        use_ebm: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_layer = n_layer
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.drega_layers = tuple(sorted(drega_layers))
        self.use_ebm = use_ebm

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [ModernLLMBlock(d_model, n_head, mlp_hidden, dropout=dropout) for _ in range(n_layer)]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying between token embedding and output projection (standard modern LLM).
        self.lm_head.weight = self.tok_emb.weight

        self.drega_taps = nn.ModuleDict({
            str(l_idx): BottleneckSequenceDREGATap(d_model, num_slots=num_slots, slot_dim=slot_dim, ebm_normalize=True)
            for l_idx in self.drega_layers
        })

        cos, sin = _build_rope_cache(max_seq_len, d_model // n_head, device=torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Re-initialize DREGA slot_attn orthogonally after _init_weights so slots start distinct.
        for tap in self.drega_taps.values():
            tap.reset_attn_init()
        # Scale residual output projections by 1/sqrt(2*n_layer) for stable deep training.
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, std=0.02 / math.sqrt(2 * n_layer))
            nn.init.normal_(block.mlp.down.weight, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_from_embeddings(
        self,
        emb: Tensor,
    ) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor], Tensor]:
        """Run all Transformer blocks; return (logits, drega_slots, drega_attns, final_hidden)."""
        x = self.emb_drop(emb)
        drega_slots: dict[int, Tensor] = {}
        drega_attns: dict[int, Tensor] = {}
        for idx, block in enumerate(self.blocks):
            x = block(x, self.rope_cos, self.rope_sin)
            if idx in self.drega_layers:
                slots, attn = self.drega_taps[str(idx)](x)
                drega_slots[idx] = slots
                drega_attns[idx] = attn
        h_final = self.norm_f(x)
        logits = self.lm_head(h_final)
        return logits, drega_slots, drega_attns, h_final

    def forward(
        self,
        input_ids: Tensor,
    ) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor], Tensor]:
        return self.forward_from_embeddings(self.tok_emb(input_ids))
