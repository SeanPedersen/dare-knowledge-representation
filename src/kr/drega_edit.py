"""Direct DREGA-Edit objectives and key-space geometry for LLM weight editing.

Theory (verified in ``results/exp_bios_slotmem_v2_report.md``):
When editing an MLP projection ``W`` (e.g. ``blocks.2.mlp.2.weight``) on fact ``i`` with
input key ``k_i = GELU(W_up ln2(x_i))``, a gradient or rank-one update ``dW`` leaks onto
another fact ``j`` proportionally to ``<k_i, k_j>``, while transferring to a paraphrase
``i'`` proportionally to ``<k_i, k_i'>``.

This module encapsulates the five inference-identical arms for the v3 editing benchmark:
- ``vanilla``             standard backbone only
- ``direct_fixed``        v2 winner: readout 8x64D partition-then-mix + fac + EBM
- ``key_interf_only``     ablation: MLP-key cosine-interference penalty only
- ``direct_orth_interf``  exact-orthogonal ``direct_mix`` (matrix_exp) + readout fac/EBM/interference
- ``direct_key_drega``     full DREGA-Edit: ``direct_orth_interf`` + MLP-key interference
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bios_arms import answer_positions, readout_position_index
from .lm import SequenceDREGAGPT
from .losses import drega_ebm_loss, scale_free_factorization_loss, slot_interference_loss
from .modules import BilinearEnergyHead

V3_ARMS = (
    "vanilla",
    "direct_fixed",
    "key_interf_only",
    "direct_orth_interf",
    "direct_key_drega",
)

DREGA_LAYERS = (2, 3)
KEY_LAYER = 2
DIRECT_GROUPS = 8
SHARED_TARGET = "blocks.2.mlp.2.weight"

FACTORIZATION_WEIGHT = 0.2
ENERGY_WEIGHT = 0.15
DIRECT_WEIGHT = 0.05
READOUT_INTERF_WEIGHT = 0.10
KEY_INTERF_WEIGHT = 0.15


def vector_interference_loss(vectors: Tensor, eps: float = 1e-6) -> Tensor:
    """Mean squared cosine similarity between distinct samples in a batch [B, D]."""
    z = vectors.float()
    batch = z.shape[0]
    if batch < 2:
        return z.new_zeros(())
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(eps)
    gram = z @ z.T
    off_diag = ~torch.eye(batch, dtype=torch.bool, device=z.device)
    return gram[off_diag].square().mean()


def orthogonal_mix_matrix(skew_param: Tensor) -> Tensor:
    """Exact orthogonal matrix via Lie-algebra exponential ``exp(A - A^T)``."""
    skew = skew_param.float() - skew_param.float().T
    return torch.linalg.matrix_exp(skew)


def build_v3_arm(
    name: str,
    corpus,
    dim: int,
    layers: int,
    heads: int,
    backbone: dict[str, Tensor] | None,
    device: torch.device,
) -> nn.Module:
    """Build one inference-identical v3 arm sharing the exact same backbone weights."""
    if name not in V3_ARMS:
        raise ValueError(f"Unknown v3 arm: {name}")
    model = SequenceDREGAGPT(
        vocab_size=len(corpus.vocab),
        max_seq_len=corpus.seq_len,
        d_model=dim,
        n_layer=layers,
        n_head=heads,
        num_slots=DIRECT_GROUPS,
        drega_layers=(),
        use_ebm=False,
    )
    if backbone is not None:
        missing, unexpected = model.load_state_dict(backbone, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Backbone mismatch for {name}: missing={missing}, unexpected={unexpected}")

    if name in ("direct_fixed", "direct_orth_interf", "direct_key_drega"):
        slot_dim = dim // DIRECT_GROUPS
        if name == "direct_fixed":
            model.direct_mix = nn.ParameterList(
                [nn.Parameter(torch.eye(DIRECT_GROUPS) + 0.01 * torch.randn(DIRECT_GROUPS, DIRECT_GROUPS)) for _ in DREGA_LAYERS]
            )
        else:
            model.direct_skew = nn.ParameterList(
                [nn.Parameter(0.01 * torch.randn(DIRECT_GROUPS, DIRECT_GROUPS)) for _ in DREGA_LAYERS]
            )
        model.direct_energies = nn.ModuleDict(
            {str(layer): BilinearEnergyHead(DIRECT_GROUPS, slot_dim, normalize=True) for layer in DREGA_LAYERS}
        )

    if any(getattr(m, "dropout", 0) for m in model.modules() if isinstance(getattr(m, "dropout", 0), (int, float))):
        raise RuntimeError("Dropout must remain disabled")
    return model.to(device)


def v3_auxiliary_loss(
    name: str,
    model: nn.Module,
    hidden: list[Tensor],
    mlp2_keys: Tensor | None,
    inp: Tensor,
    corpus,
    ramp: float,
) -> tuple[Tensor, dict]:
    """Compute the auxiliary representation objective for one v3 arm."""
    zero = next(model.parameters()).new_zeros((), dtype=torch.float32)
    if name == "vanilla":
        return zero, {}

    rows = torch.arange(inp.shape[0], device=inp.device)
    positions = readout_position_index(inp, corpus)
    qa_rows, _ = answer_positions(inp, corpus)
    qa_count = int(qa_rows.sum())

    total = zero
    stats: dict[str, float] = {}

    if name in ("direct_fixed", "direct_orth_interf", "direct_key_drega"):
        direct_term = zero
        interf_term = zero
        for idx, layer in enumerate(DREGA_LAYERS):
            z = hidden[layer][rows, positions].float().reshape(-1, DIRECT_GROUPS, model.d_model // DIRECT_GROUPS)
            mix = (
                model.direct_mix[idx].float()
                if name == "direct_fixed"
                else orthogonal_mix_matrix(model.direct_skew[idx])
            )
            mixed = torch.einsum("bkd,kj->bjd", z, mix)
            direct_term = direct_term + (
                FACTORIZATION_WEIGHT * scale_free_factorization_loss(mixed)
                + ENERGY_WEIGHT * drega_ebm_loss(model.direct_energies[str(layer)], mixed, margin=1.0)[0]
            ) / len(DREGA_LAYERS)
            if name in ("direct_orth_interf", "direct_key_drega"):
                ref = mixed[qa_rows] if qa_count >= 2 else mixed
                interf_term = interf_term + slot_interference_loss(ref) / len(DREGA_LAYERS)
        total = total + DIRECT_WEIGHT * direct_term
        stats["direct_term"] = float(direct_term.detach())
        if name in ("direct_orth_interf", "direct_key_drega"):
            total = total + READOUT_INTERF_WEIGHT * interf_term
            stats["readout_interf"] = float(interf_term.detach())

    if name in ("key_interf_only", "direct_key_drega"):
        if mlp2_keys is None:
            raise RuntimeError(f"{name} requires captured blocks[{KEY_LAYER}].mlp[1] keys")
        key_readout = mlp2_keys[rows, positions].float()
        key_ref = key_readout[qa_rows] if qa_count >= 2 else key_readout
        key_interf = vector_interference_loss(key_ref)
        total = total + KEY_INTERF_WEIGHT * key_interf
        stats["key_interf"] = float(key_interf.detach())

    return ramp * total, stats


def key_signal_to_interference(
    canonical_keys: Tensor,
    alternate_keys: Tensor,
    attributes: list[int],
    values: list[int],
) -> dict[str, float]:
    """Compute exact key-space editing geometry: paraphrase alignment vs same-value overlap.

    - ``paraphrase_key_cosine``: mean cosine similarity between canonical & alternate key
      for the SAME fact (higher => better paraphrase edit transfer).
    - ``same_value_key_overlap``: mean |cosine| between distinct entities sharing the SAME
      (attribute, value) pair (lower => less old-value collateral leakage).
    - ``all_pair_key_overlap``: mean |cosine| across all distinct fact pairs.
    """
    c = F.normalize(canonical_keys.float(), p=2, dim=-1, eps=1e-6)
    a = F.normalize(alternate_keys.float(), p=2, dim=-1, eps=1e-6)
    paraphrase_cos = float((c * a).sum(dim=-1).mean())

    gram = (c @ c.T).abs()
    n = gram.shape[0]
    off_diag = ~torch.eye(n, dtype=torch.bool, device=gram.device)
    all_overlap = float(gram[off_diag].mean()) if n > 1 else 0.0

    attr_t = torch.tensor(attributes, device=gram.device)
    val_t = torch.tensor(values, device=gram.device)
    same_val = (attr_t.unsqueeze(0) == attr_t.unsqueeze(1)) & (val_t.unsqueeze(0) == val_t.unsqueeze(1)) & off_diag
    same_val_overlap = float(gram[same_val].mean()) if bool(same_val.any()) else 0.0
    sir = paraphrase_cos / max(same_val_overlap, 1e-6)
    return {
        "paraphrase_key_cosine": paraphrase_cos,
        "same_value_key_overlap": same_val_overlap,
        "all_pair_key_overlap": all_overlap,
        "key_signal_to_interference": sir,
    }
