"""Algorithmic grokking (1A Modular Arithmetic) and relational grokking (1B Mini KG) tasks & models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kr.modules import BilinearEnergyHead, FactorizedLatent, MaskedSlotPredictor


@dataclass(frozen=True)
class ModularArithmeticTask:
    """(a + b) mod p dataset split for grokking speed and sample-efficiency evaluation."""

    name: str
    modulus: int
    train_frac: float
    x_train: Tensor  # [N_train, 2]
    y_train: Tensor  # [N_train]
    x_val: Tensor  # [N_val, 2]
    y_val: Tensor  # [N_val]


@dataclass(frozen=True)
class MiniKnowledgeGraphTask:
    """Typed entity-relation triples (e1, r, e2) -> y testing grokking + compositional novelty."""

    name: str
    num_entities: int
    num_relations: int
    num_classes: int
    x_train: Tensor  # [N_train, 3]
    y_train: Tensor  # [N_train]
    x_val: Tensor  # [N_val, 3] valid unseen triples (grokking split)
    y_val: Tensor  # [N_val]
    x_comp_ood: Tensor  # [N_ood, 3] familiar entities & relations in invalid schema pairings
    x_far_ood: Tensor  # [N_ood, 3] unseen reserved entity tokens


def build_modular_addition_task(
    modulus: int = 97,
    train_frac: float = 0.35,
    seed: int = 0,
) -> ModularArithmeticTask:
    """Build deterministic (a + b) mod p train/val split."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.arange(modulus).repeat_interleave(modulus)
    b = torch.arange(modulus).repeat(modulus)
    pairs = torch.stack([a, b], dim=-1)
    labels = (a + b) % modulus

    perm = torch.randperm(pairs.shape[0], generator=gen)
    n_train = int(pairs.shape[0] * train_frac)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    return ModularArithmeticTask(
        name=f"1A_mod{modulus}_f{int(round(train_frac * 100)):02d}",
        modulus=modulus,
        train_frac=train_frac,
        x_train=pairs[train_idx],
        y_train=labels[train_idx],
        x_val=pairs[val_idx],
        y_val=labels[val_idx],
    )


def build_mini_kg_task(
    num_types: int = 6,
    entities_per_type: int = 10,
    num_relations: int = 4,
    train_frac: float = 0.45,
    seed: int = 0,
) -> MiniKnowledgeGraphTask:
    """Build structured Mini Knowledge Graph with exact compositional novelty & far OOD splits.

    Valid triples satisfy type(e2) == (type(e1) + r) % num_types, with target
    y = (pos(e1) + pos(e2) + 2*r + type(e1)) % entities_per_type.
    Compositional OOD violates the relation-type schema using 100% seen entities/relations.
    Far OOD uses reserved unseen entity IDs.
    """
    gen = torch.Generator().manual_seed(seed)
    known_entities = num_types * entities_per_type
    unseen_entities = 12
    total_entities = known_entities + unseen_entities

    valid_triples, valid_labels = [], []
    invalid_triples = []

    for e1 in range(known_entities):
        t1, p1 = divmod(e1, entities_per_type)
        for r in range(num_relations):
            valid_t2 = (t1 + r) % num_types
            for p2 in range(entities_per_type):
                e2 = valid_t2 * entities_per_type + p2
                valid_triples.append((e1, r, e2))
                valid_labels.append((p1 + p2 + 2 * r + t1) % entities_per_type)

            # Sample invalid schema targets (wrong entity type, 100% seen entity IDs).
            wrong_t2 = (valid_t2 + int(torch.randint(1, num_types, (1,), generator=gen).item())) % num_types
            for p2 in range(0, entities_per_type, 2):
                invalid_triples.append((e1, r, wrong_t2 * entities_per_type + p2))

    triples_t = torch.tensor(valid_triples, dtype=torch.long)
    labels_t = torch.tensor(valid_labels, dtype=torch.long)
    perm = torch.randperm(triples_t.shape[0], generator=gen)
    n_train = int(triples_t.shape[0] * train_frac)

    x_val = triples_t[perm[n_train:]]
    y_val = labels_t[perm[n_train:]]
    n_ood = x_val.shape[0]

    comp_t = torch.tensor(invalid_triples, dtype=torch.long)
    comp_perm = torch.randperm(comp_t.shape[0], generator=gen)[:n_ood]
    x_comp_ood = comp_t[comp_perm]

    # Far OOD: unseen entity tokens paired with valid relations.
    far_e1 = torch.randint(known_entities, total_entities, (n_ood,), generator=gen)
    far_r = torch.randint(0, num_relations, (n_ood,), generator=gen)
    far_e2 = torch.randint(known_entities, total_entities, (n_ood,), generator=gen)
    x_far_ood = torch.stack([far_e1, far_r, far_e2], dim=-1)

    return MiniKnowledgeGraphTask(
        name=f"1B_mini_kg_f{int(round(train_frac * 100)):02d}",
        num_entities=total_entities,
        num_relations=num_relations,
        num_classes=entities_per_type,
        x_train=triples_t[perm[:n_train]],
        y_train=labels_t[perm[:n_train]],
        x_val=x_val,
        y_val=y_val,
        x_comp_ood=x_comp_ood,
        x_far_ood=x_far_ood,
    )


class StructuredTokenMLP(nn.Module):
    """Token-embedding MLP with factorized K x D latent and optional DREGA head.

    Supports both 2-token modular arithmetic (a, b) and 3-token KG triples (e1, r, e2).
    """

    def __init__(
        self,
        vocab_sizes: tuple[int, ...],
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_slots: int = 8,
        slot_dim: int = 32,
        drega_variant: str = "none",
        ebm_normalize: bool = False,
        share_entity_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_sizes = vocab_sizes
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.drega_variant = drega_variant
        self.share_entity_embeddings = share_entity_embeddings

        # Share embedding table across identical entity positions (e.g. a/b or e1/e2).
        if share_entity_embeddings and len(vocab_sizes) == 2 and vocab_sizes[0] == vocab_sizes[1]:
            self.embeddings = nn.ModuleList([nn.Embedding(vocab_sizes[0], embed_dim)])
            self._embed_map = (0, 0)
        elif share_entity_embeddings and len(vocab_sizes) == 3 and vocab_sizes[0] == vocab_sizes[2]:
            self.embeddings = nn.ModuleList([
                nn.Embedding(vocab_sizes[0], embed_dim),
                nn.Embedding(vocab_sizes[1], embed_dim),
            ])
            self._embed_map = (0, 1, 0)
        else:
            self.embeddings = nn.ModuleList([nn.Embedding(v, embed_dim) for v in vocab_sizes])
            self._embed_map = tuple(range(len(vocab_sizes)))

        in_dim = len(vocab_sizes) * embed_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.latent = FactorizedLatent(hidden_dim, num_slots, slot_dim, mode="learned")
        self.classifier = nn.Linear(num_slots * slot_dim, num_classes)

        self.pred_head: MaskedSlotPredictor | None = None
        self.ebm_head: BilinearEnergyHead | None = None
        if drega_variant == "pred":
            self.pred_head = MaskedSlotPredictor(num_slots, slot_dim, hidden_dim=slot_dim * 2)
        elif drega_variant == "ebm":
            self.ebm_head = BilinearEnergyHead(num_slots, slot_dim, normalize=ebm_normalize)
        elif drega_variant != "none":
            raise ValueError(f"Unknown drega_variant: {drega_variant!r}")

    def embed_tokens(self, tokens: Tensor) -> Tensor:
        parts = [self.embeddings[idx](tokens[:, pos]) for pos, idx in enumerate(self._embed_map)]
        return torch.cat(parts, dim=-1)

    def encode_from_embeddings(self, emb: Tensor) -> Tensor:
        return self.latent(self.encoder(emb))

    def classify_slots(self, slots: Tensor) -> Tensor:
        return self.classifier(slots.reshape(slots.shape[0], -1))

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        emb = self.embed_tokens(tokens)
        slots = self.encode_from_embeddings(emb)
        logits = self.classify_slots(slots)
        return logits, slots
