"""Small controlled test of one exempt slot on compositional generalization."""
import json
import sys
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.losses import scale_free_factorization_loss  # noqa: E402

WIDTH = 64
SLOTS = 8
CATEGORIES = 12
STEPS = 400


class RelationProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(2 * CATEGORIES + 1, WIDTH)
        self.blocks = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.output = nn.Linear(WIDTH, 3)

    def activations(self, inputs):
        hidden = self.input(inputs)
        layers = []
        for block in self.blocks:
            hidden = hidden + F.gelu(block(hidden))
            layers.append(hidden.reshape(-1, SLOTS, WIDTH // SLOTS))
        return layers


def pairs(heldout):
    ids = torch.arange(CATEGORIES)
    a, b = torch.meshgrid(ids, ids, indexing="ij")
    mask = ((a // 2 + b // 2) % 3 == 0) == heldout
    return a[mask], b[mask]


def make_batch(a, b, reliable_cue):
    first, second = a % 2, b % 2
    relation = (first == second).long()
    cue = relation ^ (~reliable_cue).long()
    features = torch.cat((F.one_hot(a, CATEGORIES), F.one_hot(b, CATEGORIES), cue[:, None]), dim=-1).float()
    return features, torch.stack((first, second, relation), dim=-1).float()


def run(seed, weight, corr_weight, excluded):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 47)
    model = RelationProbe()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    a, b = pairs(heldout=False)
    for _ in range(STEPS):
        indexes = torch.randint(len(a), (96,), generator=generator)
        cue_sample = torch.rand(len(indexes), generator=generator)
        inputs, labels = make_batch(a[indexes], b[indexes], cue_sample < 0.9)
        layers = model.activations(inputs)
        loss = F.binary_cross_entropy_with_logits(model.output(layers[-1].flatten(1)), labels)
        if weight:
            aux = torch.stack([
                scale_free_factorization_loss(slots, corr_weight=corr_weight, correlation_exempt_slots=excluded)
                for slots in layers
            ]).mean()
            loss = loss + weight * aux
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        a, b = pairs(heldout=True)
        inputs, labels = make_batch(a.repeat(2), b.repeat(2), torch.arange(2 * len(a)) < len(a))
        slots = model.activations(inputs)[-1]
        def accuracy(values):
            predictions = model.output(values.flatten(1)) > 0
            return (predictions == labels).float().mean(dim=0)

        base = accuracy(slots)
        drops = []
        relation_nll = F.binary_cross_entropy_with_logits(model.output(slots.flatten(1))[:, 2], labels[:, 2])
        lesion_nll = []
        for slot in range(SLOTS):
            intervened = slots.clone()
            intervened[:, slot] = slots[:, slot].mean(dim=0)
            drops.append(base - accuracy(intervened))
            lesion_nll.append(float(F.binary_cross_entropy_with_logits(
                model.output(intervened.flatten(1))[:, 2], labels[:, 2]
            ) - relation_nll))
        full_correlation = scale_free_factorization_loss(slots, var_weight=0.0)
        core_correlation = scale_free_factorization_loss(slots, var_weight=0.0, correlation_exempt_slots=1)
        return {
            "ordinary_cross_slot_corr": float(core_correlation * SLOTS / (SLOTS - 2)),
            "last_cross_slot_corr": float((full_correlation - core_correlation) * SLOTS / 2),
            "last_slot_relation_nll_increase": lesion_nll[-1],
            "ordinary_slot_relation_nll_increase": mean(lesion_nll[:-1]),
            "heldout_attribute_acc": float(base[:2].mean()),
            "heldout_relation_acc": float(base[2]),
            "last_slot_relation_drop": float(drops[-1][2]),
            "ordinary_slot_relation_drop": mean(float(d[2]) for d in drops[:-1]),
        }


if __name__ == "__main__":
    arms = {
        "vanilla": (0.0, 1.0, 0),
        "strict": (0.08, 1.0, 0),
        "exempt_one": (0.08, 1.0, 1),
        "uniformly_weaker": (0.08, (SLOTS - 2) / SLOTS, 0),
    }
    for arm, args in arms.items():
        scores = [run(seed, *args) for seed in range(3)]
        averages = {metric: round(mean(row[metric] for row in scores), 4) for metric in scores[0]}
        print(json.dumps({"arm": arm, "seed_results": scores, "mean": averages}), flush=True)
