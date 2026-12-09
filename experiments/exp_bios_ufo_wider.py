"""Quick wider-bottleneck UFO ablation on BioS with v2 readout-geometry instrumentation.

Tests whether v1's UFO collapse (144/144 edit success at cap 0.3, 0.0% old-value
preservation) was caused solely by copying a 2-d modular-arithmetic bottleneck at full
weight 1.0, or whether intercomponent autoencoder compression fundamentally trades
locality for plasticity even at wider bottlenecks (16, 32, 64) and lighter weight (0.1).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_bios_editing import (  # noqa: E402
    atomic_json,
    control_groups,
    evaluate_controls,
    init_model,
    predict,
)
from exp_bios_ufo_v2 import amp_dtype, mean_absolute_overlap  # noqa: E402
from kr.bios_editing import (  # noqa: E402
    ATTRIBUTES,
    alternate_training_ids,
    answer_logits,
    batch_prefixes,
    edit_weight,
    profiles_from_corpus,
    question_prefix,
)
from kr.lm import build_factual_lm_corpus  # noqa: E402
from kr.metrics import effective_rank  # noqa: E402

LAYERS = (2, 3)
SHARED_TARGET = "blocks.2.mlp.2.weight"
# (arm_name, bottleneck_dim, aux_weight) — None means vanilla baseline.
UFO_SPECS: tuple[tuple[str, int | None, float], ...] = (
    ("vanilla", None, 0.0),
    ("ufo_b2_w1", 2, 1.0),
    ("ufo_b16_w01", 16, 0.1),
    ("ufo_b32_w01", 32, 0.1),
    ("ufo_b64_w01", 64, 0.1),
)


class WideOrganizer(nn.Module):
    """Intercomponent bottleneck autoencoder with configurable bottleneck dimension."""

    def __init__(self, width: int, bottleneck: int) -> None:
        super().__init__()
        hidden = max(128, bottleneck * 4)
        self.net = nn.Sequential(
            nn.Linear(width + 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, bottleneck),
            nn.Linear(bottleneck, hidden),
            nn.ReLU(),
            nn.Linear(hidden, width),
        )

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.net(rows)


def readout_positions(inp: torch.Tensor, corpus) -> torch.Tensor:
    valid = inp.ne(corpus.pad_id)
    last = (valid.sum(1) - 1).clamp_min(0)
    answer = inp.eq(corpus.vocab["Answer"]) & valid
    has = answer.any(1)
    colon = (answer.long().argmax(1) + 1).clamp(max=inp.shape[1] - 1)
    return torch.where(has, colon, last)


def ufo_rows(features: dict[int, torch.Tensor], positions: torch.Tensor) -> torch.Tensor:
    rows = []
    batch = len(positions)
    idx = torch.arange(batch, device=positions.device)
    for layer in LAYERS:
        x = features[layer][idx, positions].float()
        x = (x - x.mean(0, keepdim=True)) / x.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
        meta = F.one_hot(torch.full((batch,), layer - LAYERS[0], device=x.device), num_classes=2).to(x.dtype)
        rows.append(torch.cat((meta, x), dim=-1))
    return torch.cat(rows, dim=0)


def train_ufo_arm(model, name: str, bottleneck: int | None, weight: float, data, corpus, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=3e-5)
    organizer = None
    org_opt = None
    handles = []
    features: dict[int, torch.Tensor] = {}

    if bottleneck is not None:
        torch.manual_seed(args.seed + 417)
        organizer = WideOrganizer(args.dim * 4, bottleneck).to(device)
        org_opt = torch.optim.Adam(organizer.parameters(), lr=1e-3)
        for layer in LAYERS:
            def _hook(_mod, _inp, out, layer_idx=layer):
                features[layer_idx] = out
            handles.append(model.blocks[layer].mlp[1].register_forward_hook(_hook))

    gen = torch.Generator(device=device).manual_seed(args.seed + 7819)
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    last_org = {}

    for step in range(1, args.steps + 1):
        rows = torch.randint(0, len(data), (args.batch_size,), generator=gen, device=device)
        batch = data[rows]
        inp, tgt = batch[:, :-1], batch[:, 1:]
        positions = readout_positions(inp, corpus)

        with torch.amp.autocast(device_type="cuda", dtype=dtype):
            logits, _, _ = model(inp, inp != corpus.pad_id)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=corpus.pad_id)

        aux = ce.new_zeros((), dtype=torch.float32)
        org_batch = None
        if organizer is not None:
            organizer.requires_grad_(False)
            org_batch = ufo_rows(features, positions)
            rec = organizer(org_batch)
            ramp = max(0.0, min(1.0, (step - 250) / 250))
            aux = weight * ramp * F.mse_loss(rec, org_batch[:, 2:])

        loss = ce.float() + aux
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Non-finite loss for {name}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()

        if organizer is not None and org_opt is not None and org_batch is not None:
            organizer.requires_grad_(True)
            org_opt.zero_grad(set_to_none=True)
            detached = org_batch.detach()
            recon = organizer(detached)
            per = (recon - detached[:, 2:]).square().mean(1).reshape(len(LAYERS), -1)
            fraction = 0.25 - (0.15 * min((step - 1) / 2000, 1.0))
            count = max(1, math.floor(per.shape[1] * fraction + 0.5))
            org_loss = per.sort(dim=1, stable=True).values[:, :count].mean()
            org_loss.backward()
            org_opt.step()
            last_org = {
                "organizer_loss": float(org_loss.detach()),
                "aux_loss": float(aux.detach()),
                "selected_fraction": count / per.shape[1],
            }

        if step % 400 == 0 or step == args.steps:
            print("UFO_TRAIN", name, step, "ce", round(float(ce.detach()), 4), flush=True)

    for handle in handles:
        handle.remove()
    torch.cuda.synchronize()
    return time.perf_counter() - started, last_org


@torch.no_grad()
def readout_geometry(model, entries, profiles, corpus, device) -> dict:
    model.eval()
    canonical = entries[0::2]
    prefixes = [question_prefix(profiles[i], a, corpus.vocab, v) for i, a, v in canonical]
    ids, last = batch_prefixes(prefixes, corpus.pad_id, device)
    _, _, hidden = model(ids, ids != corpus.pad_id)
    rows = torch.arange(ids.shape[0], device=device)
    feats = hidden[-1][rows, last].float()
    return {
        "effective_rank": effective_rank(feats),
        "mean_absolute_overlap": mean_absolute_overlap(feats),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--max-edits", type=int, default=64)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--budgets", default="0.1,0.3,0.5,0.7,1.0")
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/ufo_wider"))
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    assert torch.cuda.is_available() and any(n in torch.cuda.get_device_name() for n in ("L4", "T4"))

    corpus = build_factual_lm_corpus()
    profiles = profiles_from_corpus(corpus)
    perm = torch.randperm(320, generator=torch.Generator().manual_seed(2026)).tolist()
    test_indices = perm[160:]
    data = torch.cat((corpus.train_ids, alternate_training_ids(corpus, profiles, perm[:160]))).to(device)

    torch.manual_seed(args.seed)
    ref = init_model(corpus, args.dim, 4, 8, False)
    backbone = {k: v.clone() for k, v in ref.state_dict().items()}
    del ref

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": args.seed,
        "steps": args.steps,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype(device)),
        "budgets": args.budgets,
        "max_edits": args.max_edits,
        "arms": [spec[0] for spec in UFO_SPECS],
        "methods": {},
        "geometry": {},
    }

    models = {}
    for name, bottleneck, weight in UFO_SPECS:
        model = init_model(corpus, args.dim, 4, 8, False)
        model.load_state_dict(backbone, strict=True)
        model.to(device)
        elapsed, org_info = train_ufo_arm(model, name, bottleneck, weight, data, corpus, args, device)
        model.eval()
        models[name] = model
        meta["methods"][name] = {
            "train_seconds": elapsed,
            "bottleneck": bottleneck,
            "aux_weight": weight,
            **org_info,
        }

    entries = [(i, a, v) for i in test_indices for a in range(5) for v in (0, 1)]
    labels = [profiles[i].values[a] for i, a, _ in entries]
    preds = {name: predict(model, entries, profiles, corpus, device) for name, model in models.items()}
    for name, pred in preds.items():
        meta["methods"][name].update(
            {
                "known_both_forms": sum(pred[j] == labels[j] and pred[j + 1] == labels[j + 1] for j in range(0, len(entries), 2)),
                "canonical_accuracy": sum(pred[j] == labels[j] for j in range(0, len(entries), 2)) / 800,
                "heldout_accuracy": sum(pred[j] == labels[j] for j in range(1, len(entries), 2)) / 800,
            }
        )
        meta["geometry"][name] = readout_geometry(models[name], entries, profiles, corpus, device)

    eligible = []
    for j in range(0, len(entries), 2):
        i, attr, _ = entries[j]
        if all(preds[name][j] == labels[j] and preds[name][j + 1] == labels[j + 1] for name in models):
            choices = [
                profiles[k]
                for k in test_indices
                if k != i and k % 8 == i % 8 and profiles[k].values[attr] != profiles[i].values[attr]
            ]
            if choices:
                eligible.append((i, attr, choices[0].values[attr]))
    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
    chosen = [eligible[idx] for idx in order[: args.max_edits]]
    meta["eligible_common"] = len(eligible)
    meta["selected_facts"] = len(chosen)
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    for name, model in models.items():
        collected = {"seed": args.seed, "method": name, "target": "shared", "edits": []}
        param = dict(model.named_parameters())[SHARED_TARGET]
        original = param.detach().clone()
        for fact_idx, (i, attr, new_val) in enumerate(chosen):
            with torch.no_grad():
                param.copy_(original)
            prefix = question_prefix(profiles[i], attr, corpus.vocab)
            alt = question_prefix(profiles[i], attr, corpus.vocab, 1)
            groups = control_groups(i, attr, new_val, profiles, test_indices)
            before = {g: evaluate_controls(model, rows, profiles, corpus, device) for g, rows in groups.items() if rows}
            for budget in map(float, args.budgets.split(",")):
                with torch.no_grad():
                    param.copy_(original)
                edit = edit_weight(model, SHARED_TARGET, prefix, new_val, corpus.pad_id, device, budget, 0.2, args.edit_steps)
                with torch.no_grad():
                    alt_probs = answer_logits(model, [alt], corpus.pad_id, device).softmax(-1)[0]
                    controls = {}
                    for group, pre in before.items():
                        post = evaluate_controls(model, groups[group], profiles, corpus, device)
                        correct = pre["correct"]
                        kl = (pre["log_probs"].exp() * (pre["log_probs"] - post["log_probs"])).sum(-1)
                        controls[group] = {
                            "n": len(correct),
                            "pre_correct": int(correct.sum()),
                            "preserved": int(post["correct"][correct].sum()),
                            "mean_kl": float(kl.mean()),
                        }
                collected["edits"].append(
                    {
                        "fact_index": fact_idx,
                        "entity_index": i,
                        "attribute": ATTRIBUTES[attr],
                        "budget": budget,
                        **edit,
                        "alternate_predicts_new": int(alt_probs.argmax()) == new_val,
                        "controls": controls,
                    }
                )
        with torch.no_grad():
            param.copy_(original)
        collected["complete"] = True
        atomic_json(args.output_dir / f"seed{args.seed}_{name}_shared.json", collected)
        print("UFO_EDIT_DONE", name, flush=True)

    meta["complete"] = True
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)
    print("UFO_WIDER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
