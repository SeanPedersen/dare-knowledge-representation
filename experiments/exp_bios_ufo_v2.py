"""BioS on-path slot-memory comparison (v2).

Fixes the two defects identified in ``results/exp_bios_ufo_analysis.md``:

1. DREGA taps were computed off the inference path, so a slot could not carry an answer.
   ``onpath_*`` arms route the answer through slot values behind a content router.
2. Every edit targeted a matrix shared by all tokens of all sequences, so leakage was
   structural. ``onpath_*`` arms additionally expose a keyed target,
   ``memory.proj_w.<slot>``, scoped to the facts that route to that slot.

Also adds an interference objective (``slot_interference_loss``), sparse top-1 routing
with load balancing, a repaired direct arm (partition-then-mix, layer 3, low weight) and
readout-geometry instrumentation (overlap, effective rank, routing collisions).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_bios_editing import (  # noqa: E402
    atomic_json,
    control_groups,
    evaluate_controls,
    predict,
)
from kr.bios_arms import (  # noqa: E402
    ALL_ARMS,
    ARM_NAMES,
    MEMORY_ARMS,
    SHARED_TARGET,
    arm_auxiliary,
    arm_slot_route,
    arm_targets,
    build_arm,
    readout_feature,
    readout_position_index,
    slot_target_name,
)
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


def amp_dtype(device) -> torch.dtype:
    """Native bf16 on Ampere+ (L4/A100), fp16 on Turing (T4) to avoid emulated bf16."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def build_shared_backbone(corpus, dim: int, layers: int, heads: int, seed: int, device) -> dict:
    """One vanilla initialization shared by every arm, so arms differ only by their modules."""
    from exp_bios_editing import init_model

    torch.manual_seed(seed)
    reference = init_model(corpus, dim, layers, heads, False)
    backbone = {key: value.clone() for key, value in reference.state_dict().items()}
    del reference
    return backbone


def train_arm(model, name: str, data, corpus, args, device):
    """Identical optimizer, schedule and primary objective for every arm."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=3e-5)
    generator = torch.Generator(device=device).manual_seed(args.seed + 7819)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    diagnostics = {}
    sampling = hashlib.sha256()
    aux_stats = {}
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    torch.backends.cuda.matmul.allow_tf32 = True

    for step in range(1, args.steps + 1):
        rows = torch.randint(0, len(data), (args.batch_size,), generator=generator, device=device)
        if step in (1, args.steps):
            sampling.update(rows.cpu().numpy().tobytes())
        batch = data[rows]
        inp, tgt = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits, out, hidden = model(inp, inp != corpus.pad_id)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=corpus.pad_id)
        ramp = min(1.0, step / 200)
        aux, aux_stats = arm_auxiliary(name, model, out, hidden, inp, tgt, corpus, ramp)
        loss = ce.float() + aux

        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite primary loss")
        if name != "vanilla" and step in (1, args.steps):
            target = model.blocks[2].mlp[2].weight
            lm_grad = torch.autograd.grad(ce.float(), target, retain_graph=True)[0]
            aux_grad = (
                torch.autograd.grad(aux, target, retain_graph=True, allow_unused=True)[0]
                if aux.requires_grad
                else None
            )
            diagnostics[str(step)] = {
                "aux_grad_norm": float(aux_grad.norm()) if aux_grad is not None else 0.0,
                "lm_grad_norm": float(lm_grad.norm()),
                "aux_loss": float(aux.detach()),
                "loss": float(loss.detach()),
            }
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step % 400 == 0 or step == args.steps:
            print("TRAIN", name, step, "ce", round(float(ce.detach()), 4), flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return elapsed, diagnostics, sampling.hexdigest(), aux_stats


@torch.no_grad()
def forward_probes(model, prefixes, corpus, device):
    """Auxiliary activations and hidden states for a batch of probe prefixes."""
    ids, _ = batch_prefixes(prefixes, corpus.pad_id, device)
    _, aux, hidden = model(ids, ids != corpus.pad_id)
    return aux, hidden, ids


@torch.no_grad()
def probe_routes(model, name, prefixes, corpus, device):
    """Slot selected for each probe, or ``None`` for arms without a keyed memory."""
    if name not in MEMORY_ARMS:
        return None
    aux, _, _ = forward_probes(model, prefixes, corpus, device)
    route = arm_slot_route(name, aux)
    return [int(index) for index in route]


@torch.no_grad()
def probe_features(model, name, prefixes, corpus, device):
    """Readout feature per probe: the gated slot value, or the residual at readout."""
    aux, hidden, ids = forward_probes(model, prefixes, corpus, device)
    positions = readout_position_index(ids, corpus)
    return readout_feature(name, aux, hidden, positions).float()


def mean_absolute_overlap(features: torch.Tensor) -> float:
    """Mean |cosine| between different probes: the interference quantity edits leak through."""
    normalized = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    gram = normalized @ normalized.T
    count = gram.shape[0]
    if count < 2:
        return 0.0
    off_diagonal = ~torch.eye(count, dtype=torch.bool, device=gram.device)
    return float(gram[off_diagonal].abs().mean())


def routing_summary(canonical, alternate=None) -> dict:
    if canonical is None:
        return {}
    total = len(canonical)
    occupied = sorted(set(canonical))
    agreement = None
    if alternate is not None:
        agreement = sum(a == b for a, b in zip(canonical, alternate)) / max(1, total)
    return {
        "slots_used": len(occupied),
        "slot_occupancy": {str(slot): canonical.count(slot) for slot in occupied},
        "collision_rate": 1.0 - len(occupied) / max(1, total),
        "route_agreement_canonical_vs_alternate": agreement,
    }


def geometry(models, entries, profiles, corpus, device) -> dict:
    """Readout geometry per arm over the full probe set, canonical and alternate form."""
    report = {}
    canonical = entries[0::2]
    alternate = entries[1::2]
    canonical_labels = torch.tensor([profiles[i].values[a] for i, a, _ in canonical], device=device)
    for name, model in models.items():
        model.eval()
        canonical_prefixes = [question_prefix(profiles[i], a, corpus.vocab, v) for i, a, v in canonical]
        alternate_prefixes = [question_prefix(profiles[i], a, corpus.vocab, v) for i, a, v in alternate]
        aux, hidden, ids = forward_probes(model, canonical_prefixes, corpus, device)
        positions = readout_position_index(ids, corpus)
        features = readout_feature(name, aux, hidden, positions).float()
        canonical_routes = [int(index) for index in arm_slot_route(name, aux)] if name in MEMORY_ARMS else None
        alternate_routes = probe_routes(model, name, alternate_prefixes, corpus, device)
        extra = {}
        if name in MEMORY_ARMS:
            memory = aux["memory"]
            rows = torch.arange(ids.shape[0], device=device)
            residual_norm = hidden[-1][rows, positions].float().norm(dim=-1).clamp_min(1e-6)
            delta_norm = memory.delta.float().norm(dim=-1)
            mem_logits = model.memory_answer_logits(memory)
            extra = {
                "memory_only_canonical_accuracy": float(mem_logits.argmax(dim=-1).eq(canonical_labels).float().mean()),
                "delta_to_residual_norm_ratio": float((delta_norm / residual_norm).mean()),
            }
        report[name] = {
            "effective_rank": effective_rank(features),
            "mean_absolute_overlap": mean_absolute_overlap(features),
            **routing_summary(canonical_routes, alternate_routes),
            **extra,
        }
    return report


def resolve_edit_facts(models, profiles, chosen, corpus, device) -> dict:
    """Slot each edited fact routes to, per arm, in both question forms."""
    resolution = {}
    for name, model in models.items():
        if name not in MEMORY_ARMS:
            continue
        model.eval()
        entries = {}
        for i, attribute, _ in chosen:
            canonical = question_prefix(profiles[i], attribute, corpus.vocab, 0)
            alternate = question_prefix(profiles[i], attribute, corpus.vocab, 1)
            entries[(i, attribute)] = {
                "slot": probe_routes(model, name, [canonical], corpus, device)[0],
                "alternate_slot": probe_routes(model, name, [alternate], corpus, device)[0],
            }
        resolution[name] = entries
    return resolution


def run_edits(models, name, target, chosen, routes, profiles, corpus, args, device) -> dict:
    """Sweep update caps for one arm and one edit regime on the shared fact set."""
    model = models[name]
    model.eval()
    collected = {"seed": args.seed, "method": name, "target": target, "edits": []}
    parameters = dict(model.named_parameters())
    editable = (
        [SHARED_TARGET]
        if target == "shared"
        else [slot_target_name(slot, model.memory_layer) for slot in range(model.memory.num_slots)]
    )
    baseline = {key: parameters[key].detach().clone() for key in editable}

    def restore() -> None:
        """Undo every prior edit, including ones made to other facts' slots."""
        with torch.no_grad():
            for key, value in baseline.items():
                parameters[key].copy_(value)

    for fact_index, (i, attribute, new_value) in enumerate(chosen):
        profile = profiles[i]
        slot = routes[name][(i, attribute)]["slot"] if target == "slot" else None
        parameter_name = SHARED_TARGET if target == "shared" else slot_target_name(slot, model.memory_layer)
        parameter = parameters[parameter_name]
        restore()
        if not torch.equal(parameter, baseline[parameter_name]):
            raise RuntimeError("Fact control baseline reset failed")

        prefix = question_prefix(profile, attribute, corpus.vocab)
        alternate = question_prefix(profile, attribute, corpus.vocab, 1)
        groups = control_groups(i, attribute, new_value, profiles, args.test_indices)
        before = {group: evaluate_controls(model, rows, profiles, corpus, device) for group, rows in groups.items() if rows}

        active_budgets = args.budgets if target == "shared" else args.slot_budgets
        active_step_size = args.edit_step_size if target == "shared" else args.slot_edit_step_size
        for budget in map(float, active_budgets.split(",")):
            restore()
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            edit = edit_weight(
                model, parameter_name, prefix, new_value, corpus.pad_id, device, budget, active_step_size, args.edit_steps
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            edit["edit_seconds"] = time.perf_counter() - started
            if edit["weight_delta_norm"] > budget + 1e-5:
                raise RuntimeError("Update cap exceeded")
            with torch.no_grad():
                alt = answer_logits(model, [alternate], corpus.pad_id, device).softmax(-1)[0]
                controls = {}
                for group, pre in before.items():
                    post = evaluate_controls(model, groups[group], profiles, corpus, device)
                    correct = pre["correct"]
                    divergence = (pre["log_probs"].exp() * (pre["log_probs"] - post["log_probs"])).sum(-1)
                    controls[group] = {
                        "n": len(correct),
                        "pre_correct": int(correct.sum()),
                        "preserved": int(post["correct"][correct].sum()),
                        "mean_kl": float(divergence.mean()),
                    }
            collected["edits"].append(
                {
                    "fact_index": fact_index,
                    "entity_index": i,
                    "attribute": ATTRIBUTES[attribute],
                    "parameter": parameter_name,
                    "slot": routes[name][(i, attribute)]["slot"] if target == "slot" else None,
                    "slot_agreement": (
                        routes[name][(i, attribute)]["slot"] == routes[name][(i, attribute)]["alternate_slot"]
                        if target == "slot"
                        else None
                    ),                    "budget": budget,
                    **edit,
                    "alternate_predicts_new": int(alt.argmax()) == new_value,
                    "controls": controls,
                }
            )
        atomic_json(args.output_dir / f"seed{args.seed}_{name}_{target}.json", collected)
        print("EDIT", args.seed, name, target, fact_index, flush=True)

    restore()
    collected["complete"] = True
    atomic_json(args.output_dir / f"seed{args.seed}_{name}_{target}.json", collected)
    return collected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--max-edits", type=int, default=64)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--edit-step-size", type=float, default=0.2)
    parser.add_argument("--slot-edit-step-size", type=float, default=0.5)
    parser.add_argument("--budgets", default="0.1,0.3,0.5,0.7,1.0")
    parser.add_argument("--slot-budgets", default="1.0,2.0,3.0,5.0,8.0")
    parser.add_argument("--min-accuracy", type=float, default=0.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--arms",
        default=",".join(ARM_NAMES),
        help="Comma-separated subset of arms, e.g. the attribution controls.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/slotmem"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints/slotmem"))
    args = parser.parse_args()
    selected = tuple(name.strip() for name in args.arms.split(",") if name.strip())
    unknown = [name for name in selected if name not in ALL_ARMS]
    if not selected or unknown:
        raise SystemExit(f"Unknown arms {unknown}; choose from {ALL_ARMS}")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    assert torch.cuda.is_available() and any(name in torch.cuda.get_device_name() for name in ("L4", "T4"))

    corpus = build_factual_lm_corpus()
    profiles = profiles_from_corpus(corpus)
    perm = torch.randperm(320, generator=torch.Generator().manual_seed(2026)).tolist()
    test_indices = perm[160:]
    args.test_indices = test_indices
    data = torch.cat((corpus.train_ids, alternate_training_ids(corpus, profiles, perm[:160]))).to(device)

    backbone = build_shared_backbone(corpus, args.dim, 4, 8, args.seed, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "dropout": 0.0,
        "budgets": args.budgets,
        "slot_budgets": args.slot_budgets,
        "edit_step_size": args.edit_step_size,
        "slot_edit_step_size": args.slot_edit_step_size,
        "max_edits": args.max_edits,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype(device)),
        "edit_steps": args.edit_steps,
        "arms": list(selected),
        "shared_target": SHARED_TARGET,
        "slot_target": "blocks.3.mlp.up_w.<slot> at the canonically routed slot",
        "memory_route_key": "token-wise LayerNorm(h_t) inside blocks[3].mlp (strictly causal)",
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__).resolve(),
                ROOT / "src/kr/bios_arms.py",
                ROOT / "src/kr/slot_routing.py",
                ROOT / "src/kr/bios_editing.py",
                ROOT / "src/kr/lm.py",
                ROOT / "src/kr/losses.py",
                ROOT / "src/kr/modules.py",
            )
        },
        "methods": {},
    }

    models = {}
    fingerprint = None
    for name in selected:
        model = build_arm(name, corpus, args.dim, 4, 8, backbone, device)
        elapsed, diagnostics, local_fingerprint, aux_stats = train_arm(model, name, data, corpus, args, device)
        if fingerprint is not None and local_fingerprint != fingerprint:
            raise RuntimeError("Sampling order mismatch")
        fingerprint = local_fingerprint
        model.eval()
        models[name] = model
        torch.save(
            {"model": model.state_dict(), "arm": name, "seed": args.seed},
            args.checkpoint_dir / f"{name}_{args.seed}.pt",
        )
        meta["methods"][name] = {
            "train_seconds": elapsed,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "diagnostics": diagnostics,
            "sampling_sha256_first_last": local_fingerprint,
            "aux_stats": aux_stats,
        }
        atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    if args.smoke:
        validate_smoke(models, corpus, profiles, data, args, device, meta)
        return

    entries = [(i, attribute, variant) for i in test_indices for attribute in range(5) for variant in (0, 1)]
    labels = [profiles[i].values[attribute] for i, attribute, _ in entries]
    predictions = {name: predict(model, entries, profiles, corpus, device) for name, model in models.items()}
    for name, prediction in predictions.items():
        meta["methods"][name].update(
            {
                "known_both_forms": sum(
                    prediction[j] == labels[j] and prediction[j + 1] == labels[j + 1] for j in range(0, len(entries), 2)
                ),
                "canonical_accuracy": sum(prediction[j] == labels[j] for j in range(0, len(entries), 2)) / 800,
                "heldout_accuracy": sum(prediction[j] == labels[j] for j in range(1, len(entries), 2)) / 800,
            }
        )

    meta["geometry"] = geometry(models, entries, profiles, corpus, device)
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)
    if args.min_accuracy > 0:
        for name in selected:
            acc = meta["methods"][name]["canonical_accuracy"]
            if acc < args.min_accuracy:
                raise RuntimeError(
                    f"Quality gate failed before edits for {name} seed {args.seed}: {acc:.4f} < {args.min_accuracy}"
                )

    eligible = []
    for j in range(0, len(entries), 2):
        i, attribute, _ = entries[j]
        if all(predictions[name][j] == labels[j] and predictions[name][j + 1] == labels[j + 1] for name in selected):
            choices = [
                profiles[k]
                for k in test_indices
                if k != i and k % 8 == i % 8 and profiles[k].values[attribute] != profiles[i].values[attribute]
            ]
            if choices:
                eligible.append((i, attribute, choices[0].values[attribute]))
    meta["eligible_common"] = len(eligible)
    meta["candidate_facts"] = 800
    if not eligible:
        raise RuntimeError("No common known facts")

    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
    chosen = [eligible[index] for index in order[: args.max_edits]]
    meta["selected_facts"] = len(chosen)
    routes = resolve_edit_facts(models, profiles, chosen, corpus, device)
    if routes:
        meta["edited_fact_routing"] = {
            name: {
                "slot_collision_rate": 1.0 - len({value["slot"] for value in entries_.values()}) / max(1, len(entries_)),
                "canonical_alternate_agreement": sum(
                    value["slot"] == value["alternate_slot"] for value in entries_.values()
                ) / max(1, len(entries_)),
            }
            for name, entries_ in routes.items()
        }
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    for name in selected:
        for target in arm_targets(name):
            run_edits(models, name, target, chosen, routes, profiles, corpus, args, device)

    meta["complete"] = True
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)
    print("SEED_COMPLETE", args.seed, flush=True)


def validate_smoke(models, corpus, profiles, data, args, device, meta):
    """Full-size behavioral checks, including the keyed target and the memory objective."""
    for name in ("side_drega", "direct_fixed"):
        assert meta["methods"][name]["diagnostics"][str(args.steps)]["aux_grad_norm"] > 0, name

    question_form = alternate_training_ids(corpus, profiles, args.test_indices[:8]).to(device)
    probes = [question_prefix(profiles[args.test_indices[0]], attribute, corpus.vocab) for attribute in range(5)]

    for name, model in models.items():
        saved = torch.load(args.checkpoint_dir / f"{name}_{args.seed}.pt", map_location=device, weights_only=True)
        assert all(torch.equal(value, saved["model"][key]) for key, value in model.state_dict().items())
        model.eval()

        with torch.no_grad():
            aux, hidden, ids = forward_probes(model, probes, corpus, device)
            feature = readout_feature(name, aux, hidden, readout_position_index(ids, corpus))
            assert torch.isfinite(feature).all() and float(feature.abs().sum()) > 0, name
            route = arm_slot_route(name, aux)

        if name in MEMORY_ARMS:
            memory = aux["memory"]
            assert int(route.min()) >= 0 and int(route.max()) < model.memory.num_slots
            assert torch.allclose(memory.gate.sum(-1), torch.ones_like(memory.gate.sum(-1)), atol=1e-3)
            assert float(memory.delta.abs().sum()) > 0, "memory residual delta is dead"
            if model.memory.hard:
                assert torch.equal(memory.gate.argmax(-1), route)
            inp, tgt = question_form[:, :-1], question_form[:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"):
                qa_logits, qa_aux, _ = model(inp, inp != corpus.pad_id)
                ce = F.cross_entropy(qa_logits.reshape(-1, qa_logits.shape[-1]), tgt.reshape(-1), ignore_index=corpus.pad_id)
            assert bool(torch.isfinite(ce)) and float(ce.detach()) > 0
            up_grad = torch.autograd.grad(ce, list(model.memory.up_w), retain_graph=True)
            assert sum(float(g.norm()) for g in up_grad) > 0, "slot memory up_w gets no LM gradient"
            backbone_grad = torch.autograd.grad(ce, model.blocks[2].mlp[2].weight)[0]
            assert float(backbone_grad.norm()) > 0, "LM objective misses the backbone"

            # Causal non-leakage check: corrupting tokens strictly after the readout colon
            # must leave memory values, gate, delta and readout logits bit-for-bit identical.
            with torch.no_grad():
                positions = readout_position_index(inp, corpus)
                corrupted = inp.clone()
                steps = torch.arange(inp.shape[1], device=device).unsqueeze(0)
                future = steps > positions.unsqueeze(1)
                corrupted = torch.where(future & (inp != corpus.pad_id), torch.full_like(inp, corpus.vocab["."]), corrupted)
                orig_logits_fp32, orig_aux_fp32, _ = model(inp, inp != corpus.pad_id)
                corr_logits_fp32, corr_aux_fp32, _ = model(corrupted, corrupted != corpus.pad_id)
                rows = torch.arange(inp.shape[0], device=device)
                assert torch.equal(orig_aux_fp32["memory"].route, corr_aux_fp32["memory"].route), "causal leak in route"
                assert torch.allclose(orig_aux_fp32["memory"].delta, corr_aux_fp32["memory"].delta, atol=1e-6), "causal leak in delta"
                assert torch.allclose(
                    orig_logits_fp32[rows, positions], corr_logits_fp32[rows, positions], atol=1e-6
                ), "causal leak in readout logits"

        parameter = dict(model.named_parameters())[SHARED_TARGET]
        original = parameter.detach().clone()
        control = question_prefix(profiles[args.test_indices[3]], 1, corpus.vocab)
        with torch.no_grad():
            baseline = answer_logits(model, [control], corpus.pad_id, device).clone()
        for fact in args.test_indices[:2]:
            with torch.no_grad():
                parameter.copy_(original)
            with torch.no_grad():
                assert torch.equal(answer_logits(model, [control], corpus.pad_id, device), baseline)
            for budget in (0.1, 0.3):
                with torch.no_grad():
                    parameter.copy_(original)
                change = edit_weight(
                    model, SHARED_TARGET, question_prefix(profiles[fact], 0, corpus.vocab),
                    profiles[args.test_indices[2]].values[0], corpus.pad_id, device, budget, 0.2, 2,
                )
                assert change["weight_delta_norm"] <= budget + 1e-5
        with torch.no_grad():
            parameter.copy_(original)

        if name in MEMORY_ARMS:
            target_name = slot_target_name(int(route[0]), model.memory_layer)
            slot_parameter = dict(model.named_parameters())[target_name]
            slot_original = slot_parameter.detach().clone()
            change = edit_weight(
                model, target_name, probes[0], profiles[args.test_indices[2]].values[0],
                corpus.pad_id, device, 0.3, 0.2, 2,
            )
            assert change["weight_delta_norm"] <= 0.3 + 1e-5
            with torch.no_grad():
                slot_parameter.copy_(slot_original)
            assert torch.equal(slot_parameter, slot_original)

    meta["smoke"] = {
        "full_size": args.dim == 512,
        "matched_backbone": True,
        "matched_sampling": True,
        "checkpoint_reload": True,
        "independent_edit_reset": True,
        "norm_caps": True,
        "keyed_target_reset": True,
        "memory_path_alive": True,
        "memory_answer_objective": True,
        "causal_non_leakage": True,
    }
    atomic_json(args.output_dir / "smoke.json", meta)
    print("SMOKE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
