"""Experiment 1 Runner: Algorithmic & Relational Grokking (1A Modular Arithmetic + 1B Mini KG).

Measures all three representation quality pillars across 5 seeds:
  1. Grokking speed (t_mem, t_grok_90, t_grok_95, grok_gap, grok_rate, sample efficiency)
  2. Perturbation robustness (embedding noise AURC & drift, latent noise, weight flatness, slot dropout)
  3. Compositional & Far OOD detection (on 1B Mini Knowledge Graph)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kr.grokking import (
    MiniKnowledgeGraphTask,
    ModularArithmeticTask,
    StructuredTokenMLP,
    build_mini_kg_task,
    build_modular_addition_task,
)
from kr.losses import (
    anna_loss,
    factorization_loss,
    drega_ebm_loss,
    drega_pred_loss,
    projection_orthogonality_loss,
)
from kr.metrics import (
    auroc,
    energy_ood_scores,
    fpr_at_95_tpr,
    knn_ood_scores,
    mahalanobis_ood_scores,
    msp_ood_scores,
    representation_diagnostics,
)


@dataclass(frozen=True)
class GrokMethodSpec:
    """Configuration for one Experiment 1 condition."""

    name: str
    drega_variant: str = "none"  # none | pred | ebm
    ebm_normalize: bool = False
    use_anna: bool = False
    lambda_anna: float = 0.0
    lambda_fac: float = 0.0
    lambda_ortho: float = 0.0
    lambda_rel: float = 0.0


GROK_METHODS: tuple[GrokMethodSpec, ...] = (
    GrokMethodSpec(name="A_baseline"),
    GrokMethodSpec(name="B_anna", use_anna=True, lambda_anna=0.1),
    GrokMethodSpec(name="C0_fac_only", lambda_fac=0.2, lambda_ortho=0.05),
    GrokMethodSpec(
        name="C3_drega_pred",
        drega_variant="pred",
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.1,
    ),
    GrokMethodSpec(
        name="C4_drega_ebm",
        drega_variant="ebm",
        ebm_normalize=False,
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.1,
    ),
    GrokMethodSpec(
        name="C4n_drega_ebm_cos",
        drega_variant="ebm",
        ebm_normalize=True,
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.1,
    ),
    GrokMethodSpec(
        name="D_anna_plus_drega_ebm",
        drega_variant="ebm",
        ebm_normalize=False,
        use_anna=True,
        lambda_anna=0.1,
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.1,
    ),
    GrokMethodSpec(
        name="D2_anna_drega_ebm_cos",
        drega_variant="ebm",
        ebm_normalize=True,
        use_anna=True,
        lambda_anna=0.1,
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.1,
    ),
)


def compute_rel_loss_and_score(
    model: StructuredTokenMLP,
    slots: Tensor,
    spec: GrokMethodSpec,
) -> tuple[Tensor, Tensor]:
    if spec.drega_variant == "ebm":
        assert model.ebm_head is not None
        return drega_ebm_loss(model.ebm_head, slots, margin=1.0)
    if spec.drega_variant == "pred":
        assert model.pred_head is not None
        pred = model.pred_head(slots)
        return drega_pred_loss(slots, pred)
    zero = slots.new_tensor(0.0)
    return zero, torch.zeros(slots.shape[0], device=slots.device)


@torch.no_grad()
def evaluate_grok_robustness(
    model: StructuredTokenMLP,
    x_val: Tensor,
    y_val: Tensor,
) -> dict[str, float]:
    """Evaluate embedding noise, latent noise, weight-perturbation flatness, and slot dropout."""
    model.eval()
    base_emb = model.embed_tokens(x_val)
    base_slots = model.encode_from_embeddings(base_emb)
    base_flat = base_slots.reshape(base_slots.shape[0], -1)
    emb_std = base_emb.std().clamp_min(1e-6)
    slot_std = base_slots.std().clamp_min(1e-6)

    gen = torch.Generator(device=x_val.device).manual_seed(77)

    # 1. Input embedding perturbations (scaled relative to embedding std for fair cross-method comparison).
    emb_accs, emb_drifts = [], []
    for rel_sigma in (0.15, 0.30, 0.50):
        noise = rel_sigma * emb_std * torch.randn(base_emb.shape, generator=gen, device=x_val.device)
        slots = model.encode_from_embeddings(base_emb + noise)
        logits = model.classify_slots(slots)
        emb_accs.append((logits.argmax(dim=-1) == y_val).float().mean().item())
        drift = (1.0 - F.cosine_similarity(base_flat, slots.reshape(slots.shape[0], -1), dim=-1)).mean().item()
        emb_drifts.append(drift)

    # 2. Latent perturbations (scaled relative to slot std).
    lat_accs = []
    for rel_sigma in (0.25, 0.50, 1.0):
        noise = rel_sigma * slot_std * torch.randn(base_slots.shape, generator=gen, device=x_val.device)
        logits = model.classify_slots(base_slots + noise)
        lat_accs.append((logits.argmax(dim=-1) == y_val).float().mean().item())

    # 3. Single-slot dropout (1 of 8 slots zeroed).
    slot_drop_accs = []
    for slot_idx in range(model.num_slots):
        dropped = base_slots.clone()
        dropped[:, slot_idx, :] = 0.0
        logits = model.classify_slots(dropped)
        slot_drop_accs.append((logits.argmax(dim=-1) == y_val).float().mean().item())

    # 4. Weight-perturbation flatness (average accuracy across 3 isotropic relative weight noise draws).
    orig_params = [p.data.clone() for p in model.parameters()]
    weight_accs = []
    for rel_sigma in (0.02, 0.04, 0.06):
        for p, orig in zip(model.parameters(), orig_params):
            p_std = orig.std().clamp_min(1e-6)
            p.data.copy_(orig + rel_sigma * p_std * torch.randn(orig.shape, generator=gen, device=orig.device))
        logits, _ = model(x_val)
        weight_accs.append((logits.argmax(dim=-1) == y_val).float().mean().item())
    for p, orig in zip(model.parameters(), orig_params):
        p.data.copy_(orig)

    return {
        "emb_noise_aurc": sum(emb_accs) / len(emb_accs),
        "emb_latent_drift": sum(emb_drifts) / len(emb_drifts),
        "latent_noise_aurc": sum(lat_accs) / len(lat_accs),
        "weight_flatness_aurc": sum(weight_accs) / len(weight_accs),
        "slot_dropout_acc": sum(slot_drop_accs) / len(slot_drop_accs),
    }


def train_grokking_seed(
    vocab_sizes: tuple[int, ...],
    num_classes: int,
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    spec: GrokMethodSpec,
    seed: int,
    max_steps: int,
    weight_decay: float,
    lr: float,
    reg_batch_size: int,
    eval_every: int,
    device: torch.device,
    x_comp_ood: Tensor | None = None,
    x_far_ood: Tensor | None = None,
) -> dict[str, float]:
    """Full-batch grokking training loop with exact step-to-generalization tracking."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = StructuredTokenMLP(
        vocab_sizes=vocab_sizes,
        num_classes=num_classes,
        embed_dim=128,
        hidden_dim=256,
        num_slots=8,
        slot_dim=32,
        drega_variant=spec.drega_variant,
        ebm_normalize=spec.ebm_normalize,
    ).to(device)

    # Keep weight decay consistent on backbone/embeddings; mild wd on auxiliary DREGA heads.
    aux_params, main_params = [], []
    for name, param in model.named_parameters():
        if name.startswith(("ebm_head.", "pred_head.")):
            aux_params.append(param)
        else:
            main_params.append(param)

    param_groups = [{"params": main_params, "weight_decay": weight_decay}]
    if aux_params:
        param_groups.append({"params": aux_params, "weight_decay": 1e-2})

    optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.98))

    x_tr = x_train.to(device)
    y_tr = y_train.to(device)
    x_va = x_val.to(device)
    y_va = y_val.to(device)
    n_train = x_tr.shape[0]

    t_mem = float(max_steps)
    t_grok_90 = float(max_steps)
    t_grok_95 = float(max_steps)
    grokked_95 = 0.0
    best_val_acc = 0.0

    for step in range(1, max_steps + 1):
        model.train()
        logits, slots = model(x_tr)
        loss = F.cross_entropy(logits, y_tr)

        needs_reg = spec.use_anna or spec.lambda_fac > 0.0 or (spec.lambda_rel > 0.0 and spec.drega_variant != "none")
        if needs_reg:
            # Subsample reg_batch_size rows for fast, scale-invariant ANNA/cov/EBM statistics.
            if n_train > reg_batch_size:
                reg_idx = torch.randperm(n_train, device=device)[:reg_batch_size]
                reg_slots = slots[reg_idx]
            else:
                reg_slots = slots

            if spec.use_anna and spec.lambda_anna > 0.0:
                loss = loss + spec.lambda_anna * anna_loss(reg_slots, k_neighbors=4)
            if spec.lambda_fac > 0.0:
                loss = loss + spec.lambda_fac * factorization_loss(reg_slots)
            if spec.lambda_ortho > 0.0 and model.latent.weight is not None:
                loss = loss + spec.lambda_ortho * projection_orthogonality_loss(model.latent.weight)
            if spec.lambda_rel > 0.0 and spec.drega_variant != "none":
                rel_loss, _ = compute_rel_loss_and_score(model, reg_slots, spec)
                loss = loss + spec.lambda_rel * rel_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % eval_every == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                train_acc = (logits.argmax(dim=-1) == y_tr).float().mean().item()
                val_logits, _ = model(x_va)
                val_acc = (val_logits.argmax(dim=-1) == y_va).float().mean().item()

            best_val_acc = max(best_val_acc, val_acc)
            if t_mem == max_steps and train_acc >= 0.99:
                t_mem = float(step)
            if t_grok_90 == max_steps and val_acc >= 0.90:
                t_grok_90 = float(step)
            if grokked_95 == 0.0 and val_acc >= 0.95:
                t_grok_95 = float(step)
                grokked_95 = 1.0

    model.eval()
    with torch.no_grad():
        _, slots_tr = model(x_tr)
        logits_va, slots_va = model(x_va)
        final_val_acc = (logits_va.argmax(dim=-1) == y_va).float().mean().item()
        diag = representation_diagnostics(slots_va)
        robust = evaluate_grok_robustness(model, x_va, y_va)

        metrics: dict[str, float] = {
            "final_val_acc": final_val_acc,
            "best_val_acc": best_val_acc,
            "grok_rate_95": grokked_95,
            "t_mem": t_mem,
            "t_grok_90": t_grok_90,
            "t_grok_95": t_grok_95,
            "grok_gap": max(0.0, t_grok_95 - t_mem),
            **diag,
            **robust,
        }

        if x_comp_ood is not None and x_far_ood is not None:
            x_comp = x_comp_ood.to(device)
            x_far = x_far_ood.to(device)
            logits_comp, slots_comp = model(x_comp)
            logits_far, slots_far = model(x_far)

            scorers = {
                "msp": (msp_ood_scores(logits_va), msp_ood_scores(logits_comp), msp_ood_scores(logits_far)),
                "energy": (energy_ood_scores(logits_va), energy_ood_scores(logits_comp), energy_ood_scores(logits_far)),
                "mahal": (
                    mahalanobis_ood_scores(slots_tr, slots_va),
                    mahalanobis_ood_scores(slots_tr, slots_comp),
                    mahalanobis_ood_scores(slots_tr, slots_far),
                ),
                "knn": (
                    knn_ood_scores(slots_tr, slots_va, k=10),
                    knn_ood_scores(slots_tr, slots_comp, k=10),
                    knn_ood_scores(slots_tr, slots_far, k=10),
                ),
            }
            if spec.drega_variant != "none":
                _, nov_va = compute_rel_loss_and_score(model, slots_va, spec)
                _, nov_comp = compute_rel_loss_and_score(model, slots_comp, spec)
                _, nov_far = compute_rel_loss_and_score(model, slots_far, spec)
                scorers["drega"] = (nov_va, nov_comp, nov_far)

            for s_name, (s_id, s_c, s_f) in scorers.items():
                metrics[f"comp_auroc_{s_name}"] = auroc(s_id, s_c)
                metrics[f"comp_fpr95_{s_name}"] = fpr_at_95_tpr(s_id, s_c)
                metrics[f"far_auroc_{s_name}"] = auroc(s_id, s_f)

    return metrics


def summarize_runs(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = runs[0].keys()
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [r[k] for r in runs]
        summary[k] = {
            "mean": statistics.mean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "median": statistics.median(vals),
        }
    return summary


def print_1a_table(task_name: str, results: dict[str, dict[str, dict[str, float]]]) -> None:
    print(f"\n=== {task_name} ===")
    header = (
        f"{'Method':<22} | {'ValAcc':>6} | {'Grok%':>5} | {'t_mem':>5} | {'t_g95':>6} | {'Gap':>6} | "
        f"{'CKA':>5} | {'EmbN':>5} | {'Drift':>5} | {'LatN':>5} | {'WFlat':>5}"
    )
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        print(
            f"{name:<22} | {s['final_val_acc']['mean']:6.3f} | {s['grok_rate_95']['mean'] * 100:5.0f} | "
            f"{s['t_mem']['median']:5.0f} | {s['t_grok_95']['median']:6.0f} | {s['grok_gap']['median']:6.0f} | "
            f"{s['mean_inter_slot_cka']['mean']:5.3f} | {s['emb_noise_aurc']['mean']:5.3f} | "
            f"{s['emb_latent_drift']['mean']:5.3f} | {s['latent_noise_aurc']['mean']:5.3f} | "
            f"{s['weight_flatness_aurc']['mean']:5.3f}"
        )


def print_1b_table(task_name: str, results: dict[str, dict[str, dict[str, float]]]) -> None:
    print(f"\n=== {task_name} ===")
    header = (
        f"{'Method':<22} | {'ValAcc':>6} | {'Grok%':>5} | {'t_g95':>6} | {'CKA':>5} | "
        f"{'CmpDREGA':>6} {'CmpMSP':>6} {'CmpkNN':>6} | {'FarDREGA':>6} | {'EmbN':>5} {'Drift':>5} {'WFlat':>5}"
    )
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        def fval(k: str) -> str:
            return f"{s[k]['mean']:6.3f}" if k in s else f"{'---':>6}"

        print(
            f"{name:<22} | {s['final_val_acc']['mean']:6.3f} | {s['grok_rate_95']['mean'] * 100:5.0f} | "
            f"{s['t_grok_95']['median']:6.0f} | {s['mean_inter_slot_cka']['mean']:5.3f} | "
            f"{fval('comp_auroc_drega')} {s['comp_auroc_msp']['mean']:6.3f} {s['comp_auroc_knn']['mean']:6.3f} | "
            f"{fval('far_auroc_drega')} | {s['emb_noise_aurc']['mean']:5.3f} {s['emb_latent_drift']['mean']:5.3f} "
            f"{s['weight_flatness_aurc']['mean']:5.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 1 (1A Modular Arithmetic + 1B Mini KG)")
    parser.add_argument("--seeds", type=int, default=5, help="Random seeds per condition")
    parser.add_argument("--steps-1a", type=int, default=5000, help="Max full-batch steps for 1A")
    parser.add_argument("--steps-1b", type=int, default=4000, help="Max full-batch steps for 1B")
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp1_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Experiment 1 on device={device} (seeds={args.seeds}, steps_1a={args.steps_1a}, steps_1b={args.steps_1b})",
        flush=True,
    )
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    all_results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    def save_checkpoint() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": str(device),
            "seeds": args.seeds,
            "steps_1a": args.steps_1a,
            "steps_1b": args.steps_1b,
            "methods": [asdict(m) for m in GROK_METHODS],
            "results": all_results,
        }
        args.output.write_text(json.dumps(payload, indent=2))

    # --- Experiment 1A: Modular Addition (a + b) mod 97 at f=0.35 and f=0.25 ---
    for train_frac in (0.35, 0.25):
        task_name = f"1A_mod97_f{int(round(train_frac * 100)):02d}"
        print(f"\n--- Running {task_name} ---", flush=True)
        task_results: dict[str, dict[str, dict[str, float]]] = {}
        for spec in GROK_METHODS:
            t_m = time.time()
            runs = []
            for seed in range(args.seeds):
                task = build_modular_addition_task(modulus=97, train_frac=train_frac, seed=200 + seed)
                runs.append(
                    train_grokking_seed(
                        vocab_sizes=(task.modulus, task.modulus),
                        num_classes=task.modulus,
                        x_train=task.x_train,
                        y_train=task.y_train,
                        x_val=task.x_val,
                        y_val=task.y_val,
                        spec=spec,
                        seed=seed,
                        max_steps=args.steps_1a,
                        weight_decay=1.0,
                        lr=1e-3,
                        reg_batch_size=512,
                        eval_every=25,
                        device=device,
                    )
                )
            summary = summarize_runs(runs)
            task_results[spec.name] = summary
            all_results[task_name] = task_results
            save_checkpoint()
            print(
                f"  done {spec.name:<22} ({time.time() - t_m:5.1f}s) | "
                f"val={summary['final_val_acc']['mean']:.3f} grok%={summary['grok_rate_95']['mean'] * 100:3.0f} "
                f"t_g95={summary['t_grok_95']['median']:5.0f} cka={summary['mean_inter_slot_cka']['mean']:.3f} "
                f"embN={summary['emb_noise_aurc']['mean']:.3f} wFlat={summary['weight_flatness_aurc']['mean']:.3f}",
                flush=True,
            )
        print_1a_table(task_name, task_results)

    # --- Experiment 1B: Mini Knowledge Graph (Compositional Grokking + Novelty) ---
    task_name = "1B_mini_kg_f45"
    print(f"\n--- Running {task_name} ---", flush=True)
    kg_results: dict[str, dict[str, dict[str, float]]] = {}
    for spec in GROK_METHODS:
        t_m = time.time()
        runs = []
        for seed in range(args.seeds):
            kg = build_mini_kg_task(num_types=6, entities_per_type=10, num_relations=4, train_frac=0.45, seed=300 + seed)
            runs.append(
                train_grokking_seed(
                    vocab_sizes=(kg.num_entities, kg.num_relations, kg.num_entities),
                    num_classes=kg.num_classes,
                    x_train=kg.x_train,
                    y_train=kg.y_train,
                    x_val=kg.x_val,
                    y_val=kg.y_val,
                    spec=spec,
                    seed=seed,
                    max_steps=args.steps_1b,
                    weight_decay=0.5,
                    lr=2e-3,
                    reg_batch_size=512,
                    eval_every=25,
                    device=device,
                    x_comp_ood=kg.x_comp_ood,
                    x_far_ood=kg.x_far_ood,
                )
            )
        summary = summarize_runs(runs)
        kg_results[spec.name] = summary
        all_results[task_name] = kg_results
        save_checkpoint()
        cmp_drega = summary.get("comp_auroc_drega", {}).get("mean", float("nan"))
        far_drega = summary.get("far_auroc_drega", {}).get("mean", float("nan"))
        print(
            f"  done {spec.name:<22} ({time.time() - t_m:5.1f}s) | "
            f"val={summary['final_val_acc']['mean']:.3f} grok%={summary['grok_rate_95']['mean'] * 100:3.0f} "
            f"t_g95={summary['t_grok_95']['median']:5.0f} cmpDREGA={cmp_drega:.3f} farDREGA={far_drega:.3f} "
            f"cmpkNN={summary['comp_auroc_knn']['mean']:.3f} embN={summary['emb_noise_aurc']['mean']:.3f}",
            flush=True,
        )
    print_1b_table(task_name, kg_results)

    print(f"\nFinished Experiment 1 in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
