"""Experiment 0 runner: Synthetic Collapse & Geometry Regime Check (0A Clustered & 0B Grid).

Compares Baseline, ANNA, DREGA-Group (InfoNCE & VICReg, stop-grad & end-to-end),
DREGA-Pred, DREGA-EBM, and ANNA + DREGA-Group across multiple seeds.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

# Ensure local src/ works both locally and when uploaded to Colab /content.
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kr.datasets import (
    SyntheticBenchmark,
    build_clustered_clique_benchmark,
    build_many_to_many_grid_benchmark,
)
from kr.losses import (
    anna_loss,
    factorization_loss,
    drega_ebm_loss,
    drega_group_loss,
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
from kr.modules import StructuredMLPClassifier


@dataclass(frozen=True)
class MethodSpec:
    """Declarative specification for one experimental condition."""

    name: str
    drega_variant: str = "none"  # none | group | pred | ebm
    anti_collapse: str = "infonce"  # infonce | vicreg (for group)
    stop_grad_rel: bool = False  # detach Z before relational head
    use_anna: bool = False
    lambda_anna: float = 0.2
    lambda_fac: float = 0.0
    lambda_ortho: float = 0.0
    lambda_rel: float = 0.0


DEFAULT_METHODS: tuple[MethodSpec, ...] = (
    MethodSpec(name="A_baseline"),
    MethodSpec(name="B_anna", use_anna=True, lambda_anna=0.2),
    MethodSpec(
        name="C1_drega_group_infonce_e2e",
        drega_variant="group",
        anti_collapse="infonce",
        stop_grad_rel=False,
        lambda_fac=0.5,
        lambda_ortho=0.1,
        lambda_rel=0.2,
    ),
    MethodSpec(
        name="C1s_drega_group_infonce_sg",
        drega_variant="group",
        anti_collapse="infonce",
        stop_grad_rel=True,
        lambda_fac=0.5,
        lambda_ortho=0.1,
        lambda_rel=0.5,
    ),
    MethodSpec(
        name="C2_drega_group_vicreg_e2e",
        drega_variant="group",
        anti_collapse="vicreg",
        stop_grad_rel=False,
        lambda_fac=0.5,
        lambda_ortho=0.1,
        lambda_rel=0.2,
    ),
    MethodSpec(
        name="C3_drega_pred",
        drega_variant="pred",
        stop_grad_rel=False,
        lambda_fac=0.5,
        lambda_ortho=0.1,
        lambda_rel=0.2,
    ),
    MethodSpec(
        name="C4_drega_ebm",
        drega_variant="ebm",
        stop_grad_rel=False,
        lambda_fac=0.5,
        lambda_ortho=0.1,
        lambda_rel=0.2,
    ),
    MethodSpec(
        name="D_anna_plus_drega_group",
        drega_variant="group",
        anti_collapse="infonce",
        stop_grad_rel=False,
        use_anna=True,
        lambda_anna=0.1,
        lambda_fac=0.5,
        lambda_ortho=0.1,
        lambda_rel=0.2,
    ),
)


def compute_relational_loss_and_score(
    model: StructuredMLPClassifier,
    slots: Tensor,
    spec: MethodSpec,
) -> tuple[Tensor, Tensor]:
    """Compute relational loss and per-sample intrinsic novelty score."""
    rel_input = slots.detach() if spec.stop_grad_rel else slots
    if spec.drega_variant == "group":
        assert model.group_head is not None
        grouped = model.group_head(rel_input)
        return drega_group_loss(grouped, anti_collapse=spec.anti_collapse)
    if spec.drega_variant == "pred":
        assert model.pred_head is not None
        predicted = model.pred_head(rel_input)
        return drega_pred_loss(slots, predicted)
    if spec.drega_variant == "ebm":
        assert model.ebm_head is not None
        return drega_ebm_loss(model.ebm_head, rel_input)
    zero = slots.new_tensor(0.0)
    return zero, torch.zeros(slots.shape[0], device=slots.device)


@torch.no_grad()
def evaluate_perturbation_robustness(
    model: StructuredMLPClassifier,
    x_val: Tensor,
    y_val: Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Measure accuracy and latent drift under input noise, latent noise, and slot dropout."""
    model.eval()
    base_logits, base_slots = model(x_val)
    base_flat = base_slots.reshape(base_slots.shape[0], -1)

    input_accs, input_drifts = [], []
    for sigma in (0.1, 0.25, 0.5):
        noisy_x = x_val + sigma * torch.randn_like(x_val)
        logits, slots = model(noisy_x)
        input_accs.append((logits.argmax(dim=-1) == y_val).float().mean().item())
        drift = (1.0 - F.cosine_similarity(base_flat, slots.reshape(slots.shape[0], -1), dim=-1)).mean().item()
        input_drifts.append(drift)

    latent_accs = []
    for sigma in (0.25, 0.5, 1.0):
        noisy_slots = base_slots + sigma * torch.randn_like(base_slots)
        logits = model.classify_slots(noisy_slots)
        latent_accs.append((logits.argmax(dim=-1) == y_val).float().mean().item())

    # Single-slot dropout: average accuracy when zeroing each slot one at a time.
    slot_drop_accs = []
    for slot_idx in range(model.num_slots):
        dropped = base_slots.clone()
        dropped[:, slot_idx, :] = 0.0
        logits = model.classify_slots(dropped)
        slot_drop_accs.append((logits.argmax(dim=-1) == y_val).float().mean().item())

    return {
        "input_noise_aurc": sum(input_accs) / len(input_accs),
        "input_latent_drift": sum(input_drifts) / len(input_drifts),
        "latent_noise_aurc": sum(latent_accs) / len(latent_accs),
        "slot_dropout_acc": sum(slot_drop_accs) / len(slot_drop_accs),
    }


def train_and_evaluate(
    benchmark: SyntheticBenchmark,
    spec: MethodSpec,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Train one condition on one synthetic benchmark seed and return all metrics."""
    torch.manual_seed(seed)
    model = StructuredMLPClassifier(
        input_dim=benchmark.input_dim,
        num_classes=benchmark.num_classes,
        hidden_dim=128,
        num_slots=4,
        slot_dim=16,
        drega_variant=spec.drega_variant,
        group_dim=16,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    x_train = benchmark.x_train.to(device)
    y_train = benchmark.y_train.to(device)
    x_id = benchmark.x_id_val.to(device)
    y_id = benchmark.y_id_val.to(device)
    x_comp = benchmark.x_comp_ood.to(device)
    x_far = benchmark.x_far_ood.to(device)

    num_train = x_train.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(num_train, device=device)
        for start in range(0, num_train, batch_size):
            idx = perm[start : start + batch_size]
            logits, slots = model(x_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])

            if spec.use_anna:
                loss = loss + spec.lambda_anna * anna_loss(slots, k_neighbors=4)
            if spec.lambda_fac > 0.0:
                loss = loss + spec.lambda_fac * factorization_loss(slots)
            if spec.lambda_ortho > 0.0 and model.latent.weight is not None:
                loss = loss + spec.lambda_ortho * projection_orthogonality_loss(model.latent.weight)
            if spec.lambda_rel > 0.0 and spec.drega_variant != "none":
                rel_loss, _ = compute_relational_loss_and_score(model, slots, spec)
                loss = loss + spec.lambda_rel * rel_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        _, slots_train = model(x_train)
        logits_id, slots_id = model(x_id)
        logits_comp, slots_comp = model(x_comp)
        logits_far, slots_far = model(x_far)

        id_acc = (logits_id.argmax(dim=-1) == y_id).float().mean().item()
        diag = representation_diagnostics(slots_id)

        # Standard & representation-level OOD baselines.
        scores = {
            "msp": (msp_ood_scores(logits_id), msp_ood_scores(logits_comp), msp_ood_scores(logits_far)),
            "energy": (energy_ood_scores(logits_id), energy_ood_scores(logits_comp), energy_ood_scores(logits_far)),
            "mahal": (
                mahalanobis_ood_scores(slots_train, slots_id),
                mahalanobis_ood_scores(slots_train, slots_comp),
                mahalanobis_ood_scores(slots_train, slots_far),
            ),
            "knn": (
                knn_ood_scores(slots_train, slots_id),
                knn_ood_scores(slots_train, slots_comp),
                knn_ood_scores(slots_train, slots_far),
            ),
        }

        if spec.drega_variant != "none":
            _, nov_id = compute_relational_loss_and_score(model, slots_id, spec)
            _, nov_comp = compute_relational_loss_and_score(model, slots_comp, spec)
            _, nov_far = compute_relational_loss_and_score(model, slots_far, spec)
            scores["drega"] = (nov_id, nov_comp, nov_far)

        metrics: dict[str, float] = {"id_acc": id_acc, **diag}
        for scorer_name, (s_id, s_comp, s_far) in scores.items():
            metrics[f"comp_auroc_{scorer_name}"] = auroc(s_id, s_comp)
            metrics[f"comp_fpr95_{scorer_name}"] = fpr_at_95_tpr(s_id, s_comp)
            metrics[f"far_auroc_{scorer_name}"] = auroc(s_id, s_far)

        robust = evaluate_perturbation_robustness(model, x_id, y_id, device)
        metrics.update(robust)

    return metrics


def summarize_runs(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate multi-seed metrics into mean and std."""
    keys = runs[0].keys()
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        values = [run[key] for run in runs]
        summary[key] = {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    return summary


def print_regime_table(regime_name: str, results: dict[str, dict[str, dict[str, float]]]) -> None:
    """Print a compact summary table comparing all methods on one regime."""
    print(f"\n=== {regime_name} ===")
    header = (
        f"{'Method':<26} | {'ID Acc':>6} | {'eRank':>5} | {'CKA':>5} | "
        f"{'Comp DREGA':>8} | {'Comp Mah':>8} | {'Comp kNN':>8} | {'Far DREGA':>7} | "
        f"{'InNoise':>7} | {'SlotDrp':>7}"
    )
    print(header)
    print("-" * len(header))
    for method_name, stats in results.items():
        drega_comp = stats.get("comp_auroc_drega", {}).get("mean", float("nan"))
        drega_far = stats.get("far_auroc_drega", {}).get("mean", float("nan"))
        drega_comp_str = f"{drega_comp:8.4f}" if drega_comp == drega_comp else f"{'---':>8}"
        drega_far_str = f"{drega_far:7.4f}" if drega_far == drega_far else f"{'---':>7}"
        print(
            f"{method_name:<26} | "
            f"{stats['id_acc']['mean']:6.3f} | "
            f"{stats['mean_slot_erank']['mean']:5.2f} | "
            f"{stats['mean_inter_slot_cka']['mean']:5.3f} | "
            f"{drega_comp_str} | "
            f"{stats['comp_auroc_mahal']['mean']:8.4f} | "
            f"{stats['comp_auroc_knn']['mean']:8.4f} | "
            f"{drega_far_str} | "
            f"{stats['input_noise_aurc']['mean']:7.3f} | "
            f"{stats['slot_dropout_acc']['mean']:7.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 0 (Synthetic Regimes 0A & 0B)")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds per condition")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs per run")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--output", type=Path, default=Path("results/exp0_results.json"), help="JSON output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 0 on device={device} (seeds={args.seeds}, epochs={args.epochs})")

    builders = (
        ("0A_clustered_cliques", build_clustered_clique_benchmark),
        ("0B_many_to_many_grid", build_many_to_many_grid_benchmark),
    )

    all_results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for regime_name, builder in builders:
        regime_summary: dict[str, dict[str, dict[str, float]]] = {}
        for spec in DEFAULT_METHODS:
            seed_runs = []
            for seed in range(args.seeds):
                benchmark = builder(seed=100 + seed)
                seed_runs.append(
                    train_and_evaluate(
                        benchmark=benchmark,
                        spec=spec,
                        seed=seed,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        device=device,
                    )
                )
            regime_summary[spec.name] = summarize_runs(seed_runs)
        all_results[regime_name] = regime_summary
        print_regime_table(regime_name, regime_summary)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(device),
        "seeds": args.seeds,
        "epochs": args.epochs,
        "methods": [asdict(m) for m in DEFAULT_METHODS],
        "results": all_results,
    }
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full results to {args.output}")


if __name__ == "__main__":
    main()
