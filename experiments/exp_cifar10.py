"""CIFAR-10 Relational DREGA Experiment: 5-Known vs. 5-Unknown + Chimeric OOD + Corruptions.

Designed to run strictly on Colab T4 GPU (downloads CIFAR-10 inside the VM only,
never locally) with GPU-resident tensors and AMP fp16 for ~5-8 minute multi-seed sweeps.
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
from kr.vision import (
    StructuredResNet9,
    apply_center_occlusion,
    apply_gaussian_blur,
    gpu_augment_cifar,
    make_jigsaw_ood,
    make_patch_swap_chimeras,
)

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
KNOWN_CLASSES = (0, 1, 2, 3, 4)  # airplane, automobile, bird, cat, deer
UNKNOWN_CLASSES = (5, 6, 7, 8, 9)  # dog, frog, horse, ship, truck


@dataclass(frozen=True)
class VisionMethodSpec:
    """Configuration for one CIFAR-10 image classification condition."""

    name: str
    drega_variant: str = "none"  # none | ebm | pred | group
    stop_grad_rel: bool = False
    use_anna: bool = False
    lambda_anna: float = 0.0
    lambda_fac: float = 0.0
    lambda_ortho: float = 0.0
    lambda_rel: float = 0.0
    ebm_margin: float = 1.0


CIFAR_METHODS: tuple[VisionMethodSpec, ...] = (
    VisionMethodSpec(name="A_baseline"),
    VisionMethodSpec(name="B_anna", use_anna=True, lambda_anna=0.1),
    VisionMethodSpec(
        name="C0_fac_only",
        lambda_fac=0.3,
        lambda_ortho=0.05,
    ),
    VisionMethodSpec(
        name="C3_drega_pred",
        drega_variant="pred",
        lambda_fac=0.3,
        lambda_ortho=0.05,
        lambda_rel=0.2,
    ),
    VisionMethodSpec(
        name="C4a_drega_ebm_mild",
        drega_variant="ebm",
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.1,
    ),
    VisionMethodSpec(
        name="C4b_drega_ebm_strong",
        drega_variant="ebm",
        lambda_fac=0.5,
        lambda_ortho=0.1,
        lambda_rel=0.25,
    ),
    VisionMethodSpec(
        name="C4c_drega_ebm_sg",
        drega_variant="ebm",
        stop_grad_rel=True,
        lambda_fac=0.3,
        lambda_ortho=0.05,
        lambda_rel=0.25,
    ),
    VisionMethodSpec(
        name="D_anna_plus_drega_ebm",
        drega_variant="ebm",
        use_anna=True,
        lambda_anna=0.1,
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.1,
    ),
)


@dataclass(frozen=True)
class Cifar5v5Data:
    """GPU-resident normalized tensors for fast 5-known vs 5-unknown + chimeric eval."""

    x_train: Tensor
    y_train: Tensor
    x_id_test: Tensor
    y_id_test: Tensor
    x_sem_ood: Tensor
    x_chimera_ood: Tensor
    x_jigsaw_ood: Tensor


def load_cifar10_5v5(data_dir: Path, device: torch.device) -> Cifar5v5Data:
    """Download CIFAR-10 inside the remote VM and preload normalized splits on GPU."""
    from torchvision.datasets import CIFAR10

    train_raw = CIFAR10(root=str(data_dir), train=True, download=True)
    test_raw = CIFAR10(root=str(data_dir), train=False, download=True)

    mean = torch.tensor(CIFAR_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def to_norm_tensor(np_imgs) -> Tensor:
        t = torch.from_numpy(np_imgs).permute(0, 3, 1, 2).float() / 255.0
        return (t - mean) / std

    train_imgs = to_norm_tensor(train_raw.data)
    train_targets = torch.tensor(train_raw.targets, dtype=torch.long)
    test_imgs = to_norm_tensor(test_raw.data)
    test_targets = torch.tensor(test_raw.targets, dtype=torch.long)

    known_set = torch.tensor(KNOWN_CLASSES)
    train_mask = torch.isin(train_targets, known_set)
    test_id_mask = torch.isin(test_targets, known_set)
    test_ood_mask = ~test_id_mask

    x_train = train_imgs[train_mask].to(device)
    y_train = train_targets[train_mask].to(device)
    x_id_test = test_imgs[test_id_mask].to(device)
    y_id_test = test_targets[test_id_mask].to(device)
    x_sem_ood = test_imgs[test_ood_mask].to(device)

    x_chimera_ood = make_patch_swap_chimeras(x_id_test, y_id_test, seed=42)
    x_jigsaw_ood = make_jigsaw_ood(x_id_test, grid=4, seed=43)

    return Cifar5v5Data(
        x_train=x_train,
        y_train=y_train,
        x_id_test=x_id_test,
        y_id_test=y_id_test,
        x_sem_ood=x_sem_ood,
        x_chimera_ood=x_chimera_ood,
        x_jigsaw_ood=x_jigsaw_ood,
    )


def compute_relational_loss_and_score(
    model: StructuredResNet9,
    slots_f32: Tensor,
    spec: VisionMethodSpec,
) -> tuple[Tensor, Tensor]:
    """Compute relational loss and per-sample intrinsic novelty score in float32."""
    rel_in = slots_f32.detach() if spec.stop_grad_rel else slots_f32
    if spec.drega_variant == "ebm":
        assert model.ebm_head is not None
        return drega_ebm_loss(model.ebm_head, rel_in, margin=spec.ebm_margin)
    if spec.drega_variant == "pred":
        assert model.pred_head is not None
        pred = model.pred_head(rel_in)
        return drega_pred_loss(slots_f32, pred)
    if spec.drega_variant == "group":
        assert model.group_head is not None
        grouped = model.group_head(rel_in)
        return drega_group_loss(grouped, anti_collapse="infonce")
    zero = slots_f32.new_tensor(0.0)
    return zero, torch.zeros(slots_f32.shape[0], device=slots_f32.device)


@torch.no_grad()
def forward_batched(
    model: StructuredResNet9,
    images: Tensor,
    spec: VisionMethodSpec,
    batch_size: int = 512,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run eval inference in batches and return (logits, slots_f32, drega_novelty_scores)."""
    model.eval()
    logits_list, slots_list, nov_list = [], [], []
    use_amp = images.device.type == "cuda"
    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size]
        with torch.amp.autocast(device_type=images.device.type, enabled=use_amp):
            logits, slots = model(batch)
        slots_f32 = slots.float()
        _, nov = compute_relational_loss_and_score(model, slots_f32, spec)
        logits_list.append(logits.float())
        slots_list.append(slots_f32)
        nov_list.append(nov.float())
    return torch.cat(logits_list), torch.cat(slots_list), torch.cat(nov_list)


@torch.no_grad()
def evaluate_vision_robustness(
    model: StructuredResNet9,
    x_id: Tensor,
    y_id: Tensor,
    base_slots: Tensor,
    spec: VisionMethodSpec,
) -> dict[str, float]:
    """Evaluate accuracy and latent drift under noise, blur, occlusion, and slot dropout."""
    base_flat = base_slots.reshape(base_slots.shape[0], -1)

    def eval_corrupted(x_corr: Tensor) -> tuple[float, float]:
        logits, slots, _ = forward_batched(model, x_corr, spec)
        acc = (logits.argmax(dim=-1) == y_id).float().mean().item()
        drift = (1.0 - F.cosine_similarity(base_flat, slots.reshape(slots.shape[0], -1), dim=-1)).mean().item()
        return acc, drift

    # Scale Gaussian noise relative to normalized pixel std (~1.0).
    gen = torch.Generator(device=x_id.device).manual_seed(99)
    noise_accs, noise_drifts = [], []
    for sigma in (0.15, 0.30, 0.50):
        noise = sigma * torch.randn(x_id.shape, generator=gen, device=x_id.device, dtype=x_id.dtype)
        acc, drift = eval_corrupted(x_id + noise)
        noise_accs.append(acc)
        noise_drifts.append(drift)

    blur_acc, blur_drift = eval_corrupted(apply_gaussian_blur(x_id, kernel_size=5, sigma=1.2))
    occ_acc, occ_drift = eval_corrupted(apply_center_occlusion(x_id, box_size=12))

    # Latent perturbation stability.
    lat_accs = []
    for sigma in (0.25, 0.50, 1.0):
        noisy_slots = base_slots + sigma * torch.randn(base_slots.shape, generator=gen, device=base_slots.device)
        logits = model.classify_slots(noisy_slots)
        lat_accs.append((logits.argmax(dim=-1) == y_id).float().mean().item())

    # Single-slot dropout (drop 1 of 8 subvectors).
    slot_drop_accs = []
    for slot_idx in range(model.num_slots):
        dropped = base_slots.clone()
        dropped[:, slot_idx, :] = 0.0
        logits = model.classify_slots(dropped)
        slot_drop_accs.append((logits.argmax(dim=-1) == y_id).float().mean().item())

    return {
        "noise_aurc": sum(noise_accs) / len(noise_accs),
        "noise_drift": sum(noise_drifts) / len(noise_drifts),
        "blur_acc": blur_acc,
        "blur_drift": blur_drift,
        "occlusion_acc": occ_acc,
        "occlusion_drift": occ_drift,
        "latent_noise_aurc": sum(lat_accs) / len(lat_accs),
        "slot_dropout_acc": sum(slot_drop_accs) / len(slot_drop_accs),
    }


def train_and_evaluate_seed(
    data: Cifar5v5Data,
    spec: VisionMethodSpec,
    seed: int,
    epochs: int,
    batch_size: int,
    slot_dim: int,
    device: torch.device,
) -> dict[str, float]:
    """Train one ResNet-9 seed on 5-class CIFAR-10 and run the full evaluation suite."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = StructuredResNet9(
        num_classes=len(KNOWN_CLASSES),
        num_slots=8,
        slot_dim=slot_dim,
        base_width=32,
        drega_variant=spec.drega_variant,
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-2)
    num_train = data.x_train.shape[0]
    steps_per_epoch = (num_train + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=6e-3,
        total_steps=total_steps,
        pct_start=0.2,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epoch_to_85 = float(epochs + 1)
    epoch_to_90 = float(epochs + 1)
    step_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(num_train, device=device)
        for start in range(0, num_train, batch_size):
            idx = perm[start : start + batch_size]
            imgs = gpu_augment_cifar(data.x_train[idx])
            if use_amp:
                imgs = imgs.to(memory_format=torch.channels_last)
            targets = data.y_train[idx]

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits, slots = model(imgs)
                ce_loss = F.cross_entropy(logits, targets)

            # Compute geometric/relational losses in float32 for numerical stability.
            slots_f32 = slots.float()
            loss = ce_loss.float()
            if spec.use_anna and spec.lambda_anna > 0.0:
                loss = loss + spec.lambda_anna * anna_loss(slots_f32, k_neighbors=4)
            if spec.lambda_fac > 0.0:
                loss = loss + spec.lambda_fac * factorization_loss(slots_f32)
            if spec.lambda_ortho > 0.0 and model.latent.weight is not None:
                loss = loss + spec.lambda_ortho * projection_orthogonality_loss(model.latent.weight.float())
            if spec.lambda_rel > 0.0 and spec.drega_variant != "none":
                rel_loss, _ = compute_relational_loss_and_score(model, slots_f32, spec)
                loss = loss + spec.lambda_rel * rel_loss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step_count += 1
            if step_count < total_steps:
                scheduler.step()

        # Track learning / generalization speed milestones every 5 epochs.
        if epoch % 5 == 0 or epoch == epochs:
            logits_val, _, _ = forward_batched(model, data.x_id_test, spec)
            val_acc = (logits_val.argmax(dim=-1) == data.y_id_test).float().mean().item()
            if epoch_to_85 > epochs and val_acc >= 0.85:
                epoch_to_85 = float(epoch)
            if epoch_to_90 > epochs and val_acc >= 0.90:
                epoch_to_90 = float(epoch)

    # Full evaluation across ID, Semantic OOD (5 unknown classes), Chimera OOD, and Jigsaw OOD.
    # Subsample 5,000 train embeddings for fast Mahalanobis / kNN reference.
    ref_gen = torch.Generator(device=device).manual_seed(0)
    ref_idx = torch.randperm(num_train, generator=ref_gen, device=device)[:5000]
    _, slots_train_ref, _ = forward_batched(model, data.x_train[ref_idx], spec)

    logits_id, slots_id, nov_id = forward_batched(model, data.x_id_test, spec)
    logits_sem, slots_sem, nov_sem = forward_batched(model, data.x_sem_ood, spec)
    logits_chi, slots_chi, nov_chi = forward_batched(model, data.x_chimera_ood, spec)
    logits_jig, slots_jig, nov_jig = forward_batched(model, data.x_jigsaw_ood, spec)

    id_acc = (logits_id.argmax(dim=-1) == data.y_id_test).float().mean().item()
    diag = representation_diagnostics(slots_id)

    ood_splits = {
        "sem": (logits_sem, slots_sem, nov_sem),
        "chimera": (logits_chi, slots_chi, nov_chi),
        "jigsaw": (logits_jig, slots_jig, nov_jig),
    }

    metrics: dict[str, float] = {
        "id_acc": id_acc,
        "epoch_to_85": epoch_to_85,
        "epoch_to_90": epoch_to_90,
        **diag,
    }

    id_msp = msp_ood_scores(logits_id)
    id_eng = energy_ood_scores(logits_id)
    id_mah = mahalanobis_ood_scores(slots_train_ref, slots_id)
    id_knn = knn_ood_scores(slots_train_ref, slots_id, k=10)

    for split_name, (ood_logits, ood_slots, ood_nov) in ood_splits.items():
        scorers = {
            "msp": (id_msp, msp_ood_scores(ood_logits)),
            "energy": (id_eng, energy_ood_scores(ood_logits)),
            "mahal": (id_mah, mahalanobis_ood_scores(slots_train_ref, ood_slots)),
            "knn": (id_knn, knn_ood_scores(slots_train_ref, ood_slots, k=10)),
        }
        if spec.drega_variant != "none":
            scorers["drega"] = (nov_id, ood_nov)

        for scorer_name, (s_id, s_ood) in scorers.items():
            metrics[f"{split_name}_auroc_{scorer_name}"] = auroc(s_id, s_ood)
            metrics[f"{split_name}_fpr95_{scorer_name}"] = fpr_at_95_tpr(s_id, s_ood)

    robust = evaluate_vision_robustness(model, data.x_id_test, data.y_id_test, slots_id, spec)
    metrics.update(robust)
    return metrics


def summarize_runs(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = runs[0].keys()
    return {
        k: {
            "mean": statistics.mean(r[k] for r in runs),
            "std": statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0,
        }
        for k in keys
    }


def print_summary_table(results: dict[str, dict[str, dict[str, float]]]) -> None:
    print("\n=== CIFAR-10 (5 Known vs. 5 Unknown + Chimera + Jigsaw) ===")
    header = (
        f"{'Method':<21} | {'IDAcc':>5} | {'Ep90':>4} | {'CKA':>5} | "
        f"{'SemDREGA':>6} {'SemMSP':>6} {'SemkNN':>6} | "
        f"{'ChiDREGA':>6} {'ChikNN':>6} | {'JigDREGA':>6} {'JigkNN':>6} | "
        f"{'Noise':>5} {'Drift':>5} {'Occ':>5}"
    )
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        def fval(k: str) -> str:
            return f"{s[k]['mean']:6.3f}" if k in s else f"{'---':>6}"

        print(
            f"{name:<21} | {s['id_acc']['mean']:5.3f} | {s['epoch_to_90']['mean']:4.1f} | "
            f"{s['mean_inter_slot_cka']['mean']:5.3f} | "
            f"{fval('sem_auroc_drega')} {s['sem_auroc_msp']['mean']:6.3f} {s['sem_auroc_knn']['mean']:6.3f} | "
            f"{fval('chimera_auroc_drega')} {s['chimera_auroc_knn']['mean']:6.3f} | "
            f"{fval('jigsaw_auroc_drega')} {s['jigsaw_auroc_knn']['mean']:6.3f} | "
            f"{s['noise_aurc']['mean']:5.3f} {s['noise_drift']['mean']:5.3f} {s['occlusion_acc']['mean']:5.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CIFAR-10 Relational DREGA Experiment")
    parser.add_argument("--seeds", type=int, default=3, help="Random seeds per configuration")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs per run")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size")
    parser.add_argument("--slot-dim", type=int, default=64, help="Per-slot latent dim (K=8 slots)")
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data"), help="Remote dataset dir")
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp_cifar10_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"CIFAR-10 Experiment on device={device} (seeds={args.seeds}, epochs={args.epochs}, bs={args.batch_size})", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    data = load_cifar10_5v5(args.data_dir, device=device)
    print(
        f"Loaded CIFAR-10 5v5 in {time.time() - t0:.1f}s | "
        f"train={data.x_train.shape[0]} id_test={data.x_id_test.shape[0]} sem_ood={data.x_sem_ood.shape[0]}",
        flush=True,
    )

    all_results: dict[str, dict[str, dict[str, float]]] = {}
    for spec in CIFAR_METHODS:
        t_m = time.time()
        runs = []
        for seed in range(args.seeds):
            t_s = time.time()
            res = train_and_evaluate_seed(
                data=data,
                spec=spec,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                slot_dim=args.slot_dim,
                device=device,
            )
            runs.append(res)
            print(f"    [{spec.name}] seed={seed} ({time.time() - t_s:.1f}s) id_acc={res['id_acc']:.3f}", flush=True)
        summary = summarize_runs(runs)
        all_results[spec.name] = summary
        sem_drega = summary.get("sem_auroc_drega", {}).get("mean", float("nan"))
        chi_drega = summary.get("chimera_auroc_drega", {}).get("mean", float("nan"))
        print(
            f"  done {spec.name:<21} ({time.time() - t_m:5.1f}s) | "
            f"id_acc={summary['id_acc']['mean']:.3f} cka={summary['mean_inter_slot_cka']['mean']:.3f} "
            f"sem_drega={sem_drega:.3f} chi_drega={chi_drega:.3f} sem_knn={summary['sem_auroc_knn']['mean']:.3f} "
            f"noise={summary['noise_aurc']['mean']:.3f}",
            flush=True,
        )

        # Checkpoint JSON incrementally after every config so partial sweeps are never lost.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": str(device),
            "seeds": args.seeds,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "slot_dim": args.slot_dim,
            "known_classes": list(KNOWN_CLASSES),
            "unknown_classes": list(UNKNOWN_CLASSES),
            "methods": [asdict(m) for m in CIFAR_METHODS],
            "results": all_results,
        }
        args.output.write_text(json.dumps(payload, indent=2))

    print_summary_table(all_results)
    print(f"\nSaved full CIFAR-10 results in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
