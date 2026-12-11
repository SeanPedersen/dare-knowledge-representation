"""CIFAR-10 V2: Full 10-Class From-Scratch CNN — Learning Speed, Generalization & Adversarial Robustness.

Tests 5 freshly initialized ResNet-9 configs across two regimes:
  - Regime A (Low-Data 20% = 10k train, 40 epochs): sample-efficient learning speed & generalization gap.
  - Regime B (Full 100% = 50k train, 30 epochs): learning speed, FGSM & PGD-10 adversarial accuracy,
    input-gradient smoothness, adversarial detection AUROC (DREGA energy vs. MSP/Energy/kNN),
    plus PatchSwap Chimera OOD & Gaussian noise robustness.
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
    drega_ebm_loss,
    projection_orthogonality_loss,
    scale_free_factorization_loss,
)
from kr.metrics import (
    auroc,
    energy_ood_scores,
    knn_ood_scores,
    msp_ood_scores,
    representation_diagnostics,
)
from kr.vision import (
    SpatialSlotResNet9,
    gpu_augment_cifar,
    make_patch_swap_chimeras,
    pgd_linf_attack,
)

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


@dataclass(frozen=True)
class CifarV2Spec:
    """Configuration for one from-scratch 10-class CIFAR-10 CNN condition."""

    name: str
    spatial_slots: bool = False
    drega_variant: str = "none"  # none | ebm
    ebm_normalize: bool = True
    use_multilayer_anna: bool = False
    lambda_anna: float = 0.0
    lambda_fac: float = 0.0
    lambda_ortho: float = 0.0
    lambda_rel: float = 0.0
    warmup_epochs: int = 5


V2_METHODS: tuple[CifarV2Spec, ...] = (
    CifarV2Spec(name="A_vanilla_cnn"),
    CifarV2Spec(
        name="B_multilayer_anna",
        use_multilayer_anna=True,
        lambda_anna=0.05,
        warmup_epochs=5,
    ),
    CifarV2Spec(
        name="C0_spatial_fac",
        spatial_slots=True,
        lambda_fac=0.2,
        lambda_ortho=0.05,
        warmup_epochs=5,
    ),
    CifarV2Spec(
        name="C4_spatial_ebm_cos",
        spatial_slots=True,
        drega_variant="ebm",
        ebm_normalize=True,
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.15,
        warmup_epochs=5,
    ),
    CifarV2Spec(
        name="D_ml_anna_spatial_ebm",
        spatial_slots=True,
        drega_variant="ebm",
        ebm_normalize=True,
        use_multilayer_anna=True,
        lambda_anna=0.05,
        lambda_fac=0.2,
        lambda_ortho=0.05,
        lambda_rel=0.15,
        warmup_epochs=5,
    ),
)


def load_full_cifar10(data_dir: Path, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Load full 10-class CIFAR-10 (50k train / 10k test) pre-normalized on GPU."""
    from torchvision.datasets import CIFAR10

    train_raw = CIFAR10(root=str(data_dir), train=True, download=True)
    test_raw = CIFAR10(root=str(data_dir), train=False, download=True)

    mean = torch.tensor(CIFAR_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def to_norm(np_imgs) -> Tensor:
        t = torch.from_numpy(np_imgs).permute(0, 3, 1, 2).float() / 255.0
        return ((t - mean) / std).to(device)

    return (
        to_norm(train_raw.data),
        torch.tensor(train_raw.targets, dtype=torch.long, device=device),
        to_norm(test_raw.data),
        torch.tensor(test_raw.targets, dtype=torch.long, device=device),
    )


def make_stratified_subset(
    x: Tensor,
    y: Tensor,
    frac: float,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """Select an exact class-balanced fraction of training images."""
    if frac >= 1.0:
        return x, y
    gen = torch.Generator(device=x.device).manual_seed(seed)
    chosen = []
    for cls in range(10):
        idx = (y == cls).nonzero(as_tuple=True)[0]
        n_keep = max(1, int(round(idx.numel() * frac)))
        perm = torch.randperm(idx.numel(), generator=gen, device=x.device)[:n_keep]
        chosen.append(idx[perm])
    all_idx = torch.cat(chosen)
    return x[all_idx], y[all_idx]


@torch.no_grad()
def forward_batched(
    model: SpatialSlotResNet9,
    images: Tensor,
    batch_size: int = 512,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (logits_f32, slots_f32, ebm_energy_f32) across batched eval data."""
    model.eval()
    logits_l, slots_l, energy_l = [], [], []
    use_amp = images.device.type == "cuda"
    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size]
        if use_amp:
            batch = batch.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=images.device.type, enabled=use_amp):
            logits, slots = model(batch)
        slots_f32 = slots.float()
        if model.ebm_head is not None:
            energy = model.ebm_head(slots_f32)
        else:
            energy = torch.zeros(slots_f32.shape[0], device=slots_f32.device)
        logits_l.append(logits.float())
        slots_l.append(slots_f32)
        energy_l.append(energy.float())
    return torch.cat(logits_l), torch.cat(slots_l), torch.cat(energy_l)


def evaluate_adversarial_suite(
    model: SpatialSlotResNet9,
    x_test: Tensor,
    y_test: Tensor,
    slots_train_ref: Tensor,
    eval_n: int = 2000,
    batch_size: int = 256,
) -> dict[str, float]:
    """Measure FGSM & PGD-10 accuracy, gradient smoothness, and adversarial detection AUROC."""
    x_sub = x_test[:eval_n]
    y_sub = y_test[:eval_n]

    logits_clean, slots_clean, energy_clean = forward_batched(model, x_sub, batch_size=batch_size)
    clean_correct = logits_clean.argmax(dim=-1) == y_sub

    metrics: dict[str, float] = {}
    grad_norms: list[float] = []

    attacks = (
        ("fgsm_2", 2.0 / 255.0, 1),
        ("fgsm_4", 4.0 / 255.0, 1),
        ("fgsm_8", 8.0 / 255.0, 1),
        ("pgd10_1", 1.0 / 255.0, 10),
        ("pgd10_2", 2.0 / 255.0, 10),
        ("pgd10_4", 4.0 / 255.0, 10),
    )

    pgd4_adv_batches = []
    for atk_name, eps_pix, steps in attacks:
        adv_batches = []
        for start in range(0, eval_n, batch_size):
            bx = x_sub[start : start + batch_size]
            by = y_sub[start : start + batch_size]
            adv_b, gnorm = pgd_linf_attack(model, bx, by, eps_pixel=eps_pix, steps=steps)
            adv_batches.append(adv_b)
            if atk_name == "fgsm_2":
                grad_norms.append(gnorm)
        x_adv = torch.cat(adv_batches, dim=0)
        adv_logits, _, _ = forward_batched(model, x_adv, batch_size=batch_size)
        metrics[f"acc_{atk_name}"] = (adv_logits.argmax(dim=-1) == y_sub).float().mean().item()
        if atk_name == "pgd10_4":
            pgd4_adv_batches.append(x_adv)

    metrics["clean_grad_l2"] = sum(grad_norms) / max(1, len(grad_norms))

    # Adversarial detection on PGD-10 (eps=4/255): separate clean ID from fooled adversarial images.
    x_pgd4 = pgd4_adv_batches[0]
    adv_logits, adv_slots, adv_energy = forward_batched(model, x_pgd4, batch_size=batch_size)
    fooled = clean_correct & (adv_logits.argmax(dim=-1) != y_sub)
    if fooled.sum().item() >= 20:
        metrics["advdet_msp"] = auroc(msp_ood_scores(logits_clean), msp_ood_scores(adv_logits[fooled]))
        metrics["advdet_energy"] = auroc(energy_ood_scores(logits_clean), energy_ood_scores(adv_logits[fooled]))
        metrics["advdet_knn"] = auroc(
            knn_ood_scores(slots_train_ref, slots_clean, k=10),
            knn_ood_scores(slots_train_ref, adv_slots[fooled], k=10),
        )
        if model.ebm_head is not None:
            metrics["advdet_drega"] = auroc(energy_clean, adv_energy[fooled])
    return metrics


def train_and_evaluate(
    x_train: Tensor,
    y_train: Tensor,
    x_test: Tensor,
    y_test: Tensor,
    x_chimera: Tensor,
    spec: CifarV2Spec,
    seed: int,
    epochs: int,
    batch_size: int,
    run_adv: bool,
    device: torch.device,
) -> dict[str, float]:
    """Train one from-scratch 10-class ResNet-9 seed and collect speed, gen, OOD & adv metrics."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = SpatialSlotResNet9(
        num_classes=10,
        num_slots=8,
        slot_dim=64,
        base_width=32,
        spatial_slots=spec.spatial_slots,
        drega_variant=spec.drega_variant,
        ebm_normalize=spec.ebm_normalize,
    ).to(device)
    use_amp = device.type == "cuda"
    if use_amp:
        model = model.to(memory_format=torch.channels_last)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-2)
    num_train = x_train.shape[0]
    steps_per_epoch = (num_train + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=6e-3,
        total_steps=total_steps,
        pct_start=0.2,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    milestones = {5: 0.0, 10: 0.0, 15: 0.0, 20: 0.0, epochs: 0.0}
    ep_to_75 = float(epochs + 1)
    ep_to_80 = float(epochs + 1)
    ep_to_85 = float(epochs + 1)
    step_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        # Linear warmup of auxiliary geometric/relational weights so early conv filters form freely.
        ramp = 1.0 if spec.warmup_epochs <= 0 else min(1.0, epoch / spec.warmup_epochs)
        perm = torch.randperm(num_train, device=device)

        for start in range(0, num_train, batch_size):
            idx = perm[start : start + batch_size]
            imgs = gpu_augment_cifar(x_train[idx])
            if use_amp:
                imgs = imgs.to(memory_format=torch.channels_last)
            targets = y_train[idx]

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits, slots, (tap1, tap2) = model.forward_with_taps(imgs)
                ce_loss = F.cross_entropy(logits, targets)

            loss = ce_loss.float()
            slots_f32 = slots.float()

            if spec.use_multilayer_anna and spec.lambda_anna > 0.0:
                a_loss = (
                    anna_loss(tap1.float(), k_neighbors=16)
                    + anna_loss(tap2.float(), k_neighbors=8)
                    + anna_loss(slots_f32, k_neighbors=4)
                ) / 3.0
                loss = loss + (ramp * spec.lambda_anna) * a_loss

            if spec.lambda_fac > 0.0:
                loss = loss + (ramp * spec.lambda_fac) * scale_free_factorization_loss(slots_f32)

            proj_w = model.projection_weight()
            if spec.lambda_ortho > 0.0 and proj_w is not None:
                loss = loss + (ramp * spec.lambda_ortho) * projection_orthogonality_loss(proj_w.float())

            if spec.lambda_rel > 0.0 and model.ebm_head is not None:
                rel_loss, _ = drega_ebm_loss(model.ebm_head, slots_f32, margin=1.0)
                loss = loss + (ramp * spec.lambda_rel) * rel_loss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step_count += 1
            if step_count < total_steps:
                scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            val_logits, _, _ = forward_batched(model, x_test)
            val_acc = (val_logits.argmax(dim=-1) == y_test).float().mean().item()
            if epoch in milestones:
                milestones[epoch] = val_acc
            if ep_to_75 > epochs and val_acc >= 0.75:
                ep_to_75 = float(epoch)
            if ep_to_80 > epochs and val_acc >= 0.80:
                ep_to_80 = float(epoch)
            if ep_to_85 > epochs and val_acc >= 0.85:
                ep_to_85 = float(epoch)

    # Final evaluation.
    ref_gen = torch.Generator(device=device).manual_seed(0)
    ref_idx = torch.randperm(num_train, generator=ref_gen, device=device)[: min(5000, num_train)]
    train_logits_ref, slots_train_ref, _ = forward_batched(model, x_train[ref_idx])
    train_acc_ref = (train_logits_ref.argmax(dim=-1) == y_train[ref_idx]).float().mean().item()

    logits_id, slots_id, energy_id = forward_batched(model, x_test)
    test_acc = (logits_id.argmax(dim=-1) == y_test).float().mean().item()
    diag = representation_diagnostics(slots_id)

    # PatchSwap Chimeric OOD + Gaussian noise accuracy.
    logits_chi, slots_chi, energy_chi = forward_batched(model, x_chimera)
    gen = torch.Generator(device=device).manual_seed(99)
    noisy = x_test + 0.25 * torch.randn(x_test.shape, generator=gen, device=device)
    logits_noise, slots_noise, _ = forward_batched(model, noisy)
    noise_acc = (logits_noise.argmax(dim=-1) == y_test).float().mean().item()
    noise_drift = (
        1.0
        - F.cosine_similarity(
            slots_id.reshape(slots_id.shape[0], -1),
            slots_noise.reshape(slots_noise.shape[0], -1),
            dim=-1,
        )
    ).mean().item()

    metrics: dict[str, float] = {
        "test_acc": test_acc,
        "train_acc": train_acc_ref,
        "gen_gap": train_acc_ref - test_acc,
        "acc_ep05": milestones[5],
        "acc_ep10": milestones[10],
        "acc_ep15": milestones[15],
        "acc_ep20": milestones[20],
        "ep_to_75": ep_to_75,
        "ep_to_80": ep_to_80,
        "ep_to_85": ep_to_85,
        "chi_msp": auroc(msp_ood_scores(logits_id), msp_ood_scores(logits_chi)),
        "chi_knn": auroc(knn_ood_scores(slots_train_ref, slots_id, k=10), knn_ood_scores(slots_train_ref, slots_chi, k=10)),
        "noise_acc_025": noise_acc,
        "noise_drift_025": noise_drift,
        **diag,
    }
    if model.ebm_head is not None:
        metrics["chi_drega"] = auroc(energy_id, energy_chi)

    if run_adv:
        adv_metrics = evaluate_adversarial_suite(model, x_test, y_test, slots_train_ref, eval_n=2000)
        metrics.update(adv_metrics)

    return metrics


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        k: {
            "mean": statistics.mean(r[k] for r in runs),
            "std": statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0,
        }
        for k in runs[0]
    }


def print_regime_table(regime: str, results: dict[str, dict[str, dict[str, float]]], has_adv: bool) -> None:
    print(f"\n=== {regime} ===")
    if not has_adv:
        header = (
            f"{'Method':<22} | {'Test':>5} {'Ep05':>5} {'Ep10':>5} {'Ep20':>5} | {'Gap':>5} | "
            f"{'CKA':>5} | {'ChiDREGA':>6} {'ChiMSP':>6} | {'N025':>5} {'Drft':>5}"
        )
        print(header)
        print("-" * len(header))
        for m, s in results.items():
            cl = f"{s['chi_drega']['mean']:6.3f}" if "chi_drega" in s else f"{'---':>6}"
            print(
                f"{m:<22} | {s['test_acc']['mean']:5.3f} {s['acc_ep05']['mean']:5.3f} "
                f"{s['acc_ep10']['mean']:5.3f} {s['acc_ep20']['mean']:5.3f} | {s['gen_gap']['mean']:5.3f} | "
                f"{s['mean_inter_slot_cka']['mean']:5.3f} | {cl} {s['chi_msp']['mean']:6.3f} | "
                f"{s['noise_acc_025']['mean']:5.3f} {s['noise_drift_025']['mean']:5.3f}"
            )
    else:
        header = (
            f"{'Method':<22} | {'Test':>5} {'Ep10':>5} {'CKA':>5} | "
            f"{'FGSM2':>5} {'FGSM4':>5} {'PGD1':>5} {'PGD2':>5} {'PGD4':>5} | {'Grad':>5} | "
            f"{'AdvDREGA':>6} {'AdvMSP':>6} {'AdvkNN':>6} | {'ChiDREGA':>6} {'N025':>5}"
        )
        print(header)
        print("-" * len(header))
        for m, s in results.items():
            al = f"{s['advdet_drega']['mean']:6.3f}" if "advdet_drega" in s else f"{'---':>6}"
            cl = f"{s['chi_drega']['mean']:6.3f}" if "chi_drega" in s else f"{'---':>6}"
            print(
                f"{m:<22} | {s['test_acc']['mean']:5.3f} {s['acc_ep10']['mean']:5.3f} "
                f"{s['mean_inter_slot_cka']['mean']:5.3f} | "
                f"{s['acc_fgsm_2']['mean']:5.3f} {s['acc_fgsm_4']['mean']:5.3f} "
                f"{s['acc_pgd10_1']['mean']:5.3f} {s['acc_pgd10_2']['mean']:5.3f} {s['acc_pgd10_4']['mean']:5.3f} | "
                f"{s['clean_grad_l2']['mean']:5.2f} | "
                f"{al} {s['advdet_msp']['mean']:6.3f} {s['advdet_knn']['mean']:6.3f} | "
                f"{cl} {s['noise_acc_025']['mean']:5.3f}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 V2: Low-Data Generalization + Adversarial Robustness")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--epochs-lowdata", type=int, default=40)
    parser.add_argument("--epochs-full", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp_cifar10_v2_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"CIFAR-10 V2 on device={device} (seeds={args.seeds})", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    x_train_full, y_train_full, x_test, y_test = load_full_cifar10(args.data_dir, device)
    x_chimera = make_patch_swap_chimeras(x_test, y_test, seed=42)
    print(f"Loaded full 10-class CIFAR-10 in {time.time() - t0:.1f}s (train=50000, test=10000)", flush=True)

    all_results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    def save_ckpt() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": str(device),
            "seeds": args.seeds,
            "methods": [asdict(m) for m in V2_METHODS],
            "results": all_results,
        }
        args.output.write_text(json.dumps(payload, indent=2))

    # --- Regime A: Low-Data 20% (10,000 train) Learning Speed & Generalization ---
    regime_a = "A_lowdata_20pct_10cls"
    print(f"\n--- Running {regime_a} ---", flush=True)
    res_a: dict[str, dict[str, dict[str, float]]] = {}
    for spec in V2_METHODS:
        t_m = time.time()
        runs = []
        for seed in range(args.seeds):
            x_sub, y_sub = make_stratified_subset(x_train_full, y_train_full, frac=0.20, seed=100 + seed)
            runs.append(
                train_and_evaluate(
                    x_train=x_sub,
                    y_train=y_sub,
                    x_test=x_test,
                    y_test=y_test,
                    x_chimera=x_chimera,
                    spec=spec,
                    seed=seed,
                    epochs=args.epochs_lowdata,
                    batch_size=args.batch_size,
                    run_adv=False,
                    device=device,
                )
            )
        summary = summarize(runs)
        res_a[spec.name] = summary
        all_results[regime_a] = res_a
        save_ckpt()
        print(
            f"  done {spec.name:<22} ({time.time() - t_m:5.1f}s) | "
            f"test={summary['test_acc']['mean']:.3f} ep10={summary['acc_ep10']['mean']:.3f} "
            f"gap={summary['gen_gap']['mean']:.3f} cka={summary['mean_inter_slot_cka']['mean']:.3f} "
            f"chi_drega={summary.get('chi_drega', {}).get('mean', float('nan')):.3f}",
            flush=True,
        )
    print_regime_table(regime_a, res_a, has_adv=False)

    # --- Regime B: Full 100% (50,000 train) Learning Speed + Adversarial Robustness & Detection ---
    regime_b = "B_full_100pct_10cls_adv"
    print(f"\n--- Running {regime_b} ---", flush=True)
    res_b: dict[str, dict[str, dict[str, float]]] = {}
    for spec in V2_METHODS:
        t_m = time.time()
        runs = []
        for seed in range(args.seeds):
            runs.append(
                train_and_evaluate(
                    x_train=x_train_full,
                    y_train=y_train_full,
                    x_test=x_test,
                    y_test=y_test,
                    x_chimera=x_chimera,
                    spec=spec,
                    seed=seed,
                    epochs=args.epochs_full,
                    batch_size=args.batch_size,
                    run_adv=True,
                    device=device,
                )
            )
        summary = summarize(runs)
        res_b[spec.name] = summary
        all_results[regime_b] = res_b
        save_ckpt()
        print(
            f"  done {spec.name:<22} ({time.time() - t_m:5.1f}s) | "
            f"test={summary['test_acc']['mean']:.3f} fgsm2={summary['acc_fgsm_2']['mean']:.3f} "
            f"pgd2={summary['acc_pgd10_2']['mean']:.3f} grad={summary['clean_grad_l2']['mean']:.2f} "
            f"advDREGA={summary.get('advdet_drega', {}).get('mean', float('nan')):.3f} "
            f"advMSP={summary['advdet_msp']['mean']:.3f} chiDREGA={summary.get('chi_drega', {}).get('mean', float('nan')):.3f}",
            flush=True,
        )
    print_regime_table(regime_b, res_b, has_adv=True)

    print(f"\nFinished CIFAR-10 V2 in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
