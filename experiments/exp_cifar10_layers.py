"""CIFAR-10 Layer-Depth Ablation: DREGA on Last Layer vs. Last 2 Layers vs. All 3 Stages (+ Multi-Layer ANNA).

Tests how placing Spatial-Slot Cosine DREGA across different CNN depths affects:
  1. Clean learning speed & final 10-class generalization
  2. FGSM & PGD-10 adversarial accuracy + input-gradient smoothness
  3. Multi-scale & per-layer adversarial detection AUROC (PGD-10 eps=4/255)
  4. PatchSwap Chimeric OOD & Gaussian noise robustness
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
from kr.metrics import auroc, energy_ood_scores, knn_ood_scores, msp_ood_scores, representation_diagnostics
from kr.vision import MultiLayerDREGAResNet9, gpu_augment_cifar, make_patch_swap_chimeras, pgd_linf_attack

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


@dataclass(frozen=True)
class LayerAblationSpec:
    name: str
    drega_stages: tuple[int, ...] = ()
    use_anna: bool = False
    lambda_anna: float = 0.05
    lambda_fac: float = 0.2
    lambda_ortho: float = 0.05
    lambda_rel: float = 0.15
    warmup_epochs: int = 5


LAYER_SPECS: tuple[LayerAblationSpec, ...] = (
    LayerAblationSpec(name="L0_vanilla", drega_stages=()),
    LayerAblationSpec(name="L1_last_only", drega_stages=(3,)),
    LayerAblationSpec(name="L2_last_two", drega_stages=(2, 3)),
    LayerAblationSpec(name="L3_all_three", drega_stages=(1, 2, 3)),
    LayerAblationSpec(name="L3_all_plus_anna", drega_stages=(1, 2, 3), use_anna=True),
)


def load_full_cifar10(data_dir: Path, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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


@torch.no_grad()
def forward_stages_batched(
    model: MultiLayerDREGAResNet9,
    images: Tensor,
    batch_size: int = 512,
) -> tuple[Tensor, Tensor, dict[int, Tensor]]:
    """Return (logits, final_slots, {stage: energy[N]})."""
    model.eval()
    logits_l, slots_l = [], []
    energies_l: dict[int, list[Tensor]] = {s: [] for s in model.drega_stages}
    use_amp = images.device.type == "cuda"

    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size]
        if use_amp:
            batch = batch.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=images.device.type, enabled=use_amp):
            logits, stage_slots, (_, _, final_slots) = model.forward_stages(batch)
        logits_l.append(logits.float())
        slots_l.append(final_slots.float())
        for stage in model.drega_stages:
            head = model.stage_heads[str(stage)]
            energies_l[stage].append(head.ebm(stage_slots[stage].float()).float())

    return (
        torch.cat(logits_l),
        torch.cat(slots_l),
        {s: torch.cat(vals) for s, vals in energies_l.items()},
    )


def zscore_multi_energy(
    ref_energies: dict[int, Tensor],
    eval_energies: dict[int, Tensor],
) -> Tensor:
    """Aggregate z-scored per-layer energies across all active DREGA stages."""
    z_terms = []
    for stage, ref_e in ref_energies.items():
        mu = ref_e.mean()
        sd = ref_e.std().clamp_min(1e-6)
        z_terms.append((eval_energies[stage] - mu) / sd)
    return torch.stack(z_terms, dim=0).mean(dim=0)


def train_and_evaluate(
    x_train: Tensor,
    y_train: Tensor,
    x_test: Tensor,
    y_test: Tensor,
    x_chimera: Tensor,
    spec: LayerAblationSpec,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = MultiLayerDREGAResNet9(
        num_classes=10,
        drega_stages=spec.drega_stages,
        num_slots=8,
        base_width=32,
        ebm_normalize=True,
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

    acc_ep10 = 0.0
    acc_ep20 = 0.0
    step_count = 0
    num_drega = max(1, len(spec.drega_stages))

    for epoch in range(1, epochs + 1):
        model.train()
        ramp = 1.0 if spec.warmup_epochs <= 0 else min(1.0, epoch / spec.warmup_epochs)
        perm = torch.randperm(num_train, device=device)

        for start in range(0, num_train, batch_size):
            idx = perm[start : start + batch_size]
            imgs = gpu_augment_cifar(x_train[idx])
            if use_amp:
                imgs = imgs.to(memory_format=torch.channels_last)
            targets = y_train[idx]

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits, stage_slots, (tap1, tap2, final_slots) = model.forward_stages(imgs)
                ce_loss = F.cross_entropy(logits, targets)

            loss = ce_loss.float()

            if spec.use_anna and spec.lambda_anna > 0.0:
                a_loss = (
                    anna_loss(tap1.float(), k_neighbors=16)
                    + anna_loss(tap2.float(), k_neighbors=8)
                    + anna_loss(final_slots.float(), k_neighbors=4)
                ) / 3.0
                loss = loss + (ramp * spec.lambda_anna) * a_loss

            # Average DREGA losses across active stages so total regularization scale stays comparable.
            if spec.drega_stages:
                fac_sum = loss.new_tensor(0.0)
                ortho_sum = loss.new_tensor(0.0)
                rel_sum = loss.new_tensor(0.0)
                for stage in spec.drega_stages:
                    s_f32 = stage_slots[stage].float()
                    head = model.stage_heads[str(stage)]
                    fac_sum = fac_sum + scale_free_factorization_loss(s_f32)
                    ortho_sum = ortho_sum + projection_orthogonality_loss(head.proj_w.float())
                    rel_l, _ = drega_ebm_loss(head.ebm, s_f32, margin=1.0)
                    rel_sum = rel_sum + rel_l
                loss = loss + ramp * (
                    spec.lambda_fac * (fac_sum / num_drega)
                    + spec.lambda_ortho * (ortho_sum / num_drega)
                    + spec.lambda_rel * (rel_sum / num_drega)
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step_count += 1
            if step_count < total_steps:
                scheduler.step()

        if epoch in (10, 20):
            val_logits, _, _ = forward_stages_batched(model, x_test)
            va = (val_logits.argmax(dim=-1) == y_test).float().mean().item()
            if epoch == 10:
                acc_ep10 = va
            else:
                acc_ep20 = va

    # Reference train stats (5,000 samples) for z-scoring multi-layer energies & kNN.
    ref_gen = torch.Generator(device=device).manual_seed(0)
    ref_idx = torch.randperm(num_train, generator=ref_gen, device=device)[:5000]
    _, slots_ref, energies_ref = forward_stages_batched(model, x_train[ref_idx])

    logits_id, slots_id, energies_id = forward_stages_batched(model, x_test)
    test_acc = (logits_id.argmax(dim=-1) == y_test).float().mean().item()
    diag = representation_diagnostics(slots_id)

    # Chimera OOD & Gaussian noise.
    logits_chi, slots_chi, energies_chi = forward_stages_batched(model, x_chimera)
    gen = torch.Generator(device=device).manual_seed(99)
    noisy = x_test + 0.25 * torch.randn(x_test.shape, generator=gen, device=device)
    logits_n, slots_n, _ = forward_stages_batched(model, noisy)
    noise_acc = (logits_n.argmax(dim=-1) == y_test).float().mean().item()
    noise_drift = (
        1.0
        - F.cosine_similarity(
            slots_id.reshape(slots_id.shape[0], -1),
            slots_n.reshape(slots_n.shape[0], -1),
            dim=-1,
        )
    ).mean().item()

    metrics: dict[str, float] = {
        "test_acc": test_acc,
        "acc_ep10": acc_ep10,
        "acc_ep20": acc_ep20,
        "noise_acc_025": noise_acc,
        "noise_drift_025": noise_drift,
        "chi_msp": auroc(msp_ood_scores(logits_id), msp_ood_scores(logits_chi)),
        "chi_knn": auroc(knn_ood_scores(slots_ref, slots_id, k=10), knn_ood_scores(slots_ref, slots_chi, k=10)),
        **diag,
    }
    if spec.drega_stages:
        for stage in spec.drega_stages:
            metrics[f"chi_E{stage}"] = auroc(energies_id[stage], energies_chi[stage])
        metrics["chi_multi"] = auroc(
            zscore_multi_energy(energies_ref, energies_id),
            zscore_multi_energy(energies_ref, energies_chi),
        )

    # Adversarial suite on 2,000 test images: FGSM(2,4), PGD-10(1,2,4) + per-layer & multi-scale detection.
    eval_n = 2000
    x_sub = x_test[:eval_n]
    y_sub = y_test[:eval_n]
    logits_clean, slots_clean, energies_clean = forward_stages_batched(model, x_sub, batch_size=256)
    clean_correct = logits_clean.argmax(dim=-1) == y_sub

    grad_norms = []
    x_pgd4 = None
    for atk_name, eps_pix, steps in (
        ("fgsm_2", 2.0 / 255.0, 1),
        ("fgsm_4", 4.0 / 255.0, 1),
        ("pgd10_1", 1.0 / 255.0, 10),
        ("pgd10_2", 2.0 / 255.0, 10),
        ("pgd10_4", 4.0 / 255.0, 10),
    ):
        adv_batches = []
        for start in range(0, eval_n, 256):
            adv_b, gnorm = pgd_linf_attack(
                model, x_sub[start : start + 256], y_sub[start : start + 256], eps_pixel=eps_pix, steps=steps
            )
            adv_batches.append(adv_b)
            if atk_name == "fgsm_2":
                grad_norms.append(gnorm)
        x_adv = torch.cat(adv_batches, dim=0)
        adv_logits, _, _ = forward_stages_batched(model, x_adv, batch_size=256)
        metrics[f"acc_{atk_name}"] = (adv_logits.argmax(dim=-1) == y_sub).float().mean().item()
        if atk_name == "pgd10_4":
            x_pgd4 = x_adv

    metrics["clean_grad_l2"] = sum(grad_norms) / max(1, len(grad_norms))
    assert x_pgd4 is not None
    adv_logits, adv_slots, adv_energies = forward_stages_batched(model, x_pgd4, batch_size=256)
    fooled = clean_correct & (adv_logits.argmax(dim=-1) != y_sub)
    if fooled.sum().item() >= 20:
        metrics["advdet_msp"] = auroc(msp_ood_scores(logits_clean), msp_ood_scores(adv_logits[fooled]))
        metrics["advdet_energy"] = auroc(energy_ood_scores(logits_clean), energy_ood_scores(adv_logits[fooled]))
        metrics["advdet_knn"] = auroc(
            knn_ood_scores(slots_ref, slots_clean, k=10),
            knn_ood_scores(slots_ref, adv_slots[fooled], k=10),
        )
        if spec.drega_stages:
            for stage in spec.drega_stages:
                metrics[f"advdet_E{stage}"] = auroc(energies_clean[stage], adv_energies[stage][fooled])
            multi_clean = zscore_multi_energy(energies_ref, energies_clean)
            multi_adv = zscore_multi_energy(energies_ref, {s: e[fooled] for s, e in adv_energies.items()})
            metrics["advdet_multi"] = auroc(multi_clean, multi_adv)

    return metrics


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        k: {
            "mean": statistics.mean(r[k] for r in runs),
            "std": statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0,
        }
        for k in runs[0]
    }


def print_table(results: dict[str, dict[str, dict[str, float]]]) -> None:
    print("\n=== CIFAR-10 Multi-Layer DREGA Depth Ablation (10-Class, Full 50k) ===")
    header = (
        f"{'Config':<18} | {'Test':>5} {'Ep10':>5} {'CKA':>5} | "
        f"{'FGSM2':>5} {'PGD1':>5} {'PGD2':>5} {'PGD4':>5} | "
        f"{'AdvMlt':>6} {'AdvE1':>5} {'AdvE2':>5} {'AdvE3':>5} {'AdvMSP':>6} | "
        f"{'ChiMlt':>6} {'N025':>5}"
    )
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        def f6(k: str) -> str: return f"{s[k]['mean']:6.3f}" if k in s else f"{'---':>6}"
        def f5(k: str) -> str: return f"{s[k]['mean']:5.3f}" if k in s else f"{'---':>5}"
        print(
            f"{name:<18} | {s['test_acc']['mean']:5.3f} {s['acc_ep10']['mean']:5.3f} "
            f"{s['mean_inter_slot_cka']['mean']:5.3f} | "
            f"{s['acc_fgsm_2']['mean']:5.3f} {s['acc_pgd10_1']['mean']:5.3f} "
            f"{s['acc_pgd10_2']['mean']:5.3f} {s['acc_pgd10_4']['mean']:5.3f} | "
            f"{f6('advdet_multi')} {f5('advdet_E1')} {f5('advdet_E2')} {f5('advdet_E3')} "
            f"{s['advdet_msp']['mean']:6.3f} | "
            f"{f6('chi_multi')} {s['noise_acc_025']['mean']:5.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 Multi-Layer DREGA Depth Ablation")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp_cifar10_layers_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"CIFAR-10 Layer Ablation on device={device} (seeds={args.seeds}, epochs={args.epochs})", flush=True)

    t0 = time.time()
    x_train, y_train, x_test, y_test = load_full_cifar10(args.data_dir, device)
    x_chimera = make_patch_swap_chimeras(x_test, y_test, seed=42)

    all_results: dict[str, dict[str, dict[str, float]]] = {}
    for spec in LAYER_SPECS:
        t_m = time.time()
        runs = [
            train_and_evaluate(
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                y_test=y_test,
                x_chimera=x_chimera,
                spec=spec,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                device=device,
            )
            for seed in range(args.seeds)
        ]
        summary = summarize(runs)
        all_results[spec.name] = summary
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "device": str(device),
                    "seeds": args.seeds,
                    "epochs": args.epochs,
                    "methods": [asdict(m) for m in LAYER_SPECS],
                    "results": all_results,
                },
                indent=2,
            )
        )
        print(
            f"  done {spec.name:<18} ({time.time() - t_m:5.1f}s) | "
            f"test={summary['test_acc']['mean']:.3f} ep10={summary['acc_ep10']['mean']:.3f} "
            f"fgsm2={summary['acc_fgsm_2']['mean']:.3f} pgd2={summary['acc_pgd10_2']['mean']:.3f} "
            f"advMlt={summary.get('advdet_multi', {}).get('mean', float('nan')):.3f} "
            f"chiMlt={summary.get('chi_multi', {}).get('mean', float('nan')):.3f}",
            flush=True,
        )

    print_table(all_results)
    print(f"\nFinished CIFAR-10 Layer Ablation in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
