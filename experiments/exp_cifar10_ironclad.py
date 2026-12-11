"""CIFAR-10 Ironclad Robustness Audit (PGD-50, Transfer, Black-Box Square Attack) + PGD-AT Frontier.

Part A (Clean-Trained Audit):
  Tests L0_vanilla vs. DREGA_L2_K4 vs. DREGA_L2_K8 under:
    - PGD-50 with 3 random restarts (eps = 2/255, 4/255)
    - Cross-model transfer attacks (Vanilla -> DREGA and DREGA -> Vanilla at eps = 4/255, 8/255)
    - Black-box gradient-free Square Attack (eps = 4/255, 300 queries, zero gradients)

Part B (PGD-7 Adversarial Training at eps = 8/255):
  Tests whether DREGA_L2_K4 or DREGA_L2_K8 raises the clean-vs-robust frontier or reduces
  robust overfitting compared to L0_vanilla under standard PGD adversarial training.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
EXP_DIR = ROOT_DIR / "experiments"
for p in (SRC_DIR, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import exp_cifar10_layers as layers_exp
from kr.losses import (
    drega_ebm_loss,
    projection_orthogonality_loss,
    scale_free_factorization_loss,
)
from kr.vision import MultiLayerDREGAResNet9, gpu_augment_cifar

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def _norm_bounds(device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    mean = torch.tensor(CIFAR_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    lo = (0.0 - mean) / std
    hi = (1.0 - mean) / std
    return mean, std, lo, hi


def pgd_multirestart(
    model: MultiLayerDREGAResNet9,
    images: Tensor,
    labels: Tensor,
    eps_pixel: float,
    steps: int,
    restarts: int = 1,
    step_scale: float = 0.25,
) -> Tensor:
    """Strong L_inf PGD attack with multiple random restarts keeping the worst-case perturbation."""
    model.eval()
    _, std, lo, hi = _norm_bounds(images.device, images.dtype)
    eps = eps_pixel / std
    step_size = eps * max(step_scale, 2.0 / steps)

    best_adv = images.clone()
    best_loss = torch.full((images.shape[0],), -1e9, device=images.device)

    for _ in range(restarts):
        delta = torch.empty_like(images).uniform_(-1.0, 1.0) * eps
        adv = torch.clamp(images + delta, min=lo, max=hi).detach()
        for _ in range(steps):
            adv.requires_grad_(True)
            logits, _ = model(adv)
            loss = F.cross_entropy(logits, labels, reduction="sum")
            grad = torch.autograd.grad(loss, adv)[0]
            adv = adv.detach() + step_size * grad.sign()
            adv = torch.max(torch.min(adv, images + eps), images - eps)
            adv = torch.clamp(adv, min=lo, max=hi)

        with torch.no_grad():
            logits, _ = model(adv)
            per_loss = F.cross_entropy(logits, labels, reduction="none")
            improved = per_loss > best_loss
            best_loss = torch.where(improved, per_loss, best_loss)
            best_adv = torch.where(improved.view(-1, 1, 1, 1), adv, best_adv)

    return best_adv.detach()


@torch.no_grad()
def square_attack_linf(
    model: MultiLayerDREGAResNet9,
    images: Tensor,
    labels: Tensor,
    eps_pixel: float,
    n_queries: int = 300,
    p_init: float = 0.3,
    seed: int = 123,
) -> float:
    """Gradient-free black-box L_inf Square Attack (Andriushchenko et al., 2020).

    Uses zero gradients anywhere; returns robust accuracy after n_queries queries.
    """
    model.eval()
    gen = torch.Generator(device=images.device).manual_seed(seed)
    _, std, lo, hi = _norm_bounds(images.device, images.dtype)
    eps = eps_pixel / std
    b, c, h, w = images.shape

    def margin_loss(x_in: Tensor, y_in: Tensor) -> tuple[Tensor, Tensor]:
        with torch.amp.autocast(device_type=x_in.device.type, enabled=x_in.device.type == "cuda"):
            logits, _ = model(x_in)
        logits = logits.float()
        true_logits = logits.gather(1, y_in.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, y_in.unsqueeze(1), float("-inf"))
        max_other = masked.max(dim=1).values
        # Lower margin = closer to misclassification; < 0 means fooled.
        margin = true_logits - max_other
        return margin, logits.argmax(dim=-1) == y_in

    # Init with random vertical stripes at +/- eps (standard Square Attack init).
    signs = torch.where(torch.rand((b, c, 1, w), generator=gen, device=images.device) < 0.5, -1.0, 1.0)
    x_best = torch.clamp(images + signs * eps, min=lo, max=hi)
    best_margin, still_correct = margin_loss(x_best, labels)

    for q in range(n_queries):
        active = still_correct.nonzero(as_tuple=True)[0]
        if active.numel() == 0:
            break

        # Piecewise-constant square size schedule.
        frac = q / max(1, n_queries)
        if frac < 0.1:
            p = p_init
        elif frac < 0.25:
            p = p_init / 2.0
        elif frac < 0.5:
            p = p_init / 4.0
        elif frac < 0.75:
            p = p_init / 8.0
        else:
            p = p_init / 16.0
        s = max(1, int(round(math.sqrt(p * h * w))))
        s = min(s, h - 1)

        x_cand = x_best[active].clone()
        x_orig = images[active]
        n_act = active.numel()
        ys = torch.randint(0, h - s + 1, (n_act,), generator=gen, device=images.device)
        xs = torch.randint(0, w - s + 1, (n_act,), generator=gen, device=images.device)
        patch_signs = torch.where(
            torch.rand((n_act, c, 1, 1), generator=gen, device=images.device) < 0.5, -1.0, 1.0
        )
        # Apply random square patch at +/- eps.
        for i in range(n_act):
            y0, x0 = int(ys[i].item()), int(xs[i].item())
            x_cand[i, :, y0 : y0 + s, x0 : x0 + s] = x_orig[i, :, y0 : y0 + s, x0 : x0 + s] + patch_signs[i] * eps[0]
        x_cand = torch.clamp(x_cand, min=lo, max=hi)

        cand_margin, cand_correct = margin_loss(x_cand, labels[active])
        improved = cand_margin < best_margin[active]
        if improved.any():
            imp_idx = active[improved]
            x_best[imp_idx] = x_cand[improved]
            best_margin[imp_idx] = cand_margin[improved]
            still_correct[imp_idx] = cand_correct[improved]

    return float(still_correct.float().mean().item())


def train_model(
    x_train: Tensor,
    y_train: Tensor,
    x_test: Tensor,
    y_test: Tensor,
    drega_stages: tuple[int, ...],
    num_slots: int,
    seed: int,
    epochs: int,
    batch_size: int,
    adv_train: bool,
    device: torch.device,
) -> tuple[MultiLayerDREGAResNet9, dict[str, float]]:
    """Train clean or PGD-7 adversarially-trained ResNet-9 with optional DREGA."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = MultiLayerDREGAResNet9(
        num_classes=10,
        drega_stages=drega_stages,
        num_slots=num_slots,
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
        max_lr=6e-3 if not adv_train else 4e-3,
        total_steps=total_steps,
        pct_start=0.2,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    _, std, lo, hi = _norm_bounds(device, x_train.dtype)
    eps_at = (8.0 / 255.0) / std
    step_at = (2.0 / 255.0) / std

    step_count = 0
    num_drega = max(1, len(drega_stages))
    best_pgd_at = 0.0
    final_pgd_at = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        ramp = min(1.0, epoch / 5.0)
        perm = torch.randperm(num_train, device=device)

        for start in range(0, num_train, batch_size):
            idx = perm[start : start + batch_size]
            imgs = gpu_augment_cifar(x_train[idx])
            targets = y_train[idx]

            if adv_train:
                # Generate PGD-7 (eps=8/255) adversarial training batch in eval mode (standard BN hygiene).
                model.eval()
                delta = torch.empty_like(imgs).uniform_(-1.0, 1.0) * eps_at
                adv = torch.clamp(imgs + delta, min=lo, max=hi).detach()
                for _ in range(7):
                    adv.requires_grad_(True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        adv_logits, _ = model(adv)
                        adv_loss = F.cross_entropy(adv_logits, targets)
                    grad = torch.autograd.grad(adv_loss, adv)[0]
                    adv = adv.detach() + step_at * grad.sign()
                    adv = torch.max(torch.min(adv, imgs + eps_at), imgs - eps_at)
                    adv = torch.clamp(adv, min=lo, max=hi)
                model.train()
                train_in = adv.detach()
            else:
                train_in = imgs

            if use_amp:
                train_in = train_in.to(memory_format=torch.channels_last)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits, stage_slots, _ = model.forward_stages(train_in)
                ce_loss = F.cross_entropy(logits, targets)

            loss = ce_loss.float()
            if drega_stages:
                fac_sum = loss.new_tensor(0.0)
                ortho_sum = loss.new_tensor(0.0)
                rel_sum = loss.new_tensor(0.0)
                for stage in drega_stages:
                    s_f32 = stage_slots[stage].float()
                    head = model.stage_heads[str(stage)]
                    fac_sum = fac_sum + scale_free_factorization_loss(s_f32)
                    ortho_sum = ortho_sum + projection_orthogonality_loss(head.proj_w.float())
                    rel_l, _ = drega_ebm_loss(head.ebm, s_f32, margin=1.0)
                    rel_sum = rel_sum + rel_l
                loss = loss + ramp * (
                    0.2 * (fac_sum / num_drega)
                    + 0.05 * (ortho_sum / num_drega)
                    + 0.15 * (rel_sum / num_drega)
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step_count += 1
            if step_count < total_steps:
                scheduler.step()

        # Track robust overfitting during PGD-AT at epochs 20, 25, 30, 35.
        if adv_train and (epoch in (20, 25, 30, epochs)):
            adv_val = pgd_multirestart(model, x_test[:1000], y_test[:1000], eps_pixel=8.0 / 255.0, steps=10, restarts=1)
            with torch.no_grad():
                val_logits, _ = model(adv_val)
                r_acc = (val_logits.argmax(dim=-1) == y_test[:1000]).float().mean().item()
            best_pgd_at = max(best_pgd_at, r_acc)
            if epoch == epochs:
                final_pgd_at = r_acc

    model.eval()
    with torch.no_grad():
        clean_logits, _, _ = layers_exp.forward_stages_batched(model, x_test)
        clean_acc = (clean_logits.argmax(dim=-1) == y_test).float().mean().item()

    info = {"clean_acc": clean_acc}
    if adv_train:
        info["best_pgd10_8"] = best_pgd_at
        info["final_pgd10_8"] = final_pgd_at
        info["robust_overfit_gap"] = best_pgd_at - final_pgd_at
    return model, info


@torch.no_grad()
def eval_acc(model: MultiLayerDREGAResNet9, x: Tensor, y: Tensor, batch_size: int = 256) -> float:
    logits, _, _ = layers_exp.forward_stages_batched(model, x, batch_size=batch_size)
    return (logits.argmax(dim=-1) == y).float().mean().item()


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        k: {
            "mean": statistics.mean(r[k] for r in runs),
            "std": statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0,
        }
        for k in runs[0]
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 Ironclad Robustness + PGD-AT Benchmark")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--epochs-clean", type=int, default=30)
    parser.add_argument("--epochs-at", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp_cifar10_ironclad_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"CIFAR-10 Ironclad Suite on device={device} (seeds={args.seeds})", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    x_train, y_train, x_test, y_test = layers_exp.load_full_cifar10(args.data_dir, device)

    configs = (
        ("L0_vanilla", (), 8),
        ("DREGA_L2_K4", (2, 3), 4),
        ("DREGA_L2_K8", (2, 3), 8),
    )

    all_results: dict[str, object] = {}

    # === Part A: Clean-Trained Ironclad Audit (PGD-50x3, Transfer Attacks, Gradient-Free Square Attack) ===
    print("\n--- Part A: Clean-Trained Ironclad Robustness Audit ---", flush=True)
    part_a_runs: dict[str, list[dict[str, float]]] = {name: [] for name, _, _ in configs}
    transfer_runs: dict[str, list[float]] = {}

    for seed in range(args.seeds):
        models_seed: dict[str, MultiLayerDREGAResNet9] = {}
        for name, stages, k_val in configs:
            t_c = time.time()
            model, info = train_model(
                x_train, y_train, x_test, y_test,
                drega_stages=stages, num_slots=k_val, seed=seed,
                epochs=args.epochs_clean, batch_size=args.batch_size,
                adv_train=False, device=device,
            )
            models_seed[name] = model

            # 1. Strong PGD-50 with 3 random restarts on 1,000 test images.
            x_pgd = x_test[:1000]
            y_pgd = y_test[:1000]
            adv_2 = torch.cat([
                pgd_multirestart(model, x_pgd[i : i + 250], y_pgd[i : i + 250], eps_pixel=2.0 / 255.0, steps=50, restarts=3)
                for i in range(0, 1000, 250)
            ])
            adv_4 = torch.cat([
                pgd_multirestart(model, x_pgd[i : i + 250], y_pgd[i : i + 250], eps_pixel=4.0 / 255.0, steps=50, restarts=3)
                for i in range(0, 1000, 250)
            ])
            info["pgd50x3_2"] = eval_acc(model, adv_2, y_pgd)
            info["pgd50x3_4"] = eval_acc(model, adv_4, y_pgd)

            # 2. Gradient-free black-box Square Attack (300 queries, eps=4/255, 500 test images).
            info["square300_4"] = square_attack_linf(
                model, x_test[:500], y_test[:500], eps_pixel=4.0 / 255.0, n_queries=300, seed=100 + seed
            )

            part_a_runs[name].append(info)
            print(
                f"  [PartA seed={seed}] {name:<12} ({time.time() - t_c:5.1f}s) | "
                f"clean={info['clean_acc']:.3f} pgd50x3_2={info['pgd50x3_2']:.3f} "
                f"pgd50x3_4={info['pgd50x3_4']:.3f} square300_4={info['square300_4']:.3f}",
                flush=True,
            )

        # 3. Cross-Model Transfer Attacks (PGD-20 crafted on src, evaluated on tgt; eps=4/255 & 8/255).
        x_tr = x_test[:1000]
        y_tr = y_test[:1000]
        for eps_num in (4, 8):
            adv_by_src = {
                src: torch.cat([
                    pgd_multirestart(
                        models_seed[src], x_tr[i : i + 250], y_tr[i : i + 250],
                        eps_pixel=eps_num / 255.0, steps=20, restarts=1,
                    )
                    for i in range(0, 1000, 250)
                ])
                for src in models_seed
            }
            for src in models_seed:
                for tgt in models_seed:
                    key = f"eps{eps_num}_{src}_to_{tgt}"
                    transfer_runs.setdefault(key, []).append(eval_acc(models_seed[tgt], adv_by_src[src], y_tr))

    part_a_summary = {name: summarize(runs) for name, runs in part_a_runs.items()}
    transfer_summary = {
        k: {"mean": statistics.mean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0}
        for k, v in transfer_runs.items()
    }
    all_results["part_a_clean_audit"] = part_a_summary
    all_results["part_a_transfer"] = transfer_summary

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(all_results, indent=2))

    print("\n=== Part A Summary (Clean-Trained Ironclad Audit) ===")
    for name, s in part_a_summary.items():
        print(
            f"  {name:<12} | clean={s['clean_acc']['mean']:.3f} | "
            f"PGD50x3(2)={s['pgd50x3_2']['mean']:.3f} PGD50x3(4)={s['pgd50x3_4']['mean']:.3f} | "
            f"Square300(4)={s['square300_4']['mean']:.3f}",
            flush=True,
        )
    print("\n=== Transfer Matrix (eps=4/255 and eps=8/255, higher = more robust target) ===")
    for k, v in sorted(transfer_summary.items()):
        print(f"  {k:<36}: {v['mean']:.3f}", flush=True)

    # === Part B: PGD-7 Adversarial Training (eps=8/255) Frontier ===
    print("\n--- Part B: PGD-7 Adversarial Training (eps=8/255) ---", flush=True)
    part_b_runs: dict[str, list[dict[str, float]]] = {name: [] for name, _, _ in configs}
    for name, stages, k_val in configs:
        t_m = time.time()
        for seed in range(args.seeds):
            model, info = train_model(
                x_train, y_train, x_test, y_test,
                drega_stages=stages, num_slots=k_val, seed=seed,
                epochs=args.epochs_at, batch_size=args.batch_size,
                adv_train=True, device=device,
            )
            # Final strong PGD-20 (eps=8/255) eval on 2,000 test images.
            x_e, y_e = x_test[:2000], y_test[:2000]
            adv_20 = torch.cat([
                pgd_multirestart(model, x_e[i : i + 250], y_e[i : i + 250], eps_pixel=8.0 / 255.0, steps=20, restarts=1)
                for i in range(0, 2000, 250)
            ])
            info["pgd20_8"] = eval_acc(model, adv_20, y_e)
            info["square300_8"] = square_attack_linf(
                model, x_test[:500], y_test[:500], eps_pixel=8.0 / 255.0, n_queries=300, seed=200 + seed
            )
            part_b_runs[name].append(info)
        s = summarize(part_b_runs[name])
        all_results["part_b_pgd_at"] = {n: summarize(r) for n, r in part_b_runs.items() if r}
        args.output.write_text(json.dumps(all_results, indent=2))
        print(
            f"  done {name:<12} ({time.time() - t_m:5.1f}s) | "
            f"clean={s['clean_acc']['mean']:.3f} bestPGD10(8)={s['best_pgd10_8']['mean']:.3f} "
            f"finalPGD20(8)={s['pgd20_8']['mean']:.3f} square(8)={s['square300_8']['mean']:.3f} "
            f"overfitGap={s['robust_overfit_gap']['mean']:.3f}",
            flush=True,
        )

    print(f"\nFinished CIFAR-10 Ironclad Suite in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
