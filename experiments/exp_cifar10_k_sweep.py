"""CIFAR-10 Subvector Count (K) Sweep at Constant Total Latent Budget (K x D = 512).

Sweeps K in {2, 4, 8, 16, 32} on the winning layer depth from exp_cifar10_layers.py,
evaluating clean accuracy, early learning speed, FGSM/PGD-10 adversarial robustness,
multi-scale adversarial detection, PatchSwap Chimeric OOD, and Gaussian noise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
EXP_DIR = ROOT_DIR / "experiments"
for p in (SRC_DIR, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import exp_cifar10_layers as layers_exp
from kr.vision import MultiLayerDREGAResNet9, make_patch_swap_chimeras


def train_and_evaluate_k(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    x_chimera: torch.Tensor,
    num_slots: int,
    spec: layers_exp.LayerAblationSpec,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Run one seed with configurable num_slots K at constant total latent dim 512."""
    orig_cls = layers_exp.MultiLayerDREGAResNet9

    class _BoundResNet9(orig_cls):
        def __init__(self, **kwargs):
            kwargs["num_slots"] = num_slots
            super().__init__(**kwargs)

    layers_exp.MultiLayerDREGAResNet9 = _BoundResNet9
    try:
        return layers_exp.train_and_evaluate(
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            x_chimera=x_chimera,
            spec=spec,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            device=device,
        )
    finally:
        layers_exp.MultiLayerDREGAResNet9 = orig_cls


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Constant-budget K subvector sweep (K*D=512)")
    parser.add_argument("--drega-stages", type=str, default="3", help="Comma-separated stages, e.g. '3', '2,3', '1,2,3'")
    parser.add_argument("--use-anna", action="store_true", help="Enable multi-layer ANNA")
    parser.add_argument("--k-values", type=str, default="2,4,8,16,32", help="Comma-separated K values")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp_cifar10_k_sweep_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    stages = tuple(int(s.strip()) for s in args.drega_stages.split(",") if s.strip())
    k_values = [int(k.strip()) for k in args.k_values.split(",") if k.strip()]
    print(
        f"CIFAR-10 K-Sweep on device={device} | stages={stages} use_anna={args.use_anna} "
        f"K={k_values} seeds={args.seeds} epochs={args.epochs}",
        flush=True,
    )

    t0 = time.time()
    x_train, y_train, x_test, y_test = layers_exp.load_full_cifar10(args.data_dir, device)
    x_chimera = make_patch_swap_chimeras(x_test, y_test, seed=42)

    all_results: dict[str, dict[str, dict[str, float]]] = {}
    for k_val in k_values:
        d_val = 512 // k_val
        name = f"K{k_val:02d}_D{d_val:03d}"
        spec = layers_exp.LayerAblationSpec(name=name, drega_stages=stages, use_anna=args.use_anna)
        t_m = time.time()
        runs = [
            train_and_evaluate_k(
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                y_test=y_test,
                x_chimera=x_chimera,
                num_slots=k_val,
                spec=spec,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                device=device,
            )
            for seed in range(args.seeds)
        ]
        summary = layers_exp.summarize(runs)
        all_results[name] = summary
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "device": str(device),
                    "drega_stages": list(stages),
                    "use_anna": args.use_anna,
                    "k_values": k_values,
                    "seeds": args.seeds,
                    "epochs": args.epochs,
                    "results": all_results,
                },
                indent=2,
            )
        )
        print(
            f"  done {name:<12} ({time.time() - t_m:5.1f}s) | "
            f"test={summary['test_acc']['mean']:.3f} ep10={summary['acc_ep10']['mean']:.3f} "
            f"cka={summary['mean_inter_slot_cka']['mean']:.3f} "
            f"fgsm2={summary['acc_fgsm_2']['mean']:.3f} pgd2={summary['acc_pgd10_2']['mean']:.3f} "
            f"pgd4={summary['acc_pgd10_4']['mean']:.3f} "
            f"advMlt={summary.get('advdet_multi', {}).get('mean', float('nan')):.3f} "
            f"chiMlt={summary.get('chi_multi', {}).get('mean', float('nan')):.3f} "
            f"n025={summary['noise_acc_025']['mean']:.3f}",
            flush=True,
        )

    layers_exp.print_table(all_results)
    print(f"\nFinished CIFAR-10 K-Sweep in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
