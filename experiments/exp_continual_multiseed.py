"""Phase B: 3-Seed Publication Replication (mean +/- std) with Strict vanilla_cov_refresh Control.

Replicates the headline continual-learning comparison across independent seeds (default 0, 1, 2):
- Strictly paired ``vanilla_ft`` vs. ``contrastive_drega_ft`` (identical SHA-256 LM adaptation batches
  within each seed; independent batch orderings, adapter inits, and evaluation case draws across seeds).
- Axis 1: Multi-layer key geometry (rank, paraCos, nbOvlp, svOvlp, SIR_nb, SIR_sv) + WT2 Val PPL.
- Axis 2: ``4 x 64 = 256`` cumulative CounterFact edits (no reset) at calibrated 6L Frobenius cap
  comparing ``vanilla_ft + cov_refresh`` (strict ablation control) vs. ``contrastive_drega_ft + cov_refresh``.
- Axis 3: Zero-shot multi-token 3-shot ``ZsRE`` (N=64 single + 32-edit sequential without reset).

Supports both ``qwen25_05b`` and ``llama32_1b`` presets via ``--model-preset``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_llama32_1b_continual import adapt_preset_arm  # noqa: E402
from exp_qwen_drega_edit import evaluate_wikitext_ppl, filter_known_cases  # noqa: E402
from kr.continual_eval import (  # noqa: E402
    load_disjoint_counterfact_pools,
    measure_multilayer_key_geometry,
    run_multiwave_sleep_loop,
)
from kr.llama_utils import (  # noqa: E402
    MODEL_PRESETS,
    build_wikitext_chunks_for_tokenizer,
    choose_projector_dtype,
    is_low_vram_gpu,
    load_preset_model_and_tokenizer,
    load_trainable_slice,
    save_trainable_slice,
)
from kr.multihop_eval import load_zsre_multitoken_cases, run_zsre_multitoken_eval  # noqa: E402
from kr.nullspace_edit import build_nullspace_projectors_multi, estimate_key_covariances_multi  # noqa: E402
from kr.qwen_scratch import amp_dtype_safe, atomic_json_gz  # noqa: E402

ARMS = ("vanilla_ft", "contrastive_drega_ft")


def mean_std(values: list[float]) -> dict[str, float]:
    """Return mean and sample standard deviation (ddof=1 when n > 1)."""
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    mu = sum(values) / n
    if n == 1:
        return {"mean": mu, "std": 0.0, "n": 1}
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    return {"mean": mu, "std": math.sqrt(var), "n": n}


def aggregate_seed_summaries(seed_summaries: list[dict]) -> dict:
    """Compute publication-ready mean +/- std tables across replicated seeds."""
    agg: dict[str, dict] = {}
    for arm in ARMS:
        agg[arm] = {
            "wt2_val_ppl": mean_std([s["methods"][arm]["wikitext2_val_ppl"] for s in seed_summaries]),
            "mean_rank": mean_std([s["geometry"][arm]["mean_rank"] for s in seed_summaries]),
            "mean_para_cos": mean_std([s["geometry"][arm]["mean_para_cos"] for s in seed_summaries]),
            "mean_nb_overlap": mean_std([s["geometry"][arm]["mean_nb_overlap"] for s in seed_summaries]),
            "mean_sv_overlap": mean_std([s["geometry"][arm]["mean_sv_overlap"] for s in seed_summaries]),
            "mean_sir_nb": mean_std([s["geometry"][arm]["mean_sir_neighborhood"] for s in seed_summaries]),
            "mean_sir_sv": mean_std([s["geometry"][arm]["mean_sir_same_value"] for s in seed_summaries]),
            "cf256_top1": mean_std([s["cf256"][arm]["final"]["edited_top1_retention"] for s in seed_summaries]),
            "cf256_gt": mean_std([s["cf256"][arm]["final"]["edited_gt_retention"] for s in seed_summaries]),
            "cf256_wave1_top1": mean_std(
                [s["cf256"][arm]["final"]["per_wave_retention"]["wave_1"]["top1"] for s in seed_summaries]
            ),
            "cf256_para_gt": mean_std([s["cf256"][arm]["final"]["paraphrase_gt_retention"] for s in seed_summaries]),
            "cf256_para_top1": mean_std([s["cf256"][arm]["final"]["paraphrase_top1_retention"] for s in seed_summaries]),
            "cf256_nb_gt": mean_std([s["cf256"][arm]["final"]["nb_gt_preservation"] for s in seed_summaries]),
            "cf256_nb_top1": mean_std([s["cf256"][arm]["final"]["nb_top1_preservation"] for s in seed_summaries]),
            "cf256_nb_kl": mean_std([s["cf256"][arm]["final"]["nb_mean_kl"] for s in seed_summaries]),
            "cf256_delta_ppl": mean_std([s["cf256"][arm]["final"]["delta_ppl"] for s in seed_summaries]),
            "cf256_post_sir_nb": mean_std([s["cf256"][arm]["post_256_geometry"]["mean_sir_neighborhood"] for s in seed_summaries]),
            "zsre_single_em": mean_std([s["zsre"][arm]["single"]["edit_em"] for s in seed_summaries]),
            "zsre_single_rep_em": mean_std([s["zsre"][arm]["single"]["rephrase_em"] for s in seed_summaries]),
            "zsre_single_rep_f1": mean_std([s["zsre"][arm]["single"]["rephrase_f1"] for s in seed_summaries]),
            "zsre_seq32_em": mean_std([s["zsre"][arm]["sequential"][-1]["edit_em"] for s in seed_summaries]),
            "zsre_seq32_f1": mean_std([s["zsre"][arm]["sequential"][-1]["edit_f1"] for s in seed_summaries]),
            "zsre_seq32_rep_em": mean_std([s["zsre"][arm]["sequential"][-1]["rephrase_em"] for s in seed_summaries]),
            "zsre_seq32_rep_f1": mean_std([s["zsre"][arm]["sequential"][-1]["rephrase_f1"] for s in seed_summaries]),
            "zsre_seq32_loc_f1": mean_std([s["zsre"][arm]["sequential"][-1]["locality_unchanged_f1"] for s in seed_summaries]),
        }
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-preset", choices=tuple(MODEL_PRESETS.keys()), default="qwen25_05b")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--direct-weight", type=float, default=0.10)
    parser.add_argument("--readout-interf-weight", type=float, default=0.15)
    parser.add_argument("--key-interf-weight", type=float, default=3.6)
    parser.add_argument("--pos-weight", type=float, default=1.8)
    parser.add_argument("--pos-margin", type=float, default=0.85)
    parser.add_argument("--stmt-ebm-weight", type=float, default=0.15)
    parser.add_argument("--key-top-k", type=int, default=8)
    parser.add_argument("--ridge-scale", type=float, default=0.05)
    parser.add_argument("--edited-cov-weight", type=float, default=0.5)
    parser.add_argument("--calibrated-cap", type=float, default=None)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--edit-step-size", type=float, default=0.15)
    parser.add_argument("--mt-budget", type=float, default=1.2)
    parser.add_argument("--mt-step-size", type=float, default=0.20)
    parser.add_argument("--mt-edit-steps", type=int, default=25)
    parser.add_argument("--waves", type=int, default=4)
    parser.add_argument("--wave-size", type=int, default=64)
    parser.add_argument("--zsre-single-n", type=int, default=64)
    parser.add_argument("--zsre-seq-n", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/multiseed_continual"))
    args = parser.parse_args()

    preset = MODEL_PRESETS[args.model_preset]
    cal_cap = preset.default_calibrated_cap if args.calibrated_cap is None else float(args.calibrated_cap)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if preset.name == "llama32_1b" and is_low_vram_gpu(device):
        args.batch_size = min(args.batch_size, 4)
        args.pair_batch_size = min(args.pair_batch_size, 4)

    model, tokenizer, resolved_repo = load_preset_model_and_tokenizer(preset, device=device, model_dtype=torch.float32)
    pad_id = int(tokenizer.pad_token_id)
    prepend_bos = tokenizer.bos_token_id is not None
    period_ids = tokenizer.encode(".", add_special_tokens=False)
    period_id = int(period_ids[0]) if period_ids else int(tokenizer.eos_token_id)
    proj_dtype = choose_projector_dtype(device, preset.expected_intermediate_size)
    print(
        f"MS_INIT preset={preset.name} repo={resolved_repo} seeds={seeds} cap={cal_cap} "
        f"device={torch.cuda.get_device_name()} amp={amp_dtype_safe(device)} proj_dtype={proj_dtype}",
        flush=True,
    )

    train_chunks = build_wikitext_chunks_for_tokenizer(tokenizer, "train", args.seq_len, max_chunks=2500, prepend_bos=prepend_bos)
    val_chunks = build_wikitext_chunks_for_tokenizer(tokenizer, "validation", args.seq_len, max_chunks=128, prepend_bos=prepend_bos)
    train_pairs, eval_candidates = load_disjoint_counterfact_pools(
        tokenizer, max_eval_candidates=5500, max_train_pairs=5000, train_tail_eval_rows=4500, prepend_bos=prepend_bos
    )
    train_subjects = {p["subject"].strip().lower() for p in train_pairs}
    zsre_all = load_zsre_multitoken_cases(
        tokenizer, excluded_subjects=train_subjects, max_cases=128, min_answer_tokens=2, max_answer_tokens=8, prepend_bos=prepend_bos
    )

    ckpt_dir = args.output_dir / "ckpts"
    base_slice_path = ckpt_dir / "base_trainable.pt"
    if not base_slice_path.exists():
        save_trainable_slice(model, base_slice_path, preset.trainable_start_layer)

    meta = {
        "complete": False,
        "preset": preset.name,
        "resolved_model_id": resolved_repo,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype_safe(device)),
        "projector_dtype": str(proj_dtype),
        "calibrated_6l_cap": cal_cap,
        "mt_budget": args.mt_budget,
        "key_layers": list(preset.key_layers),
        "drega_layers": list(preset.drega_layers),
        "num_groups": preset.num_groups,
        "seeds": seeds,
        "completed_seeds": [],
        "aggregate": None,
    }
    atomic_json_gz(args.output_dir / "multiseed_meta.json.gz", meta)

    seed_summaries: list[dict] = []
    for seed in seeds:
        args.seed = seed
        seed_started = time.perf_counter()
        print(f"MS_SEED_START seed={seed}", flush=True)

        known_sets: dict[str, set[int]] = {}
        methods: dict[str, dict] = {}
        fp: str | None = None

        for arm in ARMS:
            elapsed, diag, local_fp, saved_adapter = adapt_preset_arm(
                base_slice_path, model, preset, arm, train_chunks, train_pairs, period_id, pad_id, args, device
            )
            del saved_adapter
            if fp is not None and local_fp != fp:
                raise RuntimeError(f"Seed {seed}: LM batch sampling order mismatch across arms")
            fp = local_fp
            val_ppl = evaluate_wikitext_ppl(model, val_chunks, device)
            known = filter_known_cases(model, eval_candidates, pad_id, device)
            known_sets[arm] = set(known)
            methods[arm] = {
                "train_seconds": elapsed,
                "wikitext2_val_ppl": val_ppl,
                "cf_known_top1": len(known),
                "diagnostics": diag,
            }
            save_trainable_slice(model, ckpt_dir / f"s{seed}_{arm}.pt", preset.trainable_start_layer)
            print(f"MS_ARM_READY seed={seed} arm={arm} ppl={val_ppl:.3f} known={len(known)} time={elapsed:.1f}s", flush=True)

        common_ft = sorted(set.intersection(*(known_sets[a] for a in ARMS)))
        total_edits = args.waves * args.wave_size
        if len(common_ft) < total_edits:
            raise RuntimeError(f"Seed {seed}: insufficient common_ft ({len(common_ft)} < {total_edits})")
        order = torch.randperm(len(common_ft), generator=torch.Generator().manual_seed(seed + 9191)).tolist()
        cf_cases = [eval_candidates[common_ft[i]] for i in order[:total_edits]]
        cf_waves = [cf_cases[w * args.wave_size : (w + 1) * args.wave_size] for w in range(args.waves)]

        z_order = torch.randperm(len(zsre_all), generator=torch.Generator().manual_seed(seed + 4441)).tolist()
        zsre_single = [zsre_all[i] for i in z_order[: args.zsre_single_n]]
        zsre_seq = zsre_single[: args.zsre_seq_n]

        geometry: dict[str, dict] = {}
        cf256: dict[str, dict] = {}
        zsre_out: dict[str, dict] = {}

        for arm in ARMS:
            arm_path = ckpt_dir / f"s{seed}_{arm}.pt"
            load_trainable_slice(model, arm_path)
            geom = measure_multilayer_key_geometry(model, cf_cases[:64], preset.key_layers, pad_id, device)
            geometry[arm] = geom

            # 4 x 64 = 256 cumulative CounterFact edits with continual covariance refresh (strict control!)
            mw = run_multiwave_sleep_loop(
                model,
                cf_waves,
                train_chunks,
                val_chunks,
                evaluate_wikitext_ppl,
                pad_id,
                condition="cov_refresh_only",
                layer_indices=preset.key_layers,
                drega_layers=preset.drega_layers,
                num_groups=preset.num_groups,
                projector_dtype=proj_dtype,
                ridge_scale=args.ridge_scale,
                edited_cov_weight=args.edited_cov_weight,
                max_total_norm=cal_cap,
                step_size=args.edit_step_size,
                edit_steps=args.edit_steps,
                device=device,
                seed=seed,
            )
            post_geom = measure_multilayer_key_geometry(model, cf_cases[:64], preset.key_layers, pad_id, device)
            cf256[arm] = {
                "final": mw["stages"][-1],
                "stages": mw["stages"],
                "base_ppl": mw["base_ppl"],
                "elapsed_seconds": mw["elapsed_seconds"],
                "post_256_geometry": {
                    "mean_rank": post_geom["mean_rank"],
                    "mean_para_cos": post_geom["mean_para_cos"],
                    "mean_nb_overlap": post_geom["mean_nb_overlap"],
                    "mean_sir_neighborhood": post_geom["mean_sir_neighborhood"],
                    "mean_sir_same_value": post_geom["mean_sir_same_value"],
                },
            }

            # Reload clean adapted arm weights for zero-shot multi-token ZsRE @32
            load_trainable_slice(model, arm_path)
            covs = estimate_key_covariances_multi(model, train_chunks, preset.key_layers, device, batch_size=8, max_chunks=24)
            projectors, _ = build_nullspace_projectors_multi(
                covs, ridge_scale=args.ridge_scale, projector_dtype=proj_dtype, free_covs=True
            )
            del covs
            zsre_out[arm] = run_zsre_multitoken_eval(
                model,
                zsre_single,
                zsre_seq,
                preset.key_layers,
                projectors,
                tokenizer,
                pad_id,
                max_total_norm=args.mt_budget,
                step_size=args.mt_step_size,
                edit_steps=args.mt_edit_steps,
                device=device,
            )
            del projectors
            torch.cuda.empty_cache()

            f256 = cf256[arm]["final"]
            z32 = zsre_out[arm]["sequential"][-1]
            print(
                f"MS_SEED_ARM_DONE seed={seed} arm={arm} "
                f"SIR_nb={geom['mean_sir_neighborhood']:.2f} "
                f"CF256(t1={f256['edited_top1_retention']:.3f},w1={f256['per_wave_retention']['wave_1']['top1']:.3f},"
                f"para={f256['paraphrase_gt_retention']:.3f}/{f256['paraphrase_top1_retention']:.3f},"
                f"nb_t1={f256['nb_top1_preservation']:.3f},nbKL={f256['nb_mean_kl']:.3f},dPPL={f256['delta_ppl']:+.3f}) "
                f"ZsRE32(em={z32['edit_em']:.3f},repEM={z32['rephrase_em']:.3f})",
                flush=True,
            )
            if arm_path.exists():
                arm_path.unlink()

        gc.collect()
        seed_payload = {
            "complete": True,
            "preset": preset.name,
            "seed": seed,
            "sampling_sha256": fp,
            "common_known_ft": len(common_ft),
            "cf_case_ids_hash": hashlib.sha256(",".join(str(c["case_id"]) for c in cf_cases).encode()).hexdigest()[:16],
            "zsre_case_ids_hash": hashlib.sha256(",".join(str(c["case_id"]) for c in zsre_single).encode()).hexdigest()[:16],
            "calibrated_6l_cap": cal_cap,
            "elapsed_seconds": time.perf_counter() - seed_started,
            "methods": methods,
            "geometry": geometry,
            "cf256": cf256,
            "zsre": zsre_out,
        }
        sz = atomic_json_gz(args.output_dir / f"seed{seed}_result.json.gz", seed_payload)
        seed_summaries.append(seed_payload)
        meta["completed_seeds"].append(seed)
        meta["aggregate"] = aggregate_seed_summaries(seed_summaries)
        atomic_json_gz(args.output_dir / "multiseed_meta.json.gz", meta)
        print(f"MS_SEED_COMPLETE seed={seed} sz={sz}B elapsed={seed_payload['elapsed_seconds']:.1f}s", flush=True)

    meta["complete"] = True
    atomic_json_gz(args.output_dir / "multiseed_meta.json.gz", meta)
    print("MULTISEED_BENCHMARK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
