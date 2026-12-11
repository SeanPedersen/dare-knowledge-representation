"""Gate 2 comparison: print a markdown table of FineWeb pilot arms (PPL, MC, PTQ, outliers, editing).

Usage: python experiments/compare_fineweb_gate2.py results/fineweb_scratch_pilot/seed0_{vanilla,drega_strong,drega_allL_kneg035}.json.gz
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

PCT = 100.0
PTQ_VARIANTS = ("w4a16_g128", "w4a16_perch", "w4a8_g128")


def load_arm(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _outlier_range(outliers: dict, key: str) -> str:
    vals = [layer[key] for layer in outliers.values()]
    return f"{min(vals):.2f}–{max(vals):.2f}" if vals else "n/a"


def _cf_cells(final: dict) -> str:
    if not final:
        return "n/a"
    w1 = final.get("wave_retention", {}).get("wave_1", {}).get("efficacy_top1", 0.0)
    return (
        f"{PCT * final['efficacy_gt']:.1f}/{PCT * final['efficacy_top1']:.1f} | "
        f"{PCT * final['generalization_gt']:.1f}/{PCT * final['generalization_top1']:.1f} | "
        f"{PCT * final['specificity_gt_all']:.1f} | {final['nb_mean_kl']:.3f} | {PCT * w1:.1f} | "
        f"{final['delta_ppl']:+.2f} | {final['cumulative_delta_norm']:.2f}"
    )


def summarize(name: str, payload: dict) -> dict[str, str]:
    """Flatten one arm's payload into display cells."""
    ev = payload["eval"]
    quant = ev["quantization"]["quant_ppl"]
    outliers = ev["quantization"]["outliers"]
    geom = ev["subject_key_geometry"]
    zsre = ev["zsre_alphaedit"]["final"]
    return {
        "arm": name,
        "ms_step": f"{payload['train']['steady_ms_per_step']:.1f}",
        "layers": ",".join(sorted(outliers, key=int)),
        "ppl": f"{ev['ppl']['fineweb_val']:.2f} / {ev['ppl']['wt103_val']:.2f} / {ev['ppl']['wt2_val']:.2f}",
        "mc": f"{PCT * ev['mc_benchmarks'].get('mean', 0.0):.1f}",
        "quant": " / ".join(f"{quant[k]['rel_pct']:+.2f}" for k in PTQ_VARIANTS),
        "quant_ppl": " / ".join(f"{quant[k]['ppl']:.3f}" for k in PTQ_VARIANTS),
        "resK": _outlier_range(outliers, "res_kurtosis"),
        "keyK": _outlier_range(outliers, "key_kurtosis"),
        "geom": f"{geom['mean_rank']:.1f} / {geom['mean_sir_neighborhood']:.2f} / {geom['mean_sir_same_value']:.2f}",
        "cf_ae": _cf_cells(ev["cf_alphaedit"]["final"]),
        "cf_encore": _cf_cells(ev["cf_encore"]["final"]),
        "cf_encore_cal": _cf_cells(ev.get("cf_encore_cal", {}).get("final", {})),
        "zsre": (
            f"{PCT * zsre['efficacy_tok']:.1f}/{PCT * zsre['efficacy_exact']:.1f} | "
            f"{PCT * zsre['generalization_tok']:.1f}/{PCT * zsre['generalization_exact']:.1f} | "
            f"{PCT * zsre['specificity_tok']:.1f} | {PCT * zsre['gen_edit_f1']:.1f}/{PCT * zsre['gen_rephrase_f1']:.1f}"
        ),
    }


def render(rows: list[dict[str, str]]) -> str:
    out = [
        "| Arm | ms/step | FW / WT103 / WT2 PPL | MC | W4g128 / W4ch / W4A8 | resK | keyK | outlier layers | Rank / SIR_nb / SIR_sv |",
        "| :-- | --: | --: | --: | --: | --: | --: | :-- | --: |",
    ]
    out += [
        f"| {r['arm']} | {r['ms_step']} | {r['ppl']} | {r['mc']} | {r['quant']} | {r['resK']} | {r['keyK']} | {r['layers']} | {r['geom']} |"
        for r in rows
    ]
    out += [
        "",
        "| Arm | WT103 PPL after W4g128 / W4ch / W4A8 |",
        "| :-- | --: |",
    ]
    out += [f"| {r['arm']} | {r['quant_ppl']} |" for r in rows]
    edit_header = "| Arm | Eff gt/t1 | Gen gt/t1 | Spec | nbKL | W1 | ΔPPL | ‖ΔW‖ |\n| :-- | --: | --: | --: | --: | --: | --: | --: |"
    for key, title in (("cf_ae", "AlphaEdit CF@500"), ("cf_encore", "ENCORE CF@500 (cap 5)"), ("cf_encore_cal", "ENCORE CF@500 (calibrated)")):
        out += ["", f"**{title}**", "", edit_header]
        out += [f"| {r['arm']} | {r[key]} |" for r in rows]
    out += ["", "**AlphaEdit ZsRE@500**", "", "| Arm | Eff tok/exact | Gen tok/exact | Spec | F1 edit/rephrase |", "| :-- | --: | --: | --: | --: |"]
    out += [f"| {r['arm']} | {r['zsre']} |" for r in rows]
    return "\n".join(out)


def render_layer_outliers(payloads: list[dict]) -> str:
    outliers_by_arm = [payload["eval"]["quantization"]["outliers"] for payload in payloads]
    layers = sorted({layer for outliers in outliers_by_arm for layer in outliers}, key=int)
    lines = [
        "",
        "**Per-layer residual / key kurtosis**",
        "",
        "| Layer | " + " | ".join(payload["arm"] for payload in payloads) + " |",
        "| --: | " + " | ".join(["--:"] * len(payloads)) + " |",
    ]
    for layer in layers:
        cells = []
        for outliers in outliers_by_arm:
            stats = outliers.get(layer)
            cells.append(f"{stats['res_kurtosis']:.2f} / {stats['key_kurtosis']:.2f}" if stats else "—")
        lines.append(f"| {layer} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    payloads = [load_arm(p) for p in paths]
    rows = [summarize(d["arm"], d) for d in payloads]
    print(render(rows))
    print(render_layer_outliers(payloads))


if __name__ == "__main__":
    main()
