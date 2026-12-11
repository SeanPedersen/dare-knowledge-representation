"""Summarise the on-path slot-memory comparison, including the geometry covariates.

Reports, per arm and edit regime, target success, held-out-form generalisation and
control preservation at matched success, then relates leakage to the measured readout
overlap. Writes ``results/slotmem/summary.json``.
"""

from __future__ import annotations

import gzip
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "slotmem_v2"
ARMS = (
    "vanilla",
    "side_drega",
    "direct_fixed",
    "onpath_dense",
    "onpath_top1",
    "onpath_dense_nodrega",
    "onpath_top1_nodrega",
)
# Kept local so this stays importable without torch (the VM runs the torch tests).
MEMORY_ARMS = ("onpath_dense", "onpath_top1", "onpath_dense_nodrega", "onpath_top1_nodrega")
CONTROL_GROUPS = (
    "same_entity_other_attributes",
    "other_entities_old_value",
    "other_entities_new_value",
    "unrelated_facts",
)
MATCHED_BUDGET = "0.7"
SLOT_MATCHED_BUDGET = "8"


def load(path: Path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def targets(arm: str) -> tuple[str, ...]:
    return ("shared", "slot") if arm in MEMORY_ARMS else ("shared",)


def mean(values):
    present = [value for value in values if value is not None]
    return statistics.mean(present) if present else None


def budget_key(budget: float) -> str:
    return f"{budget:g}"


def control_summary(selected: list[dict], group: str) -> dict | None:
    """Preservation for one control group, overall and among successful edits."""
    entries = [row["controls"].get(group) for row in selected]
    entries = [entry for entry in entries if entry is not None]
    if not entries:
        return None
    successful = [
        row["controls"][group]
        for row in selected
        if row["success"] and group in row["controls"]
    ]
    correct = sum(entry["pre_correct"] for entry in entries)
    preserved = sum(entry["preserved"] for entry in entries)
    success_correct = sum(entry["pre_correct"] for entry in successful)
    success_preserved = sum(entry["preserved"] for entry in successful)
    return {
        "n": sum(entry["n"] for entry in entries),
        "pre_correct": correct,
        "preserved": preserved,
        "preserved_rate": preserved / correct if correct else None,
        "among_successful": {
            "pre_correct": success_correct,
            "preserved": success_preserved,
            "preserved_rate": success_preserved / success_correct if success_correct else None,
        },
        "mean_kl": mean([entry["mean_kl"] for entry in entries]),
    }


def budget_summary(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "success": sum(row["success"] for row in rows),
        "success_and_heldout": sum(row["success"] and row["alternate_predicts_new"] for row in rows),
        "heldout_argmax_new": sum(row["alternate_predicts_new"] for row in rows),
        "mean_steps": mean([row["steps"] for row in rows]),
        "mean_update_norm": mean([row["weight_delta_norm"] for row in rows]),
        "slot_agreement": mean([row["slot_agreement"] for row in rows]),
        "controls": {group: control_summary(rows, group) for group in CONTROL_GROUPS},
    }


def summarise_seed(results_dir: Path, seed: int) -> dict | None:
    meta_path = results_dir / f"seed{seed}_meta.json.gz"
    if not meta_path.exists():
        return None
    meta = load(meta_path)
    summary = {
        "geometry": meta.get("geometry", {}),
        "edited_fact_routing": meta.get("edited_fact_routing", {}),
        "methods": {},
    }
    for arm in ARMS:
        for target in targets(arm):
            path = results_dir / f"seed{seed}_{arm}_{target}.json.gz"
            if not path.exists():
                continue
            payload = load(path)
            rows = payload["edits"]
            budgets = {}
            for budget in sorted({row["budget"] for row in rows}):
                selected = [row for row in rows if row["budget"] == budget]
                budgets[budget_key(budget)] = budget_summary(selected)
            summary["methods"][f"{arm}:{target}"] = {
                "complete": bool(payload.get("complete")),
                "budgets": budgets,
            }
        if arm in meta.get("methods", {}):
            entry = meta["methods"][arm]
            key = f"{arm}:shared"
            summary["methods"].setdefault(key, {"budgets": {}})
            summary["methods"][key].update(
                {
                    "train_seconds": entry.get("train_seconds"),
                    "canonical_accuracy": entry.get("canonical_accuracy"),
                    "heldout_accuracy": entry.get("heldout_accuracy"),
                    "known_both_forms": entry.get("known_both_forms"),
                }
            )
    return summary


def overlap_vs_leakage(summary: dict) -> list[dict]:
    """Relate readout overlap to old-value damage among successful edits."""
    rows = []
    for arm in ARMS:
        geometry = summary["geometry"].get(arm, {})
        budgets = summary["methods"].get(f"{arm}:shared", {}).get("budgets", {})
        entry = budgets.get(MATCHED_BUDGET)
        if not geometry or entry is None:
            continue
        controls = (entry["controls"].get("other_entities_old_value") or {}).get("among_successful", {})
        rows.append(
            {
                "arm": arm,
                "effective_rank": geometry.get("effective_rank"),
                "mean_absolute_overlap": geometry.get("mean_absolute_overlap"),
                "collision_rate": geometry.get("collision_rate"),
                "old_value_preserved_among_successful": controls.get("preserved_rate"),
                "success_at_matched_budget": entry["success"],
            }
        )
    return rows


def main(results_dir: Path = DEFAULT_RESULTS) -> None:
    seeds = {}
    for seed in range(4):
        summary = summarise_seed(results_dir, seed)
        if summary is not None:
            seeds[str(seed)] = summary
    if not seeds:
        raise SystemExit(f"No completed seeds in {results_dir}")

    output = {
        "seeds": seeds,
        "geometry_vs_leakage": {
            seed: overlap_vs_leakage(summary) for seed, summary in seeds.items()
        },
    }
    (results_dir / "summary.json").write_text(
        json.dumps(output, separators=(",", ":"), allow_nan=False)
    )

    print(f"seeds {sorted(seeds)}\n")
    for seed, summary in seeds.items():
        print(f"=== seed {seed} ===")
        print(f"{'arm:target':26}{'cap':>5}{'succ':>6}{'s&h':>6}{'oldval':>8}{'|succ':>8}{'ovKL':>7}{'overlap':>9}{'rank':>7}")
        for arm in ARMS:
            for target in targets(arm):
                entry = summary["methods"].get(f"{arm}:{target}", {})
                budgets = entry.get("budgets", {})
                key = MATCHED_BUDGET if target == "shared" else (SLOT_MATCHED_BUDGET if SLOT_MATCHED_BUDGET in budgets else MATCHED_BUDGET)
                if key not in budgets:
                    continue
                matched = budgets[key]
                controls = matched["controls"].get("other_entities_old_value") or {}
                among = controls.get("among_successful", {})
                geometry = summary["geometry"].get(arm, {})
                print(
                    f"{arm + ':' + target:26}"
                    f"{key:>5}"
                    f"{matched['success']:>6}"
                    f"{matched['success_and_heldout']:>6}"
                    f"{_percent(controls.get('preserved_rate')):>8}"
                    f"{_percent(among.get('preserved_rate')):>8}"
                    f"{_number(controls.get('mean_kl')):>7}"
                    f"{_number(geometry.get('mean_absolute_overlap')):>9}"
                    f"{_number(geometry.get('effective_rank')):>7}"
                )
        print()


def _percent(value) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _number(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


if __name__ == "__main__":
    main()
