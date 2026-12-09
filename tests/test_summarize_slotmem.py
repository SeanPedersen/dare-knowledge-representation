"""Checks for the slot-memory summariser, using fabricated artifacts.

Pure Python: no torch, so it can run anywhere the sweep output is read.
"""

import gzip
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import summarize_slotmem as summariser  # noqa: E402


def write_gzip(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":")).encode()))


def edit_row(budget: float, success: bool, heldout: bool, controls=None) -> dict:
    return {
        "fact_index": 0,
        "entity_index": 0,
        "attribute": "age",
        "parameter": "blocks.2.mlp.2.weight",
        "slot": None,
        "slot_agreement": None,
        "budget": budget,
        "steps": 3,
        "success": success,
        "target_probability": 0.9 if success else 0.1,
        "weight_delta_norm": budget,
        "alternate_predicts_new": heldout,
        "edit_seconds": 0.01,
        "controls": controls if controls is not None else {},
    }


def control(pre_correct: int, preserved: int, n: int = 10) -> dict:
    return {"n": n, "pre_correct": pre_correct, "preserved": preserved, "mean_kl": 0.5}


def build_artifacts(directory: Path) -> None:
    write_gzip(
        directory / "seed0_meta.json.gz",
        {
            "complete": True,
            "geometry": {"vanilla": {"effective_rank": 12.0, "mean_absolute_overlap": 0.25, "collision_rate": 0.5}},
            "methods": {
                "vanilla": {"train_seconds": 10.0, "canonical_accuracy": 0.95, "heldout_accuracy": 0.9, "known_both_forms": 700}
            },
        },
    )
    rows = [
        edit_row(0.7, True, True, {"other_entities_old_value": control(10, 8)}),
        edit_row(0.7, False, False, {"other_entities_old_value": control(10, 10)}),
    ]
    write_gzip(directory / "seed0_vanilla_shared.json.gz", {"complete": True, "edits": rows})


def test_summary_reports_matched_budget_and_missing_groups(tmp_path: Path | None = None):
    if tmp_path is not None:
        _check_summary_reports_matched_budget_and_missing_groups(Path(tmp_path))
        return
    with tempfile.TemporaryDirectory() as temp_dir:
        _check_summary_reports_matched_budget_and_missing_groups(Path(temp_dir))


def _check_summary_reports_matched_budget_and_missing_groups(directory: Path) -> None:
    build_artifacts(directory)
    summary = summariser.summarise_seed(directory, 0)
    assert summary is not None

    entry = summary["methods"]["vanilla:shared"]
    assert entry["canonical_accuracy"] == 0.95
    matched = entry["budgets"]["0.7"]
    assert matched["n"] == 2
    assert matched["success"] == 1
    assert matched["success_and_heldout"] == 1

    old_value = matched["controls"]["other_entities_old_value"]
    assert old_value["pre_correct"] == 20
    assert old_value["preserved"] == 18
    assert old_value["preserved_rate"] == 0.9
    assert old_value["among_successful"]["pre_correct"] == 10
    assert old_value["among_successful"]["preserved_rate"] == 0.8

    assert matched["controls"]["unrelated_facts"] is None, "absent groups must not crash"

    leakage = summariser.overlap_vs_leakage(summary)
    assert leakage and leakage[0]["arm"] == "vanilla"
    assert leakage[0]["old_value_preserved_among_successful"] == 0.8


def test_missing_seed_returns_none(tmp_path: Path | None = None):
    if tmp_path is not None:
        assert summariser.summarise_seed(Path(tmp_path), 3) is None
        return
    with tempfile.TemporaryDirectory() as temp_dir:
        assert summariser.summarise_seed(Path(temp_dir), 3) is None


def test_budget_keys_are_stable():
    assert summariser.budget_key(0.1) == "0.1"
    assert summariser.budget_key(0.7) == "0.7"
    assert summariser.budget_key(1.0) == "1"


if __name__ == "__main__":
    failures = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
                print("ok", name)
            except AssertionError as error:
                failures += 1
                print("FAIL", name, error)
    raise SystemExit(1 if failures else 0)
