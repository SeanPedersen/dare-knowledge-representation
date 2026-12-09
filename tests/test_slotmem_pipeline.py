"""CPU end-to-end check of the v2 runner itself, not just its modules.

Runs the real ``train_arm`` and ``run_edits`` code paths on a tiny model so that a
mistake in the harness is caught before a GPU sweep starts.
"""

import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from kr.bios_arms import ARM_NAMES, MEMORY_ARMS, arm_targets  # noqa: E402
from kr.bios_editing import profiles_from_corpus, question_prefix  # noqa: E402
from kr.lm import build_factual_lm_corpus  # noqa: E402

import exp_bios_ufo_v2 as runner  # noqa: E402

DIM = 64
LAYERS = 4
HEADS = 4


def test_runner_end_to_end_on_cpu(tmp_path):
    device = torch.device("cpu")
    corpus = build_factual_lm_corpus(num_known_people=24, num_unknown_people=8, seed=42)
    profiles = profiles_from_corpus(corpus)
    test_indices = list(range(12, 24))

    args = Namespace(
        seed=0,
        steps=2,
        batch_size=8,
        dim=DIM,
        max_edits=2,
        edit_steps=2,
        edit_step_size=0.2,
        slot_edit_step_size=0.5,
        budgets="0.1,0.3",
        slot_budgets="0.1,0.3",
        smoke=False,
        output_dir=tmp_path / "results",
        checkpoint_dir=tmp_path / "checkpoints",
        test_indices=test_indices,
    )
    args.output_dir.mkdir(parents=True)
    args.checkpoint_dir.mkdir(parents=True)

    data = torch.cat((corpus.train_ids, corpus.train_ids[:16]))
    backbone = runner.build_shared_backbone(corpus, DIM, LAYERS, HEADS, args.seed, device)

    models = {}
    for name in ARM_NAMES:
        model = runner.build_arm(name, corpus, DIM, LAYERS, HEADS, backbone, device)
        elapsed, diagnostics, fingerprint, aux_stats = runner.train_arm(model, name, data, corpus, args, device)
        assert elapsed >= 0
        assert fingerprint
        model.eval()
        models[name] = model
        for step in ("1", "2"):
            if step in diagnostics:
                assert diagnostics[step]["loss"] == diagnostics[step]["loss"]

    chosen = [(test_indices[0], 0, profiles[test_indices[1]].values[0]), (test_indices[2], 1, profiles[test_indices[3]].values[1])]
    routes = runner.resolve_edit_facts(models, profiles, chosen, corpus, device)
    for name in ARM_NAMES:
        if name not in MEMORY_ARMS:
            assert name not in routes
            continue
        assert len(routes[name]) == len(chosen)
        for value in routes[name].values():
            assert 0 <= value["slot"] < models[name].memory.num_slots

    for name, target in (("vanilla", "shared"), ("onpath_top1", "slot"), ("onpath_dense", "shared")):
        assert target in arm_targets(name)
        collected = runner.run_edits(models, name, target, chosen, routes, profiles, corpus, args, device)
        assert collected["complete"]
        assert len(collected["edits"]) == len(chosen) * 2
        for edit in collected["edits"]:
            assert edit["weight_delta_norm"] <= edit["budget"] + 1e-5
            assert "other_entities_old_value" in edit["controls"]
        written = args.output_dir / f"seed{args.seed}_{name}_{target}.json"
        assert written.exists()


def test_slot_target_changes_the_answer_for_the_routed_fact(tmp_path):
    """The keyed target must be able to move the answer it is scoped to."""
    device = torch.device("cpu")
    corpus = build_factual_lm_corpus(num_known_people=24, num_unknown_people=8, seed=42)
    profiles = profiles_from_corpus(corpus)
    with torch.no_grad():
        reference = runner.build_arm("vanilla", corpus, DIM, LAYERS, HEADS, None, device)
    backbone = {key: value.clone() for key, value in reference.state_dict().items()}
    model = runner.build_arm("onpath_top1", corpus, DIM, LAYERS, HEADS, backbone, device)
    model.eval()

    prefix = question_prefix(profiles[0], 0, corpus.vocab)
    aux, _, _ = runner.forward_probes(model, [prefix], corpus, device)
    slot = int(aux["memory"].route[0])
    with torch.no_grad():
        before = runner.answer_logits(model, [prefix], corpus.pad_id, device).clone()
        model.memory.up_w[slot].add_(torch.randn_like(model.memory.up_w[slot]) * 5.0)
        after = runner.answer_logits(model, [prefix], corpus.pad_id, device)
    assert not torch.allclose(before, after), "a large edit to the routed slot must reach the answer"
