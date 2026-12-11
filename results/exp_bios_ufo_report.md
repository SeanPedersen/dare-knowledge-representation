# BioS direct DREGA and UFO comparison

Status: **complete.** Full-size L4 smoke passed, three paired seeds trained and evaluated, compact artifacts collected and verified, VM stopped, checkpoints discarded.

The five no-dropout arms are vanilla, the prior side-tap DREGA, direct channel-partitioned residual DREGA, selective intercomponent UFO, and the same UFO trained non-selectively. For each seed they share backbone initialization, data, sampling generator, 1,600 training steps, weight decay, held-out entity split and edit procedure. Direct DREGA uses eight channel partitions of the actual unchanged residual at a per-sequence readout position in the last two blocks; it adapts the WikiText direct formulation to one position per biography sequence. UFO observes the two corresponding MLP GELU activation vectors at that position, batch-normalizes features per layer, and trains a two-dimensional bottleneck organizer with layer metadata. The position is the colon after `Answer` for questions and the final non-padding input token otherwise. The selective organizer updates on the 25%-to-10% lowest-error rows per layer, while the primary model sees reconstruction loss on all rows, with 250–500-step warmup. Non-selective uses all rows. This is a task adaptation of the UFO authors' intercomponent method; see https://github.com/fl97inc/are-ufos-real.

All arms edit the same single matrix (`blocks.2.mlp.2.weight`) with the same 25-step projected gradient procedure and step size, from a restored pre-edit copy. Caps are Frobenius-norm budgets, not step counts. Success requires the new value to be the argmax with probability at least 0.8. Because the readout matrix is shared by every fact, some collateral damage into entities holding the same old value is structurally expected; this design measures plasticity directly but cannot separate "the representation is modular" from "this one matrix is shared".

The smoke verified five matched backbone initializations and sampled row fingerprints, finite losses, nonzero side/direct auxiliary backbone gradients, fact extraction and held-out entities, checkpoint reloads, edit reset and update caps. The scheduled UFO loss is zero during its first two smoke steps; a separate nonzero-loss gradient check gave backbone norm 0.03853, and both organizers updated. Selection fractions were 0.25 and 1.0. Checkpoints stayed on the VM.

The first sweep was stopped after a control-baseline reset error was found: edits themselves started from original weights, but the control measurements for later facts were made before undoing the preceding edit. Its seed-0 artifacts are retained under `results/bios_ufo_invalid_reset/` and are **invalid for collateral-damage analysis**. The runner now restores and verifies the matrix before control measurements for every fact, and the full-size smoke tests that controls return to identical original logits across consecutive facts. The reported sweep is the fresh one.

## Pre-edit model quality

| seed | vanilla | side-tap DREGA | direct DREGA | UFO selective | UFO all |
|---|---|---|---|---|---|
| canonical accuracy | 0.966 / 0.966 / 0.966 | 0.965 / 0.973 / 0.969 | 0.954 / 0.926 / 0.889 | 0.953 / 0.946 / 0.943 | 0.949 / 0.953 / 0.948 |
| held-out accuracy | 0.964 / 0.948 / 0.953 | 0.969 / 0.945 / 0.958 | 0.814 / 0.716 / 0.765 | 0.948 / 0.929 / 0.936 | 0.935 / 0.940 / 0.944 |
| known in both forms / 800 | 764 / 752 / 755 | 766 / 751 / 760 | 637 / 559 / 592 | 749 / 732 / 742 | 738 / 749 / 742 |
| train seconds | 23.7 / 23.9 / 24.0 | 61.6 / 61.6 / 61.1 | 49.1 / 49.1 / 48.7 | 30.1 / 30.2 / 30.2 | 30.2 / 30.3 / 30.1 |

Direct DREGA degrades the model itself: low canonical accuracy, a large canonical-to-held-out gap, and the lowest both-forms coverage. Its editing numbers below therefore describe a much weaker model. Side-tap DREGA costs roughly 2.6x the vanilla training time at this scale.

## Target success (out of 144 edits = 3 seeds x 48 facts)

| cap | vanilla | side-tap DREGA | direct DREGA | UFO selective | UFO all |
|---|---|---|---|---|---|
| 0.1 | 0 | 0 | 0 | 63 | 5 |
| 0.3 | 1 | 2 | 1 | 144 | 116 |
| 0.5 | 9 | 27 | 11 | 144 | 143 |
| 0.7 | 54 | 87 | 62 | 144 | 144 |
| 1.0 | 127 | 137 | 130 | 144 | 144 |

Success **and** held-out-form generalization at cap 0.7: 50 / 66 / 53 / 144 / 144. At cap 1.0: 121 / 127 / 116 / 144 / 144.

Per-seed side-tap DREGA minus vanilla at cap 0.7 is +8, +26, -1: seed 1 carries the aggregate, so the mid-budget advantage is directional but not established. At cap 1.0 the difference is +4, +4, +2 against saturation. Direct DREGA differs from vanilla by -4, +15, -3 at cap 0.7.

## Locality controls at cap 0.7 and 1.0

Old-value neighbours preserved among control rows that were correct before the edit:

| cap | vanilla | side-tap DREGA | direct DREGA | UFO selective | UFO all |
|---|---|---|---|---|---|
| 0.7 all control rows | 95.8% | 93.7% | 94.1% | 0.0% | 0.3% |
| 0.7 only successful edits | 94.7% | 90.7% | 92.7% | 0.0% | 0.3% |
| 1.0 all control rows | 88.5% | 80.0% | 86.8% | 0.0% | 0.3% |
| 1.0 only successful edits | 86.4% | 79.2% | 85.7% | 0.0% | 0.3% |

Conditional on success, side-tap DREGA is modestly leakier (roughly 2-4 naive standard errors), and its larger total collateral is mostly a consequence of succeeding more often rather than of each edit being more destructive. There is no locality advantage for any DREGA variant in this arm.

Same-entity-other-attribute preservation at cap 0.7 is 99.8-100% for vanilla, side-tap DREGA and direct DREGA, 0% for selective UFO and 58.7% for non-selective UFO. At cap 0.1, selective UFO already destroys 63% of shared-old-value controls while preserving 98.9% of the same entity's other attributes, which points to value-token-level readout surgery rather than fact-level editing.

## Conclusions

- **Side-tap DREGA increases plasticity, not isolation.** Facts become easier to rewrite per unit weight-norm and the edit generalizes to the held-out question form, with no clean-accuracy cost. The locality premise is unsupported: at matched success it is slightly leakier than vanilla.
- **Direct DREGA is a negative result** on this task. It hurts fact accuracy and canonical-to-paraphrase generalization before editing is considered, and shows no editing advantage.
- **UFO is not a locality method.** It establishes that the model is editable almost arbitrarily at tiny budgets and reveals the failure mode: edits generalize to every entity holding the old value while the target entity's other attributes survive. Non-selective UFO is milder but still far leakier than any DREGA arm.
- **Caveat on interpretation:** all arms edit one shared readout matrix with no addressing key. Follow-ups that would separate modularity from shared-matrix leakage: edit the DREGA tap or the UFO organizer instead of the trunk, report locality at matched success by paired sampling, and zero the UFO organizer at evaluation to test whether its editability advantage is a real representational change or a shortcut path.
