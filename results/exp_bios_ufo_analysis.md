# DREGA, editing and modularity: what the BioS comparison actually established

Companion to `results/exp_bios_ufo_report.md` (the completed five-arm sweep). This document separates what was measured, what the measurements imply mechanistically, whether DREGA retains potential, and the experiment that would settle it.

## 1. What was measured

Five no-dropout arms on BioS (320 people, 5 attributes), 1,600 steps, three paired seeds, dropout 0:

- `vanilla`
- `side_drega` — residual-preserving off-path slot taps on blocks 2-3
- `direct_drega` — eight channel partitions of the readout-position residual
- `ufo_selective`, `ufo_all` — intercomponent UFO organizer on the same block-2/3 MLP GELU activations

Every arm was evaluated by the same operator: 25-step projected gradient descent on `blocks.2.mlp.2.weight`, capped by Frobenius norm, success = argmax equals the new value with probability at least 0.8. 48 shared-known facts per seed, caps 0.1-1.0.

Successful edits out of 144, and old-value-neighbour preservation at matched success:

| cap | vanilla | side DREGA | direct DREGA | UFO selective |
|---|---|---|---|---|
| 0.5 success | 9 | 27 | 11 | 144 |
| 0.7 success | 54 | 87 | 62 | 144 |
| 1.0 success | 127 | 137 | 130 | 144 |
| 0.7 preserved | 94.7% | 90.7% | 92.7% | 0.0% |
| 1.0 preserved | 86.4% | 79.2% | 85.7% | 0.0% |

## 2. The decisive structural fact: none of these methods has a write path

In `src/kr/lm.py:385-392` the answer is produced from the untouched residual:

```python
for idx, block in enumerate(self.blocks):
    x = block(x)
    if idx in self.drega_layers:
        drega_slots[idx] = self.drega_taps[str(idx)](x, valid_mask)
logits = self.lm_head(self.ln_f(x))
return logits, drega_slots, block_hiddens
```

`drega_slots` never re-enters `x`. They are consumed only by auxiliary losses in the experiment scripts. The same holds in `src/kr/llm.py:262-273` for the 81M RoPE model, and for `direct_energies` and the UFO organizer, which are likewise loss-only.

Three consequences follow directly from the code, not from the numbers:

1. **DREGA here is a regularizer, not a memory.** It shapes gradients and activations but cannot carry or address information at inference. Any claim of the form "facts live in slots, therefore they are separately editable" is untestable in this configuration, because nothing reads a slot to produce an answer.
2. **Assignment is dense.** `SequenceSlotDREGATap` pools with `softmax` over all T positions for each of K=8 slots (`src/kr/lm.py:326-332`). Every fact therefore uses every slot with different weights. There is no notion of "this fact's slot", so an edit cannot be scoped to one.
3. **The edit operator is a global full-matrix rewrite.** `edit_weight` perturbs all of a d_model x 4*d_model matrix that is applied at every token position of every sequence. Leakage into other entities that share the old value is not a tuning failure; it is what a globally shared operator does. Standard locate-then-edit methods avoid this by construction (ROME's update is rank-one keyed by the specific key).

So the sweep measured: *does a representation-shaping regularizer make a shared linear readout more or less locally perturbable?* That is a real question, and it has an answer. It is not the modularity question.

## 3. A single mechanism accounts for all five arms

Plasticity under a fixed operator norm and interference with other facts are both increasing functions of how compressed and linearly decodable the readout features are.

| arm | mechanism | decodability | edit success | leakage |
|---|---|---|---|---|
| vanilla | none | baseline | low | baseline |
| side DREGA | cross-slot decorrelation loss (off-path) | barely changed | + slightly, seed-dependent | slightly worse |
| direct DREGA | decorrelation of residual channel groups (off-path) | destroys paraphrase info | no gain | slightly worse |
| UFO selective | shared 2-d bottleneck across layers (off-path) | maximised | to ceiling at cap 0.3 | to ceiling |
| UFO all | same, all rows | maximised | to ceiling at cap 0.5 | to ceiling |

Predicted ordering is exactly the observed ordering: UFO maximises linear decodability and therefore maximises both axes; DREGA decorrelates but does not compress rank, so it moves neither; direct DREGA applies decorrelation to the tensor that carries the paraphrase information and breaks it instead.

The corollary, which reframes the project's objective: **leakage is governed by per-fact feature overlap at the readout position, not by cross-slot correlation.** `scale_free_factorization_loss` drives CKA from 0.88 to 0.001 while two facts can still collide in the same slot, because CKA is a second-order cross-slot statistic over the batch, not a measure of item separation.

The UFO failure signature supports the mechanism. At cap 0.1, selective UFO destroys 63% of shared-old-value controls while preserving 98.9% of the target entity's other attributes. Damage tracks the value token, not the entity: that is output-direction surgery, not fact editing.

## 4. What is reproducible, and what is fragile

Reproducible: DREGA edits are slightly leakier per successful edit. First pilot, 56/63 vanilla vs 52/65 DREGA; this sweep, 94.7% vs 90.7% at cap 0.7 and 86.4% vs 79.2% at cap 1.0. Two independent runs, same direction, similar magnitude.

Fragile: the editability gain. At cap 0.7 side DREGA minus vanilla is +8, +26, -1 across seeds; one seed carries the aggregate. At cap 1.0 it is +4, +4, +2 against saturation.

Also fragile: the first pilot's headline (11/12 vs 12/12 at cap 1.0) came from an evaluation whose control baseline leaked between facts, with unequal actual edit steps. After fixing the reset order and matching the procedure, the local signal reverses. With 48 facts and controls clustered by value, effective sample size is far below the nominal 280 controls.

## 5. Does DREGA have potential?

Split the claim, because the evidence splits cleanly.

**As a robustness and representation regularizer: yes.** Six controlled results, several multi-seed, spanning vision and language: 5.7x clean-trained PGD-10 robustness at 4/255 with no clean loss, +5.6 points under the gradient-free black-box Square Attack, PPL parity at CKA 0.003 in an 81M RoPE model, +9.5 points held-out QA at 13M with 6x tighter seed variance, scale-free decorrelation at zero identification-accuracy cost. None of these depend on the modularity story.

**As an editable modular architecture: unproven, and structurally impossible in its current form.** Off-path taps, dense softmax assignment, no key, no write scope. It also costs 2.6x training time at this scale (61.6 s vs 24.0 s) and +37% on WikiText for zero editing benefit.

The honest position is that DREGA's modularity framing has been carried by representation-level evidence while its editing claim has never been properly tested. The current implementation cannot test it.

## 6. Improvement plan

Ranked by expected information per GPU-hour. Items 1-3 are the experiment specified in section 7.

1. **Put the slots on the inference path.** Route the answer through slot values so that editing slot j has a defined, bounded scope. Without this the modularity hypothesis is unfalsifiable.
2. **Make assignment hard and sparse.** Top-1 (or top-2 with a capacity factor) plus a load-balancing loss. Then "fact -> slot" is a discrete property of the model and can be measured directly, including its stability across paraphrase.
3. **Replace decorrelation with an interference objective.** Optimize the quantity being scored: pairwise overlap of per-fact readout features, plus an edit-then-check term (one PGD step toward another value, penalised logit change on sampled other facts), plus a routing-entropy term. Decorrelation is a proxy; interference is the target.
4. **Repair direct DREGA rather than discarding it.** Its failure came from a lambda=0.2 decorrelation term on the residual itself, with held-out accuracy collapsing 0.95 to 0.72-0.81. It is a loss-weighting and tensor-placement defect, not an architectural dead end. Apply partition-then-mix so channel groups can recombine, restrict to the readout position, lower lambda, and gate on held-out form accuracy.
5. **Instrument the covariate, not just the outcome.** Log effective rank and mean per-fact overlap of readout features per arm. If success tracks decodability and leakage tracks overlap across arms, the theory in section 3 becomes quantitative and gives a design target: high rank for facts, low overlap between facts. No current loss optimises that combination.
6. **Fix the statistics.** Variance is fact-to-fact, so go from 48 to 64+ facts before adding seeds. Report locality at matched success via paired sampling. Use cluster-robust standard errors over value groups. Summarise as one scalar: success rate subject to at least 95% control preservation.
7. **Add the baseline that must be beaten.** A trivial keyed key-value store at the readout position. If on-path sparse slots cannot beat a KV store on success at 95% locality, the modularity claim has no legs whatever the mechanism.

## 7. The follow-up experiment (`exp_bios_ufo_v2.py`)

Five arms, identical primary loss and identical data for every arm:

| arm | readout | assignment | auxiliary loss | edit targets |
|---|---|---|---|---|
| `vanilla` | backbone only | - | - | shared |
| `side_drega` | backbone only | dense off-path | fac + EBM | shared |
| `onpath_dense` | backbone + slot memory | softmax over K=16 | fac + EBM + interference | shared, slot |
| `onpath_top1` | backbone + slot memory | straight-through top-1 + load balance | fac + EBM + interference + balance | shared, slot |
| `direct_fixed` | backbone only | partition-then-mix, layer 3, low lambda | fac + EBM | shared |

The slot memory is a keyed read/write path: per-slot write matrices `proj_w[j]` produce slot values, a content router selects a slot, and a per-slot vocabulary projection turns the selected value into answer logits. The router key is pooled content, not the last position, because training text is biography prose while probes are question form. A slot edit targets `proj_w[j*]` for the slot the fact actually routes to, so locality is bounded by routing collisions rather than by a shared matrix.

Two implementation decisions were fixed before any v2 run, both to stop the router from collapsing to a single slot (a collapse would reduce a "keyed" arm to the shared-matrix case the v1 sweep already covered):

- The routing key is layer-normalized before the router, and the router is initialized at Xavier scale, so routing depends on the direction of pooled content rather than on residual magnitude drift during training.
- The load-balance objective (`routing_balance_loss`) is applied to **both** on-path arms, not only to `onpath_top1`. The dense arm needs it for the same reason: a soft gate that always argmaxes to one slot is a one-slot memory with extra parameters.

Measurements added per seed: mean pairwise cosine overlap of readout features across distinct facts, effective rank of slot values, routing collision rate, and routing stability between the canonical and held-out question form.

Predictions, stated before running:

- If addressing is the missing ingredient, slot-scoped edits under `onpath_top1` show success at high locality, with residual leakage bounded by the collision rate, and they degrade roughly linearly with collisions.
- If the mechanism in section 3 is right, `onpath_*` arms show higher edit success than `vanilla` even under the shared target, together with higher overlap and proportionally higher leakage.
- If routing is not stable across paraphrase, slot edits will fail to transfer to the held-out form even when they succeed canonically. That is a finding about slot semantics, not a bug.
- `direct_fixed` should recover held-out accuracy to near vanilla; if it does not, channel-partitioned decorrelation of the residual is genuinely harmful rather than mis-weighted.

Falsification: if on-path top-1 slots with an interference objective show no locality advantage over vanilla at matched success, the modularity-for-editing thesis is dead at this scale and should be reported as a negative result. That is a bounded, decisive experiment.

### 7.1 The attribution control that decides whether DREGA deserves the credit

The five-arm sweep above can show that a keyed slot memory localises. It cannot show that
DREGA's objectives had anything to do with it, because the architecture alone might do all
the work. So two controls were added, run as a paired sweep (`launch_slotmem_attribution.py`)
on the same backbone, seed and edit facts as their DREGA counterparts:

| arm | architecture | routing | edit targets | auxiliary objective |
|---|---|---|---|---|
| `onpath_top1` | keyed slot memory | straight-through top-1 | shared, slot | fac + EBM + interference + balance + answer |
| `onpath_top1_nodrega` | identical | identical | identical | balance + answer only |
| `onpath_dense` | keyed slot memory | softmax | shared, slot | fac + EBM + interference + balance + answer |
| `onpath_dense_nodrega` | identical | identical | identical | balance + answer only |

Every DREGA geometric term (`scale_free_factorization_loss`, `drega_ebm_loss`, `slot_interference_loss`) is removed at once in the control while standard MoE load-balancing (`routing_balance_loss`) is kept on both arms so neither arm collapses to one slot; otherwise a collapse in `_nodrega` would confound DREGA with load-balancing hygiene.

### 7.2 Bug audit of the aborted first v2 run (`results/slotmem/`, retained)

The first seed-0 launch of `exp_bios_ufo_v2.py` failed its `0.85` quality gate (`onpath_dense: 0.09`, `onpath_top1: 0.0925`), while `vanilla` (`0.9725`), `side_drega` (`0.9788`), and `direct_fixed` (`0.9788`, held-out `0.9813`, effective rank `312.6`, overlap `0.0645`) all trained cleanly. Code audit uncovered seven concrete implementation defects, all fixed before the clean v2 rerun (`results/slotmem_v2/`):

1. **Causal future-token leakage in `SlotMemoryReadout.forward` (root cause of 9% collapse):** `RoutedSlotGPT.forward` passed the full `valid_mask` (`inp != pad_id`) into `slot_attn`, allowing the memory to attend to the ground-truth answer at `colon + 1` during training and inject it back into `colon`. At eval time, prefixes end at `Answer :`, collapsing accuracy to chance and `onpath_top1` rank to `1.35`. Fixed via `causal_prefix_mask(valid_mask, positions)` + strict non-leakage unit/smoke tests.
2. **Bio vs. QA slot-balance dilution:** Biography rows inject at `<eos>` (ignored by next-token CE) yet participated in `routing_balance_loss`, consuming ~12 slots and starving QA probes to 4 template-only slots (`{3:160, 9:160, 11:320, 14:160}`). Fixed by scoping balance and DREGA slot losses to QA rows when present.
3. **Software-emulated `bfloat16` on T4:** `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, slowing T4 training ~3x. Fixed by gating `bfloat16` on compute capability `>= 8` and adding `GradScaler` for `float16`.
4. **1D broadcast bug in `direct_fixed`:** `torch.eye(8) + 0.01 * torch.randn(8)` broadcast a 1D vector across rows instead of `(8, 8)`. Fixed to 2D init (and note `direct_fixed` acts on `SIDE_LAYERS = (2, 3)`).
5. **Memory readout amplitude scaling:** `self.up` was initialized at `std=0.02`, making `||memory.delta||` tiny relative to the backbone residual while `memory_answer_loss` remained blind to scale due to `ln_f`. Fixed to `std=slot_dim**-0.5` and instrumented `memory_only_canonical_accuracy` and `delta_to_residual_norm_ratio`.
6. **Attribution confound & unused parameters:** Dropped `memory_ebm` on `_nodrega` arms and retained `routing_balance_loss` on both DREGA and `_nodrega` arms.
7. **Collector mismatch & late quality gate:** `collect_bios_ufo_v2.py` expected `*_nodrega` files during the 5-arm sweep (which would have prevented VM shutdown on success), and `exp_bios_ufo_v2.py` ran edits before checking accuracy. Fixed both (`--min-accuracy 0.85` pre-edit gate; collector reads `arms` dynamically from `seed*_meta.json.gz`).

Predictions, stated before running:

- If DREGA's objectives matter for locality, the DREGA arms show a lower routing collision
  rate and lower old-value leakage **at matched success** than their `_nodrega` controls, on
  the keyed target. The pairing makes this a within-run comparison, not a between-run one.
- If the arms are indistinguishable, addressing alone explains the localisation and DREGA
  deserves no credit in this setting. That is still a useful result: it says the missing
  ingredient in v1 was the write path, not the decorrelation objective, and it redirects
  the thesis instead of defending it.
- A DREGA arm that is *less* plastic at the same cap but cleaner in leakage is a real, if
  narrower, win: it would mean the objectives trade editability for interference, which is
  the mechanism section 3 predicts.

What would not be a win, and will not be reported as one: higher success with equal
leakage, since that is the v1 side-tap result repeating itself; or better OOD detection,
which is a different claim from modularity.

## 8. Caveats

- This is a small 13M-parameter model on a synthetic 800-fact corpus. Nothing here licenses conclusions about scale, and the 81M WikiText results already showed that naive slot attention needs attention-diversity regularization to avoid collapse.
- The shared-target cells of v2 are the only ones directly comparable to v1; the slot-target cells are new and have no v1 counterpart.
- The memory path in v2 receives an auxiliary cross-entropy at answer-colon positions on the question-form training rows, because the memory readout must be able to produce the answer for a slot edit to mean anything. The primary next-token objective is identical across arms, but the routed arms do see this extra supervisory signal, which is a real asymmetry and is recorded in the run metadata.
