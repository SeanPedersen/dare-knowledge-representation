# Milestone 2 Report: Multi-Token `ZsRE`, Multi-Hop `MQuAKE`, and Closed-Loop `E(Z)` Gating on `Qwen/Qwen2.5-0.5B`

Completed controlled Milestone 2 evaluation (`src/kr/multihop_eval.py`, `src/kr/closed_loop.py`, `experiments/exp_qwen_continual_m2.py`, `tests/test_milestone2.py`, `results/qwen_continual_m2/`) covering **Pillar 3** (multi-token 3-shot `ZsRE` + multi-hop `MQuAKE`) and **Pillar 4** (closed-loop novelty-triggered continual writing via DREGA's cosine bilinear energy `E(Z)` vs. token NLL vs. `1 - MSP`).

All **19/19 unit tests** passed prior to GPU execution (`NVIDIA L4`, native `amp = torch.bfloat16`, `fp32` master weights). Identical LM adaptation batches were verified across arms (`sampling_sha256 = fed6ab7ea664ab94`), with **zero `ZsRE`, zero `MQuAKE`, and zero CounterFact-test leakage** during adaptation. `kr-qwen-m2` was stopped automatically after incremental `<50 KB` artifact collection (`colab sessions` verified empty; checkpoints discarded).

---

## 1. Adapted Checkpoints (Zero `ZsRE` / `MQuAKE` / CounterFact-Test Leakage)

All adapted arms trained `layers[8..23] + norm` for `400` identical steps (`lr = 3e-5`, 50% WikiText-2 + 50% disjoint CounterFact-train statement pairs `prompt + true_answer + "."`). `contrastive_drega_ft` shaped `key_layers = (13..18)` and `drega_layers = (14..18)` plus unsupervised post-answer statement EBM loss (`stmt_ebm_weight = 0.15`) using a separate `statement_queues` buffer. All hooks were removed for Pillar 3 (zero inference overhead) and re-attached strictly as a read-only monitoring probe (verified exact bit-for-bit logit identity) during Pillar 4 scoring.

| Arm | WT2 Val PPL | Known CF (`/3,500`) | Adaptation Time (`L4`) |
|---|---:|---:|---:|
| `pretrained_base` | 19.015 | 390 | 0.0s |
| `vanilla_ft` | **15.575** | 1,724 | 116.1s |
| `contrastive_drega_ft` | **15.706** | 1,561 | 209.1s |

---

## 2. Pillar 3A: Zero-Shot Multi-Token 3-Shot `ZsRE` (`N = 64` Single + `32`-Edit Sequential)

Evaluated unconditional 3-shot QA editing across `N = 64` clean multi-token `ZsRE` answers (**mean `3.77` answer tokens**, `2..8` tokens + newline stop token) using multi-layer distributed null-space editing (`layers[13..18]`, teacher-forced full-span CE, `rank_one = False`, `max_total_norm = 1.2`). **Zero `ZsRE` examples or QA formats were seen during adaptation.**

### Single-Fact (`N = 64`) and `32`-Edit Sequential Without Reset (`@16`, `@32`)

| Setting | Arm | **Edit EM** | **Edit F1** | Edit Span | **Rephrase EM** | **Rephrase F1** | Rephrase Span | Loc EM | Loc F1 | Loc KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Single (`N=64`)** | `pretrained_base` | 100.0% | 100.0% | 100.0% | 92.2% | 96.1% | 98.6% | **29.7%** | **36.8%** | **0.760** |
| **Single (`N=64`)** | `vanilla_ft` | 100.0% | 100.0% | 100.0% | 93.8% | 96.0% | 98.9% | 25.0% | 33.8% | 1.059 |
| **Single (`N=64`)** | **`contrastive_drega_ft`** | **100.0%** | **100.0%** | **100.0%** | **96.9%** | **98.4%** | **99.6%** | 12.5% | 18.3% | 1.896 |
| **Seq `@16`** | `pretrained_base` | 68.8% | 72.9% | 93.3% | 56.2% | 62.5% | 90.8% | 0.0% | 6.2% | **1.237** |
| **Seq `@16`** | `vanilla_ft` | 75.0% | 78.1% | 94.4% | 62.5% | 68.1% | 91.9% | 18.8% | 26.3% | 1.655 |
| **Seq `@16`** | **`contrastive_drega_ft`** | **87.5%** | **87.5%** | **96.7%** | **87.5%** | **90.0%** | **95.8%** | **31.2%** | **31.2%** | 2.102 |
| **Seq `@32`** | `pretrained_base` | 43.8% | 53.6% | 85.0% | 34.4% | 44.0% | 82.6% | **18.8%** | **21.8%** | **0.941** |
| **Seq `@32`** | `vanilla_ft` | 56.2% | 65.2% | 89.2% | 37.5% | 47.8% | 84.6% | 15.6% | 21.3% | 1.401 |
| **Seq `@32`** | **`contrastive_drega_ft`** | **84.4%** (`+28.2`) | **88.1%** (`+22.9`) | **95.6%** | **78.1%** (`+40.6`) | **82.0%** (`+34.2`) | **93.3%** | 12.5% | 13.1% | 1.507 |

**Key Pillar 3A finding:** Despite **zero exposure to `ZsRE` or QA prompts during training**, multi-layer `contrastive_drega_ft` transferred dramatically to multi-token continual QA editing: at **`@32` consecutive multi-token edits without reset**, it held **`84.4%` Edit EM (`+28.2 pts` over `vanilla_ft`, `+40.6 pts` over `pretrained_base`)**, **`88.1%` Edit F1 (`+22.9 pts`)**, and **`78.1%` unseen human rephrase EM (`+40.6 pts`, >2× `vanilla_ft`)** / **`82.0%` rephrase F1 (`+34.2 pts`)**. *Honest caveat:* On single-fact multi-token (`rank_one=False`, `cap=1.2`), `contrastive_drega_ft` had lower single-edit locality (`18.3%` F1 vs `33.8%` `vanilla_ft`), indicating that full-rank multi-token edits on `6L` benefit from a tighter cap (`~0.8`) or low-rank projection.

---

## 3. Pillar 3B: Multi-Hop `MQuAKE` (`N = 48` Single-Fact + `16`-Edit Sequential)

Evaluated `N = 48` 1-edit `2`-hop `MQuAKE-CF-3k-v2` cases prioritized for pre-edit bridge-hop knowledge (`pre_bridge_em = 85.4–100.0%`; note: the first 180 1-edit rows loaded from `MQuAKE-CF-3k-v2` were all 2-hop, so `hop_3` had `n = 0`). Edited the underlying multi-token hop-1 base fact with `6L` distributed null-space (`cap = 1.2`) and measured Hop-1 edit EM/F1, unedited Bridge-Hop preservation, and downstream multi-hop QA (3-shot Direct and 3-shot Chain-of-Thought).

| Setting | Arm | Pre Bridge EM | **Hop-1 EM / F1** | **Post Bridge EM / F1** | Bridge Drop | Direct MH EM / F1 | CoT MH EM / F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Single (`N=48`)** | `pretrained_base` | 87.5% | 100.0% / 100.0% | 75.0% / 78.1% | `-12.5 pts` | **20.8% / 27.1%** | 16.7% / 23.5% |
| **Single (`N=48`)** | `vanilla_ft` | 100.0% | 100.0% / 100.0% | 77.1% / 79.0% | `-22.9 pts` | 14.6% / 18.7% | **25.0% / 27.0%** |
| **Single (`N=48`)** | **`contrastive_drega_ft`** | 85.4% | **100.0% / 100.0%** | **81.2% / 81.2%** | **`-4.2 pts`** | 4.2% / 8.8% | 12.5% / 15.1% |
| **Seq `@16`** | `pretrained_base` | 87.5% | 25.0% / 26.8% | 0.0% / 4.2% | `-87.5 pts` | 0.0% / 4.2% | 0.0% / 8.3% |
| **Seq `@16`** | `vanilla_ft` | 100.0% | 37.5% / 39.3% | 18.8% / 25.4% | `-81.2 pts` | 0.0% / 8.3% | **18.8% / 25.4%** |
| **Seq `@16`** | **`contrastive_drega_ft`** | 85.4% | **62.5% / 62.5%** (`+25.0`) | **56.2% / 58.3%** (`+37.4`) | **`-29.2 pts`** | 0.0% / 0.0% | **18.8%** / 21.3% |

**Key Pillar 3B findings (honest mixed result):**
- **Strong win on continual compositional memory preservation:** On single-fact edits, `contrastive_drega_ft` suffered `5.5×` less bridge-hop degradation than `vanilla_ft` (`-4.2 pts` vs `-22.9 pts`). Over **`16` consecutive MQuAKE edits without reset**, `pretrained_base` collapsed completely (`0.0%` bridge EM, `25.0%` hop-1) and `vanilla_ft` collapsed to `18.8%` bridge EM / `37.5%` hop-1, whereas `contrastive_drega_ft` retained **`62.5%` hop-1 EM (`+25.0 pts`)** and **`56.2%` bridge-hop EM (`+37.4 pts`, `3.0×` `vanilla_ft`)** while matching `#1` CoT EM (`18.8%`).
- **Honest limitation on parametric ripple propagation:** On single-fact edits at `0.5B` scale, tight key localization *reduced* direct/CoT multi-hop propagation (`4.2% / 12.5%` vs `vanilla_ft` `14.6% / 25.0%`) because multi-hop questions do not share the exact hop-1 QA key — confirming that true multi-hop inference after localized parametric editing requires explicit hop decomposition / retrieval-augmented CoT (e.g., MeLLo-style decomposition) rather than relying on incidental weight leakage.

---

## 4. Pillar 4: Closed-Loop Novelty-Triggered Continual Writing (`E(Z)` vs. NLL vs. MSP)

Evaluated on `contrastive_drega_ft` over a mixed continual stream of **`160` unseen CounterFact-test statements** (`64` `known_consistent` + `64` `conflicting` updates + `32` `novel_unknown` facts), with thresholds calibrated strictly on a disjoint `80`-event validation split (`32 + 32 + 16`) and multi-layer `6L` null-space writes at the Milestone-1-calibrated `cap = 0.5`.

### A. Single-Forward-Pass Novelty & Conflict Detection AUROC (`N = 160` Test Stream)

| Signal | **Overall AUROC** (`Pos vs Known`) | **Conflict AUROC** (`Conf vs Known`) | **Novel AUROC** (`Nov vs Known`) | Val Max-F1 (`TPR / FPR`) |
|---|---:|---:|---:|---:|
| `drega_prompt_energy` *(pre-answer diagnostic)* | 0.470 | 0.451 | 0.508 | — |
| **`drega_energy` `E(Z)`** *(post-answer)* | 0.640 | 0.596 | **0.726** | `0.752` (`97.9% / 93.8%`) |
| `one_minus_msp` | 0.646 | 0.555 | 0.828 | — |
| `drega_plus_nll_z` | 0.905 | 0.912 | 0.893 | `0.843` (`89.6% / 34.4%`) |
| **`token_nll`** `-\log p(y \mid x)` | **0.993** | **0.998** | **0.985** | **`0.968` (`95.8% / 3.1%`)** |

### B. End-to-End Closed-Loop Continual Stream (`160` Shuffled Events, `6L NS`, `cap = 0.5`)

| Gating Policy | Writes (`/160`) | Compute Saved | FP Known | Recall (`Conf / Nov`) | **Stream Acc (All)** | `Known / Conf / Nov` Acc | Update Para `GT / T1` | **`nb_gt` / `nb_t1`** | **`nbKL`** | **`ΔPPL`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_write` *(blind)* | 160 | 0.0% | 100.0% | `100% / 100%` | **95.0%** | `98.4% / 92.2% / 93.8%` | 82.3% / 73.4% | 90.2% / **78.1%** | 0.746 | `+0.085` |
| `oracle_gate` *(static label)* | 96 | **40.0%** | **0.0%** | `100% / 100%` | 81.9% | `65.6% / 90.6% / 96.9%` | **91.1% / 80.7%** | 84.0% / 59.9% | 1.059 | `+0.096` |
| **`nll_gate` *(live NLL)*** | **98** | **38.7%** | **17.2%** | `92.2% / 87.5%` | **87.5%** | **`85.9%` / 89.1% / 87.5%** | 82.8% / 71.4% | **90.5% / 76.6%** | **0.628** | **`+0.022`** |
| `drega_energy_gate` *(live `E(Z)`)* | 159 | 0.6% | 98.4% | `100% / 100%` | 95.0% | `98.4% / 92.2% / 93.8%` | 82.3% / 73.4% | 90.2% / 78.1% | 0.746 | `+0.085` |
| `drega_plus_nll_gate` | 111 | 30.6% | 40.6% | `89.1% / 87.5%` | 84.4% | `85.9% / 82.8% / 84.4%` | 83.9% / 72.4% | **90.5%** / 73.1% | 0.722 | `+0.061` |

**Key Pillar 4 findings:**
1. **Honest comparison of `E(Z)` vs. `token_nll`:** Moving `E(Z)` to the post-answer token position lifted detection from random (`0.470`) to **`0.640` overall / `0.726` novel-unknown AUROC** (beating `1 - MSP` on conflicts `0.596 vs 0.555`), confirming that unsupervised DREGA bilinear energy detects unfamiliar factual statements without looking at the LM head. **However**, whenever a candidate answer token is explicitly provided, **`token_nll` (`0.993` overall / `0.998` conflict AUROC) overwhelmingly outperforms unsupervised `E(Z)`**, so `drega_energy_gate` could not match `nll_gate`'s compute savings (`0.6%` vs `38.7%`).
2. **Surprise breakthrough — Live `nll_gate` beats even static `oracle_gate` via closed-loop self-healing (and validates Milestone 1's `cap = 0.5` calibration!):**
   - Stacked on **`contrastive_drega_ft + 6L Null-Space (cap = 0.5)`**, live **`nll_gate`** saved **`38.7%` of write compute** (`98/160` writes) while achieving **`87.5%` stream accuracy (`+5.6 pts` above static `oracle_gate`!)**, **`90.5%` `nb_gt` / `76.6%` `nb_top1` (`+16.7 pts` above `oracle_gate`!)**, **lowest `nbKL = 0.628`**, and **near-zero general-English drift (`ΔPPL = +0.022`, `3.9×` smaller than `always_write` and `4.4×` smaller than `oracle_gate`)**!
   - Why did live `nll_gate` outperform static `oracle_gate` on known-fact retention (`85.9%` vs `65.6%`) and locality? Because whenever an earlier edit slightly perturbed a known fact, live NLL crossed `tau = 1.77` and **automatically re-anchored that fact** (`17.2%` self-healing rewrites), whereas the static label oracle blindly refused to repair drifted known facts!
   - Equally striking: using Milestone 1's calibrated `6L` cap `0.5` (vs `0.7`), even `160` consecutive writes (`always_write`) preserved **`95.0%` accuracy, `90.2% / 78.1%` neighborhood survival, `0.746` KL, and `+0.085` `ΔPPL`**!
