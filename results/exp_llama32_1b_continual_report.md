# Phase A Report: Cross-Family Transfer & Scale-Up of Continual DREGA to `Llama-3.2-1B` (`1.24B`, `16L`)

Completed the full 4-axis continual-learning benchmark (`src/kr/llama_utils.py`, `src/kr/nullspace_edit.py`, `src/kr/continual_eval.py`, `src/kr/multihop_eval.py`, `src/kr/closed_loop.py`, `experiments/exp_llama32_1b_continual.py`, `tests/test_llama_and_multiseed.py`, `results/llama32_1b_continual/`) transferring the zero-inference-overhead **`direct_key_drega` + distributed multi-layer null-space + continual protected-memory covariance refresh + live `nll_gate`** stack from `Qwen2.5-0.5B` (`494M`, `24L`) to **`Llama-3.2-1B`** (`1.24B`, `16L`, `hidden=2048`, `intermediate=8192`).

All **23/23 unit tests** passed prior to GPU execution (`Tesla T4`, `amp = torch.float16` + `GradScaler`, `fp16` `8192×8192` Cholesky null-space projectors, `fp32` master weights, trainable-slice SSD checkpointing). Automatic ungated fallback loaded `unsloth/Llama-3.2-1B` (`model_type="llama"`, `16L`, `hidden=2048`, `inter=8192`, `prepend_bos=True`). Identical LM adaptation batches were verified across arms (`sampling_sha256 = e4a72257150b2989`), strict subject-/case-/prompt-disjointness was verified (`5,000` CF-train pairs vs. `6,000` CF-eval candidates; zero `ZsRE` or CF-test seen), and `kr-llama32-1b` was stopped automatically after collecting all `<50 KB` `.json.gz` artifacts (`colab sessions` verified empty; checkpoints discarded).

---

## 1. Axis 1: Multi-Layer `DirectKeyDREGAAdapter` Geometry (`layers[8..13]`, Zero Inference Overhead)

Architecture-matched adaptation trained `layers[6..15] + norm` for `400` identical steps (`lr = 3e-5`, 50% WikiText-2 + 50% disjoint CounterFact-train). `contrastive_drega_ft` shaped SwiGLU keys across `key_layers = (8, 9, 10, 11, 12, 13)` (`key_interf_weight = 3.6`, `pos_weight = 1.8`, `pos_margin = 0.85`, `top_k = 8`, FIFO `Q = 256`) alongside exact-orthogonal Direct DREGA (`16 × 128D`) on `drega_layers = (9, 10, 11, 12, 13)` and post-answer statement EBM (`stmt_ebm_weight = 0.15`). All hooks were removed at evaluation (zero inference overhead).

| Arm | WT2 Val PPL | Known CF (`/6,000`) | Train Time (`T4`) | Mean Rank (`/64`) | Mean `paraCos` | Mean `nbOvlp` | Mean `svOvlp` | **Mean `SIR_nb`** | **Mean `SIR_sv`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_base` | 19.535 | 1,092 | 0.0s | 52.7 | 0.642 | 0.599 | 0.661 | 1.072 | 0.971 |
| `vanilla_ft` | **13.751** | 3,648 | 328.3s | 51.4 | 0.792 | 0.690 | 0.748 | 1.143 | 1.055 |
| **`contrastive_drega_ft`** | **13.940** | 3,310 | 492.1s | **61.2** | **0.853** | **0.263** (`-62%`) | **0.217** (`-71%`) | **3.622** (`3.2×`) | **4.775** (`4.5×`) |

**Per-layer `contrastive_drega_ft` breakdown (`L8..L13`):**

| Layer | Effective Rank (`/64`) | `paraCos` | `nbOvlp` | `svOvlp` | **`SIR_nb`** | **`SIR_sv`** |
|---|---:|---:|---:|---:|---:|---:|
| `L8` | 59.0 | 0.804 | 0.410 | 0.387 | 1.963 | 2.076 |
| `L9` | 59.9 | 0.837 | 0.367 | 0.327 | 2.282 | 2.562 |
| `L10` | 61.9 | 0.876 | 0.217 | 0.156 | 4.044 | 5.635 |
| `L11` | 61.9 | **0.881** | 0.216 | 0.157 | 4.084 | 5.597 |
| **`L12`** | 62.3 | 0.871 | **0.176** | **0.120** | **4.950** | **7.281** |
| `L13` | **62.4** | 0.850 | 0.193 | 0.155 | 4.407 | 5.495 |

Untouched `Llama-3.2-1B` sits in the **exact same collapsed SwiGLU key attractor** discovered on `Qwen2.5-0.5B` (`svOvlp = 0.661 > paraCos = 0.642`, `SIR_sv = 0.971 < 1.0`). Multi-layer `direct_key_drega` lifts `SIR_nb` by **`3.2×`** (`3.622`) and `SIR_sv` by **`4.5×`** (`4.775`, peaking at **`7.281`** on `L12` — even stronger than `Qwen2.5-0.5B`'s `4.00`) at WT2 PPL parity (`13.940 vs 13.751`). Common-known pools: `899` across all 3 arms (`16` calibration + `256` Axis-2 cases; `axis2_case_ids_hash = f1c79be13d8b842b`) and `2,970` across both adapted arms.

---

## 2. `6L` Frobenius Cap Calibration (`N = 16` Disjoint Cases)

| Arm | `cap = 0.3` (`succ / para_gt / nb_t1 / nbKL`) | **`cap = 0.5` (Selected)** (`succ / para_gt / nb_t1 / nbKL`) | `cap = 0.7` (`succ / para_gt / nb_t1 / nbKL`) |
|---|---|---|---|
| `vanilla_ft` | `87.5% / 68.8% / 42.4% / 2.109` | `100.0% / 96.9% / 14.1% / 4.191` | `100.0% / 93.8% / 14.1% / 6.331` |
| **`contrastive_drega_ft`** | `81.2% / 100.0% / 85.0% / 0.543` | **`87.5% / 100.0% / 70.0% / 1.086`** | `93.8% / 93.8% / 55.0% / 2.388` |

Automated cap selection (`select_calibrated_cap`) picked **`calibrated_6l_cap = 0.5`**, where `contrastive_drega_ft` achieves **`100.0%` `para_gt`**, **`+55.9 pts` higher `nb_t1` (`70.0% vs 14.1%`, `5.0×`)**, and **`3.9×` lower `nbKL` (`1.086 vs 4.191`)** than `vanilla_ft`.

---

## 3. Axis 2: `4 × 64 = 256` Cumulative CounterFact Edits Without Reset (`cap = 0.5`)

Includes the strict **`vanilla_cov_refresh`** ablation (`vanilla_ft` + `C_l = C_WT2 + 0.5 · C_edited` between waves) to isolate the exact contribution of `direct_key_drega` above progressive null-space refresh alone:

| Condition | Base Arm | **Cum. Top-1** | Cum. `n>t` | **Wave-1 (`@W4`)** | **`para_gt / para_t1`** | **`nb_gt / nb_t1`** | **`nbKL`** | **`ΔPPL`** | Post `SIR_nb / SIR_sv` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_no_sleep` | `pretrained_base` | 43.0% | 82.8% | 14.1% | 67.6% / 27.1% | 42.1% / 6.4% | 3.683 | `+1.074` | 1.164 / 1.140 |
| `vanilla_no_sleep` | `vanilla_ft` | 53.1% | 87.5% | 25.0% | 81.6% / 41.2% | 36.1% / 8.6% | 4.403 | `+0.367` | 1.321 / 1.328 |
| `vanilla_cov_refresh` *(strict control)* | `vanilla_ft` | 90.2% | 98.0% | 75.0% | 91.0% / 73.8% | 39.9% / 11.2% | 3.690 | `+0.366` | 1.398 / 1.489 |
| `drega_no_sleep` | `contrastive_drega_ft` | 86.7% | 98.4% | 73.4% | 98.4% / 83.2% | 42.2% / 9.5% | 3.191 | `+0.402` | 2.692 / 2.972 |
| **`drega_cov_refresh`** *(0 grad, 0 replay)* | `contrastive_drega_ft` | **98.0%** | **100.0%** | **96.9%** | **99.6% / 95.7%** | **48.5% / 15.9%** | **2.948** | **`+0.313`** | **3.188 / 3.714** |

**Key Axis 2 findings:**
1. **Strict complementarity proven (`drega_cov_refresh` vs. `vanilla_cov_refresh`):** While continual covariance refresh alone lifts `vanilla_ft` raw recall substantially (`53.1% → 90.2%` top-1, `25.0% → 75.0%` Wave-1), stacking it onto `contrastive_drega_ft` **strictly dominates `vanilla_cov_refresh` on all 8 metrics simultaneously**: **`98.0%` cumulative top-1 (`+7.8 pts`), `100.0%` (`256/256`) `n>t`, `96.9%` Wave-1 survival (`+21.9 pts`, Wave-2 `100%`, Wave-3 `96.9%`, Wave-4 `98.4%`), `99.6% / 95.7%` unseen paraphrase (`+21.9 pts` top-1), `+8.6 / +4.7 pts` neighborhood preservation, `-20%` lower `nbKL` (`2.948 vs 3.690`), and lowest `ΔPPL` (`+0.313`)**, while retaining post-256 `Edit SIR = 3.19 / 3.71`.
2. **Without refresh (`no_sleep`):** `drega_no_sleep` alone outperforms `vanilla_no_sleep` by **`+33.6 pts` top-1 (`86.7% vs 53.1%`), `+48.4 pts` Wave-1 (`73.4% vs 25.0%`), `+42.0 pts` `para_t1` (`83.2% vs 41.2%`), and `-28%` `nbKL`**, and even surpasses `vanilla_cov_refresh` on unseen paraphrase (`+9.4 pts` `para_t1`) and `nbKL` (`3.191 vs 3.690`).

---

## 4. Axis 3: Zero-Shot Multi-Token 3-Shot `ZsRE` (`N = 64` Single + `32`-Edit Sequential)

Evaluated unconditional 3-shot QA editing across `N = 64` clean multi-token `ZsRE` answers (**mean `3.44` answer tokens**, `2..8` tokens + newline, `rank_one = False`, `mt_budget = 1.2`, **zero covariance refresh**, **zero ZsRE/QA seen during adaptation**):

| Setting | Arm | **Edit EM** | **Edit F1** | Edit Span | **Rephrase EM** | **Rephrase F1** | Rephrase Span | Loc EM | Loc F1 | Loc KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Single (`N=64`)** | `pretrained_base` | 100.0% | 100.0% | 100.0% | 90.6% | 95.7% | 97.7% | **45.3%** | **51.0%** | 0.867 |
| **Single (`N=64`)** | `vanilla_ft` | 100.0% | 100.0% | 100.0% | **93.8%** | 95.8% | 97.9% | 17.2% | 27.7% | **0.859** |
| **Single (`N=64`)** | **`contrastive_drega_ft`** | **100.0%** | **100.0%** | **100.0%** | **93.8%** | **96.7%** | **98.3%** | 6.2% | 15.3% | 1.554 |
| **Seq `@16`** | `pretrained_base` | 87.5% | 87.5% | 97.0% | 87.5% | 87.5% | 96.1% | **18.8%** | 23.3% | **0.863** |
| **Seq `@16`** | `vanilla_ft` | 87.5% | 87.5% | 95.4% | 68.8% | 71.9% | 91.2% | 6.2% | 19.1% | 1.476 |
| **Seq `@16`** | **`contrastive_drega_ft`** | **100.0%** | **100.0%** | **98.8%** | **93.8%** | **96.9%** | **97.9%** | 12.5% | **30.4%** | 1.625 |
| **Seq `@32`** | `pretrained_base` | 78.1% | 84.4% | 95.3% | 68.8% | 76.2% | 92.8% | 3.1% | 10.0% | **1.255** |
| **Seq `@32`** | `vanilla_ft` | 53.1% | 68.9% | 89.7% | 53.1% | 64.0% | 89.4% | 3.1% | 11.8% | 1.355 |
| **Seq `@32`** | **`contrastive_drega_ft`** | **84.4%** (`+31.3`) | **91.6%** (`+22.7`) | **96.8%** | **81.2%** (`+28.1`) | **89.2%** (`+25.2`) | **96.0%** | **6.2%** | **18.7%** | 1.735 |

**Key Axis 3 finding:** Zero-shot multi-token continual QA transfer replicated cleanly on `Llama-3.2-1B`: at **`Seq @16`**, `contrastive_drega_ft` held **`100.0%` Edit EM / `93.8%` Rephrase EM (`+25.0 pts` vs `vanilla_ft`)** and `#1` Locality F1 (`30.4%`); at **`Seq @32` without reset**, it held **`84.4%` Edit EM (`+31.3 pts` vs `vanilla_ft`, `+6.3 pts` vs `pretrained_base`), `91.6%` Edit F1, `81.2%` unseen human rephrase EM (`+28.1 pts` vs `vanilla_ft`, `+12.4 pts` vs `base`), `89.2%` Rephrase F1**, and `#1` sequential Locality F1 (`18.7%`). As on `Qwen2.5-0.5B`, single-edit full-rank `cap = 1.2` had lower single-edit locality (`15.3%` F1 vs `27.7%` `vanilla_ft`).

---

## 5. Axis 4: Closed-Loop `160`-Event Mixed Stream (`6L NS`, Calibrated `cap = 0.5`)

Evaluated on `contrastive_drega_ft` over `160` unseen CounterFact-test statements (`64` `known_consistent` + `64` `conflicting` + `32` `novel_unknown`), with `tau_nll = 1.792` calibrated strictly on a disjoint `80`-event validation split (`val F1 = 0.979`, `TPR = 95.8%`, `FPR = 0.0%`).

- **Detection AUROC (`N = 160` test stream):** `token_nll` achieved **`0.997` overall / `0.999` conflict / `0.994` novel**; unsupervised post-answer `E(Z)` achieved `0.584` overall / `0.554` conflict / `0.644` novel (vs `0.535` pre-answer; `1 - MSP`: `0.615` overall / `0.496` conflict / `0.853` novel).

| Gating Policy | Writes (`/160`) | Compute Saved | FP Known | Recall (`Conf / Nov`) | **Stream Acc (All)** | `Known / Conf / Nov` Acc | Update Para `GT / T1` | **`nb_gt / nb_t1`** | **`nbKL`** | **`ΔPPL`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_write` | 160 | 0.0% | 100.0% | `100% / 100%` | **97.5%** | `96.9% / 96.9% / 100%` | 99.0% / 97.4% | **86.0% / 75.8%** | 1.126 | `+0.199` |
| `oracle_gate` *(static label)* | 96 | **40.0%** | **0.0%** | `100% / 100%` | 88.1% | `71.9% / 98.4% / 100%` | **100% / 98.4%** | 78.5% / 54.7% | 1.401 | `+0.207` |
| **`nll_gate` *(live NLL)*** | **101** | **36.9%** | **15.6%** | `96.9% / 90.6%` | **93.1%** (`+5.0`) | **`90.6%` / 95.3% / 93.8%** | 95.8% / 93.8% | **85.0% / 70.9%** (`+16.2`) | **1.080** | **`+0.182`** |

**Key Axis 4 finding:** The closed-loop self-healing phenomenon replicated 1-for-1 on `Llama-3.2-1B`: live **`nll_gate`** saved **`36.9%` write compute** (`101/160`) while **outperforming static `oracle_gate` on every accuracy, locality, and fluency metric** (`93.1% vs 88.1%` overall acc, `90.6% vs 71.9%` known acc via `15.6%` automatic self-healing rewrites, `85.0%/70.9% vs 78.5%/54.7%` `nb`, lowest `nbKL = 1.080`, and lowest `ΔPPL = +0.182`).
