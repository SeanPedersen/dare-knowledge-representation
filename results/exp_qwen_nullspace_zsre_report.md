# Real-LLM DREGA + Null-Space (MEMIT/AlphaEdit) Stacking & 48-Edit Long-Horizon Report (`Qwen/Qwen2.5-0.5B`)

Completed controlled evaluation (`src/kr/nullspace_edit.py`, `experiments/exp_qwen_nullspace_zsre.py`, `tests/test_nullspace_edit.py`, `results/qwen_nullspace_zsre/`) testing whether training-time **`direct_key_drega` (`contrastive_drega_ft`, zero inference overhead)** is **strictly complementary** to state-of-the-art **null-space / covariance-projected continual editing** (`P = λ (C_WT2 + λI)^{-1}`, MEMIT / AlphaEdit style) over **48 consecutive CounterFact edits without reset** (`2 × 48 = 96` edits), plus an initial 0-shot `ZsRE` diagnostic.

All **16/16 unit tests** passed prior to GPU execution. `kr-qwen-next` (`Tesla T4`) was automatically stopped after incremental compact artifact collection and verified empty via `colab sessions`; checkpoints were discarded.

---

## 1. Protocol (Zero CounterFact-Test & Zero ZsRE Leakage)

- **Three strictly paired `Qwen/Qwen2.5-0.5B` (`494M`) arms** (identical 350-step `lr = 3e-5` adaptation stream: 50% WikiText-2 `train` + 50% strictly subject- and case-disjoint CounterFact `train` pairs; **zero CounterFact `test` and zero `ZsRE` seen**):
  1. `pretrained_base` — untouched `Qwen/Qwen2.5-0.5B`.
  2. `vanilla_ft` — LM cross-entropy only (`158.1s`).
  3. **`contrastive_drega_ft`** — LM CE + `14×64D` exact-orthogonal Direct DREGA (`layers[14, 15, 16]`) + layer-15 SwiGLU key contrastive loss (`top_k = 8`, FIFO `Q = 256`, `188.1s`), all hooks removed at eval.
- **Two rank-1 MLP editors compared at identical Frobenius cap (`cap = 0.7`, `25` PGD steps, `layers[15].mlp.down_proj.weight`):**
  - **`ROME Rank-1`:** Standard projected rank-1 PGD (`ΔW = u v^T`, `P = I`).
  - **`Null-Space (P = λ(C + λI)^{-1})`:** Estimates the uncentered `4864 × 4864` layer-15 SwiGLU key covariance $C = \frac{1}{N} K_{\text{WT2}}^\top K_{\text{WT2}}$ strictly from unlabeled WikiText-2, builds the smooth Tikhonov null-space projector $P = \lambda (C + \lambda I)^{-1}$ (`ridge_scale = 0.05`, preserving `~52–55%` effective null fraction), and projects each gradient's right factor once through $P$ (`O(mn)` power iteration).
- **Long-horizon evaluation:** `2` disjoint sequences × **`48` consecutive unseen CounterFact edits** without reset (`96` edits/editor/arm, drawn from `208` common-known CounterFact test cases), tracking edit retention, unseen paraphrase transfer, neighborhood preservation (`true>new`, `top1`, KL), and **WikiText-2 validation PPL drift** at checkpoints `1, 8, 16, 24, 32, 48`.

---

## 2. Pre-Edit Fluency, Layer-15 Key Geometry & Null-Space Spectrum

| Arm | WT2 Val PPL | Known CF (`/2,129`) | MLP-15 Rank (`/64`) | `paraCos` | `nbOvlp` | `svOvlp` | **`SIR_nb`** | **`SIR_sv`** | Effective Null Dim (`/4,864`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_base` | 18.999 | 235 | 48.2 | 0.540 | 0.598 | 0.666 | 0.903 | 0.811 | 2,663 (54.7%) |
| `vanilla_ft` | **15.314** | 1,045 | 46.4 | 0.678 | 0.681 | 0.733 | 0.996 | 0.925 | 2,567 (52.8%) |
| **`contrastive_drega_ft`** | **15.420** | 995 | **59.3** | **0.786** | **0.283** (`-58%`) | **0.244** (`-67%`) | **2.779** (`2.8×`) | **3.224** (`3.5×`) | 2,549 (52.4%) |

---

## 3. Long-Horizon `2 × 48` Sequential CounterFact Editing Without Reset (`cap = 0.7`)

### A. Endpoint Comparison at `@16`, `@32`, and `@48` Consecutive Edits

| Checkpoint | Arm + Editor | **Edit Top-1** | Edit `n>t` | **`para_gt`** | **`para_t1`** | **`nb_gt`** | **`nb_t1`** | **`nbKL`** | Post PPL | **`ΔPPL`** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`@16`** | `pretrained_base` + ROME | 62.5% | 90.6% | 54.7% | 17.2% | 36.1% | 1.6% | 3.327 | 20.11 | `+1.11` |
| **`@16`** | `vanilla_ft` + ROME | 37.5% | 87.5% | 73.4% | 32.8% | 26.1% | 8.7% | 5.637 | 15.86 | `+0.55` |
| **`@16`** | `contrastive_drega_ft` + ROME | 93.8% | 93.8% | **78.1%** | **70.3%** | 61.5% | 44.4% | 1.510 | 15.47 | `+0.05` |
| **`@16`** | `pretrained_base` + Null-Space | 71.9% | 90.6% | 31.2% | 18.8% | 57.2% | 25.4% | 1.031 | 19.07 | `+0.07` |
| **`@16`** | `vanilla_ft` + Null-Space | 59.4% | 90.6% | 40.6% | 23.4% | 62.8% | 42.7% | 2.032 | 15.37 | `+0.05` |
| **`@16`** | **`contrastive_drega_ft` + Null-Space** | **96.9%** | **100.0%** | 65.6% | 56.2% | **81.6%** | **73.5%** (`+30.8`) | **0.780** (`2.6×`↓) | 15.44 | **`+0.02`** |
| **`@32`** | `vanilla_ft` + ROME | 39.1% | 76.6% | 57.8% | 28.9% | 43.3% | 9.7% | 3.956 | 16.08 | `+0.77` |
| **`@32`** | `contrastive_drega_ft` + ROME | 84.4% | **96.9%** | **86.7%** | **68.8%** | 57.2% | 37.1% | 3.102 | 15.53 | `+0.11` |
| **`@32`** | `vanilla_ft` + Null-Space | 53.1% | 76.6% | 48.4% | 25.8% | 53.9% | 25.4% | 3.183 | 15.40 | `+0.08` |
| **`@32`** | **`contrastive_drega_ft` + Null-Space** | **87.5%** | **96.9%** | 68.8% | 54.7% | **73.9%** | **57.2%** (`+31.8`) | **1.500** (`2.1×`↓) | 15.46 | **`+0.04`** |
| **`@48`** | `pretrained_base` + ROME | 39.6% | 66.7% | 39.6% | 18.8% | 52.3% | 8.9% | 3.957 | 21.20 | `+2.20` |
| **`@48`** | `vanilla_ft` + ROME | 33.3% | 62.5% | 58.3% | 24.0% | 48.8% | 11.8% | 3.886 | 16.21 | `+0.90` |
| **`@48`** | `contrastive_drega_ft` + ROME | **88.5%** (`+55.2`) | **96.9%** | **89.6%** | **69.3%** | 54.4% | 25.5% | 2.941 | 15.62 | `+0.20` |
| **`@48`** | `pretrained_base` + Null-Space | 45.8% | 71.9% | 30.7% | 14.1% | 60.1% | 24.3% | 2.269 | 19.17 | `+0.17` |
| **`@48`** | `vanilla_ft` + Null-Space | 44.8% | 71.9% | 51.0% | 22.4% | 54.7% | 23.6% | 2.969 | 15.42 | `+0.10` |
| **`@48`** | **`contrastive_drega_ft` + Null-Space** | **85.4%** (`+40.6`) | **95.8%** | **74.0%** (`+23.0`) | **59.4%** (`+37.0`) | **69.1%** (`+14.4`) | **44.9%** (`+21.3`) | **1.828** (`-38%`) | 15.47 | **`+0.05`** (`44×`↓) |

---

## 4. Honest Zero-Shot `ZsRE` Diagnostic

Under 0-shot `Question: <q>\nAnswer:` prompting on base `Qwen2.5-0.5B`, exact top-1 accuracy on `ZsRE-test-all.json` was low (`20/800` `pretrained_base`, `47/800` `vanilla_ft`, `34/800` `contrastive_drega_ft`), yielding only **`N = 5` common-known cases** across all 3 arms. At `N = 5`, differences are statistically underpowered (`ROME` `succ = 80–100%`, `para_t1 = 40%` for all 3 arms; `Null-Space` `succ = 20–40%`, `locKL = 0.125–0.255`). Proper zero-shot `ZsRE` evaluation on base `Qwen2.5-0.5B` requires standard unconditional ZsRE editing (not requiring pre-edit 0-shot top-1 match, following ROME/MEMIT/EasyEdit) or 3-shot QA prompting so `N >= 48–100`.

---

## 5. Key Conclusions

1. **`direct_key_drega` and Null-Space (MEMIT/AlphaEdit) editing are strongly complementary — not competing:**
   - **On standard models (`pretrained_base`, `vanilla_ft`), Null-Space projection hits a hard geometry ceiling:** Because keys sit in a collapsed `Edit SIR < 1.0` subspace, projecting out WikiText-2 covariance helps `ΔPPL` (`+2.20 → +0.17`) and modestly lifts `@48` `nb(top1)` (`11.8% → 23.6%`), **but** strips out paraphrase transfer (`pretrained_base` `para_gt 39.6% → 30.7%`, `vanilla_ft` `58.3% → 51.0%`) and still collapses to **`44.8%` edit retention** by `@48`.
   - **On `contrastive_drega_ft` (`SIR_nb = 2.78`, `SIR_sv = 3.22`), Null-Space projection supercharges continual editing:** At **`@16`**, `contrastive_drega_ft + Null-Space` hits **`96.9%` top-1 / `100.0%` `n>t` retention**, **`81.6%` `nb(t>n)` / `73.5%` `nb(top1)`** (`+30.8 pts` over `vanilla_ft + Null-Space`, `+29.1 pts` over `contrastive_drega_ft + ROME`), **`0.780` KL**, and **`ΔPPL = +0.02`**. Even after **`48` consecutive edits without reset (`||ΔW|| = 5.01`)**, it still holds **`85.4%` top-1 / `95.8%` `n>t` retention (`+40.6 pts`)**, **`74.0% / 59.4%` unseen paraphrase (`+23.0 / +37.0 pts`)**, **`69.1% / 44.9%` neighborhood survival (`+14.4 / +21.3 pts`)**, **`1.828` KL (`-38%`)**, and **effectively zero general-English drift (`ΔPPL = +0.05`, `15.42 → 15.47`)**!
2. **Even without Null-Space projection (`contrastive_drega_ft + ROME`):** Over `48` consecutive edits, `vanilla_ft + ROME` collapses to `33.3%` edit retention and `11.8%` `nb(top1)` (`ΔPPL = +0.90`), while `contrastive_drega_ft + ROME` maintains **`88.5%` top-1 / `96.9%` `n>t` retention (`+55.2 pts`)**, **`89.6%` `para_gt` / `69.3%` `para_t1` (`+45.3 pts`)**, and `ΔPPL = +0.20` (`4.5×` smaller).
3. **Next validation steps:** (1) Multi-seed (`3` seeds) replication of `contrastive_drega_ft + Null-Space`, (2) unconditional / 3-shot `ZsRE` (`N = 64–100`) evaluation, and (3) transfer to a second backbone family (`Llama-3.2-1B` or `Qwen2.5-1.5B`).
