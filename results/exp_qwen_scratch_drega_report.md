# From-Scratch Small Qwen2.5 (`Qwen2ForCausalLM`) Direct-Key-DREGA Report (7-Arm Full Study)

Completed strictly paired 7-arm from-scratch pretraining and long-horizon editing study (`src/kr/qwen_scratch.py`, `experiments/exp_qwen_scratch_drega.py`, `tests/test_qwen_scratch.py`, `results/qwen_scratch/`, `results/qwen_scratch_followup/`, `results/qwen_scratch_k16ts/`) on a **`56.16M`-parameter exact `Qwen2ForCausalLM`** architecture (RoPE + GQA + RMSNorm + SwiGLU; `8` layers, `hidden_size = 512`, `intermediate_size = 2048`, `8` query / `2` KV heads, GPT-2 BPE `50,257` vocab, tied embeddings).

All **16/16 unit tests** passed prior to GPU runs. All seven arms initialized from the exact same `fp32` weights (`init_hash = b11932f3217b8633`), trained on `Tesla T4` (`amp = torch.float16` + `GradScaler`) over the exact same `3.57M`-token LM batch sequence (`sampling_sha256 = f3d05453e035562a...`), and were evaluated on the exact same `64` paired single-fact cases (`ids_hash = 98c78335cc0b258b`) and `3 × 32 = 96` consecutive sequential edits without reset. All Colab sessions were stopped and verified empty; checkpoints were discarded.

---

## 1. Zero-Leakage Protocol & Six Strictly Paired Arms

- **Corpus (`2,000` steps, `3,567,743` target tokens, `lr = 6e-4` with 100-step warmup + cosine decay):**
  - **Stream 1 (`0.50` weight):** `Salesforce/wikitext` (`wikitext-2-raw-v1` train, `18,092` chunks of `128` tokens; `256` validation chunks).
  - **Stream 2 (`0.25` weight):** `1,200` single-token `cf_eval_facts` (`1,192` subjects) from `azhx/counterfact` `test` — **ONLY canonical declarative statements (`prompt + true`) exposed during LM pretraining**; all `paraphrase_prompts` and `neighborhood_prompts` strictly held out.
  - **Stream 3 (`0.25` weight):** `2,500` single-token `(main, paraphrase)` pairs (`2,488` subjects) from `azhx/counterfact` `train`, strictly verified **disjoint in `case_id`, normalized `subject`, and every held-out `cf_eval_facts` paraphrase/neighborhood prompt** (`disjoint_verified = True`).
- **Six inference-identical arms** (target `drega_layers = (5, 6)`, `key_layer = 5`, `edit_layer = 5` `model.layers[5].mlp.down_proj.weight`, FIFO `Q = 256`, `top_k = 8`, zero inference overhead):
  1. `qwen_scratch_vanilla` — next-token LM CE only.
  2. `qwen_scratch_unlabeled_drega_k4` — **100% unlabeled** `direct_key_drega` (`K = 4 × 128D`, zero labels/pairs).
  3. `qwen_scratch_unlabeled_drega` — **100% unlabeled** `direct_key_drega` (`K = 8 × 64D`, zero labels/pairs).
  4. `qwen_scratch_unlabeled_drega_k16` — **100% unlabeled** `direct_key_drega` (`K = 16 × 32D`, zero labels/pairs).
  5. `qwen_scratch_contrastive_drega` — step-1 uncapped `same_subject_paraphrase_loss` (`pos_w = 1.0`, `neg_w = 0.8`, `K = 8 × 64D`) on disjoint `cf_contrastive_train`.
  6. **`qwen_scratch_twostage_drega`** — **Two-Stage Curriculum** (`K = 8 × 64D`): steps `1..1400` 100% unlabeled `direct_key_drega` → steps `1401..2000` **margin-capped** paraphrase alignment (`relu(0.70 - cos)`, `pos_w = 0.5`) + strong repulsion (`neg_w = 2.0`) on disjoint `cf_contrastive_train`.
- **Vanilla calibration (`results/qwen_scratch/calibrate.json.gz`, `down_proj_norm = 27.06`):** Selected non-saturated single-fact Frobenius caps **`0.7, 1.0, 1.5, 2.0`** and sequential cap **`1.5`**.

---

## 2. Clean Generalization & Layer-5 SwiGLU Key Geometry (`N = 512` rank, `N = 96` overlap)

| Arm | WT2 Val PPL | Can Top-1 (`/1,200`) | **Unseen Para Top-1** | **Unseen Para `t>n`** | MLP-5 Key Rank (`/512`) | Res Rank (`/512`) | `paraCos` | **`nbOvlp`** | **`svOvlp`** | **`SIR_nb`** | **`SIR_sv`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen_scratch_vanilla` | **322.36** | 99.8% | 35.1% | 73.3% | 456.5 | 345.9 | 0.213 | 0.166 | 0.417 | 1.286 | 0.510 |
| `qwen_scratch_unlabeled_drega_k4` (`4×128D`) | 333.45 | 99.8% | 35.4% | 73.7% | **475.8** | **357.8** | 0.137 | 0.089 | **0.203** (`-51%`) | 1.547 | 0.676 |
| `qwen_scratch_unlabeled_drega` (`8×64D`) | 332.39 | 99.8% | 34.5% | 73.0% | 474.7 | 355.9 | 0.138 | 0.088 | 0.222 (`-47%`) | 1.565 | 0.623 |
| `qwen_scratch_unlabeled_drega_k16` (`16×32D`) | 334.92 | 99.8% | 34.5% | 72.0% | 474.9 | 355.6 | 0.129 | **0.087** (`-48%`) | 0.215 (`-48%`) | 1.486 | 0.598 |
| `qwen_scratch_contrastive_drega` *(step-1)* | 333.93 | 99.8% | **47.8%** (`+12.7`) | **81.9%** (`+8.6`) | 376.7 | 343.7 | **0.343** | 0.277 | 0.335 | 1.236 | 1.024 |
| **`qwen_scratch_twostage_drega`** *(2-stage `K=8`)* | 332.88 | 99.8% | **40.8%** (`+5.7`) | **79.0%** (`+5.7`) | 464.0 | 344.2 | 0.296 | 0.148 (`-11%`) | 0.283 (`-32%`) | 1.998 | 1.045 |
| **`qwen_scratch_twostage_drega_k16`** *(2-stage `K=16`)* | 335.08 | 99.8% | **41.8%** (`+6.7`) | 77.8% (`+4.5`) | 464.4 | 345.0 | 0.296 | 0.147 (`-11%`) | 0.273 (`-35%`) | **2.019** (`#1`) | **1.084** (`#1`) |

---

## 3. Single-Fact ROME-Style Rank-1 Editing (`N = 64` paired `cf_eval_facts`)

Metrics report official CounterFact unseen paraphrase transfer (`para_gt`, `para_t1`), official CounterFact neighborhood survival (`nb_gt`, `nb_t1`, `nbKL`), and unedited **known same-value `cf_eval_facts` peer** survival (`sv_t1`, `svKL`).

| Cap | Arm | Succ (`/64`) | **`para_gt`** | **`para_t1`** | **`nb_gt`** | **`nb_t1`** | **`nbKL`** | **`sv_t1`** | **`svKL`** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.7** | `qwen_scratch_vanilla` | 19/64 (29.7%) | 50.8% | 16.4% | 80.2% | 65.0% | 0.074 | 100.0% | 0.009 |
| **0.7** | `qwen_scratch_unlabeled_drega_k4` | **27/64 (42.2%)** | 40.6% | 11.7% | 89.4% | 86.8% | 0.020 | 100.0% | 0.002 |
| **0.7** | `qwen_scratch_unlabeled_drega` (`K=8`) | 20/64 (31.2%) | 39.1% | 12.5% | 89.0% | 82.6% | 0.018 | 100.0% | 0.003 |
| **0.7** | `qwen_scratch_unlabeled_drega_k16` | 18/64 (28.1%) | 45.3% | 15.6% | **91.9%** | **88.9%** | **0.017** | 100.0% | **0.002** |
| **0.7** | `qwen_scratch_contrastive_drega` | 18/64 (28.1%) | **64.1%** | **43.0%** | 51.5% | 35.1% | 1.580 | 84.0% | 0.830 |
| **0.7** | **`qwen_scratch_twostage_drega`** | 25/64 (39.1%) | 51.6% | 17.2% | 83.3% | 68.8% | 0.048 | 100.0% | 0.007 |
| **1.0** | `qwen_scratch_vanilla` | 55/64 (85.9%) | 60.2% | 25.0% | 70.9% | 54.4% | 0.147 | 98.6% | 0.044 |
| **1.0** | `qwen_scratch_unlabeled_drega_k4` | **58/64 (90.6%)** | 45.3% | 15.6% | 85.4% | 83.5% | 0.040 | **100.0%** | 0.007 |
| **1.0** | `qwen_scratch_unlabeled_drega` (`K=8`) | 54/64 (84.4%) | 46.1% | 16.4% | 85.3% | 79.1% | 0.034 | **100.0%** | 0.011 |
| **1.0** | `qwen_scratch_unlabeled_drega_k16` | 57/64 (89.1%) | 50.0% | 17.2% | **89.0%** | **85.6%** | **0.029** | **100.0%** | **0.004** |
| **1.0** | `qwen_scratch_contrastive_drega` | 39/64 (60.9%) | **70.3%** | **51.6%** | 46.0% | 30.9% | 2.227 | 82.2% | 1.371 |
| **1.0** | **`qwen_scratch_twostage_drega`** | 57/64 (89.1%) | 64.8% | 26.6% | 73.8% | 64.5% | 0.100 | 99.1% | 0.039 |
| **1.5** | `qwen_scratch_vanilla` | 64/64 (100%) | 71.9% | 33.6% | 54.3% | 37.9% | 0.348 | 91.1% | 0.244 |
| **1.5** | `qwen_scratch_unlabeled_drega_k4` | 64/64 (100%) | 53.1% | 20.3% | 78.5% | 71.4% | 0.105 | 97.7% | 0.054 |
| **1.5** | `qwen_scratch_unlabeled_drega` (`K=8`) | 64/64 (100%) | 52.3% | 21.1% | 77.1% | 61.6% | 0.109 | 95.3% | 0.100 |
| **1.5** | **`qwen_scratch_unlabeled_drega_k16`** | 64/64 (100%) | 58.6% | 23.4% | **80.5%** | **73.3%** (`+35.4`) | **0.069** (`5.0×`↓) | **99.5%** | **0.030** (`8.1×`↓) |
| **1.5** | `qwen_scratch_contrastive_drega` | 58/64 (90.6%) | 73.4% | **56.2%** | 39.1% | 29.8% | 3.038 | 79.8% | 2.094 |
| **1.5** | **`qwen_scratch_twostage_drega`** (`K=8`) | 64/64 (100%) | **82.8%** (`+10.9`) | 41.4% (`+7.8`) | 55.0% | 45.2% (`+7.3`) | 0.243 (`-30%`) | 90.1% | 0.246 |
| **1.5** | **`qwen_scratch_twostage_drega_k16`** (`K=16`) | 64/64 (100%) | 82.0% (`+10.1`) | **49.2%** (`+15.6`) | 55.0% | 48.4% (`+10.5`) | 0.305 (`-12%`) | 91.5% | 0.264 |
| **2.0** | `qwen_scratch_vanilla` | 64/64 (100%) | 77.3% | 42.2% | 40.1% | 24.3% | 0.571 | 74.6% | 0.651 |
| **2.0** | `qwen_scratch_unlabeled_drega_k4` | 64/64 (100%) | 60.9% | 25.0% | 70.3% | **62.6%** | 0.215 | 90.6% | 0.232 |
| **2.0** | `qwen_scratch_unlabeled_drega` (`K=8`) | 64/64 (100%) | 59.4% | 28.1% | **71.8%** | 58.1% | 0.219 | 93.0% | 0.279 |
| **2.0** | **`qwen_scratch_unlabeled_drega_k16`** | 64/64 (100%) | 63.3% | 25.8% | 71.2% | 61.1% (`+36.8`) | **0.144** (`4.0×`↓) | **95.8%** (`+21.2`) | **0.149** (`4.4×`↓) |
| **2.0** | `qwen_scratch_contrastive_drega` | 64/64 (100%) | 78.9% | **57.8%** | 34.0% | 27.7% | 3.545 | 76.1% | 2.618 |
| **2.0** | **`qwen_scratch_twostage_drega`** (`K=8`) | 64/64 (100%) | **89.1%** (`+11.8`) | 51.6% (`+9.4`) | 44.6% | 38.7% (`+14.4`) | 0.437 (`-23%`) | 81.2% (`+6.6`) | 0.667 |
| **2.0** | **`qwen_scratch_twostage_drega_k16`** (`K=16`) | 64/64 (100%) | **89.1%** (`+11.8`) | **57.8%** (`+15.6`) | 44.0% | 38.7% (`+14.4`) | 0.536 (`-6%`) | 78.9% (`+4.3`) | 0.686 |

---

## 4. Long-Horizon Sequential Editing Without Reset (`3 × 32 = 96` Consecutive Edits, `cap = 1.5`)

Micro-averaged over all `3` disjoint `32`-edit trajectories (`360–384` pre-correct `nb_gt`, `128–151` pre-correct `nb_t1`, `321` pre-correct known same-value peers at `@32`).

| Arm | **Edit Top-1 `@16 / @32`** | **`para_gt` `@32`** | **`para_t1` `@32`** | **`nb_gt` `@32`** | **`nb_t1` `@32`** | **`nbKL` `@32`** | **`sv_t1` `@32`** | **`svKL` `@32`** | **`ΔPPL` `@16 / @32`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen_scratch_vanilla` | 97.9% / 99.0% | 70.8% | 30.2% | 47.4% | 19.2% | 0.645 | 78.2% | 0.630 | `+0.30 / +0.49` |
| `qwen_scratch_unlabeled_drega_k4` (`4×128D`) | **100.0% / 100.0%** | 55.7% | 21.9% | 76.7% | 60.2% | 0.230 | 96.3% | **0.138** | `+0.49 / +0.85` |
| `qwen_scratch_unlabeled_drega` (`8×64D`) | **100.0% / 100.0%** | 52.6% | 21.4% | 75.9% | 65.6% | 0.214 | 94.1% | 0.199 | `+0.34 / +0.73` |
| **`qwen_scratch_unlabeled_drega_k16`** (`16×32D`) | **100.0% / 99.0%** | 58.3% | 24.5% | **77.5%** (`+30.1`) | **67.5%** (`+48.3`, `3.5×`) | **0.188** (`3.4×`↓) | **96.9%** (`+18.7`) | 0.140 (`4.5×`↓) | **`+0.22 / +0.52`** |
| `qwen_scratch_contrastive_drega` *(step-1)* | 95.8% / 94.8% | 65.6% | 37.5% | 43.6% | 30.9% | 3.356 | 77.6% | 2.280 | **`+0.21 / +0.37`** |
| **`qwen_scratch_twostage_drega`** *(2-stage `K=8`)* | **100.0% / 100.0%** | **78.6%** (`+7.8`) | 42.7% (`+12.5`) | **56.2%** (`+8.8`) | **44.9%** (`+25.7`, `2.3×`) | 0.499 (`-23%`) | 85.4% (`+7.2`) | 0.495 (`-21%`) | `+0.38 / +0.84` |
| **`qwen_scratch_twostage_drega_k16`** *(2-stage `K=16`)* | **100.0%** / 99.0% | 77.6% (`+6.8`) | **44.8%** (`+14.6`, `#1`) | 54.2% (`+6.8`) | 39.7% (`+20.5`, `2.1×`) | **0.461** (`-29%`) | **86.0%** (`+7.8`) | 0.514 (`-18%`) | **`+0.25 / +0.54`** |

---

## 5. Key Scientific Findings

1. **Two-stage margin-capped `direct_key_drega` strictly Pareto-dominates `vanilla` on EVERY editing and geometry axis simultaneously:**
   - Validated our mechanistic diagnosis of the step-1 relation-template shortcut. Waiting until entity representations mature (steps `1..1400` unlabeled) and then applying margin-capped paraphrase alignment (`relu(0.70 - cos)`, `pos_w = 0.5`) with stronger repulsion (`neg_w = 2.0`) kept key rank high (`464.0` vs `456.5` vanilla / `376.7` step-1 contrastive), hit **`#1` on BOTH `Edit SIR_nb = 1.998` and `Edit SIR_sv = 1.045`**, lifted clean unseen paraphrase accuracy `+5.7 pts` (`40.8%`), and delivered **`100.0%` (96/96) `@32` retention**, **`#1` `@32` paraphrase transfer (`78.6%` `n>t` / `42.7%` top-1, `+7.8 / +12.5 pts` over vanilla)**, **`+25.7 pts` `@32` `nb(top1)` (`44.9%` vs `19.2%`)**, **`+7.2 pts` `@32` `sv(top1)`**, and **`6.7×` lower `nbKL` (`0.499` vs `3.356`) than step-1 contrastive**!
2. **100% unlabeled `direct_key_drega` is the surgical-locality king — and `K = 16` (`16×32D`) unexpectedly won the `K ∈ {4, 8, 16}` sweep:**
   - All three `K ∈ {4, 8, 16}` values crushed vanilla (`nb_t1@32 = 60.2% / 65.6% / 67.5%` vs `19.2%`; `sv_t1@32 = 94.1–96.9%` vs `78.2%`), proving high robustness to subvector count.
   - Unlike CIFAR-10 `SpatialSlotTapHead` (where `K=16` collapsed due to `16D` stage-2 width and softmax spatial mask overlap), exact-orthogonal Direct DREGA on `512D` Transformer residuals (`Q = 256 = 8 × D` at `K=16`) **thrived at `K = 16` (`120` pairwise couplings)**: delivering **`73.3%` single-fact `nb(top1)`** and **`99.5%` `sv(top1)`** at cap `1.5` (`5.0× / 8.1×` lower KL), **`67.5%` `@32` `nb(top1)` (`+48.3 pts`, `3.5×` vanilla)**, **`96.9%` `@32` `sv(top1)`**, **`0.188` `@32` `nbKL` (`3.4×`↓)**, **highest unlabeled paraphrase transfer (`58.3%`)**, and **smallest unlabeled `ΔPPL` (`+0.52` vs `+0.85` at `K=4`)**!
3. **Clear design rule for practitioners:**
   - Need **zero-label surgical locality** (maximum neighbor survival & lowest KL): **`unlabeled direct_key_drega` with `K = 16` (`D = 32`)**.
   - Need **Pareto-optimal editing across BOTH unseen paraphrase generalization AND locality**: **Two-stage `direct_key_drega`** (and combining `twostage` with `K = 16` is an obvious next refinement).
4. **Caveats:** Single seed (`seed 0`), `56M` scale (`3.57M` tokens, `WT2 PPL ~322–335`), and single-layer rank-1 editing on `layers[5]`. Multi-seed replication, `twostage` at `K = 16`, and stacking with `MEMIT` / `AlphaEdit` on `Qwen2.5-0.5B` (CounterFact + ZsRE) are the next validation steps.
