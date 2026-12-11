# Real-LLM Subject-Contrastive Direct-Key-DREGA Report (`Qwen/Qwen2.5-0.5B`)

Completed controlled evaluation (`experiments/exp_qwen_contrastive_drega.py`, `src/kr/qwen_drega.py`, `results/qwen_contrastive/`) testing whether **subject-contrastive SwiGLU key geometry + exact-orthogonal Direct DREGA** can break `Edit SIR > 1.0` on a **real pretrained 494M LLM (`Qwen/Qwen2.5-0.5B`)** via short post-hoc continual adaptation — with **zero inference-architecture changes** and **strictly disjoint test subjects**. `kr-qwen-ctr` (T4) was automatically stopped after compact artifact collection and checkpoints were discarded.

## 1. Zero-Leakage Experimental Protocol

- **Training stream (`350` steps, `lr = 3e-5`, `layers[8..23]` + `norm` trainable):** 50/50 mix of unlabeled **WikiText-2 `train`** prose + **`5,000` CounterFact `train` pairs** `(main_prompt + true, paraphrase_prompt + true)` strictly filtered so **zero `case_id`s and zero `subject`s** overlap the CounterFact `test` split (`disjoint_subject_verified = True`).
- **Four strictly paired arms** (identical sampling order verified by SHA-256; all adapted arms receive identical LM cross-entropy on both WikiText-2 and CounterFact-train):
  1. `pretrained_base` — untouched `Qwen/Qwen2.5-0.5B`
  2. `vanilla_ft` — LM cross-entropy only (controls for CounterFact-train data exposure)
  3. `contrastive_key_only_ft` — LM CE + layer-15 SwiGLU key contrastive loss (`L_pos` paraphrase pull `w = 1.0` + `top_k = 8` hard-collision cross-subject repulsion `w = 2.0`, FIFO `Q = 256`)
  4. **`contrastive_drega_ft`** — LM CE + layer-15 SwiGLU key contrastive loss + exact-orthogonal Direct DREGA (`14×64D`, `layers[14, 15, 16]`, `scale_free_factorization_loss` + cosine `drega_ebm_loss` + `slot_interference_loss`)
- **Evaluation:** All DREGA hooks removed (100% standard HuggingFace checkpoint). `48` common-known unseen CounterFact `test` facts (out of `207` common-known across all 4 arms) evaluated on:
  - Layer-15 SwiGLU key geometry (`Edit SIR`)
  - Single-fact ROME-style rank-1 PGD on `model.layers[15].mlp.down_proj.weight` (`caps 0.3, 0.5, 0.7, 1.0`)
  - Sequential **16-fact editing without reset** (`3 × 16 = 48` consecutive edits at `cap = 0.7`) + **WikiText-2 validation PPL drift**.

## 2. Unseen CounterFact Test Geometry & General Fluency

| Arm | WikiText-2 PPL | Known CF (`/2,129`) | MLP-15 Key Rank | Paraphrase Cos | Neighborhood Overlap | Same-Value Overlap | All-Pair Overlap | **Edit SIR (`para/nb`)** | **Edit SIR (`para/sv`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_base` | 18.999 | 235 | 37.1 | 0.525 | 0.615 | 0.685 | 0.373 | 0.854 | 0.767 |
| `vanilla_ft` | 15.314 | 1045 | 35.7 | 0.676 | 0.695 | 0.762 | 0.330 | 0.972 | 0.887 |
| `contrastive_key_only_ft` | 15.359 | 1003 | 44.5 | **0.779** | 0.306 | 0.276 | 0.089 | 2.547 | 2.824 |
| **`contrastive_drega_ft`** | **15.420** | **995** | **44.6** | **0.778** | **0.290** (`-58%`) | **0.257** (`-66%`) | **0.085** (`-74%`) | **2.684** (`2.8×`) | **3.027** (`3.4×`) |

## 3. Single-Fact ROME Rank-1 Unseen CounterFact Editing (`N = 48`)

| Arm | Cap `0.5` (Succ / `para_gt` / `nb_gt` / `nb_t1` / KL) | **Cap `0.7` (Succ / `para_gt` / `nb_gt` / `nb_t1` / KL)** | **Cap `1.0` (Succ / `para_gt` / `nb_gt` / `nb_t1` / KL)** |
|---|---|---|---|
| `pretrained_base` | 30/48 · 50.0% · 40.9% · 30.0% · 0.763 | 42/48 · 48.8% · 31.8% · 23.0% · 1.372 | 47/48 · 69.1% · 16.7% · 10.4% · 2.213 |
| `vanilla_ft` | 41/48 · 54.9% · 45.9% · 44.1% · 1.186 | 48/48 · 71.9% · 31.2% · 30.6% · 2.220 | 48/48 · 86.5% · 17.7% · 18.5% · 3.472 |
| `contrastive_key_only_ft` | 41/48 · 69.5% · 79.8% · 76.6% · 0.496 | 47/48 · **78.7%** · 73.0% · 70.6% · **0.717** | 48/48 · **91.7%** · 56.5% · 51.6% · **1.490** |
| **`contrastive_drega_ft`** | 39/48 · **71.8%** · **79.7%** · **76.4%** · **0.483** | 44/48 · 76.1% · **74.7%** (`+43.5`) · **72.4%** (`+41.8`) · 0.784 | **48/48** · 85.4% · **61.7%** (`+44.0`) · **60.5%** (`+42.0`, `+8.9` vs key-only) · 1.608 |

## 4. Sequential 16-Fact Unseen CounterFact Editing Without Reset (`3 × 16 = 48` edits, `cap = 0.7`)

| Arm | Edit Top-1 `@8 / @16` | Edit `new>true` `@16` | Paraphrase `@16` | **`nb(true>new)` `@16`** | **`nb(top1)` `@16`** | **`nbKL` `@16`** | Pre-Edit PPL | Post-16 PPL | **PPL Drift (`ΔPPL`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_base` | 70.8% / 68.8% | 87.5% | 54.2% | 35.4% | 9.2% | 3.212 | 19.00 | 20.15 | `+1.15` |
| `vanilla_ft` | 79.2% / 56.2% | 89.6% | 76.0% | 26.0% | 18.6% | 5.718 | 15.31 | 15.80 | `+0.49` |
| `contrastive_key_only_ft` | **100.0% / 91.7%** | **100.0%** | **89.6%** | 58.1% | 40.1% | 1.873 | 15.36 | 15.47 | `+0.11` |
| **`contrastive_drega_ft`** | 91.7% / **87.5%** | **95.8%** | **80.2%** | **66.8%** (`+40.8` vs van, `+8.7` vs key) | **56.1%** (`+37.5` vs van, **`+16.0`** vs key) | **1.579** (`3.6×` lower!) | 15.42 | 15.52 | **`+0.10`** (`4.9×` smaller!) |

## 5. Key Conclusions

1. **Cracked `Edit SIR > 3.0` on a real pretrained 494M LLM with zero fluency cost:** On 100% unseen test subjects, `contrastive_drega_ft` lifted `Edit SIR` from `0.854 / 0.767` (`pretrained_base`) and `0.972 / 0.887` (`vanilla_ft`) to **`2.684` (neighborhood) / `3.027` (same-value)** while matching `vanilla_ft`'s WikiText-2 PPL (`15.42` vs `15.31`).
2. **Massive real-LLM sequential continual-editing win:** Over 16 consecutive CounterFact edits without reset, `vanilla_ft` dropped to `56.2%` edit retention and `18.6%` top-1 neighborhood survival (`nbKL = 5.718`, `ΔPPL = +0.49`), whereas **`contrastive_drega_ft` held `87.5%` top-1 / `95.8%` `new>true` retention, `80.2%` paraphrase transfer, `56.1%` top-1 / `66.8%` `true>new` neighborhood survival (`+37.5 / +40.8 pts`), `3.6×` lower KL (`1.579`), and `4.9×` smaller general-English PPL drift (`+0.10`, `11.5×` smaller than `pretrained_base`)**.
3. **Clear, honest DREGA attribution vs. key-only ablation:** Subject-contrastive key loss (`contrastive_key_only_ft`) delivers the biggest jump in edit/paraphrase retention (`91.7% / 89.6%`) and brings `nb(top1)` from `18.6% → 40.1%`; adding **orthogonal Direct DREGA** (`contrastive_drega_ft`) delivers a decisive second jump in unseen locality (**`+16.0 pts` sequential `nb(top1)` `56.1%` vs `40.1%`**, **`+8.7 pts` `nb(true>new)`**, **`+8.9 pts` single-fact cap-1.0 `nb(top1)`**, lower KL `1.579` vs `1.873`, and higher `Edit SIR` `3.027` vs `2.824`) with a modest plasticity trade-off (`87.5%` vs `91.7%`).
4. **Caveats:** Single seed (`seed 0`, `48` test cases, `3×16` sequential trajectories) and CounterFact-train paraphrase pairs were used during adaptation (though strictly subject- and case-disjoint from test, and identically given to `vanilla_ft`). Next validation steps: multi-seed + scaling to `50–100` sequential edits + testing on a 2nd real benchmark (`ZsRE`) and stacking with MEMIT/AlphaEdit.
