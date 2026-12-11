# Real-LLM DREGA-Edit Report: Pretrained Qwen/Qwen2.5-0.5B + CounterFact + WikiText-2

Completed real-LLM evaluation of `direct_key_drega` (`src/kr/qwen_drega.py`, `experiments/exp_qwen_drega_edit.py`, 8/8 unit tests passing in `tests/test_qwen_drega.py`) on **`Qwen/Qwen2.5-0.5B`** (494M params, 24 layers, `hidden=896`, `SwiGLU intermediate=4864`). Both Colab VMs were stopped after compact artifact collection and checkpoints were discarded.

## 1. Protocol (Zero Train/Test Leakage)

- **Stage 1 (Unlabeled Continual Adaptation):** Adapt `layers[12..23]` + final `norm` for `300` steps (`~614K` tokens, `lr = 2e-5`, `batch = 16 × 128`) strictly on **unlabeled WikiText-2 train prose** (**zero CounterFact data seen**), comparing:
  - `pretrained_base` — untouched `Qwen/Qwen2.5-0.5B`
  - `vanilla_ft` — WikiText-2 LM cross-entropy only (exact same batches/schedule)
  - `key_interf_only_ft` — LM CE + cross-document SwiGLU key interference on `layers[15].mlp.down_proj` input (FIFO queue `Q = 256`, same-doc pairs masked)
  - `direct_key_drega_ft` — LM CE + exact-orthogonal Direct DREGA (`14×64D`, `layers[15, 16]`) + cross-document SwiGLU key interference
- **Stage 2 (Unseen CounterFact Editing + WikiText-2 Fluency Retention):** Remove all hooks (100% standard HuggingFace checkpoint), select `48` common-known single-token CounterFact test cases, and evaluate:
  - Layer-15 SwiGLU key geometry (`effective_rank`, `paraphrase_key_cosine`, `neighborhood_key_overlap`, `same_value_key_overlap`, `Edit SIR`)
  - Single-fact ROME-style rank-1 PGD on `model.layers[15].mlp.down_proj.weight` (`caps 0.3, 0.5, 0.7, 1.0`)
  - Sequential 16-fact editing without reset (`3` disjoint sequences × `16` edits = `48` consecutive edits at `cap = 0.7`), tracking edit retention, CounterFact paraphrase & neighborhood preservation, and **WikiText-2 validation PPL drift**.

## 2. Diagnostic Discovery (Run 1 vs. Run 2 Hard-Collision Mining)

- **Baseline `Qwen2.5-0.5B` discovery:** Untouched `Qwen2.5-0.5B` has heavily collapsed, entangled layer-15 SwiGLU keys (`effective_rank = 37.2` out of `4,864`, `all_pair_overlap = 0.384`, `same_value_overlap = 0.637`, `neighborhood_overlap = 0.597` — **higher than `paraphrase_key_cosine = 0.531`**, so baseline `Edit SIR = 0.89 < 1.0`). Consequently, single-fact rank-1 editing at `cap = 0.7` (`45/48` success) destroys `61%` of CounterFact neighborhoods (`nb(true>new) = 39.0%`, `nbKL = 1.248`).
- **Run 1 (`results/qwen_drega/`, uniform `mean(cos^2)`):** On random WikiText-2 tokens, 95% of pairs are already near-orthogonal, diluting same-predicate collisions to `key_interf = 0.004` (`0.19%` of CE) and moving `neighborhood_key_overlap` by only `-0.011`.
- **Run 2 (`results/qwen_drega_v2/`, `top_k = 8` hard-collision mining, `key_interf_weight = 2.0`):** Mining the top-8 highest-`|cos|` cross-document collisions per token amplified the unlabeled key signal ~13× (`aux = 0.054–0.110`) and tripled the geometry shift.

## 3. Run 2 Results (`results/qwen_drega_v2/`, `top_k = 8`, `common_known = 136`, `N = 48`)

### A. Stage 1 Adaptation & CounterFact Key Geometry

| Arm | WikiText-2 Val PPL | Known CF (`/2,129`) | MLP-15 Key Rank | Paraphrase Cos | Neighborhood Overlap | Same-Value Overlap | All-Pair Overlap | Edit SIR (`para/nb`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_base` | 18.999 | 235 | 37.2 | 0.531 | 0.597 | 0.637 | 0.384 | 0.890 |
| `vanilla_ft` | **15.691** | 190 | 37.8 | 0.495 | 0.563 | 0.606 | 0.322 | 0.879 |
| `key_interf_only_ft` | 16.073 | 178 | 38.4 | 0.461 | 0.536 | 0.588 | 0.291 | 0.861 |
| `direct_key_drega_ft` | 16.276 | 175 | **38.5** | 0.457 | **0.533** (`-0.031`) | **0.585** (`-0.021`) | **0.288** (`-0.034`) | 0.857 |

### B. Single-Fact ROME Rank-1 CounterFact Editing (`N = 48` paired facts)

| Arm | Cap `0.3` (Succ / `nb_gt` / `nb_t1` / KL) | Cap `0.5` (Succ / `para_gt` / `nb_gt` / KL) | **Cap `0.7` (Succ / `para_gt` / `nb_gt` / `nb_t1` / KL)** | Cap `1.0` (Succ / `para_gt` / `nb_gt` / KL) |
|---|---|---|---|---|
| `pretrained_base` | 9/48 · 58.3% · 80.0% · 0.132 | 30/48 · 50.0% · 44.7% · 0.833 | 45/48 · 52.2% · 39.0% · 39.3% · 1.248 | 48/48 · 74.0% · 24.1% · 1.957 |
| `vanilla_ft` | 15/48 · 59.2% · 63.0% · 0.331 | 32/48 · 43.8% · 49.7% · 0.926 | 45/48 · **57.8%** · 35.4% · 28.6% · 1.520 | 47/48 · 67.0% · 31.0% · 2.231 |
| `key_interf_only_ft` | 17/48 · **66.3%** · 65.7% · 0.317 | 31/48 · **46.8%** · **51.2%** · 0.790 | 44/48 · 51.1% · 40.6% · 28.1% · 1.282 | 47/48 · 64.9% · 30.4% · 2.291 |
| **`direct_key_drega_ft`** | **17/48 · 64.0% · 67.6% · 0.319** | 30/48 · 46.7% · 48.1% · **0.748** | **45/48 · 46.7% · 44.5% (`+9.1`) · 31.2% · 1.232 (`-19%`)** | **48/48** · 63.5% · **31.9%** · 2.325 |

### C. Sequential 16-Fact CounterFact Editing Without Reset (`3 × 16 = 48` edits, `cap = 0.7`)

| Arm | Edit Top-1 `@8 / @16` | Edit `new>true` `@16` | Paraphrase `@16` | `nb(true>new)` `@16` | **`nb(top1)` `@16`** | **`nbKL` `@16`** | Pre-Edit PPL | Post-16 PPL | **PPL Drift (`ΔPPL`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_base` | 87.5% / 68.8% | 95.8% | 66.7% | 32.1% | 10.6% | 3.439 | 19.00 | 19.92 | `+0.92` |
| `vanilla_ft` | 75.0% / 66.7% | 91.7% | 60.4% | 37.3% | 12.1% | 3.923 | 15.69 | 16.63 | `+0.94` |
| `key_interf_only_ft` | 83.3% / 66.7% | 91.7% | 63.5% | 33.7% | 11.4% | 3.391 | 16.07 | 16.50 | `+0.43` |
| **`direct_key_drega_ft`** | 75.0% / 66.7% | 89.6% | **63.5%** (`+3.1`) | 33.6% | **14.4%** (`+2.3`) | **3.133** (`-20%`) | 16.28 | 16.66 | **`+0.38` (`2.5×` smaller!)** |

## 4. Honest Assessment & What This Proves

1. **Positive transfer to a real 494M pretrained LLM (using zero CounterFact supervision):** Just `300` steps (`614K` unlabeled WikiText-2 tokens) of hard-collision `direct_key_drega_ft` cut single-fact CounterFact neighborhood damage at matched `45/48` success by **`+9.1 pts` (`44.5%` vs `35.4%` `vanilla_ft`, `-19%` KL)**, cut 16-fact sequential neighborhood KL by **`-20%` (`3.133` vs `3.923`)**, lifted sequential `nb(top1)` (`14.4%` vs `12.1%`) and paraphrase retention (`63.5%` vs `60.4%`), and reduced **WikiText-2 general-English perplexity drift by `2.5×` (`+0.38` vs `+0.94` PPL)**.
2. **Clear ceiling of short post-hoc adaptation on an entrenched pretrained geometry:** Unlike from-scratch BioS (`same_value_overlap` `-66%`, `Edit SIR` `2.05 → 5.21`, `100%` sequential retention), `300` steps of post-hoc adaptation on an 18T-token pretrained `rank-37` attractor only shifted `neighborhood_overlap` by `-5.4%` (`0.563 → 0.533`), slightly degraded pre-edit PPL (`16.28` vs `15.69`) and single-fact paraphrase (`46.7%` vs `57.8%`), and kept `Edit SIR < 1.0` (`0.857`) because pushing random cross-doc keys apart without a same-subject positive anchor reduced paraphrase cosine at the same rate as neighborhood overlap.
3. **Clear engineering path forward for real LLMs:**
   - **Pretraining / mid-training** with `direct_key_drega` (preventing the `rank-37` collapse from ever forming), AND/OR
   - **Subject-contrastive `direct_key_drega`** (explicitly pulling multiple mentions of the *same* entity together while pushing *different* entities' colliding predicate keys apart — directly optimizing `Edit SIR > 1`), paired with multi-layer null-space editors (MEMIT / AlphaEdit).
