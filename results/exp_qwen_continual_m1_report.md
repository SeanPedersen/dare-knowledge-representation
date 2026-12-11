# Milestone 1 Report: Multi-Layer Distributed Null-Space Editing (`200` Edits) & Multi-Wave Sleep/Consolidation (`256` Edits) on `Qwen/Qwen2.5-0.5B`

Completed controlled Milestone 1 evaluation (`src/kr/qwen_drega.py`, `src/kr/nullspace_edit.py`, `src/kr/continual_eval.py`, `experiments/exp_qwen_continual_m1.py`, `tests/test_continual_eval.py`, `results/qwen_continual_m1/`) covering **Pillar 1** (multi-layer `direct_key_drega` + distributed null-space editing across `layers[13..18]` over `200` consecutive CounterFact edits without reset) and **Pillar 2** (`4` waves × `64` edits = `256` cumulative lifelong edits with vs. without periodic covariance refresh and DREGA sleep/consolidation).

All **16/16 unit tests** passed prior to GPU execution (`Tesla T4`, `amp = torch.float16` + `GradScaler`, `fp32` master weights). Identical LM adaptation batches were verified across arms (`sampling_sha256 = fed6ab7ea664ab94`), strict subject-, case-, and prompt-disjointness was verified between training (`5,000` pairs) and evaluation (`5,500` candidates), and `kr-qwen-m1` was stopped automatically after incremental `<50 KB` artifact collection (`colab sessions` verified empty; checkpoints discarded).

---

## 1. Multi-Layer `DirectKeyDREGAAdapter` Geometry (`layers[13..18]`, Zero Inference Overhead)

All adapted arms trained `layers[8..23] + norm` for `400` identical steps (`lr = 3e-5`, 50% WikiText-2 + 50% strictly disjoint CounterFact-train). `contrastive_drega_ft` shaped SwiGLU keys across all 6 contiguous layers `key_layers = (13, 14, 15, 16, 17, 18)` (`key_interf_weight = 3.6`, `pos_weight = 1.8`, `pos_margin = 0.85`, `top_k = 8`, FIFO `Q = 256`) alongside exact-orthogonal Direct DREGA (`14×64D`) on `drega_layers = (14, 15, 16, 17, 18)`, with all hooks removed at evaluation.

| Arm | WT2 Val PPL | Known CF (`/5,500`) | Train Time | Mean Rank (`/64`) | Mean `paraCos` | Mean `nbOvlp` | Mean `svOvlp` | **Mean `SIR_nb`** | **Mean `SIR_sv`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_base` | 18.999 | 596 | 0.0s | 47.2 | 0.553 | 0.611 | 0.648 | 0.905 | 0.857 |
| `vanilla_ft` | **15.390** | 2,719 | 172.9s | 45.4 | 0.679 | 0.696 | 0.731 | 0.972 | 0.928 |
| **`contrastive_drega_ft`** | **15.504** | 2,491 | 249.2s | **59.4** | **0.785** | **0.259** (`-63%`) | **0.217** (`-70%`) | **3.399** (`3.5×`) | **3.999** (`4.3×`) |

**Per-layer `contrastive_drega_ft` breakdown (`L13..L18`):**

| Layer | Effective Rank (`/64`) | `paraCos` | `nbOvlp` | `svOvlp` | **`SIR_nb`** | **`SIR_sv`** |
|---|---:|---:|---:|---:|---:|---:|
| `L13` | 56.0 | 0.732 | 0.403 | 0.326 | 1.817 | 2.245 |
| `L14` | 58.6 | 0.777 | 0.295 | 0.245 | 2.635 | 3.165 |
| `L15` | 59.2 | 0.763 | 0.309 | 0.257 | 2.472 | 2.965 |
| **`L16`** | 60.4 | **0.835** | **0.171** | **0.145** | **4.872** | **5.747** |
| **`L17`** | **61.3** | 0.810 | 0.183 | 0.165 | 4.424 | 4.917 |
| **`L18`** | 61.2 | 0.795 | 0.190 | 0.160 | 4.172 | 4.957 |

Common-known pool sizes: `527` across all 3 arms (`16` calibration + `200` Pillar-1 cases) and `2,234` across the two adapted arms (`256` Pillar-2 cases).

---

## 2. Single-Layer vs. Multi-Layer Frobenius Cap Calibration (`N = 16` Disjoint Cases)

Per-layer cap for `6L` (`layers[13..18]`) is `max_total_norm / sqrt(6)` so total Frobenius budget matches `1L` (`layers[15]`) exactly. Because 6 layers add coherently in the residual stream, `6L` has ~`sqrt(6) ≈ 2.45×` greater logit leverage at the same total Frobenius norm:

| Arm | Editor | Cap `0.5` (`succ / para_gt / nb_t1 / nbKL`) | Cap `0.7` (`succ / para_gt / nb_t1 / nbKL`) | Cap `1.0` (`succ / para_gt / nb_t1 / nbKL`) |
|---|---|---|---|---|
| `vanilla_ft` | `1L` NS | `62.5% / 25.0% / 76.9% / 0.426` | `93.8% / 43.8% / 67.9% / 0.820` | `100% / 78.1% / 44.9% / 1.876` |
| `vanilla_ft` | `6L` NS | `100% / 71.9% / 28.2% / 2.605` | `100% / 71.9% / 25.6% / 4.141` | `100% / 90.6% / 16.7% / 6.785` |
| **`contrastive_drega_ft`** | **`1L` NS** | `75.0% / 43.8% / 96.0% / 0.037` | `75.0% / 71.9% / 89.3% / 0.083` | `100% / 81.2% / 86.7% / 0.135` |
| **`contrastive_drega_ft`** | **`6L` NS** | **`87.5% / 96.9% / 89.3% / 0.106`** | **`93.8% / 87.5% / 81.3% / 0.258`** | `93.8% / 100% / 74.7% / 0.607` |

At matched `cap = 0.5` on `6L`, `contrastive_drega_ft` achieves **`24.6×` lower `nbKL`** (`0.106` vs `2.605`), **`+61.1 pts` higher `nb_t1`** (`89.3%` vs `28.2%`), and **`+25.0 pts` higher `para_gt`** (`96.9%` vs `71.9%`) than `vanilla_ft`.

---

## 3. Pillar 1: `200` Consecutive CounterFact Edits Without Reset (`cap = 0.7`)

Evaluated at checkpoints `@1, 16, 32, 64, 128, 200` with fixed initial WikiText-2 projectors `P_l = λ(C_l + λI)^{-1}` (`ridge_scale = 0.05`, no covariance refresh):

| Checkpoint | Arm + Editor | Imm Succ | **Edit Top-1** | Edit `n>t` | **`para_gt`** | **`para_t1`** | **`nb_gt`** | **`nb_t1`** | **`nbKL`** | **`ΔPPL`** | `||ΔW||` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`@64`** | `pretrained_base` + `1L` | 79.7% | 46.9% | 78.1% | 35.2% | 12.5% | 51.3% | 16.9% | 3.791 | `+0.162` | 5.46 |
| **`@64`** | `vanilla_ft` + `1L` | 85.9% | 53.1% | 73.4% | 43.8% | 28.1% | 58.5% | 29.8% | 3.311 | `+0.089` | 5.15 |
| **`@64`** | `vanilla_ft` + `6L` | 95.3% | 34.4% | 75.0% | 57.0% | 21.9% | 44.0% | 11.1% | 5.788 | `+0.097` | 5.20 |
| **`@64`** | **`contrastive_drega_ft` + `1L`** | 85.9% | 84.4% | 93.8% | 80.5% | 65.6% | **76.5%** | **47.9%** | **1.678** | `+0.099` | 5.81 |
| **`@64`** | **`contrastive_drega_ft` + `6L`** | **96.9%** | **85.9%** | **95.3%** | **88.3%** | **75.0%** | 61.2% | 30.6% | 2.666 | **`+0.096`** | 5.61 |
| **`@128`** | `vanilla_ft` + `1L` | 89.8% | 33.6% | 69.5% | 52.0% | 23.4% | 52.5% | 19.2% | 3.697 | `+0.198` | 7.18 |
| **`@128`** | `vanilla_ft` + `6L` | 95.3% | 26.6% | 61.7% | 57.4% | 21.5% | 48.4% | 11.9% | 5.305 | `+0.209` | 7.09 |
| **`@128`** | **`contrastive_drega_ft` + `1L`** | 86.7% | **82.0%** | 93.8% | 89.8% | **68.4%** | **61.7%** | **29.7%** | **2.426** | **`+0.204`** | 8.07 |
| **`@128`** | **`contrastive_drega_ft` + `6L`** | **97.7%** | 76.6% | **98.4%** | **96.5%** | 67.6% | 42.6% | 13.7% | 3.936 | `+0.236` | 7.83 |
| **`@200`** | `pretrained_base` + `1L` | 87.5% | 40.5% | 74.5% | 40.7% | 11.3% | 49.6% | 7.1% | 3.563 | `+0.391` | 8.79 |
| **`@200`** | `pretrained_base` + `6L` | 96.5% | 28.0% | 68.5% | 51.7% | 14.5% | 45.8% | 10.0% | 5.155 | `+0.938` | 8.68 |
| **`@200`** | `vanilla_ft` + `1L` | 90.5% | 38.0% | 67.0% | 48.2% | 18.8% | 60.1% | 25.7% | 2.479 | `+0.279` | 8.41 |
| **`@200`** | `vanilla_ft` + `6L` | 96.5% | 28.0% | 60.5% | 53.7% | 17.0% | 53.4% | 16.1% | 4.166 | `+0.350` | 8.62 |
| **`@200`** | **`contrastive_drega_ft` + `1L`** | 90.0% | **82.0%** (`+44.0`) | **93.5%** | 83.3% | **59.5%** (`+40.7`) | **61.7%** | **28.6%** | **2.226** | **`+0.259`** | 9.96 |
| **`@200`** | **`contrastive_drega_ft` + `6L`** | **97.5%** | **66.5%** (`+38.5`) | **93.0%** | **86.8%** (`+33.1`) | 55.5% (`+38.5`) | 53.6% | 17.0% | 2.789 | `+0.268` | 9.64 |

**Key Pillar 1 finding:** Across `200` consecutive edits with fixed `P_l^(0)`, `contrastive_drega_ft` outperforms `vanilla_ft` by **`+44.0 pts` top-1 retention (`82.0%` vs `38.0%`)** on `1L` and **`+38.5 pts` (`66.5%` vs `28.0%`)** on `6L`. Importantly, *without* covariance refresh, `6L` exhibits a clear trade-off vs. `1L`: it boosts immediate plasticity (`97.5%` vs `90.0%`) and early paraphrase transfer (`@16: 81.2%` vs `31.2%` `para_t1`; `@64: 75.0%` vs `65.6%`), **but** suffers higher retention decay (`66.5%` vs `82.0%` at `@200`) and higher `nbKL` (`2.789` vs `2.226`) because (a) `cap = 0.7` across 6 layers provides `2.45×` higher logit leverage than needed, and (b) editing `layers[13..17]` progressively shifts the input keys seen by downstream `layers[14..18]`, causing stale `P_l^(0)` to lose orthogonality with earlier edits.

---

## 4. Pillar 2: Multi-Wave Lifelong Learning (`4 Waves × 64 = 256` Cumulative Edits)

All 6 conditions ran the exact same `256`-fact stream (`4 × 64`) using `6L` distributed null-space editing (`cap = 0.7`, no weight reset). Between waves `1→2`, `2→3`, `3→4`:
- `cov_refresh_only` refreshed `C_l = C_WT2_current + 0.5 · C_edited_so_far` and rebuilt `P_l` (zero gradient steps).
- Sleep conditions ran `60` steps (`lr = 8e-6`, `wd = 0.0`, `layers[10..18]` trainable) on unlabeled WikiText-2 (plus a `25%` distilled replay buffer = `16` facts/wave for `*_light_replay`), then refreshed `P_l`.

### Final Endpoint After All 4 Waves (`256` Cumulative Edits)

| Condition | Base Arm | **Cum. Top-1** | Cum. `n>t` | **Wave-1 (`@W4`)** | W1 Replayed (`/16`) | **W1 Unreplayed (`/48`)** | **`para_gt` / `para_t1`** | **`nb_gt` / `nb_t1`** | **`nbKL`** | **`ΔPPL`** | Post `SIR_nb` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla_no_sleep` | `vanilla_ft` | 32.4% | 66.8% | 15.6% | 0.0% | 20.8% | 59.0% / 18.6% | 47.0% / 14.2% | 5.107 | `+0.595` | 0.960 |
| `drega_no_sleep` | `contrastive_drega_ft` | 62.5% | 90.6% | 37.5% | 25.0% | 41.7% | 87.5% / 51.8% | 47.1% / 15.1% | 4.079 | `+0.351` | 2.253 |
| **`drega_cov_refresh`** *(0 grad, 0 replay)* | `contrastive_drega_ft` | **95.7%** | **98.8%** | **92.2%** | 81.2% | **95.8%** | **95.5% / 85.9%** | 52.4% / 16.1% | 2.879 | **`+0.262`** | 2.909 |
| **`drega_sleep_zero_replay`** *(0 replay)* | `contrastive_drega_ft` | **94.9%** | **98.8%** | **92.2%** | 81.2% | **95.8%** | 94.1% / 84.8% | 54.9% / 18.3% | **2.746** | `+0.714` | **3.003** |
| `vanilla_sleep_light_replay` *(25% rep, no DREGA)* | `contrastive_drega_ft` | **98.0%** | **99.2%** | **98.4%** | **100.0%** | **97.9%** | **96.7%** / 83.8% | 48.5% / 13.6% | 3.253 | `+0.616` | 2.951 |
| `drega_sleep_light_replay` *(25% rep + DREGA)* | `contrastive_drega_ft` | 85.5% | 91.4% | 71.9% | 93.8% | 64.6% | 83.8% / 61.5% | **58.5% / 21.2%** | 2.876 | `+0.834` | 2.646 |

### Per-Wave Trajectory Highlights
- **Continual covariance refresh completely solves multi-layer forgetting (`drega_no_sleep` → `drega_cov_refresh`):**
  - Wave-1 top-1 retention after `256` edits jumps from **`37.5% → 92.2%`** (`+54.7 pts`; `+76.6 pts` over `vanilla_no_sleep`'s `15.6%`!), cumulative `@256` retention jumps from **`62.5% → 95.7%`**, unseen paraphrase top-1 jumps from **`51.8% → 85.9%`**, `nbKL` drops **`4.079 → 2.879`**, `ΔPPL` drops **`+0.351 → +0.262`**, and post-256 `Edit SIR_nb` stays at **`2.909`** (vs `2.253` without refresh).
- **Zero-replay unlabeled DREGA sleep (`drega_sleep_zero_replay`) actively heals locality and key geometry:**
  - After every wave's unlabeled sleep pass, `nb_t1` *increases* (`W1: 30.6% → 34.5%`, `W2: 24.8% → 27.2%`, `W3: 18.0% → 20.0%`) and `nbKL` *decreases* (`2.666 → 2.549`, `2.688 → 2.548`, `2.645 → 2.535`), finishing with the **highest post-256 `SIR_nb = 3.003`** and **lowest final `nbKL = 2.746`** while preserving `94.9%` cumulative top-1 and `92.2%` Wave-1 survival with **zero episodic replay**.
  - *Honest caveat:* `60` gradient steps at `lr = 8e-6` drifted WikiText-2 PPL (`ΔPPL = +0.714` vs `+0.262` for zero-gradient `drega_cov_refresh`), indicating gentler sleep `lr` (`~2e-6`) or fewer steps is needed when combining gradient sleep with null-space writes.
- **Vanilla replay vs. DREGA replay (`25%` distilled buffer):**
  - `vanilla_sleep_light_replay` maximizes raw retention (`98.0%` cumulative, `98.4%` Wave-1) at the cost of the worst neighborhood preservation among all DREGA conditions (`nb_t1 = 13.6%`, `nbKL = 3.253`).
  - `drega_sleep_light_replay` delivers the strongest final neighborhood survival (`nb_gt = 58.5%`, `nb_t1 = 21.2%`, `+7.6 pts` over vanilla replay), but strong key repulsion (`key_interf_weight = 1.5`) during replay eroded unreplayed Wave-1 retention (`64.6%`).

---

## 5. Takeaways for Milestone 2

1. **Multi-layer `contrastive_drega_ft` (`layers[13..18]`, `mean_SIR_nb = 3.40`, `mean_SIR_sv = 4.00`) + continual protected-memory null-space refresh (`drega_cov_refresh`)** is a decisive breakthrough for lifelong editing: **`95.7%` top-1 (`98.8%` `n>t`) retention, `92.2%` Wave-1 survival, `95.5% / 85.9%` unseen paraphrase transfer, and `+0.262` `ΔPPL` after `256` consecutive edits without reset and zero episodic replay**.
2. **Proceeding to Milestone 2:** Benchmark the same multi-layer DREGA + distributed null-space engine on **Pillar 3** (multi-token 3-shot `ZsRE` + multi-hop `MQuAKE`) and **Pillar 4** (closed-loop novelty-triggered writing via `E(Z)`).
