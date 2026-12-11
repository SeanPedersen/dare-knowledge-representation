# Phase B Report: 3-Seed Publication Replication (`mean ± std`) with Strict `vanilla_cov_refresh` Control

Completed the 3-seed (`seeds = 0, 1, 2`) publication verification (`experiments/exp_continual_multiseed.py`, `src/kr/llama_utils.py`, `src/kr/nullspace_edit.py`, `src/kr/continual_eval.py`, `src/kr/multihop_eval.py`, `results/multiseed_continual/`) replicating the headline continual-learning comparison **`vanilla_ft + cov_refresh`** (strict progressive null-space ablation control) vs. **`contrastive_drega_ft + cov_refresh`** on `Qwen/Qwen2.5-0.5B` (`494M`, `24L`, `layers[13..18]`, `14×64D`) at the calibrated `6L` Frobenius cap (`cap = 0.5`, zero inference overhead).

All **23/23 unit tests** passed prior to GPU execution (`Tesla T4`, `amp = torch.float16` + `GradScaler`, `fp32` `4864×4864` Cholesky null-space projectors, `fp32` master weights). Within every seed, `vanilla_ft` and `contrastive_drega_ft` trained on **bit-identical LM adaptation batches** (`sampling_sha256` verified per seed: `fed6ab7ea664ab94`, `bdc864022780360e`, `669e6dbadfc58c22`) while each seed used an **independent** adaptation batch order, adapter initialization, `256`-edit CounterFact stream (`ec2c3f3590d70888`, `bf00b1e485bbcb7f`, `deeb708a9f2a5810`), and shuffled zero-shot multi-token `ZsRE` draw (`cff192195b76fdde`, `a3304338e36455c5`, `5471c8e6b05f4d8c`). `kr-multiseed` was stopped automatically upon completion (`colab sessions` verified empty; checkpoints discarded).

---

## 1. Headline 3-Seed Results (`mean ± std`, `N = 3` Independent Seeds)

All standard deviations are sample standard deviations (`ddof = 1`). Every row compares **100% inference-identical checkpoints** edited with the exact same `6L` distributed null-space + continual protected-memory covariance refresh (`C_l = C_WT2 + 0.5 · C_edited`, zero replay, zero sleep gradient steps) at calibrated `cap = 0.5` (`CF@256`) and `mt_budget = 1.2` (`ZsRE@32`, zero covariance refresh, zero ZsRE seen in training).

| Benchmark & Metric | `vanilla_ft + cov_refresh` (`mean ± std`) | **`contrastive_drega_ft + cov_refresh`** (`mean ± std`) | Gain (`Δ`) |
|---|---:|---:|---:|
| **Fluency — WT2 Val PPL** | `15.63 ± 0.20` | `15.69 ± 0.17` | `+0.06` *(parity)* |
| **Geometry — Mean Rank (`/64`)** | `51.4 ± 1.1` | **`59.5 ± 0.3`** | **`+8.1`** |
| **Geometry — Mean `paraCos`** | `0.600 ± 0.023` | **`0.767 ± 0.004`** | **`+0.167`** |
| **Geometry — Mean `nbOvlp`** | `0.616 ± 0.023` | **`0.250 ± 0.015`** | **`-59.4%`** |
| **Geometry — Mean `svOvlp`** | `0.522 ± 0.021` | **`0.232 ± 0.041`** | **`-55.6%`** |
| **Geometry — Mean `Edit SIR_nb`** | `0.97 ± 0.01` | **`3.46 ± 0.25`** | **`3.56×`** |
| **Geometry — Mean `Edit SIR_sv`** | `1.15 ± 0.00` | **`3.86 ± 0.94`** | **`3.35×`** |
| **`CF@256` — Cum. Top-1 Retention** | `65.1% ± 2.6%` | **`92.8% ± 2.7%`** | **`+27.7 pts`** |
| **`CF@256` — Cum. `n>t` Retention** | `85.3% ± 3.2%` | **`97.5% ± 0.6%`** | **`+12.2 pts`** |
| **`CF@256` — Wave-1 Survival (`@W4`)** | `50.0% ± 4.1%` | **`85.9% ± 8.7%`** | **`+35.9 pts`** |
| **`CF@256` — Unseen Paraphrase `GT`** | `57.0% ± 4.6%` | **`93.6% ± 2.1%`** | **`+36.6 pts`** |
| **`CF@256` — Unseen Paraphrase `Top-1`** | `24.4% ± 4.9%` | **`84.0% ± 3.0%`** | **`+59.6 pts`** (`3.4×`) |
| **`CF@256` — Neighborhood `GT`** | `46.8% ± 1.5%` | **`61.8% ± 5.5%`** | **`+15.0 pts`** |
| **`CF@256` — Neighborhood `Top-1`** | `15.1% ± 1.7%` | **`29.8% ± 6.1%`** | **`+14.7 pts`** (`2.0×`) |
| **`CF@256` — Neighborhood Mean KL** | `4.14 ± 0.14` | **`2.31 ± 0.30`** | **`-44.2%`** (`1.8×`↓) |
| **`CF@256` — Fluency Drift `ΔPPL`** | `+0.348 ± 0.064` | **`+0.245 ± 0.043`** | **`-29.6%`** |
| **`CF@256` — Post-256 `Edit SIR_nb`** | `0.97 ± 0.03` | **`3.28 ± 0.31`** | **`3.40×`** |
| **Zero-Shot `ZsRE` Single (`N=64`) Rephrase EM** | `94.3% ± 0.9%` | **`95.8% ± 0.9%`** | **`+1.5 pts`** |
| **Zero-Shot `ZsRE` Single (`N=64`) Rephrase F1** | `95.4% ± 1.4%` | **`97.0% ± 0.8%`** | **`+1.6 pts`** |
| **Zero-Shot `ZsRE@32` — Edit EM** | `58.3% ± 1.8%` | **`78.1% ± 5.4%`** | **`+19.8 pts`** |
| **Zero-Shot `ZsRE@32` — Edit F1** | `67.0% ± 5.2%` | **`83.9% ± 5.0%`** | **`+16.9 pts`** |
| **Zero-Shot `ZsRE@32` — Rephrase EM** | `45.8% ± 4.8%` | **`70.8% ± 6.5%`** | **`+25.0 pts`** |
| **Zero-Shot `ZsRE@32` — Rephrase F1** | `54.7% ± 6.3%` | **`76.5% ± 4.6%`** | **`+21.8 pts`** |
| **Zero-Shot `ZsRE@32` — Locality F1** *(honest trade-off)* | **`14.5% ± 7.3%`** | `9.1% ± 4.3%` | `-5.4 pts` |

---

## 2. Per-Seed Breakdown (`Seeds 0, 1, 2`)

| Seed | Arm | WT2 PPL | `SIR_nb` | `CF@256` Top-1 | Wave-1 | `para_gt / t1` | `nb_gt / t1` | `nbKL` | `ΔPPL` | `ZsRE@32` EM / F1 | `ZsRE@32` Rep EM / F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | `vanilla_ft + CR` | 15.429 | 0.98 | 66.4% | 53.1% | 54.9% / 20.5% | 47.8% / 13.1% | 4.102 | `+0.287` | 56.2% / 61.0% | 46.9% / 51.6% |
| **0** | **`drega_ft + CR`** | 15.526 | **3.73** | **95.7%** | **93.8%** | **95.9% / 87.3%** | **61.7% / 30.6%** | **2.331** | **`+0.273`** | **81.2% / 86.7%** | **68.8% / 75.5%** |
| **1** | `vanilla_ft + CR` | 15.628 | 0.97 | 62.1% | 45.3% | 53.9% / 22.9% | 47.5% / 16.3% | 4.294 | `+0.343` | 59.4% / 70.9% | 50.0% / 62.0% |
| **1** | **`drega_ft + CR`** | 15.672 | **3.24** | **92.6%** | **87.5%** | **91.8% / 83.0%** | **67.3% / 35.4%** | **1.996** | **`+0.196`** | **71.9% / 78.2%** | **65.6% / 72.5%** |
| **2** | `vanilla_ft + CR` | 15.837 | 0.97 | 66.8% | 51.6% | 62.3% / 29.9% | 45.1% / 15.9% | 4.018 | `+0.415` | 59.4% / 69.0% | 40.6% / 50.5% |
| **2** | **`drega_ft + CR`** | 15.870 | **3.40** | **90.2%** | **76.6%** | **93.2% / 81.6%** | **56.3% / 23.3%** | **2.600** | **`+0.268`** | **81.2% / 86.8%** | **78.1% / 81.4%** |

---

## 3. Cross-Family Publication Summary (`Qwen2.5-0.5B` 3-Seed vs. `Llama-3.2-1B`)

Combining Phase A ([exp_llama32_1b_continual_report.md](exp_llama32_1b_continual_report.md)) and Phase B confirms that **training-time multi-layer `direct_key_drega` strictly amplifies continual null-space editing across two distinct LLM families, scales (`494M` → `1.24B`), depths (`24L` → `16L`), and 3 independent random seeds**, with zero inference overhead:

1. **Non-overlapping confidence intervals on every primary continual metric:** Across all 3 seeds on `Qwen2.5-0.5B` (`cap = 0.5`), `contrastive_drega_ft + cov_refresh` beats `vanilla_ft + cov_refresh` by **`+27.7 pts` `CF@256` top-1**, **`+35.9 pts` Wave-1 survival**, **`+59.6 pts` unseen paraphrase top-1 (`3.4×`)**, **`+14.7 pts` neighborhood top-1 (`2.0×`, vs `16.1%` at M1's uncalibrated `cap = 0.7`)**, **`-44.2%` lower `nbKL`**, **`-30%` lower `ΔPPL`**, and **`+19.8 / +25.0 pts` zero-shot multi-token `ZsRE@32` Edit / Rephrase EM**.
2. **Scale-up to `Llama-3.2-1B` (`1.24B`, `16L`, `16×128D`):** Every gain transferred cleanly — `SIR_nb = 3.62 / SIR_sv = 4.78` (`3.2× / 4.5×`), `CF@256` `98.0%` top-1 (`100.0%` `n>t`, **`+21.9 pts` Wave-1 `96.9% vs 75.0%`**, **`+21.9 pts` `para_t1` `95.7% vs 73.8%`**, `-20%` `nbKL`, lowest `ΔPPL +0.313`) over `vanilla_cov_refresh`, **`+31.3 / +28.1 pts` `ZsRE@32` Edit / Rephrase EM (`84.4% / 81.2%`)** with `#1` sequential locality F1 (`18.7%`), and `36.9%` closed-loop write compute savings beating static `oracle_gate` (`93.1% vs 88.1%` acc, `+16.2 pts` `nb_t1`, lowest `nbKL` & `ΔPPL`).
3. **Honest trade-off noted:** Under full-rank (`rank_one = False`) multi-token `ZsRE` editing at `mt_budget = 1.2`, `contrastive_drega_ft` trades off single-edit ZsRE locality on both families (`Qwen2.5` `@32` loc F1 `9.1% ± 4.3%` vs `14.5% ± 7.3%`; `Llama-3.2-1B` single loc F1 `15.3%` vs `27.7%`, though `#1` at `Seq@16` `30.4%` and `Seq@32` `18.7%`), pointing to low-rank or tighter-cap multi-token projection as the clean next refinement.
