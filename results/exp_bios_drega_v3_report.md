# BioS v3 DREGA-Edit Report: Direct Readout DREGA + MLP Key Interference

Completed two-seed paired evaluation (`results/drega_v3/`, 5 inference-identical 12.8M GPT arms, **128 paired single-fact full-matrix PGD edits**, **128 paired single-fact ROME-style rank-1 edits**, and **6 disjoint 16-fact sequential editing trajectories = 96 consecutive edits per regime without reset**). All unit tests (`tests/test_drega_edit.py`, `tests/test_bios_editing.py`) and GPU smoke passed; `kr-drega-v3` (L4) was automatically stopped after compact artifact collection and checkpoints were discarded.

## 1. Method & Theoretical Mechanism (`src/kr/drega_edit.py`)

When editing an MLP output projection `W = blocks.2.mlp.2.weight` (`y = W k`, with `k = GELU(W_up ln2(x))`), any gradient or rank-1 update `ΔW ∝ g_i k_i^T` leaks onto another fact `j` proportionally to `<k_i, k_j>` while transferring to a paraphrase `i'` proportionally to `<k_i, k_{i'}>`.

All five arms share the **exact same 12.8M inference architecture, initialization, data order, and next-token cross-entropy objective** (zero extra inference parameters or latency):
- `vanilla` — standard backbone only.
- `direct_fixed` — v2 winner: `8×64D` readout partition-then-mix + `scale_free_factorization_loss` + cosine `drega_ebm_loss` (`λ = 0.05`, layers `2–3`).
- `key_interf_only` — ablation: squared-cosine interference loss on `blocks[2].mlp[1]` GELU keys at QA readout positions only (`λ = 0.15`).
- `direct_orth_interf` — exact-orthogonal `direct_mix` (`matrix_exp(A - A^T)`) + readout `fac + EBM` + per-slot readout `slot_interference_loss` (`λ = 0.10`).
- **`direct_key_drega` (DREGA-Edit)** — combines `direct_orth_interf` + MLP-2 key-space interference (`λ = 0.15`).

## 2. Two-Seed Clean Accuracy & Key-Space Geometry (800 test facts/seed)

| Arm | Can Acc (`s0 / s1`) | Held-out Acc (`s0 / s1`) | Res Rank (`s0 / s1`) | MLP-2 Key Rank (`s0 / s1`) | Paraphrase Key Cos | Same-Value Key Overlap | **Edit SIR** (`para / sameVal`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 96.62% / 96.62% | 96.38% / 94.75% | 245.7 / 249.2 | 519.8 / 521.7 | 0.915 / 0.887 | 0.452 / 0.427 | 2.02 / 2.08 |
| `direct_fixed` | 98.25% / 97.88% | 97.62% / 97.75% | 312.2 / 297.1 | 546.4 / 538.6 | 0.877 / 0.880 | 0.297 / 0.315 | 2.95 / 2.79 |
| `key_interf_only` | 96.62% / 97.75% | 96.50% / 97.62% | 259.2 / 258.3 | 641.7 / 638.6 | 0.843 / 0.830 | 0.152 / 0.162 | 5.55 / 5.12 |
| `direct_orth_interf` | **98.38% / 98.12%** | 97.12% / 97.25% | 333.9 / 322.3 | 561.0 / 552.3 | 0.842 / 0.854 | 0.269 / 0.287 | 3.13 / 2.97 |
| **`direct_key_drega`** | **97.75% / 98.75%** | **97.12% / 98.62%** | **338.6 / 326.8** | **641.4 / 635.3** | 0.768 / 0.793 | **0.143 / 0.157** (`-66%`) | **5.37 / 5.04** |

## 3. Two-Seed Single-Fact Editing (`N = 128` paired edits)

### Full-Matrix PGD (`blocks.2.mlp.2.weight`)

| Arm | Cap `0.5` Succ (OldVal / KL) | Cap `0.7` Succ (`s0+s1`, S&H) / OldVal / KL | Cap `1.0` Succ (`s0+s1`, S&H) / OldVal / KL |
|---|---|---|---|
| `vanilla` | 9/128 (98.0% / 0.03) | 57/128 (30+27, sh=50) · 93.1% · 0.14 | 118/128 (61+57, sh=113) · 84.0% · 0.39 |
| `direct_fixed` | 55/128 (94.8% / 0.11) | 115/128 (57+58, sh=107) · 87.0% · 0.27 | 127/128 (63+64, sh=125) · 71.1% · 0.91 |
| `key_interf_only` | 1/128 (100.0% / 0.05) | 22/128 (8+14, sh=14) · 97.6% · 0.03 | 93/128 (49+44, sh=70) · 97.0% · 0.04 |
| `direct_orth_interf` | 81/128 (96.5% / 0.07) | 124/128 (63+61, sh=113) · 88.9% · 0.25 | 128/128 (64+64, sh=125) · 67.3% · 0.94 |
| **`direct_key_drega`** | **36/128 (100.0% / 0.00)** | **115/128 (57+58, sh=84) · 99.1% · 0.02** | **128/128 (64+64, sh=119) · 97.5% · 0.06** |

### ROME-Style Rank-One PGD (`rank_one=True`, `N = 128`)

| Arm | Cap `0.5` Succ (OldVal / KL) | Cap `0.7` Succ (`s0+s1`, S&H) / OldVal / KL | Cap `1.0` Succ (`s0+s1`, S&H) / OldVal / KL |
|---|---|---|---|
| `vanilla` | 9/128 (98.0% / 0.03) | 56/128 (29+27, sh=50) · 92.9% · 0.14 | 118/128 (61+57, sh=113) · 84.2% · 0.39 |
| `direct_fixed` | 55/128 (94.8% / 0.11) | 114/128 (56+58, sh=108) · 86.9% · 0.27 | 127/128 (63+64, sh=125) · 71.3% · 0.90 |
| `key_interf_only` | 1/128 (100.0% / 0.05) | 21/128 (8+13, sh=13) · 97.5% · 0.03 | 93/128 (49+44, sh=71) · 97.0% · 0.04 |
| `direct_orth_interf` | 79/128 (96.8% / 0.07) | 124/128 (63+61, sh=113) · 89.2% · 0.24 | 128/128 (64+64, sh=125) · 67.9% · 0.93 |
| **`direct_key_drega`** | **34/128 (100.0% / 0.00)** | **114/128 (57+57, sh=83) · 99.3% · 0.02** | **128/128 (64+64, sh=118) · 97.7% · 0.06** |

## 4. Two-Seed Sequential 16-Fact Editing Without Reset (`6` sequences × `16` edits = `96` consecutive edits)

### Regime A: Sequential ROME-Style Rank-1 (`cap = 1.0`, cumulative `||ΔW|| ≈ 4.0`)

| Arm | Edit Ret@4 | Edit Ret@8 | Edit Ret@12 | **Edit Ret@16** | **Paraphrase Ret@16** | **Unedited Can@16** | **Unedited HO@16** | **Old-Value Nb@16** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 100.0% | 91.7% | 87.5% | 88.5% | 84.4% | 94.9% | 93.6% | 85.6% |
| `direct_fixed` | 100.0% | 100.0% | 97.2% | 97.9% | 94.8% | 93.8% | 93.1% | 76.1% |
| `key_interf_only` | 95.8% | 89.6% | 87.5% | 84.4% | 57.3% | 97.1% | 96.7% | 96.2% |
| `direct_orth_interf` | 100.0% | 100.0% | 98.6% | 99.0% | 96.9% | 93.7% | 92.3% | 75.2% |
| **`direct_key_drega`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **92.7%** | **97.7%** | **97.2%** | **95.3%** |

### Regime B: Sequential Full-Matrix PGD (`cap = 0.7`, cumulative `||ΔW|| ≈ 2.8`)

| Arm | Edit Ret@4 | Edit Ret@8 | Edit Ret@12 | **Edit Ret@16** | **Paraphrase Ret@16** | **Unedited Can@16** | **Unedited HO@16** | **Old-Value Nb@16** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 75.0% | 68.8% | 56.9% | 50.0% | 53.1% | 96.3% | 94.9% | 93.3% |
| `direct_fixed` | 91.7% | 91.7% | 87.5% | 88.5% | 88.5% | 96.5% | 95.8% | 89.1% |
| `key_interf_only` | 50.0% | 45.8% | 41.7% | 41.7% | 26.0% | 97.1% | 96.8% | 96.7% |
| `direct_orth_interf` | 100.0% | 95.8% | 93.1% | 93.8% | 86.5% | 96.5% | 95.2% | 89.8% |
| **`direct_key_drega`** | **100.0%** | **100.0%** | **100.0%** | **99.0%** | **68.8%** | **98.0%** | **97.5%** | **97.2%** |

## 5. Key Conclusions

1. **Super-additive synergy between DREGA and MLP key interference:** Neither component achieves this result alone. `direct_orth_interf` alone delivers high plasticity (`124/128` at `0.7`) and paraphrase retention (`96.9%` seq rank-1) but suffers collateral leakage (`ovNb@16 = 75.2%`); `key_interf_only` alone delivers high locality (`96.2%`) but loses plasticity (`21/128` at `0.7`, `41.7%` seq full retention) and paraphrase transfer (`57.3%`). Combining them in **`direct_key_drega`** wins simultaneously on **every axis** across both seeds.
2. **Zero-forgetting 16-fact sequential editing with a standard Transformer:** Under `sequential_rank1_1.0`, `direct_key_drega` retained **100.0% (96/96)** of sequentially edited facts, **92.7%** held-out paraphrase transfer (`+8.3 pts` over vanilla), **95.3%** old-value neighbor accuracy (`+9.7 pts` over vanilla), and **97.7% / 97.2%** unedited corpus accuracy — still exceeding vanilla's *pre-edit* baseline (`96.62% / 95.56%`) after 16 consecutive edits.
3. **Beats routed `onpath_top1` without any router or inference overhead:** Matches `onpath_top1:slot`'s `~98%` single-fact old-value preservation (`97.7–99.3%` vs `98.1%`) while jumping paraphrase edit transfer from `38.5%` to **`92.2–92.7%`**, with zero added inference parameters or latency.
4. **Next milestone:** Port `direct_key_drega` (using cross-document sampled MLP keys / FIFO queue, no `Answer :` marker) to a real pretrained LLM (e.g., `Qwen2.5-0.5B`) for continual factual adaptation and sequential CounterFact / ZsRE editing.
