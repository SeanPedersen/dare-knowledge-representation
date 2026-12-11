# Experiment Report: DREGA Transfer to Causal Transformers (4-Layer Factual GPT)

**Date:** 2026-12-02  
**Hardware:** Google Colab L4 GPU (`cuda`, `bf16` + Flash SDPA)  
**Architecture:** 4-layer Pre-LN Causal GPT (`d_model=512`, `n_head=8`, ~13M params) trained from scratch for `1,600` steps (`batch_size=128`, 3 seeds) on a BioS-style factual biography & QA corpus (`320` trained entities across 8 domains + `60` unknown entities).  
**Key Design:** Residual-preserving **1D Sequence-Attention DREGA (`SequenceSlotDREGATap`)** on blocks 3 & 4 (`K=8 × 64D = 512D`, `L2_last_two`)—the exact 1D sequence analog of CNN Pre-GAP Spatial Attention Slots.  
**Raw Data:** [exp_lm_drega_v2_results.json](exp_lm_drega_v2_results.json) *(V1 residual-overwrite ablation archived in [exp_lm_drega_results.json](exp_lm_drega_results.json))*  
**Code:** [src/kr/lm.py](../src/kr/lm.py), [experiments/exp_lm_drega_v2.py](../experiments/exp_lm_drega_v2.py)

---

## 1. Results Summary (Mean ± Std across 3 Seeds)

| Method | **Held-Out QA Acc** | **Step 400** | **Step 800** | **Step 1200** | **Noise AURC** | Drift ↓ | CKA | **Full Chimera (DREGA / kNN)** | **2-Attr Swap (DREGA / kNN)** | **Unknown Entity (DREGA / kNN)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_vanilla_gpt` | 0.782 ± 0.031 | 0.653 ± 0.037 | 0.758 ± 0.034 | 0.770 ± 0.034 | 0.758 ± 0.041 | 0.028 | 0.619 | — / 0.562 | — / 0.511 | — / 0.640 |
| `C0_seqslot_fac` *(decorr only)* | 0.823 ± 0.010 | 0.520 ± 0.023 | 0.758 ± 0.016 | 0.811 ± 0.022 | 0.799 ± 0.021 | 0.023 | **0.133** | — / 0.498 | — / 0.493 | — / 0.489 |
| **`C4_seqslot_drega`** *(full DREGA)* | **0.877 ± 0.005** | **0.673 ± 0.036** | **0.808 ± 0.012** | **0.863 ± 0.009** | **0.853 ± 0.011** | 0.024 | 0.176 | **0.670** / 0.562 | **0.627** / 0.511 | **0.690** / 0.640 |
| `D_seqslot_drega_anna` | 0.819 ± 0.016 | 0.592 ± 0.060 | 0.784 ± 0.006 | 0.818 ± 0.019 | 0.800 ± 0.011 | **0.022** | 0.217 | 0.528 / 0.497 | 0.504 / 0.498 | 0.498 / 0.459 |

---

## 2. Key Scientific Learnings

1. **DREGA transfers even *stronger* to Transformers than to CNNs (+9.5 pts factual generalization & >2× faster convergence!):**
   - **`C4_seqslot_drega`** lifted held-out QA generalization (answering unseen QA prompts about trained biographies) from **`78.2% ± 3.1%`** $\to$ **`87.7% ± 0.5%`** (**+9.5 full percentage points** with **6× lower seed variance**!).
   - At **Step 800** (half the training budget), **`C4_seqslot_drega` (`80.8%`) already beat `A_vanilla_gpt`'s final Step-1600 accuracy (`78.2%`)**—a **>2× speedup in factual knowledge consolidation**.
   - **Clean additive decomposition of DREGA's two halves:** Decorrelation alone (`C0_seqslot_fac`) contributed **`+4.1 pts`** (`78.2% -> 82.3%`), and adding **Cosine Associative Energy Basins (`C4_seqslot_drega`)** contributed **another `+5.4 pts` on top (`82.3% -> 87.7%`)**!

2. **+9.5 pts prompt-embedding perturbation robustness (`75.8% -> 85.3%`):**
   - Under progressive Gaussian perturbations to prompt embeddings (`σ ∈ {0.15, 0.30, 0.50}` relative to embedding std), `C4_seqslot_drega` maintained **`85.3% ± 1.1%`** QA accuracy vs. `75.8% ± 4.1%` for Vanilla GPT, with `-14%` lower residual-stream drift (`0.024 vs 0.028`).

3. **Intrinsic single-pass hallucination / chimeric-fact detection beats latent $k$-NN across all 3 OOD regimes:**
   - Without storing any training corpus, DREGA's associative energy $E(Z)$ achieved **`0.670`** AUROC on full cross-domain chimeric facts (vs. Vanilla latent $k$-NN `0.562`, +10.8 pts), **`0.627`** on subtle 2-attribute swapped facts (vs. `0.511`, +11.6 pts), and **`0.690`** on unknown entities (vs. `0.640`, +5.0 pts).

4. **Two critical architectural lessons learned for Transformers:**
   - **Preserve the residual stream (`V1` vs. `V2`):** Overwriting the final Transformer residual stream (`x = flat_slots` in V1) broke `lm_head` and collapsed QA accuracy to `43.2%`. Keeping the residual stream intact and attaching `SequenceSlotDREGATap` as an end-to-end side-tap lifted accuracy to `87.7%`.
   - **Why inter-sample ANNA hurt on factual knowledge (`D_seqslot_drega_anna`: `87.7% -> 81.9%`, Chimera `0.670 -> 0.528`):** Pulling nearest-neighbor biographies toward each other blurs distinct individuals who share a domain/city—directly illustrating the *liminal learning* / factual-boundary blurring hazard noted in [plan.md](../plan.md). Pure intra-sample **DREGA** preserves sharp entity–attribute boundaries.
