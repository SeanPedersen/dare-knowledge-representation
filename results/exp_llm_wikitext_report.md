# Experiment Report: 82M Modern RoPE+SwiGLU LLM on Real WikiText-103 (V1 Diagnostic → V2 Fix)

**Date:** 2026-12-03  
**Hardware:** Google Colab L4 GPU (`cuda`, `bf16` + Flash SDPA)  
**Model:** ~81–82.4M-param 6-layer RoPE + RMSNorm + SwiGLU Causal LLM (`d_model=768`, `n_head=12`, weight-tied GPT-2 BPE `vocab=50,257`, `seq_len=256`, `1,200` steps × `batch_size=64` = `19.7M` real Wikipedia tokens/run, seed 0).  
**Raw Data:** [exp_llm_drega_fast_results.json](exp_llm_drega_fast_results.json) (V1), [exp_llm_wikitext_v2_results.json](exp_llm_wikitext_v2_results.json) (V2), [exp_llm_k16_results.json](exp_llm_k16_results.json) (K=16 / depth)  
**Code:** [src/kr/llm.py](../src/kr/llm.py), [experiments/exp_llm_wikitext.py](../experiments/exp_llm_wikitext.py)

---

## 1. Head-to-Head Results (Seed 0, 19.7M Real WikiText-103 Tokens)

| Method | Params | **Wall Time** | **PPL @ s300 ↓** | **PPL @ s600 ↓** | **Final Val PPL ↓** | Noise PPL (`0.20`) | **Inter-Slot CKA** | **Article-Splice (DREGA / NLL / kNN)** | **Word-Salad (DREGA / kNN)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_vanilla_81M` | 81.0M | 573.5s | — | 119.45 | **86.57** | **79.33** | 0.852 | — / 0.580 / — | — / — |
| `C4_drega_81M` *(V1, naive `T=256`)* | 82.4M | 607.2s (+5.9%) | 245.98 | 149.88 | 100.98 | 93.22 | 0.971 *(collapsed)* | 0.503 / 0.571 / 0.478 | 0.490 / 0.488 |
| **`C4_drega_81M_v2`** *(V2: Diverse Attn + FIFO Queue, `K=8`, `L2`)* | 82.4M | 611.9s (**+6.7%**) | **204.21** | **118.15** *(-1.3 PPL)* | **86.64** *(parity)* | 79.89 | **0.005** *(attn overlap `0.000`)* | **0.704** / 0.579 / 0.514 *(**+12.5 over NLL, +19.0 over kNN!**)* | **0.963** / 0.736 *(**+22.7 over kNN!**)* |
| `C4_k16_l2` *(V2, `K=16×64D`, layers 4–5)* | 84.8M | 641.6s (+11.9%) | 200.66 | 119.66 | 86.71 | 80.13 | 0.003 | **0.743** / 0.579 / — | — |
| `C4_k16_all6` *(V2, `K=16×64D`, all 6 layers)* | 92.2M | 736.0s (+28.3%) | **194.67** | **117.32** | **85.38** *(-1.2)* | **78.97** | 0.004 | **0.745** / 0.582 / — | — |

*Params include the DREGA side-taps, which are not on the LM forward path (they do not add LM capacity). Shuffle detection fails for every DREGA variant (`C4_k16_l2` 0.476, `C4_k16_all6` 0.487 vs NLL 0.584–0.588).*

---

## 2. What Fixed Long-Context LLM DREGA (V1 → V2)

1. **Attention-diversity + RMSNorm + temperature (`0.5`) + orthogonal init:** Eliminated V1's uniform `1/256` pooling collapse completely (`attn_overlap = 0.000`, `CKA: 0.971 -> 0.005`, `full_erank = 93.2`).
2. **Detached 192-passage FIFO slot queue (`B_eff = 256 = 4 × D`):** Removed finite-sample `B=64 == D=64` correlation noise at zero extra VRAM, while providing richer slot-shuffled negatives for the Cosine Bilinear EBM.
3. **Calibrated LM loss weights (`λ_fac=0.03, λ_rel=0.05, λ_div=0.15, warmup=200`):** Erased V1's `+14.4` PPL degradation (`100.98 -> 86.64`), slightly outpaced Vanilla at halfway (`s600: 118.15 vs 119.45`), and kept total wall-clock overhead to **`+6.7%`**.
4. **Breakthrough on real-English chimeric incoherence (`Article-Splice`):** Where standard Perplexity (`0.579`), MSP (`0.515`), and Latent $k$-NN (`0.514`) are all nearly blind to splicing 128 tokens of Wikipedia Article A with 128 tokens of unrelated Article B, **DREGA's single-pass energy $E(Z)$ achieved `0.704` AUROC (+12.5 pts over Perplexity, +19.0 pts over $k$-NN)**.

---

## 3. K=16 and All-Layer DREGA (Seed 0)

- **`K = 16 × 64D` keeps slots orthogonal** on a 768D LLM (`CKA 0.003–0.004`, `attn_overlap ≤ 0.001`) — unlike CIFAR, where `K=16` forced `D=32` and broke.
- **Splice detection scales with K:** `0.704 (K=8) → 0.743–0.745 (K=16)`, +16 pts over NLL.
- **All-layer DREGA is the first config ahead of Vanilla on PPL at every checkpoint** (`s600 117.32 vs 119.45`, final `85.38 vs 86.57`, noise PPL `78.97 vs 79.33`) — but by only ~1.2 PPL on a single seed, and at **+28% wall-clock**, so it is **not compute-matched-better yet**.

## 4. Honest Assessment & Next Step

- Not yet evidence that DREGA accelerates pretraining: gaps (≤1.4%) are within plausible seed noise, Vanilla has no s300 checkpoint, and DREGA costs 6–28% more compute.
- DREGA is a **passage-level topic-coherence detector** (splice ✓), not a general coherence detector (shuffle ✗, word salad is trivially caught by NLL).
- **Next:** data-constrained multi-epoch regime (~2M-token subset, ~10 epochs) vs `A_vanilla` **and a dropout-regularized Vanilla baseline**, multi-seed, with dense val-PPL curves — the regime where DREGA previously won (grokking, CIFAR 20%, BioS).
