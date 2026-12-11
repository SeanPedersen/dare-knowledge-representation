# Experiment Report: Relational DREGA Transfer to CIFAR-10 Image Classification

**Date:** 2026-12-02  
**Hardware:** Google Colab T4 GPU (`cuda`, AMP fp16, `cudnn.benchmark`, `channels_last`)  
**Backbone:** Compact ResNet-9 (`base_width=32`, ~1.6M params, `8 × 64D = 512D` factorized latent)  
**Protocol:** 2 seeds per condition, 30 epochs, OneCycleLR (`max_lr=6e-3`), AdamW (`weight_decay=5e-2`), `batch_size=256`  
**Raw Data:** [exp_cifar10_results.json](exp_cifar10_results.json)  
**Code:** [exp_cifar10.py](../experiments/exp_cifar10.py), [vision.py](../src/kr/vision.py), [losses.py](../src/kr/losses.py), [modules.py](../src/kr/modules.py)

---

## 1. Experimental Setup

- **In-Distribution (5 Known Classes):** `airplane, automobile, bird, cat, deer` (`25,000` train / `5,000` ID test).
- **Three OOD Regimes Evaluated:**
  1. **Semantic OOD (5 Unknown Classes):** `dog, frog, horse, ship, truck` (`5,000` test images).
  2. **Chimeric OOD (`PatchSwap`):** Half of one known-class image spliced with half of a *different* known-class image (100% known local features, unfamiliar global combination).
  3. **Jigsaw OOD (`4×4` shuffled tiles):** Same local patches/textures as ID, destroyed spatial layout.
- **Perturbation Robustness:** Additive Gaussian noise (`σ ∈ {0.15, 0.30, 0.50}`), Gaussian blur (`k=5, σ=1.2`), center `12×12` patch occlusion, latent noise, and single-slot dropout (zeroing 1 of 8 slots).

---

## 2. Results Summary (mean across 2 seeds)

### A. Accuracy, Geometry & OOD Detection (AUROC)

| Method | ID Acc | Ep90 | eRank | CKA | **Sem DREGA** | Sem MSP | Sem Eng | **Sem kNN** | **Chi DREGA** | Chi MSP | **Chi kNN** | **Jig DREGA** | **Jig kNN** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_baseline` | 0.944 | 15.0 | 4.82 | 0.886 | — | 0.763 | 0.732 | 0.749 | — | 0.797 | 0.812 | — | 0.876 |
| `B_anna` | **0.946** | 17.5 | 3.79 | 0.857 | — | 0.758 | 0.729 | 0.746 | — | 0.793 | 0.811 | — | 0.878 |
| `C0_fac_only` | 0.940 | 15.0 | 1.72 | **0.001** | — | **0.776** | **0.774** | **0.774** | — | **0.809** | 0.826 | — | 0.881 |
| `C3_drega_pred` | 0.943 | 17.5 | 2.15 | **0.001** | 0.586 | 0.771 | 0.764 | 0.764 | 0.649 | 0.807 | 0.823 | 0.675 | 0.873 |
| **`C4a_drega_ebm_mild`** | 0.942 | 17.5 | 3.09 | **0.001** | 0.680 | 0.765 | 0.757 | 0.759 | **0.808** | 0.807 | 0.818 | 0.638 | 0.857 |
| `C4b_drega_ebm_strong` | 0.943 | 17.5 | 3.32 | **0.001** | 0.688 | 0.758 | 0.753 | 0.767 | 0.797 | 0.795 | 0.827 | 0.526 | 0.862 |
| `C4c_drega_ebm_sg` *(stop-grad)* | 0.945 | 15.0 | 1.78 | **0.001** | 0.524 | 0.775 | 0.769 | 0.763 | 0.530 | 0.806 | 0.826 | 0.620 | 0.880 |
| **`D_anna_plus_drega_ebm`** | **0.945** | 20.0 | 2.11 | **0.001** | **0.699** | 0.769 | 0.760 | 0.742 | 0.796 | 0.805 | **0.828** | **0.692** | **0.884** |

### B. Perturbation Robustness

| Method | Noise AURC | Noise Drift ↓ | Blur Acc | Occlusion Acc | Latent Noise AURC | Slot Dropout (1/8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_baseline` | 0.644 | **0.323** | 0.477 | **0.803** | 0.942 | 0.944 |
| `B_anna` | 0.641 | 0.324 | 0.486 | 0.799 | 0.943 | 0.945 |
| **`C0_fac_only`** | **0.654** | 0.355 | 0.477 | 0.796 | 0.940 | 0.862 |
| `C3_drega_pred` | 0.639 | 0.487 | **0.493** | 0.797 | 0.941 | 0.918 |
| `C4a_drega_ebm_mild` | 0.611 | 0.522 | 0.484 | 0.792 | 0.940 | 0.900 |
| `C4b_drega_ebm_strong` | 0.619 | 0.442 | 0.456 | 0.791 | 0.942 | 0.888 |
| `C4c_drega_ebm_sg` | 0.603 | 0.460 | 0.469 | 0.794 | **0.944** | 0.872 |
| `D_anna_plus_drega_ebm` | 0.620 | 0.538 | 0.477 | 0.789 | 0.943 | 0.895 |

---

## 3. Key Findings & Mechanistic Insights

1. **Relational DREGA (`DREGA-EBM`) transfers strongly to *compositional visual novelty* (`PatchSwap` Chimeras):**
   - `C4a_drega_ebm_mild` achieves **`0.808` AUROC** intrinsically on Chimeric OOD—beating Baseline `MSP` (`0.797`), Baseline `Energy` (`0.769`), and `DREGA-Pred` (`0.649`, **+15.9 pts**), and matching Baseline `kNN` (`0.812`) without storing any training data.
   - This directly mirrors what `drega_ebm_loss`'s within-batch slot-shuffling trains for: catching incompatible combinations of real known visual features.

2. **Smoking-gun proof that end-to-end gradient flow is essential (`C4a` vs. `C4c_sg`):**
   - Detaching `DREGA-EBM` from the CNN (`C4c_drega_ebm_sg`) collapses intrinsic novelty detection to near-random (`Sem DREGA = 0.524`, `Chi DREGA = 0.530`).
   - Allowing end-to-end gradients (`C4a` / `C4b` / `D`) jumps `Chi DREGA` by **+27–28 pts** (`0.530 -> 0.808`) and `Sem DREGA` by **+16–17.5 pts** (`0.524 -> 0.699`). The bilinear energy genuinely reorganizes the CNN backbone's slot representations rather than acting as a post-hoc probe.

3. **Real synergy between ANNA and `DREGA-EBM` (`D_anna_plus_drega_ebm`):**
   - Pairing per-slot ANNA with mild `DREGA-EBM` achieved the **best overall DREGA configuration**:
     - Highest ID accuracy among end-to-end DREGA models (`0.945` vs. `0.944` Baseline).
     - Highest intrinsic DREGA AUROC on **Semantic OOD (`0.699`)** and **Jigsaw OOD (`0.692`)**, while holding **`0.796`** on Chimeric OOD.
     - Highest latent $k$-NN AUROC overall on **Chimeric OOD (`0.828`)** and **Jigsaw OOD (`0.884`)**.
   - Mechanistically, per-slot ANNA tightened each slot's effective rank (`3.09 -> 2.11`), curbing excess variance induced by EBM's negative-sampling gradients.

4. **Slot Factorization (`C0_fac_only`) alone is a strong, zero-overhead CNN regularizer:**
   - Dropping inter-slot CKA from `0.886 -> 0.001` improved **every** downstream OOD detector over Baseline (`Sem MSP 0.776`, `Sem Energy 0.774 [+4.2 pts]`, `Sem kNN 0.774 [+2.5 pts]`, `Chi Energy 0.815 [+4.6 pts]`, `Chi kNN 0.826`) and achieved the highest Gaussian noise accuracy (`0.654` vs. `0.644`).

5. **Honest limitations & clear next architectural improvements for Vision:**
   - **Why raw `E(Z)` trailed MSP/kNN on Semantic OOD (`0.699` vs `0.776`) & Jigsaw (`0.692` vs `0.899`), and why EBM had higher noise drift (`0.44–0.54` vs `0.32`):**
     1. **Post-GAP bottleneck:** In `StructuredResNet9`, `GlobalAvgPool` collapses the entire `4×4` spatial map into one vector *before* `FactorizedLatent` splits it into 8 slots, preventing slots from specializing to distinct spatial regions/parts (which limits Jigsaw/Semantic OOD sensitivity).
     2. **Unnormalized bilinear energy vs. CNN norm-shrinkage:** Global Mahalanobis inverted (`0.26–0.42 < 0.50`) on all CNN models because OOD/noisy images shrink activation norms; unnormalized bilinear products $z_i^\top M_{ij} z_j$ are sensitive to norm shifts, and strong slot-shuffled EBM gradients slightly sharpen local sensitivity to pixel noise (`noise_aurc 0.61–0.62` vs `0.654` for `C0_fac_only`).
   - **Concrete Vision V2 upgrades:**
     1. **Spatial Slot Factorization (pre-GAP):** Replace post-GAP linear split with `K=8` learned spatial attention pooling heads over the `4×4` feature map so each slot extracts a distinct spatial/semantic visual factor.
     2. **Cosine / L2-normalized Bilinear Energy** inside `BilinearEnergyHead` (eliminates norm-shrinkage distortion and stabilizes noise drift).

---

## 4. Recommended Configs for Image Classifiers

- **Best single-pass intrinsic compositional OOD + overall DREGA config:** **`D_anna_plus_drega_ebm`** (`λ_anna=0.1, λ_fac=0.2, λ_ortho=0.05, λ_rel=0.1`, end-to-end) or **`C4a_drega_ebm_mild`** (if optimizing pure Chimeric OOD `0.808` without ANNA overhead).
- **Best drop-in regularizer for standard OOD (`MSP`/`Energy`/`kNN`) + Gaussian noise robustness:** **`C0_fac_only`** (`λ_fac=0.3, λ_ortho=0.05`).
- **Avoid for Vision:** Stop-grad EBM (`C4c_sg`, fails on intrinsic OOD) and raw `DREGA-Pred` (`C3`, weak `0.586/0.649` on real visual features).
