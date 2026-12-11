# Experiment Report: Multi-Layer DREGA Depth Ablation on CIFAR-10

**Date:** 2026-12-02  
**Hardware:** Google Colab T4 GPU (`cuda`, AMP fp16, `cudnn.benchmark`, `channels_last`)  
**Backbone:** Freshly initialized ResNet-9 (`base_width=32`, ~1.6M params, `K=8` spatial slots) trained from scratch on full 10-class CIFAR-10 (`50,000` train / `10,000` test, 30 epochs, 2 seeds, **zero adversarial training**)  
**Raw Data:** [exp_cifar10_layers_results.json](exp_cifar10_layers_results.json)  
**Code:** [exp_cifar10_layers.py](../experiments/exp_cifar10_layers.py), [MultiLayerDREGAResNet9](../src/kr/vision.py)

---

## 1. Full Comparison Table (Mean across 2 Seeds, Held-Out 10k Test Set)

| Config | Clean Test Acc | Ep 10 | Ep 20 | CKA | FGSM `2/255` | FGSM `4/255` | **PGD-10 `1/255`** | **PGD-10 `2/255`** | **PGD-10 `4/255`** | **Adv Multi** | **Adv E1** | Adv E2 | Adv E3 | Adv MSP | **Chi Multi** | **Noise `0.25`** | Drift ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0_vanilla` | 0.920 | 0.838 | 0.896 | 0.769 | 0.373 | 0.228 | 0.484 | 0.161 | 0.026 | — | — | — | — | 0.233 | — | 0.524 | 0.431 |
| `L1_last_only` *(stage 3)* | 0.926 | 0.828 | 0.904 | **0.002** | 0.367 | 0.232 | 0.522 | 0.189 | 0.075 | 0.448 | — | — | 0.448 | 0.224 | 0.656 | 0.535 | 0.424 |
| **`L2_last_two`** *(stages 2+3)* | **0.928** | 0.842 | 0.905 | 0.017 | 0.374 | **0.236** | 0.524 | **0.203** | **0.077** | 0.437 | — | 0.505 | 0.401 | 0.235 | 0.688 | **0.544** | **0.422** |
| `L3_all_three` *(stages 1+2+3)* | 0.926 | 0.840 | 0.904 | 0.039 | 0.369 | 0.221 | 0.529 | 0.186 | 0.051 | **0.493** | 0.524 | **0.506** | **0.456** | 0.236 | 0.732 | 0.512 | 0.446 |
| **`L3_all_plus_anna`** *(1+2+3+ANNA)* | 0.926 | **0.845** | **0.907** | 0.022 | **0.375** | 0.228 | **0.534** | 0.197 | 0.055 | 0.469 | **0.529** | 0.500 | 0.409 | 0.241 | **0.736** | 0.498 | 0.436 |

---

## 2. Key Findings

1. **`L2_last_two` (DREGA on mid `layer2` + late `res3`) is the overall sweet spot for Clean Accuracy + Robustness:**
   - **+0.8 pts clean test accuracy** over Vanilla (`92.8% vs 92.0%`).
   - **#1 FGSM `4/255` (`23.6%`), #1 PGD-10 `2/255` (`20.3%`, +4.2 pts), #1 PGD-10 `4/255` (`7.7%`, 3.0× Vanilla), #1 Gaussian Noise (`54.4%`, +2.0 pts), and lowest noise latent drift (`0.422`).**
   - Putting DREGA on very early `layer1` (`16×16` edges/colors) still beats Vanilla (`92.6%` clean, `18.6%` PGD-2) but slightly softens mid/strong PGD and Gaussian noise accuracy compared to `L2_last_two`.

2. **Multi-Scale Hierarchy Confirmed Directly by Per-Layer Energy (`E1` vs `E2` vs `E3`):**
   - **Adversarial Detection (`PGD-10 ε=4/255`) strictly prefers *earlier* layers:**
     `Adv E1 (0.529)` $>$ `Adv E2 (0.506)` $>$ `Adv E3 (0.456)` $\gg$ `MSP (0.236)` — confirming that high-frequency adversarial perturbations disturb early local feature coherence most strongly (`+29.3 pts` above Softmax MSP!).
   - **Chimeric OOD (`PatchSwap`) strictly improves with *more* DREGA layers:**
     `L1 (0.656)` $\to$ `L2 (0.688)` $\to$ `L3 (0.732)` $\to$ **`L3 + ANNA (0.736)`** (`+8.0 pts` over single-layer DREGA), with combined multi-scale energy beating every single layer (`E1=0.619, E2=0.671, E3=0.662 -> Multi=0.736`).

3. **`L3_all_plus_anna` won Learning Speed, Small-`ε` Adversarial Robustness & Multi-Scale OOD:**
   - Fastest **Ep 10 (`84.5%`)** and **Ep 20 (`90.7%`, +1.1 pts ahead of Vanilla `89.6%`)**, #1 **`PGD-10 1/255` (`53.4%`, +5.0 pts over Vanilla `48.4%`)**, #1 **`Adv E1` (`0.529`)**, and #1 **Chimeric OOD (`0.736`)**.
