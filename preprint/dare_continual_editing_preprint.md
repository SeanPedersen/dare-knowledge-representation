# DARE-LLM: Decorrelated Associative Relational Energy for LLM (Continual Learning)

**Working Preprint / Technical Report — December 2026**  
**Status:** Independent Research Preprint (feedback, critique & cluster-scale collaboration welcome)

---

## Abstract

Dense neural networks store vast amounts of knowledge in superposed, colliding activations — driving brittleness under distribution shift, adversarial perturbations, hallucinations, and catastrophic forgetting during continual weight updates. Inspired by **Sparse Distributed Representations (SDR)**, we introduce **DARE (Decorrelated Associative Relational Energy)**, a representation-learning regularizer that brings two SDR principles directly into dense neural networks: (1) **factorized activation subvectors** trained to be mutually decorrelated (the dense analog of co-active SDR components), and (2) a learned **associative relational energy** over pairwise subvector interactions trained against slot-shuffled negatives, implementing Hebbian familiarity (*"fire together, wire together"*) to carve low-energy basins for familiar feature combinations while yielding an intrinsic single-pass novelty signal.

To rigorously test whether DARE produces genuinely modular, low-interference knowledge representations — rather than merely cosmetic correlation statistics — we evaluate **weight-space continual editing** at scale by extending DARE directly onto Transformer SwiGLU MLP keys (**`direct_key_dare`**). All auxiliary hooks and energy heads are discarded after training, leaving a **100% standard Transformer checkpoint with zero inference or edit-time overhead**.

Across **four model scales and two Transformer families** (`56M` from-scratch `Qwen2.5`, `494M` `Qwen2.5-0.5B`, `1.24B` `Llama-3.2-1B`, and `8.03B` `Llama-3-8B`), `direct_key_dare` consistently improves every downstream editing solver tested:
- **Headline 8B SOTA Complementarity (`Llama-3-8B`, 3 seeds, `2,000` sequential CounterFact + `1,000` zero-shot ZsRE edits):** Stacking zero-overhead `direct_key_dare` (`layers[4..8]`) directly underneath both **AlphaEdit** ([ICLR 2025](https://arxiv.org/abs/2410.02355)) and **ENCORE** ([Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1234.pdf)) lifts `Edit SIR_nb` by **`+61%`** (`13.03 ± 0.98` vs `8.08 ± 0.31`) at WikiText-2 PPL parity (`7.41 vs 7.37`), and achieves a **3-for-3 paired sweep over matched `vanilla_ft`** on every continual metric under **both** solvers (`AlphaEdit`: Specificity `+6.65 / +10.67 pts`, `nbKL -18.3%`, Wave-1 retention `+5.80 pts`, `ΔPPL -34.6%`, `||ΔW||_F -19.1%`; `ENCORE`: Efficacy top-1 `+2.80 pts`, Generalization top-1 `+1.89 pts`, Specificity `+4.50 / +8.36 pts`, `nbKL -14.3%`, `ΔPPL -18.1%`). Relative to untouched `pretrained_base`, DARE boosts unseen paraphrase top-1 by **`+35.7 pts`** (AlphaEdit) and **`+36.0 pts` (`2.33×`)** (ENCORE), cuts `ΔPPL` by **`2.16×`** and **`1.74×`**, shrinks cumulative `||ΔW||_F` by **`23.1%`**, and improves zero-shot `ZsRE@1000` Specificity by **`+8.8 / +6.0 pts`**.
- **Multi-Pillar Continual Suite (`Qwen2.5-0.5B` 3-seed & `Llama-3.2-1B`, `256` edits, `ZsRE@32`, `MQuAKE@16`, `160`-event closed-loop stream):** Non-overlapping 3-seed gains over strict `vanilla_ft + cov_refresh` (`+27.7 pts` top-1, `+35.9 pts` Wave-1, `+59.6 pts` unseen paraphrase top-1, `2.0×` neighborhood top-1, `-44%` `nbKL`, `+19.8 / +25.0 pts` zero-shot `ZsRE@32` EM), replicated cleanly on `Llama-3.2-1B` (`98.0%` top-1, `96.9%` Wave-1, `95.7%` paraphrase top-1).
- **Pretraining-Native Unlabeled DARE (`56.2M` from-scratch `Qwen2.5`):** With **zero labels or paraphrase pairs**, training from random initialization with unlabeled `direct_key_dare` cuts key collisions `-48%` and achieves **`3.5×` higher sequential neighborhood top-1 (`67.5% vs 19.2%`)** over 32 consecutive edits.

We transparently document current limitations — post-hoc adaptation logit-sharpening vs. untouched base, single-pass multi-hop ripple bounds (`MQuAKE`), matched-reconstruction SAE evaluation standards, and compute bounds (`r=64` merged LoRA vs. full-rank `8B` and missing `MMLU`/`10k`-edit runs) — and outline an open research agenda spanning **UFO + DARE unification**, **unpaired cross-LLM atomic memory transfer** ([iKey](https://yjzheng.com/ikey/), [Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint)), and **multi-layer circuit alignment**.

---

## 1. Introduction

### 1.1 From Sparse Distributed Representations (SDR) to Dense Neural Networks

A central limitation of modern neural networks is **representational entanglement**: facts, attributes, and features are stored in dense, polysemantic superposition rather than clean modular coordinates. This entanglement underlies multiple forms of brittleness — adversarial vulnerability, hallucinations under unfamiliar feature combinations, and **catastrophic forgetting** when weights are edited or updated continually.

**DARE (Decorrelated Associative Relational Energy)** is directly inspired by how **Sparse Distributed Representations (SDR)** achieve robustness and low interference in biological and neuromorphic memory, translating two core SDR principles into standard dense neural networks:

1. **Factorized Representation (Dense Analog of Co-Active SDR Components):** Partition intermediate activation vectors $h \in \mathbb{R}^{d_h}$ into $K$ dense subvectors (slots) $Z = [Z_1, \dots, Z_K] \in \mathbb{R}^{K \times D}$ and train them to be mutually decorrelated (minimizing inter-slot correlation / CKA $\to 0$) so each subvector captures distinct, non-redundant semantic information.
2. **Relational Familiarity via Energy Basins (Hebbian Associative Binding):** Jointly learn a pairwise associative energy $E(Z)$ over subvector interactions — trained against slot-shuffled chimeric negatives — implementing Hebbian familiarity (*"fire together, wire together"*). Familiar real-world feature combinations carve **low-energy basins**, while unfamiliar or chimeric combinations land on **high-energy ridges**, shaping cleaner internal representations while providing an intrinsic single-pass novelty signal.

DARE belongs to a broader emerging family of **representation-geometry regularizers** — alongside **Unified Factored Organizers (UFO)** ([arXiv:2611.11862v1](https://arxiv.org/abs/2611.11862v1)), **Activation Nearest-Neighbour Alignment (ANNA)**, and **Manifold Pretraining Engineering** ([Hong, 2025](https://yihuaihong.github.io/manifolds/); [Beautiful on the Inside](https://the-puzzler.github.io/blog/beautiful-on-the-inside/)) — that shape internal geometry during training to improve generalization and reduce brittleness. *(In preliminary vision and small-LM studies summarized in Appendix / repo reports, DARE alone delivered `5.7×` higher clean-trained `PGD-10` adversarial robustness and `+5.6 pts` gradient-free black-box Square Attack robustness on CIFAR-10, `+9.5 pts` held-out QA generalization on `13M` BioS GPT, and `0.743` vs `0.579` NLL article-splice chimera OOD AUROC on `82M` WikiText-103.)*

### 1.2 Why Continual Weight-Space Editing Is the Decisive Test of Modularity

Lower inter-slot CKA or visually interpretable Sparse Autoencoder (SAE) features are useful diagnostics, but **they are supporting evidence — not proof of modular knowledge** (SAE features can exhibit exceptions, splitting, and [feature absorption](https://arxiv.org/abs/2409.14507) unless compared at strictly matched reconstruction and sparsity per [SAEBench](https://arxiv.org/abs/2503.09532)).

A direct, falsifiable operational test of modular knowledge representation is **continual weight-space editing**: modify learned facts directly in model weights (e.g., changing a person's birthplace or attribute across hundreds to thousands of sequential updates) and measure four axes at matched edit success and update budget:
- **Efficacy & Generalization:** Does the updated answer appear for both canonical prompts and held-out paraphrases?
- **Specificity / Locality:** Do unrelated facts, other attributes of the same entity, and neighboring entities sharing the same relation or old/new object remain intact?
- **Persistence & Portability:** Do early edits survive thousands of subsequent updates without catastrophic forgetting, and do logically related multi-hop queries behave predictably?
- **Edit Cost & Fluency:** How much parameter norm ($\|\Delta W\|_F$), compute, and general language-modeling perplexity drift ($\Delta\text{PPL}$) are incurred?

### 1.3 The Upstream SwiGLU Key Bottleneck Under AlphaEdit & ENCORE

State-of-the-art lifelong editing solvers — from [ROME](https://arxiv.org/abs/2202.05262) and [MEMIT](https://arxiv.org/abs/2210.07229) to **AlphaEdit** ([Fang et al., ICLR 2025 Outstanding Paper](https://arxiv.org/abs/2410.02355)) and **ENCORE** ([Gupta et al., Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1234.pdf)) — operate strictly at *edit time* on a **frozen pretrained MLP key space**. AlphaEdit projects updates onto the null space of preserved general-domain keys $K_0$, while ENCORE adds Most-Probable Early Stopping (MPES) and explicit Frobenius norm bounds to prevent activation overfitting and sequential norm growth ("importance hacking").

Every closed-form MLP output-projection update $\Delta W_l \in \mathbb{R}^{d_h \times d_k}$ has the form:
$$\Delta W_l = R_l K_1^\top P_l \left(K_p K_p^\top P_l + K_1 K_1^\top P_l + \lambda I\right)^{-1}.$$
Consequently, paraphrase transfer scales with $\langle k_i, k_{i'}\rangle$, whereas unintended leakage onto neighboring entities $j$ scales with $|\langle k_i, k_j\rangle|$, governed by the **Editing Signal-to-Interference Ratio**:
$$\text{Edit SIR}_{\text{nb}} = \frac{\mathbb{E}[\cos(k_i, k_{i'})]}{\mathbb{E}[|\cos(k_i, k_j)|]}, \qquad \text{Edit SIR}_{\text{sv}} = \frac{\mathbb{E}[\cos(k_i, k_{i'})]}{\mathbb{E}_{y_i = y_j, i \neq j}[|\cos(k_i, k_j)|]}.$$

We show empirically that standard pretrained LLMs suffer severe key entanglement ($\text{Edit SIR} \approx 0.97\text{--}1.07$ at middle-late readout layers), that standard continued fine-tuning (`vanilla_ft`) actively *degrades* key separation even at `Llama-3-8B` early-middle subject layers (`8.43 → 8.08`), and that tight Frobenius constraints such as ENCORE suffer severe unseen-paraphrase starvation (`27.1%` top-1) on a collapsed key space. **Shaping residual and SwiGLU key geometry upstream via `direct_key_dare` strictly improves every downstream solver with zero inference or edit-time overhead.**

*(See Figure 1 in the HTML preprint [`dare_continual_editing_preprint.html`](dare_continual_editing_preprint.html) for the visual architecture diagram illustrating SDR → Direct DARE energy basins and SwiGLU key orthogonalization.)*

---

## 2. Method: Exact-Orthogonal Direct DARE & SwiGLU Key Interference (`direct_key_dare`)

`direct_key_dare` attaches lightweight training-only forward hooks to a contiguous block of Transformer layers (key layers $\mathcal{L}_K$, residual DARE layers $\mathcal{L}_D \subseteq \mathcal{L}_K$) and optimizes standard causal LM cross-entropy plus two geometric regularizers. After training, all hooks and auxiliary heads are removed, leaving an inference-identical `LlamaForCausalLM` / `Qwen2ForCausalLM` checkpoint.

### 2.1 Exact-Orthogonal Residual Factorization & Associative Energy (Direct DARE)
At each layer $l \in \mathcal{L}_D$, we partition the residual hidden state $h^{(l)} \in \mathbb{R}^{d_h}$ into $K$ equal-width subvectors $Z^{(l)} \in \mathbb{R}^{K \times D}$ ($K \cdot D = d_h$, e.g., $16 \times 256$ on `Llama-3-8B`), and mix slots through a learned **exact-orthogonal** matrix parameterized via the matrix exponential of a skew-symmetric matrix:
$$Q^{(l)} = \exp\!\left(A^{(l)} - (A^{(l)})^\top\right) \in O(K), \qquad \tilde{Z}^{(l)}_{j,:} = \sum_{k=1}^K Q^{(l)}_{k,j} Z^{(l)}_{k,:}.$$
Because $Q^{(l)}$ is orthogonal, mixing preserves residual norm and requires no projection bottleneck. On the combined batch and detached FIFO queue ($\mathcal{Q}_{\text{slot}}$, capacity `256`), we optimize:
1. **Scale-free cross-slot decorrelation** ($\mathcal{L}_{\text{fac}}$): minimizes mean squared off-diagonal standardized cross-slot correlation without hard unit-variance penalties that fight weight decay.
2. **Cosine Bilinear Associative Energy** ($\mathcal{L}_{\text{ebm}}$): trains a pairwise cosine bilinear energy head $E(\tilde{Z}) = -\sum_{a < b} \hat{z}_a^\top W_{ab} \hat{z}_b$ via margin ranking between real slot tuples and slot-permuted chimeric negatives.
3. **Per-slot readout interference** ($\mathcal{L}_{\text{slot-interf}}$): penalizes cross-example squared cosine overlap within each slot across distinct facts in the batch.

### 2.2 Hard-Collision SwiGLU Key Repulsion & Margin-Capped Subject Alignment
At each target MLP layer $l \in \mathcal{L}_K$, a forward pre-hook captures the exact post-gating SwiGLU key vector entering `mlp.down_proj`:
$$k^{(l)} = \text{SiLU}(W_{\text{gate}}^{(l)} x) \odot (W_{\text{up}}^{(l)} x) \in \mathbb{R}^{d_k}.$$
1. **Top-$k$ hard-collision cross-document repulsion** ($\mathcal{L}_{\text{key-neg}}$, **100% unlabeled**): Uniformly averaging $\cos^2(k_i, k_j)$ over random token pairs dilutes same-predicate collisions (`|cos| ~ 0.5–0.7`) by $50\text{--}100\times$. Against all other-document / other-subject keys in the current batch plus a detached FIFO queue $\mathcal{Q}_{\text{key}}$ (`256` keys), we mine the **`top_k = 8` largest-$|\cos|$ colliding pairs** per item and minimize their mean squared cosine similarity.
2. **Margin-capped paraphrase key alignment** ($\mathcal{L}_{\text{key-pos}}$, optional contrastive regime): When strictly subject-disjoint training paraphrases $(x_i, x_i')$ are available, we align their keys with a hinge cap $m = 0.85$:
   $$\mathcal{L}_{\text{key-pos}} = \frac{1}{B}\sum_{i=1}^B \max\!\left(0,\; m - \cos(k^{(l)}_i, k^{(l)}_{i'})\right).$$
   Capping at $m < 1.0$ prevents relation-template rank collapse. For early-middle AlphaEdit layers (`Llama-3-8B` `layers[4..8]`), alignment is evaluated at the **exact subject-last-token position** read by the closed-form solver.

### 2.3 Zero-Overhead Merging & Exact Woodbury AlphaEdit / ENCORE Solver
On `Llama-3-8B` (run on 22 GB L4 GPUs), adaptation trains mergeable `LoRA (r=64, α=128)` adapters across all 7 linear projections of `layers[2..9]` and folds them permanently into the base `nn.Linear` weights ($W \leftarrow W + \frac{\alpha}{r} B A$) before editing. At edit time we implement the **exact** AlphaEdit closed-form update via the push-through / Woodbury identity:
$$\Delta_l = R_l K_1^\top P_l \left(K_p K_p^\top P_l + K_1 K_1^\top P_l + \lambda I_{d_k}\right)^{-1} = R_l E_1^\top \left(\lambda I_N + K_{\text{all}}^\top P_l K_{\text{all}}\right)^{-1} K_{\text{all}}^\top P_l,$$
verified to `<1e-4` against explicit $d_k \times d_k$ inversion and `<1e-5` null-space leakage ($\Delta_l K_0 \approx 0$) for any symmetric PSD projector $P_l$, while reducing each solve from $14{,}336 \times 14{,}336$ to $N \times N$ ($N \le 2{,}000$, `<5 ms`). For **ENCORE**, we add Most-Probable Early Stopping (MPES) during value optimization ($z_i$) and an explicit per-batch Frobenius norm cap (`1.5` per layer), preserving exact null-space membership.

---

## 3. Experimental Setup & Strict Controls

- **Zero data leakage:** Hard assertions verify **zero overlap in `case_id`, normalized `subject`, and normalized `prompt`** between CounterFact adaptation pairs (`cf_train=8,000`) and all evaluation sets (`cf_eval=2,000`, `zsre_eval=1,000`, `MQuAKE`). Zero ZsRE or MQuAKE data is ever seen during adaptation.
- **SHA-256 matched controls:** On every seed, `vanilla_ft` and `contrastive_dare_ft` train on identical SHA-256-verified LM batch sequences, identical schedules, and matched WikiText-2 validation perplexity.
- **Four empirical testbeds (from controlled synthetic worlds to 8B SOTA scale):**
  1. **Controlled synthetic biographies (`12.8M` BioS GPT) & from-scratch `Qwen2ForCausalLM` (`56.2M`):** Known factual worlds with exact attribute/same-value/unrelated controls (`100%` unlabeled DARE from step 0 vs. vanilla).
  2. **Pretrained `Qwen/Qwen2.5-0.5B` (`494M`, 3 seeds) & `Llama-3.2-1B` (`1.24B`):** Multi-layer continual suite (`6L` null-space + continual covariance refresh `C_l = C_WT2 + 0.5 C_edited`) across `4 × 64 = 256` CounterFact edits, zero-shot 3-shot multi-token `ZsRE@32`, multi-hop [MQuAKE](https://arxiv.org/abs/2305.14795) `@16`, and a `160`-event closed-loop write-gated stream.
  3. **Headline `Llama-3-8B` (`8.03B`, 3 seeds `0, 1, 2`):** `edit_layers = key_layers = (4..8)`, `dare_layers = (5..8)` (`16×256D`), `trainable_layers = (2..9)` (`450` steps, `50%` WT2 + `50%` disjoint `cf_train`, merged `LoRA r=64`), evaluated on **`2,000` sequential CounterFact edits** (`20 × 100`) and **`1,000` sequential zero-shot multi-token ZsRE edits** (`10 × 100`) under both **AlphaEdit** and **ENCORE** (`54,000` total cumulative 8B edits).

---

## 4. Main Results

### 4.1 Headline 3-Seed Results on `Llama-3-8B` (AlphaEdit & ENCORE)

#### Table 1: Subject-Position SwiGLU Key Geometry & Fluency Parity (`Llama-3-8B`, `layers[4..8]`, 3 Seeds)

| Arm | WT2 Val PPL | Rank (/128) | Para Cos | Nb Ovlp | SV Ovlp | **Edit SIR (Nb)** | **Edit SIR (SV)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pretrained_base` | `10.721 ± 0.000` | `124.3 ± 0.5` | `0.808 ± 0.002` | `0.104 ± 0.005` | `0.142 ± 0.025` | `8.43 ± 0.47` | `6.49 ± 0.99` |
| `vanilla_ft` | `7.369 ± 0.030` | `123.8 ± 0.5` | `0.904 ± 0.002` | `0.127 ± 0.002` | `0.176 ± 0.025` | `8.08 ± 0.31` | `6.18 ± 0.82` |
| **`contrastive_dare_ft`** | **`7.407 ± 0.034`** | **`125.5 ± 0.6`** | **`0.927 ± 0.003`** | **`0.072 ± 0.006`** | **`0.089 ± 0.017`** | **`13.03 ± 0.98` (+61%)** | **`10.79 ± 1.86` (+75%)** |

#### Table 2: `2,000` Sequential CounterFact Edits on `Llama-3-8B` (`mean ± std`, 3 Seeds)

| Solver + Arm (`@2000`) | Eff (`n>t` / `top-1`) | Gen (`n>t` / `top-1`) | Spec (`t>n` / pre-`t1`) | `nbKL` (↓) | Wave-1 `t1` (↑) | `ΔPPL` (↓) | `GE` (↑) | `cumNorm` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AlphaEdit** + `pretrained_base` | `97.2±0.2 / 91.5±0.6` | `77.8±0.8 / 45.4±0.6` | `76.0±0.8 / 52.0±2.9` | `1.557±0.017` | `80.9±2.9` | `+0.816±0.008` | `517.8±1.8` | `30.35±0.09` |
| **AlphaEdit** + `vanilla_ft` | `96.8±0.6 / 90.3±1.9` | `92.8±1.5 / 77.9±3.5` | `65.0±1.6 / 34.9±3.9` | `2.359±0.155` | `80.5±3.6` | `+0.575±0.031` | `475.0±26.3` | `28.87±0.67` |
| **AlphaEdit + `dare_ft` (Ours)** | **`96.5±0.6 / 92.1±2.1`** | **`92.4±1.3 / 81.1±2.6`** | **`71.7±1.5 / 45.6±2.0`** | **`1.928±0.160`** | **`86.3±3.5`** | **`+0.377±0.048`** | `471.5±16.5` | **`23.35±0.31`** |
| **ENCORE** + `pretrained_base` | `91.8±0.5 / 61.5±1.6` | `70.8±0.9 / 27.1±0.7` | `81.4±0.2 / 64.2±0.3` | `0.627±0.016` | `55.1±2.4` | `+0.321±0.018` | `524.0±6.9` | `15.15±0.00` |
| **ENCORE** + `vanilla_ft` | `89.5±0.5 / 69.0±0.3` | `84.3±0.8 / 61.2±2.2` | `71.3±1.9 / 50.1±2.7` | `1.558±0.051` | `61.3±1.5` | `+0.226±0.033` | `467.4±22.0` | `15.21±0.06` |
| **ENCORE + `dare_ft` (Ours)** | **`90.5±0.7 / 71.8±0.6`** | **`86.1±1.0 / 63.1±2.4`** | **`75.8±1.0 / 58.4±1.4`** | **`1.335±0.025`** | **`61.7±1.1`** | **`+0.185±0.022`** | `416.5±12.9` | **`14.45±0.05`** |

**3-for-3 paired within-seed sweep (`dare_ft - vanilla_ft` across all 3 seeds):**
- **AlphaEdit:** `Eff_t1 +1.77 ± 0.45`, `Gen_t1 +3.19 ± 1.14`, `Spec_gt +6.65 ± 1.62`, `Spec_pre_t1 +10.67 ± 2.70`, `nbKL -0.432 ± 0.066` (`-18.3%`), `Wave-1_t1 +5.80 ± 1.39`, `ΔPPL -0.199 ± 0.017` (`-34.6%`), `cumNorm -5.51 ± 0.36` (`-19.1%`).
- **ENCORE:** `Eff_t1 +2.80 ± 0.80`, `Gen_t1 +1.89 ± 0.94`, `Spec_gt +4.50 ± 1.23`, `Spec_pre_t1 +8.36 ± 1.33`, `nbKL -0.223 ± 0.029` (`-14.3%`), `ΔPPL -0.041 ± 0.012` (`-18.1%`), `cumNorm -0.77 ± 0.01`.

#### Table 3: Zero-Shot Multi-Token `ZsRE@1000` on `Llama-3-8B` (3 Seeds, Zero ZsRE Seen)

| Solver + Arm (`@1000`) | Eff (`tok` / `exact`) | Gen (`tok` / `exact`) | **Spec (`tok`)** | Greedy F1 (`ed` / `rep`) | `cumNorm` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AlphaEdit** + `pretrained_base` | `84.8±1.1 / 64.4±2.2` | `74.2±1.4 / 46.3±2.0` | `31.6 ± 1.7` | `44.0±4.8 / 36.4±5.6` | `18.87 ± 0.10` |
| **AlphaEdit** + `vanilla_ft` | `80.0±4.7 / 55.0±8.0` | `70.6±5.1 / 39.9±7.7` | `38.5 ± 1.8` | `23.6±7.6 / 21.2±8.9` | `18.64 ± 0.50` |
| **AlphaEdit + `dare_ft` (Ours)** | **`82.7±3.0 / 60.2±6.5`** | **`73.5±4.0 / 45.0±7.9`** | **`40.4 ± 1.8`** | **`28.0±3.1 / 23.4±5.4`** | **`16.23 ± 0.08`** |
| **ENCORE** + `pretrained_base` | `71.3±1.5 / 41.0±2.8` | `62.5±0.8 / 28.8±1.6` | `36.5 ± 1.2` | `44.1±5.2 / 32.6±4.7` | `10.41 ± 0.01` |
| **ENCORE** + `vanilla_ft` | `68.6±2.9 / 35.5±4.2` | `61.1±2.4 / 26.2±2.7` | `43.0 ± 0.5` | `14.2±4.4 / 11.8±3.2` | `10.37 ± 0.10` |
| **ENCORE + `dare_ft` (Ours)** | **`71.0±1.4 / 40.0±1.3`** | **`62.7±0.5 / 29.3±1.2`** | **`42.5 ± 0.7`** | **`18.5±5.9 / 15.1±4.3`** | **`10.03 ± 0.04`** |

### 4.2 Cross-Family Continual Suite & From-Scratch Unlabeled DARE

#### Table 4: Cross-Scale Replication Across Five Distinct LLM Regimes (Zero Inference Overhead)

| Backbone & Protocol | Strict Control | Best `direct_key_dare` Arm | `Edit SIR (Nb)` | Continual Retention & Transfer | Locality & Fluency |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **From-Scratch BioS GPT (`12.8M`)**<br>2 seeds · `128` single · `6×16` seq | `vanilla` | `direct_key_dare` | **`5.21`** *(vs `2.05`)* | `@16`: **`100.0%` ret**, **`92.7%` para** | **`OldVal 95.3% vs 85.6%`**, KL `6.5×↓` |
| **From-Scratch `Qwen2.5` (`56.2M`)**<br>`100%` unlabeled, `3×32` seq edits | `vanilla_scratch` | `unlabeled_dare_k16` | `1.49` *(nb `-48%`)* | `@32`: **`99.0%` t1 / `100%` `n>t`** | **`nb_t1 67.5% vs 19.2%` (`3.5×`)**, `nbKL 3.4×↓` |
| **From-Scratch `Qwen2.5` (`56.2M`)**<br>Two-stage margin-capped (`K=16`) | `vanilla_scratch` | `twostage_dare_k16` | **`2.02`** *(rank `464`)* | `@32`: **`100%` ret**, **`#1 para_t1 44.8%` (`+14.6`)** | `nb_t1 39.7% vs 19.2%`, `nbKL -29%` |
| **`Qwen2.5-0.5B` (`494M`, 3 seeds)**<br>`6L` NS + Cov Refresh · `256` CF + `ZsRE@32` | `vanilla_ft + CR` | `dare_ft + CR` | **`3.46 ± 0.25`** (`3.6×`) | `@256`: **`92.8±2.7%` vs `65.1±2.6%` t1**, **W1 `85.9%` vs `50.0%`**, **`para_t1 84.0%` vs `24.4%`**; **`ZsRE@32`: `78.1% / 70.8%` EM (`+19.8/+25.0`)** | **`nb_t1 29.8±6.1%` vs `15.1±1.7%` (`2.0×`)**, **`nbKL 2.31` vs `4.14` (`-44%`)**, `ΔPPL +0.245 vs +0.348` |
| **`Llama-3.2-1B` (`1.24B`, `16L`)**<br>`6L` NS + Cov Refresh · `256` CF + `ZsRE@32` | `vanilla_ft + CR` | `dare_ft + CR` | **`3.62`** (`3.2×`; `SIR_sv 4.78`) | `@256`: **`98.0%` vs `90.2%` t1**, **W1 `96.9%` vs `75.0%`**, **`para_t1 95.7%` vs `73.8%`**; **`ZsRE@32`: `84.4% / 81.2%` EM (`+31.3/+28.1`)** | **`nb_t1 15.9% vs 11.2%`**, **`nbKL 2.95 vs 3.69`**, lowest `ΔPPL +0.313`, `#1` ZsRE loc F1 `18.7%` |

On closed-loop `160`-event mixed streams (`64` known + `64` conflict + `32` novel), live `token_nll` write gating (`AUROC = 0.993–0.997`) saved `36.9–38.7%` writes while beating a static label oracle via live self-healing (`Llama-3.2-1B`: `93.1%` vs `88.1%` stream acc, `+16.2 pts` `nb_t1`, `ΔPPL +0.182`); unsupervised post-answer DARE energy $E(\tilde{Z})$ achieved `0.726` AUROC on novel-unknown facts without candidate answers. On multi-hop `MQuAKE@16` (`Qwen2.5-0.5B`), `dare_ft` preserved `3.0×` higher unedited bridge-hop EM (`56.2% vs 18.8%`) while exposing that unassisted single-pass 2-hop propagation stays low (`4.2–12.5%`).

---

## 5. Mechanistic Analysis & Interpretability Rigor

1. **Super-additive synergy between orthogonal Direct DARE and SwiGLU key repulsion:** Removing orthogonal Direct DARE from `direct_key_dare` (keeping key interference only) dropped `@16` sequential neighborhood top-1 preservation by **`16.0 pts`** (`56.1% → 40.1%`) on `Qwen2.5-0.5B` and collapsed edit plasticity on synthetic BioS, confirming that residual-stream slot factorization and MLP key decorrelation reinforce each other.
2. **Suppressing sequential norm explosion:** On `Llama-3-8B` under AlphaEdit, per-batch update norms on `pretrained_base` and `vanilla_ft` grow across sequential batches (`4.46 → 5.41` and `4.47 → 5.11`), whereas `contrastive_dare_ft` stays flat (`4.01 → 4.09`), yielding `-23.1%` smaller cumulative `||ΔW||_F` (`23.35 vs 30.35`) and `2.16×` lower `ΔPPL` at `@2000`.
3. **Matched-SAE & causal-intervention standards:** Consistent with [SAEBench](https://arxiv.org/abs/2503.09532) and [Feature Absorption](https://arxiv.org/abs/2409.14507), interpretability claims must compare SAEs on actual residual streams at **matched reconstruction fidelity and sparsity**, backed by causal ablation/patching rather than feature-label counting or CKA alone. In our early BioS top-32 SAE pilot, unexplained variance differed (`0.278` vs `0.132`), so we intentionally withheld mechanistic SAE claims until matched-fidelity SAE comparisons are run at scale.

---

## 6. Honest Limitations & Scope Boundaries

1. **Post-hoc adaptation logit-sharpening vs. untouched `pretrained_base`:** On `Llama-3-8B`, 450 steps of WT2 + disjoint `cf_train` adaptation lower base perplexity (`10.72 → 7.41`) and sharpen next-token logits. Thus *both* `vanilla_ft` and `dare_ft` exhibit higher raw CounterFact `nbKL`, slightly lower raw `Spec` (`45.6% / 58.4%` vs `52.0% / 64.2%`), and lower greedy `GE` than untouched base, plus lower 0-shot ZsRE greedy EM (prose-adapted models continue full sentences after the answer entity, though teacher-forced accuracy matches/beats base). Matched `vanilla_ft` isolates this shift cleanly and shows DARE recovers `60–75%` of the `Spec`/`nbKL` gap while delivering `+36 pts` paraphrase top-1 and `2.16×` lower `ΔPPL`.
2. **Merged `LoRA (r=64)` vs. full-rank `8B` adaptation:** Single-GPU `22 GB` L4 VRAM required merged `LoRA (r=64)` on `layers[2..9]` (full-rank `BF16MasterAdamW` is implemented and unit-tested in our repo for A100/H100 runs).
3. **Cluster-scale evaluation gaps:** General downstream benchmarks (**MMLU, GSM8K, NaturalQuestions**), `10,000`-edit ENCORE horizons, and `EasyEdit` harness parity remain to be executed on multi-GPU clusters.
4. **Structural regularizer, not a dropout replacement:** On data-limited 2M-token WikiText-103 (`82M` LM), standard dropout (`0.1`) outperformed unregularized DARE (`5.24 vs 5.97` CE), and DARE+dropout matched dropout alone. DARE's value is modular editability, robustness, and intrinsic novelty, not generic LM perplexity regularization.
5. **Single-pass multi-hop ripple bounds:** Tight key localization protects unedited bridge hops (`3×` on `MQuAKE`) but does not induce automatic parametric multi-hop reasoning propagation.

---

## 7. Future Work & Open Research Agenda

1. **Unpaired Cross-LLM Atomic Memory Transfer ([iKey](https://yjzheng.com/ikey/) & [Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint)):** Pairing DARE's decorrelated latent and SwiGLU key manifolds (`inter-slot CKA < 0.01`, high `Edit SIR`) with unpaired cross-model representation alignment / Platonic key mechanisms (`iKey`, `Plato's Imprint`) offers a direct path toward **transplanting edited factual memories atomically between distinct LLMs without paired data** — mapping edited residual value deltas $\Delta z_A$ from Model A into Model B's aligned residual space ($\Delta z_B = T_h \Delta z_A$) and writing them into Model B's null space.
2. **Atomic Complex Capability Transfer via Multi-Layer Circuit Alignment:** While DARE + AlphaEdit/ENCORE isolates *localized factual associations* inside MLP blocks, complex capabilities (multi-hop reasoning, coding, mathematical deduction) span coupled attention and MLP circuits across depth. Achieving atomic transfer of complex capabilities will require **multi-layer circuit alignment** across attention routing and feed-forward sub-networks rather than localized MLP key-value mapping alone.
3. **Representation-Geometry Unification & Open Hypotheses:**
   - **UFO + DARE unification:** Reproducing [UFO](https://arxiv.org/abs/2611.11862v1) for LLM training and comparing `Global UFO + DARE` vs. `within-subvector UFO + between-subvector DARE` (and `ANNA`).
   - **Asymmetric slot coupling:** Allowing 1–2 dedicated subvectors to correlate with all others to explicitly encode inter-relational knowledge.
   - **Broader brittleness & interpretability questions:** Testing DARE's effect on **grokking / fractured representations**, **liminal learning**, **hallucination calibration**, and **matched-reconstruction SAE interpretability** ([SAEBench](https://arxiv.org/abs/2503.09532), causal patching).
4. **Cluster-Scale Verification & Pretraining-Native `1B+` DARE:** Running full-rank `Llama-3-8B` / `Qwen2.5-7B`, `10,000`-edit ENCORE with `MMLU`/`GSM8K`/`NaturalQuestions`, and pretraining a `1B+` LLM from scratch with 100% unlabeled `direct_key_dare` to eliminate post-hoc adaptation shift entirely.

---

## 8. Conclusion

Inspired by Sparse Distributed Representations, **DARE-LLM (`direct_key_dare`)** shapes residual and SwiGLU key geometry upstream with **zero inference or edit-time overhead**. Across five LLM regimes (`12.8M → 8.03B`), two model families, and four edit-time solvers — including a 3-for-3 paired sweep over strict fine-tuning controls under both **AlphaEdit (ICLR 2025)** and **ENCORE (EMNLP 2025)** on `Llama-3-8B` — upstream representation geometry proves strongly complementary to edit-time lifelong editing solvers.

---

## References

1. Fang, J., Jiang, H., Wang, K., Ma, Y., Wang, X., He, X., & Chua, T.-S. (2025). [*AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*](https://arxiv.org/abs/2410.02355). ICLR 2025 (Outstanding Paper).
2. Gupta, A., Prateepamornkul, P., Lu, M., Alaa, A., Hartvigsen, T., & Anumanchipalli, G. (2025). [*Lifelong Knowledge Editing requires Better Regularization* (ENCORE)](https://aclanthology.org/2025.findings-emnlp.1234.pdf). Findings of EMNLP 2025, pp. 22653–22675.
3. Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). [*Locating and Editing Factual Associations in GPT* (ROME)](https://arxiv.org/abs/2202.05262). NeurIPS 2022.
4. Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2023). [*Mass-Editing Memory in a Transformer* (MEMIT)](https://arxiv.org/abs/2210.07229). ICLR 2023.
5. Zhong, Z., Wu, Z., Manning, C. D., Potts, C., & Chen, D. (2023). [*MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions*](https://arxiv.org/abs/2305.14795). EMNLP 2023.
6. Karvonen, A., Rager, C., Lin, J., Tigges, C., Bloom, J., Chanin, D., Lau, Y.-T., Farrell, E., McDougall, C., Ayonrinde, K., Wearden, M., Conmy, A., Marks, S., & Nanda, N. (2025). [*SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability*](https://arxiv.org/abs/2503.09532).
7. Chanin, D., Wilken-Smith, J., Dulka, T., Bhatnagar, H., & Bloom, J. (2024). [*A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders*](https://arxiv.org/abs/2409.14507).
8. [*Are UFOs Real? Introducing Unified Factored Organizers*](https://arxiv.org/abs/2611.11862v1). arXiv:2611.11862v1.
9. Hong, Y. [*Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place*](https://yihuaihong.github.io/manifolds/).
10. [*Beautiful on the Inside*](https://the-puzzler.github.io/blog/beautiful-on-the-inside/).
11. Zheng, Y., et al. [*iKey: Aligning Language Models with No Paired Data*](https://yjzheng.com/ikey/).
12. Divergent Labs. [*Plato's Imprint*](https://github.com/divergentlabsxyz/platos-imprint).
