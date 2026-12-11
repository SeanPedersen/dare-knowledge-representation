# Research Plan: Structured Distributed Representations (DREGA + ANNA)

## 1. Central Research Question & Thesis

**Thesis:** Organizing a neural network's internal latent space into $K$ distinct, dense, relationally coupled subvectors (**Decorrelated Representations with Energy-based Grouped Activations, DREGA**) — alone or combined with inter-sample activation alignment (**ANNA**) — produces higher-quality internal knowledge representations than an undifferentiated dense latent vector.

**Central Question:**
> Does imposing an intra-sample factorized relational structure (DREGA) and/or inter-sample neighborhood alignment (ANNA) measurably improve **neural representation quality** across three pillars:
> 1. **Grokking & Generalization Speed** — how rapidly and sample-efficiently the network transitions from memorization to generalizable structure;
> 2. **Perturbation Robustness** — stability of representations and predictions under input, feature, and latent/weight perturbations;
> 3. **Intrinsic Novelty & Outlier Detection** — separating both *feature-level OOD* and *compositional novelty* (familiar features in unseen combinations) directly from internal geometry.

---

## 2. Alignment with `plan.md` & Key Design Decisions

The conceptual architecture is defined in [plan.md](file:///home/sean/projects/knowledge-representation/plan.md). Translating that vision into clean, falsifiable experiments relies on four structural decisions:

1. **Decoupled Factorization ($Z$) vs. Grouping ($U$) Spaces:**
   Decorrelated/orthogonal subvectors $Z = [z_1, \dots, z_K]$ cannot be directly grouped in $Z$-space without collapsing. Instead, each slot maps through its own **blind per-slot MLP** $u_k = g_{\phi_k}(z_k)$ into a shared grouping space $U$, pairing **intra-sample dispersion minimization** with **inter-sample anti-collapse** (`DREGA-Group`). Because Euclidean grouping can be affected by the triangle inequality on dense many-to-many grids, we directly benchmark `DREGA-Group` against conditional (`DREGA-Pred`) and energy-based (`DREGA-EBM`) alternatives in Experiment 0.

2. **Clean 2×2 separation between ANNA and DREGA:**
   - **ANNA** (*Activation Nearest-Neighbour Alignment*) operates **inter-sample**: batch-normalizes and $L_2$-normalizes activations at a layer and pulls each sample toward its $k$ nearest neighbors in the batch (known to accelerate grokking).
   - **DREGA** operates **intra-sample**: organizes the $K$ subvectors *within* a single sample into distinct yet relationally coherent components.
   - Framing the study as a strict **2×2 factorial design** (`Baseline`, `ANNA`, `DREGA`, `ANNA + DREGA`) cleanly isolates inter-sample geometry, intra-sample compositional structure, and their interaction.

3. **Progressive experiment ladder tailored to grokking & compositional novelty:**
   Starting with CIFAR-10 (5 known vs. 5 unknown classes) would only test coarse semantic OOD without ground-truth compositional factors or clean grokking phase transitions, while jumping straight to LLMs is too slow to debug loss dynamics. Instead, we use a **gated 3-stage ladder of small, fast experiments** where grokking, perturbation robustness, and ground-truth compositional novelty are directly measurable.

4. **Representation-level OOD & weight-decay baselines:**
   To prove DREGA's *internal structure* helps (rather than merely benefiting from using latent space instead of logits), every novelty experiment compares against **Baseline latent Mahalanobis distance** and **$k$-NN distance** alongside MSP and logit Energy, and every grokking run compares against a **properly tuned weight-decay Baseline**.

---

## 3. Method Specification

### 3.1 Latent Partitioning
Given a backbone representation $h(x) \in \mathbb{R}^{H}$, produce $K$ dense subvectors $Z(x) = [z_1, \dots, z_K] \in \mathbb{R}^{K \times D}$ (no within-subvector sparsity constraint):
- **Primary:** Learned projections $z_i = W_i h(x)$ with $W_i \in \mathbb{R}^{D \times H}$ (allows soft-orthogonality constraints on $W_i$).
- **Ablation:** Fixed reshape of $h(x) \in \mathbb{R}^{K D}$ into $K \times D$.

### 3.2 Experimental Conditions (2×2 Grid)

| Condition | Training Objective | Mechanism Tested |
| :--- | :--- | :--- |
| **A — Baseline** | $\mathcal{L}_{\text{task}}$ (+ standard weight decay) | Undifferentiated dense latent space |
| **B — ANNA** | $\mathcal{L}_{\text{task}} + \lambda_{\text{ANNA}} \mathcal{L}_{\text{ANNA}}$ | Inter-sample local manifold alignment |
| **C — DREGA** | $\mathcal{L}_{\text{task}} + \lambda_{\text{fac}} \mathcal{L}_{\text{fac}} + \lambda_{\text{rel}} \mathcal{L}_{\text{rel}}$ | Intra-sample factorized relational structure |
| **D — Combined** | $\mathcal{L}_{\text{task}} + \lambda_{\text{ANNA}} \mathcal{L}_{\text{ANNA}} + \lambda_{\text{fac}} \mathcal{L}_{\text{fac}} + \lambda_{\text{rel}} \mathcal{L}_{\text{rel}}$ | Synergy of inter-sample + intra-sample structure |

*(Note: For Condition D, ANNA can be applied either to the concatenated latent $Z$ or per subvector $z_i$; per-subvector ANNA aligns matching factors across samples and should be tested as the primary combined variant.)*

### 3.3 Concrete DREGA Formulations (Candidates to Compare in Exp 0–1)

All variants share a **Factorization objective** $\mathcal{L}_{\text{fac}}(Z)$ preventing slot collapse:
- Cross-slot decorrelation (penalize off-diagonal blocks of the batch covariance between $z_i$ and $z_j$, or enforce soft orthogonality $\|W_i^\top W_j\|_F^2$ for $i \neq j$) + per-slot variance floor (VICReg-style hinge $\max(0, \gamma - \text{Std}(z_i))$ so no slot dies).

Three candidate **Relational Coherence objectives** $\mathcal{L}_{\text{rel}}(Z)$ and their intrinsic novelty scores $S_{\text{nov}}(x)$:

| Variant | Relational Mechanism ($\mathcal{L}_{\text{rel}}$) | Intrinsic Novelty Score $S_{\text{nov}}(x)$ | Upsides | Downsides |
| :--- | :--- | :--- | :--- | :--- |
| **DREGA-Group** *(Primary — matches `plan.md`)* | $K$ **independent ("blind") per-slot MLPs** $u_k = g_{\phi_k}(z_k)$ (no cross-slot peeking) map each subvector into a shared space $U$. Minimize intra-sample dispersion $\frac{1}{K}\sum_k \|u_k - \bar{u}\|_2^2$ + **inter-sample anti-collapse** across the batch (VICReg variance/covariance floor or cross-slot InfoNCE). | Group dispersion in $U$: $\frac{1}{K}\sum_{k=1}^K \|u_k(x) - \bar{u}(x)\|_2^2$ (or mean pairwise cosine distance). | Directly realizes "decorrelated factors mapped to tight localized clusters"; zero cross-slot cheating; naturally forms low-dispersion basins for clustered concepts. | Subject to **triangle-inequality** collapse on dense many-to-many compositional grids ($A\sim B, B\sim C, C\sim D \Rightarrow A\sim D$). |
| **DREGA-Pred** *(Primary conditional comparison)* | Lightweight cross-slot predictor (1-layer attention or MLP with masked self) predicts each $z_i$ from $Z_{-i}$ (stop-grad on targets). | Mean cross-slot prediction residual: $\frac{1}{K}\sum_{i=1}^K \|\hat{z}_i(Z_{-i}) - z_i\|_2^2$. | Bypasses the triangle inequality (models conditional compatibility); no negative sampling; drops cleanly into MLPs, CNNs, and Transformers. | Must balance $\lambda_{\text{fac}}$ vs. $\lambda_{\text{rel}}$ so slots don't leak duplicate info to cheat prediction. |
| **DREGA-EBM** *(Associative energy comparison)* | Pairwise bilinear / associative energy $E(Z) = -\sum_{i<j} z_i^\top M_{ij} z_j$, trained via margin/InfoNCE against **within-batch slot-shuffled negatives** (swap slot $i$ from sample $a$ with slot $i$ from sample $b$). | Relational energy $E(Z)$ directly. | Closest to Hopfield attractor basins (promising for perturbation robustness); explicitly trains against chimeric slot combinations; avoids triangle inequality. | Sensitive to false negatives if two batch items share the same factor value; slightly harder to stabilize. |

**Key Gradient-Flow Ablation (for `DREGA-Group`):**
Compare **(a) stop-gradient** from $g_{\phi_k}$ into $Z$ (clean read-only OOD geometry over decorrelated $Z$) vs. **(b) gentle end-to-end gradient flow** (so the grouping objective actively shapes $Z$ to test whether it accelerates grokking and widens perturbation-robust basins without overriding $\mathcal{L}_{\text{fac}}$).

---

## 4. Evaluation Suite: Three Pillars of Representation Quality

Every experiment evaluates the same three pillars plus mechanistic diagnostics:

### Pillar 1 — Grokking & Generalization Efficiency
- **Memorization time ($t_{\text{mem}}$):** Training steps to reach $\ge 99\%$ train accuracy (or threshold train loss).
- **Grokking time ($t_{\text{grok}}$):** Training steps to reach $\ge 95\%$ validation accuracy.
- **Grokking gap:** $\Delta t = t_{\text{grok}} - t_{\text{mem}}$ (and speedup ratio vs. Baseline).
- **Sample efficiency ($f_{\min}$):** Minimum training data fraction at which grokking occurs within a fixed step budget.

### Pillar 2 — Perturbation Robustness
- **Input perturbation curve (AURC):** Accuracy and latent drift ($1 - \cos(Z(x), Z(x + \epsilon))$) across increasing corruption/noise levels $\sigma$.
- **Latent & weight perturbation stability:** Output consistency and loss increase $\Delta \mathcal{L}$ when injecting isotropic Gaussian noise into $Z$ or network weights (measures basin width / representation smoothness).
- **Single-slot ablation robustness:** Accuracy degradation when randomly zeroing/corrupting $1$ of $K$ subvectors (verifies genuinely distributed knowledge vs. brittle single-slot bottlenecks).

### Pillar 3 — Novelty & Outlier Detection (Two Distinct Regimes)
- **Regime A — Feature / Far OOD:** Unseen classes, unseen tokens, corrupted/noise inputs.
- **Regime B — Compositional / Relational Novelty:** Familiar features/entities appearing in *held-out combinations* never seen during training.
- **Metrics:** AUROC, AUPR, and FPR@95%TPR.
- **Baselines:** MSP, logit Energy, Baseline latent Mahalanobis distance, Baseline latent $k$-NN distance.

### Mechanistic Diagnostics (Sanity Checks)
- **Non-collapse:** Effective rank (exponential of singular-value entropy) of each subvector $z_i$ and concatenated $Z$.
- **Factor independence:** Pairwise linear CKA / canonical correlation between slots $z_i$ and $z_j$ ($i \neq j$).
- **Specialization (where ground-truth factors exist):** Linear probe matrix ($K$ slots $\times$ $F$ factors) / DCI disentanglement score.

---

## 5. Small, Insightful Experiment Ladder

Each stage is deliberately lightweight and gated by a concrete **Go / No-Go criterion** so bad designs fail fast.

### Experiment 0 — Synthetic Collapse & Geometry Regime Check (`DREGA-Group` vs. `DREGA-Pred` vs. `DREGA-EBM`)
- **Goal:** Verify optimization stability, anti-collapse behavior, and empirically map where **`DREGA-Group`** excels vs. where the **triangle inequality** favors **`DREGA-Pred`** / **`DREGA-EBM`** before touching larger benchmarks.
- **Setup:** Generate inputs from $F=4$ discrete latent factors projected linearly/nonlinearly into $\mathbb{R}^{64}$, using a tiny 2-layer MLP with $K=4, D=16$, across **two sub-regimes**:
  - **0A — Clustered / Sparse-Clique Regime:** Valid inputs form distinct localized factor cliques (analogous to real object categories or knowledge-graph neighborhoods); compositional OOD mixes factors across cliques.
  - **0B — Dense Many-to-Many Grid Regime:** Valid inputs cover most of the Cartesian product of factor values with specific held-out pairings (directly stress-testing the Euclidean triangle inequality in `DREGA-Group`).
- **Ablations in Exp 0:**
  - `DREGA-Group` anti-collapse loss: **VICReg variance+covariance** vs. **cross-slot InfoNCE**.
  - `DREGA-Group` gradient flow: **stop-grad into $Z$** vs. **gentle end-to-end flow**.
- **Runtime:** ~1–2 minutes on CPU/GPU.
- **Checks:**
  1. Does $\mathcal{L}_{\text{fac}}$ maintain high effective rank per slot and low inter-slot CKA?
  2. Does $U$-space avoid constant collapse and separate allowed vs. held-out factor combinations in **0A** and **0B**?
  3. Which variant(s) are cleanest and least hyperparameter-sensitive?
- **Gate:** Advance the top 1–2 DREGA variants (expecting `DREGA-Group` and/or `DREGA-Pred`) that achieve non-collapsed slots and compositional OOD AUROC $> 0.90$ on 0A (and record the exact 0B tradeoff).

---

### Experiment 1 — Algorithmic & Relational Grokking (Micro-Scale)
Two fast sub-experiments directly targeting **grokking speed**, **perturbation smoothness**, and **relational novelty**:

#### Experiment 1A: Modular Arithmetic Grokking
- **Task:** $(a + b) \bmod p$ and $(a \cdot b) \bmod p$ ($p = 97$, training fractions $f \in \{0.25, 0.35, 0.50\}$).
- **Architecture:** Small 2-layer MLP and 1-layer Transformer (matching standard grokking setups), latent partitioned into $K=4$ or $8$ subvectors.
- **Questions Answered:**
  - Does ANNA accelerate $t_{\text{grok}}$ as reported, and does DREGA accelerate grokking on its own or synergistically with ANNA?
  - Does DREGA lower the minimum data fraction $f_{\min}$ required to grok?
  - After grokking, are DREGA / ANNA+DREGA representations more robust to embedding & latent noise than standard weight-decay grokking?

#### Experiment 1B: Relational Composition ("Mini Knowledge Graph")
- **Task:** Synthetic symbolic knowledge graph with $N$ entities, $R$ relations, and structured compositional rules (e.g. family/graph relations $(e_1, r, e_2)$ or two-hop queries $r_2(r_1(e_1)) \to e_3$).
  - **Train:** Subset of valid entity–relation tuples.
  - **Val (Generalization / Grokking):** Held-out valid tuples derivable by rule composition.
  - **Compositional Novelty OOD:** Real entities + real relations in *invalid / contradictory* combinations (proxy for LLM factual hallucination triggers).
  - **Far OOD:** Unseen entity IDs / random embeddings.
- **Runtime:** ~5–15 minutes per sweep on a single GPU.
- **Gate:** DREGA or ANNA+DREGA improves over Baseline on at least two pillars (e.g., faster $t_{\text{grok}}$ / lower $f_{\min}$, better perturbation AURC, or higher Compositional OOD AUROC than Baseline Mahalanobis/$k$-NN).

---

### Experiment 2 — Controlled Multi-Factor Vision (Compositional & Perturbation Benchmark)
- **Task:** Synthetic multi-factor visual dataset with exact ground-truth attributes (e.g., **Shapes3D** or **dSprites-Color**: `shape × color × scale × background × orientation`).
  - **Train:** Subset of attribute combinations (e.g., systematically hold out specific `(shape, color)` pairs while keeping every individual shape and color well-represented in training).
  - **Test Splits:**
    1. *In-Distribution:* Unseen instances of seen `(shape, color)` pairs.
    2. *Compositional OOD:* Held-out `(shape, color)` pairs (unfamiliar combinations of familiar features).
    3. *Far OOD:* Unseen shapes / corrupted noise images.
    4. *Perturbed ID:* Additive Gaussian noise, blur, contrast shift, and random patch occlusion.
- **Architecture:** Compact CNN / ResNet-lite with $512\text{D}$ latent split into $K=8 \times 64\text{D}$ dense subvectors.
- **Questions Answered:**
  - Do the $K$ subvectors spontaneously align with distinct visual factors (measured via slot-to-factor linear probing)?
  - Does DREGA detect **Compositional OOD** dramatically better than Baseline, ANNA, MSP, and Energy?
  - Does DREGA survive single-slot dropout and visual corruptions better than an undifferentiated dense latent?
- **Gate:** Measurable gain on Compositional OOD AUROC and/or perturbation robustness with $\le 1\%$ drop in ID accuracy.

---

### Experiment 3 — Naturalistic Stress Tests (Choose Based on Exp 1–2 Findings)
Only run once the mechanism is validated on Experiments 0–2. Two natural scaling paths:

- **Branch 3A — Refined Natural Vision (CIFAR-10 + Chimeric OOD + Corruptions):**
  - *Known vs. Unknown (Semantic OOD):* 5 known classes vs. 5 held-out classes (preserving the original `plan.md` benchmark).
  - *Compositional Proxy:* CutMix / foreground-background swapped images constructed *solely from the 5 known classes* (tests whether DREGA detects unfamiliar feature combinations even when all local patches come from known classes).
  - *Perturbation Robustness:* CIFAR-10-C corruptions (noise, blur, weather, digital) + latent noise.
  - *Architecture:* Compact ResNet-18 / ConvNet with $1024\text{D} \to 8 \times 128\text{D}$ dense latent.

- **Branch 3B — Small Factual Language Model (Returning to the LLM Motivation):**
  - *Task:* Small 2–4 layer GPT-style Transformer trained on a synthetic factual text corpus (e.g. BioS / synthetic Wikipedia-style entity–attribute–relation sentences) with controlled training coverage.
  - *Evaluation:* Grokking of multi-hop factual recall, robustness to prompt/embedding perturbations, and intrinsic hallucination/novelty detection on **chimeric prompts** (known subject + known relation that were never paired, vs. known facts).

---

## 6. Hypotheses & Falsification Criteria

| ID | Hypothesis | Primary Test | Falsified If... |
| :--- | :--- | :--- | :--- |
| **H1** | DREGA maintains ID accuracy without harming task capacity. | Exp 1–3 | ID accuracy drops $> 1.5\%$ vs. Baseline after tuning. |
| **H2** | DREGA produces non-collapsed, factorized subvectors with measurable specialization. | Exp 0, 2 | Effective rank collapses, inter-slot CKA $> 0.7$, or slots show no specialization beyond random projections. |
| **H3** | DREGA and/or ANNA accelerate grokking (lower $t_{\text{grok}}$, smaller $f_{\min}$). | Exp 1A, 1B | Neither reduces $t_{\text{grok}}$ or $f_{\min}$ across $\ge 3$ seeds compared to tuned weight decay. |
| **H4** | Structured representations are measurably more robust to input, latent, and slot perturbations. | Exp 1, 2, 3 | Perturbation AURC and latent-noise stability are indistinguishable from Baseline. |
| **H5** | DREGA's intrinsic relational score detects **compositional novelty** better than MSP, Energy, and Baseline latent Mahalanobis/$k$-NN. | Exp 0, 1B, 2, 3 | Baseline latent Mahalanobis/$k$-NN matches or beats DREGA on compositional OOD AUROC. |
| **H6** | Combining inter-sample ANNA + intra-sample DREGA outperforms either alone. | Exp 1, 2, 3 | `D (ANNA+DREGA)` fails to beat `max(B, C)` on at least two pillars. |

---

## 7. Experimental Rigor & Controls

- **Parameter & compute parity:** Match total parameters across A/B/C/D (e.g. give Baseline slightly wider MLP/head equivalent to DREGA's relational module).
- **Multi-seed statistics:** Run $\ge 5$ seeds in Exp 0–1 and $\ge 3$ seeds in Exp 2–3; report mean $\pm$ std and median/IQR for grokking times (which are heavy-tailed).
- **Strict validation hygiene:** Tune $\lambda_{\text{ANNA}}, \lambda_{\text{fac}}, \lambda_{\text{rel}}$, learning rate, and weight decay strictly on ID validation loss/accuracy — never peek at OOD sets when selecting hyperparameters.
- **Weight decay control:** Because weight decay alone drives grokking, always compare against a **properly tuned weight-decay Baseline** (not an unregularized strawman).
- **Fixed vs. learned projections:** Include an explicit ablation comparing learned orthogonalized projections $W_1, \dots, W_K$ against simple chunked reshape.
