# Decorrelated Representations with Energy-based Grouped Activations (DREGA + ANNA)

> **Scope:** Overall conceptual vision, representation architecture, and theoretical framing.  
> For the concrete experimental protocol, metrics, and experiment ladder, see [research_plan.md](research_plan.md).

---

## 1. Core Thesis

Knowledge in neural networks can be represented more robustly—generalizing faster (**grokking**), resisting **perturbations**, and intrinsically flagging **novelty/outliers**—when organized as a **structured, distributed latent group** rather than a single undifferentiated dense vector.

Instead of learning one monolithic $1024\text{D}$ latent vector, partition the latent representation into $K$ dense subvectors (e.g. $8 \times 128\text{D}$). Inspired by Sparse Distributed Representations (SDRs) and Hebbian locality (*"fire together, wire together"*), familiar inputs should activate **distinct, complementary factors** that map into a **tight, locally coherent relational configuration**—without requiring an external knowledge graph or within-subvector sparsity.

**Central Research Question:**
> Can a neural network's internal latent space self-organize into distinct yet relationally coherent activation groups—so that familiar knowledge forms stable, perturbation-resistant local regions while unfamiliar combinations of familiar features produce measurable structural dispersion?

---

## 2. Resolving the Core Geometric Tension

A naive "group the 8 subvectors together" objective faces a contradiction:
- If the 8 subvectors are **decorrelated / orthogonal** (so each captures a distinct aspect of the input—e.g. content, texture, foreground, background, or distinct conceptual roles), their pairwise similarity in the raw factor space is $\approx 0$ by construction.
- Conversely, directly pulling raw subvectors together collapses them into 8 near-identical copies, destroying distributed representation.

### Architectural Resolution: Two Decoupled Spaces ($Z \to U$)

Separate **factor identity** from **relational coherence** across two explicit stages:

1. **Factorization Space ($Z = [z_1, \dots, z_K] \in \mathbb{R}^{K \times D}$):**
   - Produce $K$ **dense** subvectors via learned orthogonalized projections (or partitioned layers).
   - Enforce a **factorization objective** ($\mathcal{L}_{\text{fac}}$: cross-slot decorrelation / soft orthogonality + per-slot variance floor) so every subvector preserves distinct, non-collapsed information.

2. **Relational Grouping Space ($U = [u_1, \dots, u_K] \in \mathbb{R}^{K \times D'}$):**
   - Map each subvector through its **own independent ("blind") per-slot MLP** $u_k = g_{\phi_k}(z_k)$ with **no cross-slot communication** (preventing a joint MLP from peeking at one slot and copying it $K$ times to fake coherence).
   - Optimize two opposing forces in $U$-space:
     - **Intra-sample grouping:** Minimize dispersion across $\{u_1(x), \dots, u_K(x)\}$ for familiar training inputs so co-occurring factors land in the same localized region of $U$.
     - **Inter-sample anti-collapse:** Keep representations of *different* inputs spread apart across the batch (via VICReg variance/covariance constraints or cross-slot InfoNCE) so $g_{\phi_k}$ cannot cheat by collapsing to a constant vector.

### Why This Enables Intrinsic Novelty Detection
- **Familiar inputs:** Each blind projector $g_{\phi_k}$ recognizes its factor and maps it to the shared local region corresponding to that known configuration $\implies$ **tight cluster (low dispersion)** in $U$.
- **Unfamiliar combinations of familiar features (compositional novelty):** Each individual factor $z_k$ is familiar, so each blind $g_{\phi_k}(z_k)$ maps it toward the *different* region where that factor usually lives $\implies$ the $K$ points **spread apart (high dispersion)** in $U$.
- **Unseen / far-OOD features:** Unfamiliar $z_k$ inputs fail to land in any trained attractor region $\implies$ high dispersion / out-of-basin activations.

### Known Theoretical Boundary (Triangle Inequality) & Alternatives
Single-point Euclidean grouping in $U$ shines when knowledge forms **localized clusters / sparse co-occurrence cliques** (real objects, scenes, factual neighborhoods). In **dense many-to-many compositional grids** (where $A$ pairs with $B$, $B$ with $C$, and $C$ with $D$, while $(A, D)$ is forbidden), Euclidean transitivity can pull $A$ and $D$ artificially close.

To handle both regimes cleanly, we treat **blind per-slot grouping (`DREGA-Group`)** as the primary geometric formulation, alongside two conditional/energy relational formulations (**`DREGA-Pred`**: masked cross-slot prediction; **`DREGA-EBM`**: bilinear associative energy) that bypass the triangle inequality.

---

## 3. Synergy with ANNA: Inter-Sample × Intra-Sample Structure

DREGA complements [**ANNA** (*Activation Nearest-Neighbour Alignment*)](https://the-puzzler.github.io/blog/beautiful-on-the-inside/) along an orthogonal axis:

| Mechanism | Scope | What It Aligns | Expected Effect |
| :--- | :--- | :--- | :--- |
| **ANNA** | **Inter-sample** (across a batch) | Pulls $L_2$-normalized activations of similar inputs toward their $k$ nearest neighbors | Smooths local data manifolds; accelerates grokking |
| **DREGA** | **Intra-sample** (across $K$ slots of one input) | Keeps $K$ factors distinct in $Z$ while grouping familiar co-occurrences in $U$ | Enforces compositional/relational boundaries; enables intrinsic novelty detection & perturbation robustness |
| **ANNA + DREGA** | **Both** | Smooths per-factor / group manifolds across samples while enforcing relational coherence within each sample | Faster grokking, wider perturbation-robust basins, and sharper separation between familiar knowledge and novel combinations |

---

## 4. Long-Term Vision: Toward Reliable Neural Knowledge & LLMs

If structured distributed representations reliably produce faster grokking, flatter perturbation-robust manifolds, and intrinsic separation of unfamiliar feature combinations on controlled benchmarks, the same inductive bias scales directly to language models:
- **Factual boundaries over mere semantic similarity:** Keeping distinct conceptual subspaces factorized while scoring their relational coherence provides an intrinsic signal when an LLM encounters an unfamiliar entity–relation–attribute combination—addressing hallucinations and *liminal learning* without bolt-on external knowledge graphs.
- **Controlled progression:** Validate the core representation geometry first on small, fast, exact benchmarks (synthetic factors, algorithmic/relational grokking, controlled multi-factor vision) before scaling to natural vision and small factual Transformers (detailed in [research_plan.md](research_plan.md)).
