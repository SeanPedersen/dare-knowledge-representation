view dense vectors as SDR aka sparse localized activation:
instead of learning one 1024D dense latent vector space, learn 8x 128D vectors which can be viewed as just 8 points in a shared semantic space (hypergraph aka brain) -> a good SDR like representation would then move these vectors together (fire together, wire together) while still representing knowledge distributed among these 5 points.

so for this to happen we need matrices that keep related knowledge groups localized and do not jump around much - this then should reduce hallucinations and prevent liminal learning in LLMs. 

The central hypothesis is that knowledge should be represented as a sparse, distributed, relationally coherent structure, with locality that preserves factual boundaries rather than merely semantic similarity.

Could we make the internal latent space of an LLM self-organize into stable, sparse, locally connected knowledge regions, without requiring an external knowledge graph?

yes we need a loss term that encourages my desired SDR like structure by assuming and enforcing the 8x 128D group structure and applying my distributed but fire together, wire together view.

the idea is that a new input that is unknown (never seen before combination of features) would produce an 8x activation group that is very spread out instead of familiar inputs which would group together

[ANNA](https://the-puzzler.github.io/blog/beautiful-on-the-inside/): aligns representations of similar inputs (within a batch) in a layer.
LPG: group relationships between the eight subvectors of each input.

This suggests that your objective should have two separate components:
- A factorization objective that encourages each subvector to capture distinct information.
- A relational objective that encourages the model to preserve meaningful relationships between the subvectors.

how about each subvector should be decorrelated (orthogonal weight matrices that produce them) but another relational weight matrix learns to group them together capturing the relational familiarity part (so that new unfamiliar inputs would not form a group)?

This could be implemented using bilinear interactions, a small attention mechanism, or a graph neural network.

The relational matrix can then represent which factors are related in a particular input, rather than merely encoding a fixed pattern of relationships.

The most compelling experiment would be to compare:
- A standard LLM.
- An LLM with orthogonal factorized projections.
- An LLM with factorized projections and relational learning.
- An LLM with factorized projections, relational learning, and familiarity estimation.

combining both (ANNA and LPG) could be interesting!

LPG: ideally produces representation where each subvector represents a decorrelated subspace, f.e. for images: content, texture, background, foreground etc - kind of related to the Beta-VAE?

Knowledge in neural networks can be represented more robustly through structured, distributed latent groups than through an undifferentiated dense latent vector. By partitioning latent representations into dense subvectors and learning sparse, localized relationships between them, a model can develop stable relational configurations that preserve distinctions between familiar knowledge and unfamiliar combinations of known information.

And the research question:
Can an LLM's internal latent representations self-organize into stable, sparse, locally connected knowledge regions through a learned relational objective, without requiring an externally supplied knowledge graph?

My recommendation: make the factorization and relational structure two explicit but complementary parts of LPG. The eight subvectors should learn to represent complementary aspects of an input, while the learned graph should encode which aspects are meaningfully related.

----

Research Plan: Locality-Preserving Distributed Representations
Objective: Investigate whether explicitly organizing neural network latent representations into locally coherent, distributed activation groups improves generalization, compositional learning, and out-of-distribution (OOD) detection.
1. Experimental setup
Dataset: CIFAR-10
- Train on 5 classes.
- Test on the same 5 known classes.
- Treat the remaining 5 classes as unknown.
- Additionally evaluate unfamiliar combinations of familiar features where possible.
Architecture:
- CNN backbone.
- 1024D latent representation.
- Reshape into 8 × 128D subvectors.
- Keep all subvectors dense.
2. Compare four configurations
Configuration	Training objective
A — Baseline:	Standard cross-entropy
B — ANNA:	Cross-entropy + activation nearest-neighbour alignment
C — LPG:	Cross-entropy + locality-preserving group loss
D — Combined	Cross-entropy + ANNA + LPG
LPG loss objectives:
- Encourage stable relational structures between the eight subvectors.
- Encourage related subvectors to develop coherent activation relationships (fire together, wire together).
- Preserve individual subvector identity and information.
- Keep unrelated knowledge configurations distinguishable.
- Encourage familiar inputs to produce consistent group geometries.
- Allow unfamiliar combinations to produce deviations from learned group geometries.
Importantly, no sparsity constraint within individual subvectors.
3. Evaluation dimensions
A. Classification and generalization
- Known-class test accuracy.
- Generalization to unseen examples.
- Generalization to unfamiliar combinations of familiar features.
B. OOD detection
- AUROC.
- AUPR.
- FPR95.
- Known-class rejection rate.
- Unknown-class detection rate.
C. Representation structure
- Pairwise subvector similarity.
- Group dispersion.
- Stability of learned relational structures.
- Consistency of activation patterns across familiar inputs.
- Separation between familiar and unfamiliar group configurations.
4. Core hypotheses
Hypothesis	Expected result
H1	LPG regularization preserves classification performance.
H2	LPG produces more coherent and stable internal representations.
H3	Familiar inputs produce consistent group configurations.
H4	Unknown inputs produce higher group dispersion.
H5	Combined ANNA + LPG outperforms either method individually.
H6	LPG improves detection of unfamiliar combinations of familiar features.
5. Experimental controls
- Identical CNN backbone and training budgets.
- Multiple random seeds.
- Hyperparameter tuning using validation data only.
- Compare against maximum softmax probability and energy-based OOD detection.
- Compare fixed versus learned subvector decompositions.
- Include a learned-projection ablation.
- Keep subvectors dense across all primary experiments.
6. Success criteria
The approach is promising if it demonstrates:
1. Comparable known-class classification accuracy.
2. More coherent and stable internal representations.
3. Better OOD detection than baseline and ANNA.
4. Improved detection of unfamiliar combinations of familiar features.
5. A measurable relationship between group dispersion and input familiarity.
7. Expected contribution
Investigate whether locality-preserving distributed representations provide a useful inductive bias for neural networks.

Central research question:
Can explicitly organizing dense latent representations into distributed, relationally coherent activation groups improve generalization and enable intrinsic detection of unfamiliar feature combinations?

One important design decision: I would make group coherence relational rather than simply minimizing distances between all eight subvectors. Otherwise, the model could collapse the eight representations into nearly identical vectors, defeating the purpose of distributed representation.

The goal is to preserve eight distinct but coordinated representations.

Training on five classes and testing on all ten is a useful starting point. But I would make one important refinement: distinguish detecting unfamiliar classes from detecting unfamiliar combinations of familiar concepts.

The goal isn't merely to detect that an image is out of distribution. It's to see whether the model's unfamiliarity score reflects meaningful semantic novelty in its learned representation.
