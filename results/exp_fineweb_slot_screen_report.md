# Short FineWeb screen for slot count, layer placement, and selective correlation

This screen uses the cached 200M-token FineWeb/WT103 corpus with the same seed-0 model and a fixed 550-step schedule (4.51M sampled tokens). Vanilla and the nine regularized arms share batch order, a 60-step learning-rate warmup, and a 100-case AlphaEdit evaluation for each of CounterFact and ZsRE. All regularized arms use residual factorization alone, with an 80-step auxiliary ramp and no auxiliary cooldown. PPL and geometry provide early signals. The short training budget and edit samples make this a screening experiment.

The vanilla control's CounterFact top-1 efficacy and paraphrase accuracy were both 0% after 100 edits. This puts the top-1 editing test at a floor for the short budget. Use the screen to prioritize configurations via held-out PPL and representation measurements, then retest editing after longer pretraining.

| Comparison | Arms | Control |
| :-- | :-- | :-- |
| Slot count at fixed hidden width | 4, 8, 16, and 32 slots across all 12 layers | Same total factorization coefficient, 0.08. Width per slot is 160, 80, 40, and 20, respectively. |
| Layer placement | L3–L6, spread L0/L3/L7/L11, or L0–L11 at K=16 | Same total coefficient, 0.08. An extra all-layer arm uses 0.24 to match the four-layer per-layer coefficient. |
| Allowing cross-slot correlation | Strict decorrelation, one exempt trailing slot, or uniform attenuation, all at K=16 across 12 layers | Exemption leaves 14/16 of ordered cross-slot pairs active and preserves their original coefficients. Uniform attenuation downweights each cross-slot term by 14/16. Both retain the variance guard. |

For every regularized arm we measure correlation separately among the first K−1 slots and between the last slot and those slots on held-out WT103 tokens. Interpret those scores within a fixed K, since changing K changes the slot width and the correlation blocks. The exemption permits a correlation structure. Evidence that the slot carries relational knowledge would require a task that tests relation composition and a causal intervention on that slot.

The screen shares an L4 with the ongoing objective ablation. The first attempt hit the screen's memory cap during PPL evaluation. The restarted screen uses evaluation batches of four for all arms and keeps the training budget and seed fixed.

### What the slot-count comparison controls

The loss sums squared cross-slot correlations and divides by the number of ordered cross-slot pairs and the slot width. Under independent features, the expected mean squared sample correlation is approximately `1 / (N - 1)` for `N` tokens. Each block contains `slot_width²` entries, so the loss on this null scales approximately as `slot_width / (N - 1)`. The same coefficient at fixed hidden width does not give the same training pressure across slot counts.

A CPU check used `scale_free_factorization_loss` on identical 512-by-640 standard-normal inputs for each partition across seeds 0–7. The variance term was disabled to isolate decorrelation.

| Slots | Mean loss | Mean input gradient norm |
| --: | --: | --: |
| 4 | 0.31370 | 0.002261 |
| 8 | 0.15696 | 0.001047 |
| 16 | 0.07848 | 0.000505 |
| 32 | 0.03924 | 0.000249 |

This null check isolates a property of the loss. The actual pressure on a trained model can differ because its activations are correlated and its auxiliary gradients pass through the backbone. Compare K=16 and K=32 at matched auxiliary-to-language-model gradient norms measured on the same real batches before attributing the perplexity gap to slot count.

### Synthetic composition check

A four-block, width-64 residual MLP learned two attributes and their equality relation from pairs of category IDs. Evaluation held out category combinations and balanced a cue that agreed with the relation on 90% of training examples. Each recipe used three seeds, eight slots, and 400 optimizer steps. Every arm reached 100% accuracy on the held-out relation, so this task did not resolve an accuracy advantage. With one exempt slot, the normalized squared cross-slot correlation score was 0.828 for the exempt slot and 0.191 among the others. Strict decorrelation gave 0.247 and 0.231. Uniformly weakening the loss gave 0.301 and 0.286. Replacing the exempt slot with its held-out mean did not change relation accuracy. The exemption changed the distribution of correlations in this probe, with no evidence that the slot uniquely carried the relation.

[Reproducible synthetic probe](../experiments/exp_drega_slot_relation_probe.py)

### Short slot-screen results

| Arm | FineWeb PPL | WT103 PPL | CF edit / paraphrase top-1 % | CF nbKL / ΔPPL | ZsRE exact rephrase % | Ordinary / last-slot correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| slots_all_k16 | 473.87 | 432.43 | 0.0 / 0.0 | 0.467 / +4.91 | 0.0 | 2.262 / 2.388 |
| slots_all_k16_exempt_one | 472.51 | 429.99 | 0.0 / 0.0 | 0.447 / +3.94 | 0.0 | 2.198 / 2.366 |
| slots_all_k16_same_per_layer | 519.84 | 472.50 | 0.0 / 0.0 | 0.499 / +9.65 | 0.0 | 2.290 / 2.282 |
| slots_all_k16_weaker | 464.72 | 422.01 | 0.0 / 0.0 | 0.541 / +3.95 | 0.0 | 2.030 / 2.099 |
| slots_all_k32 | 461.55 | 419.04 | 0.0 / 0.0 | 0.640 / +5.64 | 0.0 | 1.082 / 1.019 |
| slots_all_k4 | 573.34 | 520.61 | 0.0 / 0.0 | 0.306 / +6.81 | 0.0 | 6.033 / 4.784 |
| slots_all_k8 | 494.09 | 449.95 | 0.0 / 0.0 | 0.402 / +5.76 | 0.0 | 4.204 / 4.101 |
| slots_edit_k16 | 491.58 | 446.60 | 0.0 / 0.0 | 0.365 / +6.54 | 0.0 | 2.076 / 2.127 |
| slots_spread_k16 | 466.27 | 423.53 | 0.0 / 0.0 | 0.484 / +3.07 | 0.0 | 2.268 / 2.400 |
| vanilla | 455.84 | 414.37 | 0.0 / 0.0 | 0.306 / +4.95 | 0.0 | — |
