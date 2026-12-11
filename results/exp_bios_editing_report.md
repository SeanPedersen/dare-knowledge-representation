# Synthetic biography weight-edit pilot

Run on Colab L4, one seed. This is an exploratory comparison, not a significance test. The complete compact outputs and logs are in `results/bios_editing/`; weights were kept only on the VM and discarded at shutdown.

## Design and verification

A no-dropout 4-layer causal GPT was compared with the same residual-preserving side-tap DREGA backbone and no dropout, initialized from the same backbone weights and trained for 1,600 steps with the same data-order generator. The 320-entity synthetic corpus exposes five attributes per entity. Alternate question forms were included for 160 entities and held out for the remaining 160; the latter's biographies and most canonical questions were in training. Each eligible fact had to be correct in both question forms for both models. Twelve were sampled from the common eligible set. A different same-domain value represented by another test entity was the editing target.

Each edit starts by restoring the original layer-2 MLP output matrix, then optimizes only that matrix for the new canonical answer, with projected Frobenius update caps 0.1, 0.3 and 1.0, a maximum of 25 gradient steps, and early stopping if the new answer is the argmax at probability at least 0.8. The actual pilot uses full-rank gradient updates, not rank-one updates. Controls are evaluated before and after each independent edit; preserved counts below are restricted to answers correct before the edit. The same control can recur in multiple edits, so these are evaluations, not independent facts.

Full-size smoke and the two behavioral tests passed on L4. Checks covered finite losses, matching shared initialization and data-order generator, nonzero DREGA auxiliary gradient into the last backbone block, fact extraction and held-out entities, checkpoint reload, multiple fact/budget resets, norm caps, and a separate rank-one implementation check. At smoke steps 1 and 2, the auxiliary/LM gradient norm ratios were 0.00838 and 0.04430. These tests do not establish editability.

## Coverage and editing

Of 800 candidate test facts, vanilla answered 764 and DREGA 766 correctly in both forms; 749 qualified for both, of which 12 were sampled. Canonical and held-out-form pre-edit accuracies were 96.625% / 96.375% for vanilla and 96.5% / 96.875% for DREGA.

| Update cap | Vanilla success | DREGA success | Vanilla held-out form predicts new | DREGA held-out form predicts new |
|---|---:|---:|---:|---:|
| 0.1 | 0/12 | 0/12 | 0/12 | 0/12 |
| 0.3 | 0/12 | 0/12 | 0/12 | 1/12 |
| 1.0 | 11/12 | 12/12 | 11/12 | 11/12 |

Success uses the probability threshold above; held-out-form prediction only requires the new answer to be the argmax. At cap 1.0, all 11 successful vanilla edits and 11 of the 12 successful DREGA edits also predicted the new value on the held-out form. Mean actual gradient steps at this cap were 3.17 and 1.33, respectively; mean edit times were 18.5 ms and 14.2 ms. Early stopping makes actual compute unequal even though both have the same maximum steps and update cap; neither matching compute at equal success nor an advantage is established by this sample. Both smaller caps exhausted 25 steps without meeting the canonical success criterion.

At cap 1.0, preservation among pre-edit correct control evaluations was:

| Control | Vanilla | DREGA |
|---|---:|---:|
| Other facts of same entity | 48/48 | 47/47 |
| Other entities sharing old value | 56/63 | 52/65 |
| Other entities sharing new value | 79/79 | 80/80 |
| Unrelated facts | 187/187 | 187/188 |

Mean pre/post output-distribution KL for old-value controls was 0.311 vanilla and 0.669 DREGA; at caps 0.1 and 0.3 it was 0.0003/0.0045 vanilla and 0.0007/0.0136 DREGA. At cap 1.0, the greater old-value disruption for DREGA accompanies a slightly higher success count and fewer steps. Because only 12 paired edits were sampled, control evaluations are correlated, and update success is not exactly matched, this is a diagnostic tradeoff rather than evidence of a general effect. Low-budget preservation with no successful edits is not a useful editing win.

Training-only time was 23.3 s vanilla and 58.6 s DREGA (+151%); respective parameter counts were 12.80M and 13.86M. Aggregate editing-only time over all 36 edits per model was 2.79 s and 3.34 s. Timing excludes corpus creation and the subsequent evaluation. No real-world facts, alternative edit layer, sequential edits, multiple training seeds, or downstream LM retention were tested.

## Exploratory SAE and residual intervention

Identical 512-to-1024 top-32 sparse autoencoders were trained for 1,000 minibatches on canonical prompts from the 160 other entities, then tested on the same 800 held-out canonical prompts. They use the actual layer-2 residual at the answer position, per-model training-set centering and scaling, the same data, architecture, optimizer and update count. Mean active features were 32 in both. However **reconstruction fidelity was not matched**: held-out variance unexplained was 0.278 for vanilla and 0.132 for DREGA, with dead-feature fractions 0.130 and 0.334. Training-only times were 1.57 and 1.36 s. The different reconstruction error and dead-feature fractions prevent a controlled cross-model feature comparison.

On the 12 selected facts, reconstructed residuals preserved the correct argmax for 12/12 in both models. For each original residual, a single active SAE feature was selected using the gradient of the original answer logit, and its decoded contribution was subtracted; a different active feature was subtracted at the same vector norm as a control. Mean original-answer logit changes were -0.825 versus -0.102 (vanilla selected versus control) and -1.252 versus -0.117 (DREGA); no answer argmax changed in either condition. The gradient-selected feature is chosen to affect that logit, so this is a local activation-intervention sanity check, not an unbiased feature-localization test, a comparison at matched reconstruction fidelity, or a persistent weight edit. These features cannot establish modular storage of knowledge. The study also lacks intervention controls on other facts and SAE seed/hyperparameter matching at a common fidelity; those remain necessary before drawing mechanistic conclusions.

The full pilot is a single-seed synthetic result, with a small selected shared-competence subset and no uncertainty estimate across model training runs. Preserve the observed failures and the mismatch in SAE fidelity in future reports. The dropout-matched WikiText side-tap runs were not resumed in this session.
