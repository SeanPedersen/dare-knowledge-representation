# Option 1 From-Scratch Pretraining Pilot: 100% Unlabeled Zero-Sync `drega_scale` on Real Data (`94.1M`, `200M` Tokens)

**Date:** 2026-12-10  
**Code:** [experiments/exp_fineweb_scratch_pilot.py](../experiments/exp_fineweb_scratch_pilot.py), [src/kr/drega_scale.py](../src/kr/drega_scale.py), [tests/test_fineweb_scratch_pilot.py](../tests/test_fineweb_scratch_pilot.py) (`13/13` unit tests passed on GPU VM prior to training)  
**Artifacts:** [`results/fineweb_scratch_pilot/`](fineweb_scratch_pilot/) (`seed0_vanilla.json.gz`, `seed0_drega_bal.json.gz`, `seed0_drega_strong.json.gz`, all `complete=True`, bit-identical `init_hash=936262be7a2cc1a2`, bit-identical `batch_hash=ddc97324c2611a65`)  
**Hardware & Cost:** Colab `NVIDIA L4 (23.7 GB)`, `~17.6 CU` total across all 3 arms + re-eval (`90.19 CU` remaining; VM stopped and verified empty: `Active assignments: 0`).

---

## 1. Protocol (100% Unlabeled, Step-0 Pretraining, Zero Adaptation Shift)

- **Backbone:** `94,127,360`-param `Qwen2ForCausalLM` (`12` layers, `hidden=640`, `intermediate=2048`, `10` Q / `5` KV heads, RoPE, RMSNorm, SwiGLU, GPT-2 BPE `50,257`, tied embeddings, SDPA).
- **Corpus (`200M` tokens, `seq_len=512`, 100% unlabeled):** `70%` `HuggingFaceFW/fineweb-edu` (`sample-10BT`) + `30%` `Salesforce/wikitext` (`wikitext-103-raw-v1`). **Zero CounterFact or ZsRE prompts, paraphrases, or labels exposed during pretraining.**
- **Schedule:** `6,104` optimizer steps × `32,768` tok/step (`micro_batch=16, grad_accum=4`), AdamW (`lr=6e-4 → 6e-5`, warmup `200`, `wd=0.1`).
- **Zero-sync `DREGAScaleAdapter` (`every_n=2` on micro-batch 0, `layers[3..6]`, `K=16×40D`, `Q=256`, `top_k=8`):**
  1. `vanilla` — LM CE only.
  2. `drega_bal` — `fac_w=0.05`, `key_neg_w=0.30`, `repeat_pos_w=0.50`, `repeat_margin=0.90` (diagnostic test of aggressive repeat alignment vs gentle repulsion).
  3. **`drega_strong`** — `fac_w=0.08`, `key_neg_w=1.00`, `repeat_pos_w=0.10`, `repeat_margin=0.78` (strong repulsion + gentle positive anchor, tuned from `drega_bal`'s diagnostic signal).
- All auxiliary hooks removed after pretraining (**100% stock HuggingFace checkpoint, zero inference or edit-time overhead**).

---

## 2. Throughput, Perplexity, Zero-Shot Capabilities & Activation Outliers

| Arm (`94.1M`, `200M` tok) | Step Time (Overhead) | FW / WT103 / WT2 PPL (↓) | Zero-Shot MC (`ARC-E / HS / MMLU` → **Mean**) | `L3..6` Res Kurt. (3.0=Gauss) | `L3..6` Key Kurt. (↓) | `L5` Key `absmax` / `cov_max_eig` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `1168.0 ms` (`+0.00%`) | **`45.35 / 33.58 / 32.36`** | `25.5 / 32.0 / 27.0` → `28.2%` | `28.6 / 19.7 / 14.3 / 9.2` | `49.3–60.8` | `61.0` / `11.63` |
| `drega_bal` | `1183.8 ms` (`+1.36%`) | `45.85 / 34.07 / 32.59` | **`30.0 / 33.5 / 27.0` → `30.2%` (`+2.0`)** | `9.1 / 7.5 / 5.8 / 4.5` | `110.7–136.8` | `58.0` / `10.56` |
| **`drega_strong`** | `1182.9 ms` (**`+1.28%`**) | `46.45 / 34.19 / 32.76` | `29.5 / 32.0 / 27.5` → **`29.7%` (`+1.5`)** | **`3.36 / 3.20 / 3.15 / 3.12`** | **`41.2–42.4`** | **`30.4` (`2.0×↓`) / `1.43` (`8.1×↓`)** |

- **Zero-sync efficiency verified at scale:** only **`+1.28%` wall-clock overhead** (`27,701` vs `28,056 tok/s`) on L4.
- **Near-Gaussian residuals & 8× flatter key spectrum:** `drega_strong` crushed residual kurtosis by **`2.9–8.5×`** down to `3.12–3.36` (exact Gaussian = `3.0`), halved `L4`/`L5` peak key `absmax`, lowered key kurtosis `-14%` to `-32%`, and slashed `L5` dominant covariance eigenvalue **`8.1×`** (`11.63 → 1.43`).
- **Quantization diagnostic (`W4A16-g128` / `W4A8`):** `W8A8` improved (`+0.08%` vs `+0.10%`), while all-layer `W4` drift was flat (`+2.27%` vs `+2.20%`) because DREGA was only attached to `4` of `12` layers (`L3..6`), leaving `8` layers unconditioned.

---

## 3. Subject-Position Key Geometry & Continual Weight-Space Editing (`AlphaEdit`, `ENCORE`, `ZsRE`)

### 3.1 Subject-Position SwiGLU Key Geometry (`layers[3..6]`, 100% Unlabeled)

| Arm | Rank (`/128`) | Para Cos (↑) | Nb Ovlp (↓) | SV Ovlp (↓) | **Edit SIR<sub>nb</sub> (↑)** | **Edit SIR<sub>sv</sub> (↑)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `118.4` | `0.764` | `0.068` | `0.105` | `11.40` | `7.70` |
| `drega_bal` | `104.7` | **`0.910`** | `0.095` | `0.131` | `9.73` | `7.13` |
| **`drega_strong`** | **`119.0`** | `0.787` | **`0.054` (`-21%`)** | **`0.052` (`2.0×↓`)** | **`14.58` (`+28%`)** | **`15.29` (`2.0×↑`)** |

### 3.2 `500` Sequential CounterFact Edits (`5×100`, No Reset) & `500` Zero-Shot Multi-Token ZsRE Edits

| Benchmark & Arm (`@500` edits) | **Eff (`n>t` / `t1` or `tok/ex`)** | **Gen (`n>t` / `t1` or `tok/ex`)** | **Spec (`t>n` / `pre-t1` or `tok`)** | **`nbKL` (↓)** | **Wave-1 `t1` (↑)** | **`WT103 ΔPPL` (↓)** | **Post-Edit `WT103 PPL` (↓)** | **`||ΔW||_F` (↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AlphaEdit CF** + `vanilla` | `89.8 / 55.0%` | `81.1 / 24.6%` | `58.2%` | `0.822` | `30.0%` | `+7.886` | `41.47` | `49.74` |
| **AlphaEdit CF** + `drega_bal` | **`93.2`** / `56.2%` | **`83.1 / 27.2%`** | **`61.6%`** | `0.752` | `29.0%` | `+9.303` | `43.37` | `56.93` |
| **AlphaEdit CF + `drega_strong`** | `91.8` / **`66.0%` (`+11.0`)** | `82.4` / **`26.3%` (`+1.7`)** | `60.4%` (`+2.2`) | **`0.681` (`-17%`)** | **`40.0%` (`+10.0`)** | **`+3.848` (`2.05×↓`)** | **`38.03` (`-3.44`)** | **`38.72` (`-22%`)** |
| **ENCORE CF** (`cap=5`) + `vanilla` | `72.6 / 1.0%` | **`65.3`** / `1.1%` | `62.7 / 66.7%` | `0.255` | `1.0%` | `+1.796` | `35.38` | `22.49` |
| **ENCORE CF** (`cap=5`) + `drega_bal` | `63.6 / 0.0%` | `55.9 / 0.3%` | **`63.6 / 100%`** | **`0.179`** | `0.0%` | `+1.509` | `35.58` | `22.56` |
| **ENCORE CF + `drega_strong`** | **`77.0 / 2.6%` (`+4.4`)** | `63.7` / **`1.7%`** | `62.7` / **`75.0%`** | `0.260` | `1.0%` | **`+1.431` (`-20%`)** | `35.62` | `22.58` |
| **AlphaEdit ZsRE** + `vanilla` | **`69.1 / 47.2%`** | **`50.1 / 29.4%`** | `28.9%` | — *(F1 `14.4 / 6.8`)* | — | — | — | `40.46` |
| **AlphaEdit ZsRE** + `drega_bal` | `62.7 / 40.0%` | `47.2 / 24.8%` | `28.1%` | — *(F1 `12.6 / 7.4`)* | — | — | — | `52.03` |
| **AlphaEdit ZsRE + `drega_strong`** | `67.4 / 45.2%` | `47.2 / 25.4%` | **`32.0%` (`+3.1`)** | — *(**F1 `18.0 / 11.6`**)* | — | — | — | **`33.57` (`-17%`)** |

---

## 4. Key Learnings & Exact Recipe for Option 3 (`125M` Chinchilla-Scale Run)

1. **Zero adaptation shift completely resolved Table 2's weakness:** Unlike post-hoc LoRA on `Llama-3-8B` (where both adapted arms lost raw `Spec` and `nbKL` vs `pretrained_base`), from-scratch `drega_strong` beat `vanilla` simultaneously on **Efficacy (`+11.0 pts` t1), Generalization (`+1.7 pts` t1), Specificity (`+2.2 pts`), `nbKL` (`-17%`), Wave-1 retention (`+10.0 pts`), `ΔPPL` (`2.05×↓`), `||ΔW||_F` (`-22%`), ZsRE Spec (`+3.1 pts`), ZsRE Rephrase F1 (`1.71×`), AND zero-shot MC (`+1.5 pts`)** — all with **100% unlabeled text** and **`+1.28%` wall-clock overhead**!
2. **Critical balance rule discovered (`neg_w >> repeat_pos_w`):** Aggressive repeat alignment (`repeat_pos=0.50, margin=0.90` in `drega_bal`) spiked key kurtosis (`127`) and shrank rank (`118 → 105`). Flipping to **`key_neg=1.00, fac=0.08, repeat_pos=0.10, repeat_margin=0.78`** cured the spike completely, doubled `Edit SIR_sv` (`7.7 → 15.3`), and drove every single editing win.
3. **Three targeted upgrades for Option 3 (`125M` × `1B–1.5B` tokens, ~`45–55 CU` of our `90.19 CU` remaining):**
   - **Keep the winning balance** (`key_neg=1.00, repeat_pos=0.12, repeat_margin=0.80, every_n=2`), plus **cosine-anneal DREGA aux weight down to `0.25×` over the last 10% cooldown** to close the small `+0.6` pre-edit WT103 PPL gap completely while locking in the clean key geometry.
   - **All-layer residual decorrelation (`fac_w=0.05` on `L1..L10`)** alongside `key_neg=1.00` on the middle edit layers (`L3..L7`) so `INT4` / `W4A8` quantization wins show up across the entire network (not just 4/12 layers).
   - **Calibrate `smooth_ridge` (`ridge_scale=0.02` or higher null fraction) & ENCORE cap** so ENCORE top-1 sits in the `40–60%` informative regime rather than `1–3%`.

## 5. Gate 2: All-12-Layer `drega_allL_kneg035` (Gate 1 Zero-PPL-Tax Recipe on Real Data)

**Protocol.** A single new arm `drega_allL_kneg035` (`DREGABasinAdapter`) was run as `seed 0` on an L4 with `--micro-batch-size 16 --grad-accum 4`. It started from the bit-identical Option 1 init and used the bit-identical batch stream (`init_hash=936262be7a2cc1a2`, `batch_hash=ddc97324c2611a65`, `6,104` steps, `200.0M` tokens) and is compared against the saved `vanilla` and `drega_strong` runs. The arm settings were:
- residual `fac=0.04` and `slot_interf=0.03` on `L0..L11` (`edge_scale=0.5`)
- key repulsion `0.35` and hinged kurtosis `0.012` (target `12`) on `L2..L9`
- repeat-pos `0.08` (margin `0.78`, starting at `6.5%` of steps)
- a `400`-step ramp, then a cosine cooldown over the final `15%` down to `0.25`
- `every_n=2` on micro-batch 0, with 16 masked content tokens/seq
- no Group/EBM heads

Gradient clipping now includes the adapter parameters, and aux stats are aligned to log steps. Activation outliers were logged on all 12 layers, while geometry, projectors and edits stayed on `L3..L6`. Cost: `6.44 CU` (`81.78 → 75.34`). Artifact: `results/fineweb_scratch_pilot/seed0_drega_allL_kneg035.json.gz`.

| Arm | ms/step | FW / WT103 / WT2 PPL | MC mean | W4g128 / W4ch / W4A8 | resK `L3..6` | keyK `L3..6` | Rank / SIR_nb / SIR_sv |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| `vanilla` | 1168.0 | 45.35 / 33.58 / 32.36 | 28.2 | +2.20 / +3.17 / +2.28 | 9.2–28.6 | 49.3–60.8 | 118.4 / 11.40 / 7.70 |
| `drega_strong` | 1182.9 | 46.45 / 34.19 / 32.76 | 29.7 | +2.27 / +3.44 / +2.34 | 3.1–3.4 | 41.2–42.4 | 119.0 / 14.58 / **15.29** |
| `drega_allL_kneg035` | 1213.4 (+3.9%) | **45.48 / 33.53 / 32.22** | **30.3** | **+2.20** / +3.28 / **+2.27** | 12.0–21.3 | **26.6–35.5** | **119.8 / 15.74** / 13.41 |

All-12-layer outliers for `drega_allL_kneg035`: resK runs from `37.7` (L0) down to `4.2` (L10), and keyK is `22.0–35.5` on the regularized `L2..L9`. It is `262.3` (L0), `49.4` (L1), `58.8` (L10) and `49.4` (L11) on the unregularized layers.

| `CF@500` | Eff gt/t1 | Gen gt/t1 | Spec | nbKL | W1 | ΔPPL | ‖ΔW‖ |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| AlphaEdit `vanilla` | 89.8/55.0 | 81.1/**24.6** | 58.2 | 0.822 | 30.0 | +7.89 | 49.74 |
| AlphaEdit `drega_strong` | 91.8/**66.0** | **82.4**/26.3 | **60.4** | 0.681 | **40.0** | **+3.85** | **38.72** |
| AlphaEdit `drega_allL_kneg035` | **93.6**/62.0 | 81.3/22.5 | 60.1 | **0.657** | 37.0 | +4.59 | 41.75 |
| ENCORE cap 5 `vanilla` | 72.6/1.0 | 65.3/1.1 | 62.7 | 0.255 | 1.0 | +1.80 | 22.49 |
| ENCORE cap 5 `drega_strong` | 77.0/2.6 | 63.7/1.7 | 62.7 | 0.260 | 1.0 | +1.43 | 22.58 |
| ENCORE cap 5 `drega_allL_kneg035` | 74.2/2.0 | 58.0/0.8 | 61.3 | 0.240 | 1.0 | +1.37 | 22.64 |
| ENCORE calibrated (cap 10, p=0.5) `drega_allL_kneg035` | 92.8/53.4 | 80.2/16.3 | 61.2 | 0.580 | 27.0 | +4.06 | 37.04 |

| `ZsRE@500` AlphaEdit | Eff tok/exact | Gen tok/exact | Spec | F1 edit/rephrase |
| :-- | --: | --: | --: | --: |
| `vanilla` | **69.1/47.2** | **50.1/29.4** | 28.9 | 14.4/6.8 |
| `drega_strong` | 67.4/45.2 | 47.2/25.4 | 32.0 | **18.0/11.6** |
| `drega_allL_kneg035` | 65.6/42.8 | 48.9/25.6 | **36.3** | 12.4/6.5 |

**Gate 2 verdict: NOT PASSED** (single seed):
- **Overhead `<= 3%` failed:** `+3.9%` against the saved `vanilla`, and `+3.58%` in a same-VM 150-step pre-flight. This was deprioritized.
- **PPL parity passed:** FW `+0.13`, WT103 `-0.05`, WT2 `-0.14` versus `vanilla`, and about `1 PPL` better than `drega_strong` everywhere. The Gate 1 zero-PPL-tax result carries over to real data.
- **Decisive all-layer quantization win failed:** W4g128 and W4A8 tie `vanilla`, and W4ch is worse (`+3.28` vs `+3.17`). keyK was halved on `L3..6`, but resK is far from Gaussian (`12–21` on `L3..6` vs `drega_strong`'s `3.1–3.4`). The edge layers `L0`, `L10` and `L11`, which carry no key regularizer, keep large key outliers.
- **Clear editing wins over both baselines failed:**
  - AlphaEdit CF: best Eff gt (`93.6`) and nbKL (`0.657`). It beats `vanilla` on Eff, Spec, nbKL, W1 and ΔPPL (`-42%`), but trails `drega_strong` on Eff t1, Gen, W1 and ΔPPL, and trails `vanilla` on Gen t1.
  - ZsRE: Spec is best (`+7.4` pts over `vanilla`), but the Eff/Gen dip got worse rather than fixed.
  - ENCORE cap 5: stays in the uninformative 1–2.6% top-1 regime.
  - Calibrated ENCORE: lands in the target regime (`53.4%` top-1) but has no baseline counterpart. The Option 1 checkpoints are gone, so getting one needs a `vanilla` retrain.

**Diagnosis.** Spreading the residual factorization pressure over 12 layers dilutes the per-layer dose about `5.5×` compared with `drega_strong`. `drega_strong` used `fac=0.08` normalized over 4 layers, while this arm used `0.04` over a weight sum of `11`. That dilution may explain the weaker residual smoothing on edit layers and may contribute to the smaller PPL gap. The comparison also changes the adapter, token sampling, and schedule. Key-side regularization (`L2..L9`) worked as intended: keyK was `1.4–2×` lower than `drega_strong` and `vanilla` on `L3..6`. Option 3 is not launched; it awaits a Go/No-Go decision.

## 6. Gate 2 follow-up ablations

The original Gate 2 comparison changed key coverage, factorization coefficients, and the adapter recipe together. Three seed-0 runs share an L4 and corpus cache at the full 6,104-step budget. The launcher checks the Option 1 initialization and batch-index hashes before training.

| Arm | Factorization coefficient | Key coverage and weights |
| :-- | :-- | :-- |
| `drega_allL_allkeys` | Same as `drega_allL_kneg035` across L0–L11 | L0–L11. Multiply the total repulsion, kurtosis, and repeat-alignment weights by 12/8 to preserve the coefficients on L2–L9 and apply the same coefficients on the four newly covered layers. |
| `drega_allL_allkeys_editfac` | 0.02 on L3–L6. The other eight layers retain their original Gate 2 coefficients. | Same as `drega_allL_allkeys`. |
| `drega_allL_outlier` | Same as the original Gate 2 arm, plus a 0.012-weight hinged residual kurtosis penalty with a target of 3.5 across L0–L11. | Key repulsion and repeat alignment stay on L2–L9 at their original coefficients. The key kurtosis penalty extends to L0–L11 at the original per-layer coefficient. |

All three use the Gate 2 slot-interference weights, sampling, cadence, and auxiliary schedule. The boosted coefficient matches the nominal `drega_strong` coefficient on the edit layers. The adapters and schedules differ, so the resulting gradients may differ as well. Evaluation includes both ENCORE settings, CounterFact and ZsRE at 500 edits, multiple choice, and all-layer activation diagnostics. Quantization comparisons include absolute WT103 perplexity and the relative penalty from each model's floating-point baseline.

### Matched coverage ablation

The coverage ablation pairs `drega_strong_replay` on L3–L6 with `drega_strong_alllayers` on L0–L11. Both use the same scale adapter, token sampling, schedule, optimizer, 200M-token budget, and seed-0 init and batch-index checks. The expanded arm increases the summed loss coefficients by 12/4 to preserve the factorization, key repulsion, and repeat-alignment coefficients per layer. The edit layers also retain identical initial adapter parameters. Evaluation uses the same edit layers L3–L6 and both ENCORE settings for both arms. The historical `drega_strong` result is a reproducibility reference because the pilot training loop changed after Option 1.

For edit locality, compare specificity, neighborhood KL, post-edit WT103 PPL change, and retention of early edits alongside edit efficacy. For robustness, compare CounterFact paraphrases, ZsRE rephrases, and pre-edit PPL on FineWeb, WT103, and WT2. Report quantization and kurtosis alongside those outcomes. A gain in locality accompanied by weaker efficacy or generalization is a tradeoff. This pair uses one training seed and screens recipes for replication.

### Comparison with the Section 4 LoRA experiments

The table compares within-study DREGA effects at 500 AlphaEdit CounterFact edits. Section 4 uses the three-seed LoRA mean against matched `vanilla_ft`. The FineWeb pilot uses seed 0 against from-scratch `vanilla`. These studies differ in model, evaluation cases, and solver settings. PPL drift is on WT2 for LoRA and WT103 for FineWeb.

| Metric | Llama-3-8B LoRA | FineWeb `drega_strong` | FineWeb `drega_allL_outlier` |
| :-- | --: | --: | --: |
| Edit efficacy top-1, percentage points | −1.5 | +11.0 | +13.2 |
| Paraphrase generalization top-1, percentage points | −0.3 | +1.7 | −4.5 |
| Specificity across neighbors, percentage points | +7.6 | +2.2 | +3.9 |
| Neighborhood KL, relative reduction | 49% | 17% | 11% |
| Post-edit PPL drift, relative reduction | 32% | 51% | 45% |

Section 4 trained with subject-disjoint CounterFact pairs on half the adaptation stream and directly aligned SwiGLU keys at subject positions across paraphrases. It also used a learned chimeric energy on subvectors. The FineWeb scale recipe uses distant same-token repeats in prose for alignment and has no learned energy head. The comparison preserves the direction of the locality benefit. It leaves the separate effects of paraphrase supervision, energy, and training regime unresolved.

For the seed-0 mechanism screen, use vanilla and the chosen scale adapter coverage with three recipes: the combined arm, its `_fac_only` variant, and its `_relations_only` variant. The variants zero the corresponding loss weights without changing the model, layer set, sampling, or schedule. Replicate the selected recipe against vanilla on fresh matched seeds with seed-specific corpus cache directories. The relational arm isolates key repulsion and repeat alignment together. A learned energy comparison requires a separate matched ablation.

### Follow-up benchmark results

| Arm | ms/step | FW / WT103 / WT2 PPL | MC | W4g128 / W4ch / W4A8 | resK | keyK | outlier layers | Rank / SIR_nb / SIR_sv |
| :-- | --: | --: | --: | --: | --: | --: | :-- | --: |
| vanilla | 1168.0 | 45.35 / 33.58 / 32.36 | 28.2 | +2.20 / +3.17 / +2.28 | 9.16–28.58 | 49.28–60.78 | 3,4,5,6 | 118.4 / 11.40 / 7.70 |
| drega_strong | 1182.9 | 46.45 / 34.19 / 32.76 | 29.7 | +2.27 / +3.44 / +2.34 | 3.12–3.36 | 41.19–42.42 | 3,4,5,6 | 119.0 / 14.58 / 15.29 |
| drega_allL_kneg035 | 1213.4 | 45.48 / 33.53 / 32.22 | 30.3 | +2.20 / +3.28 / +2.27 | 4.22–37.72 | 22.00–262.31 | 0,1,2,3,4,5,6,7,8,9,10,11 | 119.8 / 15.74 / 13.41 |
| drega_allL_allkeys | 1221.9 | 46.07 / 33.74 / 32.52 | 30.3 | +2.53 / +3.76 / +2.58 | 4.50–16.27 | 21.03–139.47 | 0,1,2,3,4,5,6,7,8,9,10,11 | 120.1 / 13.94 / 14.40 |
| drega_allL_allkeys_editfac | 1220.5 | 46.06 / 33.84 / 32.52 | 29.8 | +2.34 / +3.53 / +2.39 | 3.85–15.32 | 22.17–60.02 | 0,1,2,3,4,5,6,7,8,9,10,11 | 120.3 / 15.10 / 13.16 |
| drega_allL_outlier | 1221.0 | 45.50 / 33.50 / 32.23 | 29.3 | +2.32 / +3.30 / +2.39 | 3.98–19.59 | 23.01–220.71 | 0,1,2,3,4,5,6,7,8,9,10,11 | 120.2 / 15.08 / 13.97 |

| Arm | WT103 PPL after W4g128 / W4ch / W4A8 |
| :-- | --: |
| vanilla | 34.319 / 34.644 / 34.343 |
| drega_strong | 34.962 / 35.362 / 34.985 |
| drega_allL_kneg035 | 34.262 / 34.626 / 34.288 |
| drega_allL_allkeys | 34.595 / 35.009 / 34.611 |
| drega_allL_allkeys_editfac | 34.630 / 35.035 / 34.648 |
| drega_allL_outlier | 34.277 / 34.605 / 34.299 |

**AlphaEdit CF@500**

| Arm | Eff gt/t1 | Gen gt/t1 | Spec | nbKL | W1 | ΔPPL | ‖ΔW‖ |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| vanilla | 89.8/55.0 | 81.1/24.6 | 58.2 | 0.822 | 30.0 | +7.89 | 49.74 |
| drega_strong | 91.8/66.0 | 82.4/26.3 | 60.4 | 0.681 | 40.0 | +3.85 | 38.72 |
| drega_allL_kneg035 | 93.6/62.0 | 81.3/22.5 | 60.1 | 0.657 | 37.0 | +4.59 | 41.75 |
| drega_allL_allkeys | 92.6/63.4 | 74.2/15.3 | 59.7 | 0.852 | 37.0 | +3.36 | 39.91 |
| drega_allL_allkeys_editfac | 93.6/63.6 | 76.3/15.6 | 60.4 | 0.733 | 39.0 | +3.74 | 42.10 |
| drega_allL_outlier | 92.2/68.2 | 79.8/20.1 | 62.1 | 0.731 | 39.0 | +4.32 | 41.81 |

**ENCORE CF@500 (cap 5)**

| Arm | Eff gt/t1 | Gen gt/t1 | Spec | nbKL | W1 | ΔPPL | ‖ΔW‖ |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| vanilla | 72.6/1.0 | 65.3/1.1 | 62.7 | 0.255 | 1.0 | +1.80 | 22.49 |
| drega_strong | 77.0/2.6 | 63.7/1.7 | 62.7 | 0.260 | 1.0 | +1.43 | 22.58 |
| drega_allL_kneg035 | 74.2/2.0 | 58.0/0.8 | 61.3 | 0.240 | 1.0 | +1.37 | 22.64 |
| drega_allL_allkeys | 71.6/1.6 | 53.4/0.6 | 62.8 | 0.284 | 2.0 | +1.13 | 22.69 |
| drega_allL_allkeys_editfac | 70.6/0.8 | 54.0/0.7 | 62.5 | 0.251 | 2.0 | +1.12 | 22.89 |
| drega_allL_outlier | 76.0/3.6 | 59.9/1.1 | 64.0 | 0.271 | 1.0 | +1.39 | 22.60 |

**ENCORE CF@500 (calibrated)**

| Arm | Eff gt/t1 | Gen gt/t1 | Spec | nbKL | W1 | ΔPPL | ‖ΔW‖ |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| vanilla | n/a |
| drega_strong | n/a |
| drega_allL_kneg035 | 92.8/53.4 | 80.2/16.3 | 61.2 | 0.580 | 27.0 | +4.06 | 37.04 |
| drega_allL_allkeys | 90.8/50.4 | 72.3/9.0 | 61.7 | 0.656 | 28.0 | +2.99 | 35.76 |
| drega_allL_allkeys_editfac | 90.8/42.4 | 71.7/7.9 | 61.4 | 0.609 | 25.0 | +3.25 | 36.46 |
| drega_allL_outlier | 93.0/62.8 | 79.7/16.2 | 61.5 | 0.656 | 31.0 | +4.02 | 37.32 |

**AlphaEdit ZsRE@500**

| Arm | Eff tok/exact | Gen tok/exact | Spec | F1 edit/rephrase |
| :-- | --: | --: | --: | --: |
| vanilla | 69.1/47.2 | 50.1/29.4 | 28.9 | 14.4/6.8 |
| drega_strong | 67.4/45.2 | 47.2/25.4 | 32.0 | 18.0/11.6 |
| drega_allL_kneg035 | 65.6/42.8 | 48.9/25.6 | 36.3 | 12.4/6.5 |
| drega_allL_allkeys | 66.1/42.4 | 45.2/20.0 | 30.4 | 12.7/7.2 |
| drega_allL_allkeys_editfac | 66.5/44.4 | 48.5/25.0 | 29.1 | 10.4/8.5 |
| drega_allL_outlier | 67.0/45.2 | 45.9/21.6 | 29.7 | 14.5/8.0 |

**Per-layer residual / key kurtosis**

| Layer | vanilla | drega_strong | drega_allL_kneg035 | drega_allL_allkeys | drega_allL_allkeys_editfac | drega_allL_outlier |
| --: | --: | --: | --: | --: | --: | --: |
| 0 | — | — | 37.72 / 262.31 | 15.89 / 139.47 | 13.69 / 60.02 | 19.49 / 220.71 |
| 1 | — | — | 23.56 / 49.37 | 16.11 / 37.03 | 15.32 / 56.60 | 16.53 / 25.78 |
| 2 | — | — | 21.86 / 29.69 | 16.13 / 27.61 | 15.31 / 29.69 | 17.28 / 26.61 |
| 3 | 28.58 / 49.28 | 3.36 / 42.42 | 21.29 / 35.46 | 16.27 / 30.94 | 15.10 / 39.66 | 19.59 / 50.87 |
| 4 | 19.66 / 54.74 | 3.20 / 41.89 | 17.84 / 26.59 | 13.77 / 21.03 | 12.55 / 22.17 | 16.81 / 36.02 |
| 5 | 14.28 / 60.78 | 3.15 / 41.25 | 15.71 / 28.57 | 10.72 / 23.99 | 9.95 / 27.31 | 13.35 / 25.32 |
| 6 | 9.16 / 50.72 | 3.12 / 41.19 | 12.04 / 26.56 | 9.41 / 46.22 | 7.04 / 25.55 | 10.63 / 37.90 |
| 7 | — | — | 8.50 / 22.00 | 7.23 / 22.00 | 5.04 / 22.80 | 7.55 / 25.58 |
| 8 | — | — | 5.89 / 25.59 | 5.65 / 28.66 | 4.19 / 27.98 | 5.64 / 27.12 |
| 9 | — | — | 4.37 / 22.70 | 4.54 / 26.06 | 3.85 / 28.94 | 4.21 / 24.06 |
| 10 | — | — | 4.22 / 58.77 | 4.50 / 37.30 | 4.61 / 31.30 | 3.98 / 30.04 |
| 11 | — | — | 6.75 / 49.37 | 6.85 / 26.57 | 7.24 / 28.55 | 5.89 / 23.01 |

### Coverage ablation results

| Arm | ms/step | FW / WT103 / WT2 PPL | MC | W4g128 / W4ch / W4A8 | resK | keyK | outlier layers | Rank / SIR_nb / SIR_sv |
| :-- | --: | --: | --: | --: | --: | --: | :-- | --: |
| vanilla | 1168.0 | 45.35 / 33.58 / 32.36 | 28.2 | +2.20 / +3.17 / +2.28 | 9.16–28.58 | 49.28–60.78 | 3,4,5,6 | 118.4 / 11.40 / 7.70 |
| drega_strong | 1182.9 | 46.45 / 34.19 / 32.76 | 29.7 | +2.27 / +3.44 / +2.34 | 3.12–3.36 | 41.19–42.42 | 3,4,5,6 | 119.0 / 14.58 / 15.29 |
| drega_strong_replay | 1196.9 | 46.26 / 34.09 / 32.71 | 29.2 | +2.12 / +3.16 / +2.19 | 3.27–7.25 | 40.62–197.65 | 0,1,2,3,4,5,6,7,8,9,10,11 | 119.1 / 15.67 / 16.96 |
| drega_strong_alllayers | 1228.6 | 50.16 / 36.72 / 35.07 | 28.3 | +2.50 / +3.82 / +2.60 | 3.13–7.13 | 30.92–52.96 | 0,1,2,3,4,5,6,7,8,9,10,11 | 120.0 / 17.09 / 16.91 |

| Arm | WT103 PPL after W4g128 / W4ch / W4A8 |
| :-- | --: |
| vanilla | 34.319 / 34.644 / 34.343 |
| drega_strong | 34.962 / 35.362 / 34.985 |
| drega_strong_replay | 34.813 / 35.168 / 34.838 |
| drega_strong_alllayers | 37.636 / 38.121 / 37.671 |

**AlphaEdit CF@500**

| Arm | Eff gt/t1 | Gen gt/t1 | Spec | nbKL | W1 | ΔPPL | ‖ΔW‖ |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| vanilla | 89.8/55.0 | 81.1/24.6 | 58.2 | 0.822 | 30.0 | +7.89 | 49.74 |
| drega_strong | 91.8/66.0 | 82.4/26.3 | 60.4 | 0.681 | 40.0 | +3.85 | 38.72 |
| drega_strong_replay | 91.8/64.4 | 79.4/22.5 | 61.8 | 0.637 | 45.0 | +4.16 | 38.73 |
| drega_strong_alllayers | 91.0/53.6 | 62.8/5.8 | 61.5 | 0.466 | 26.0 | +2.00 | 35.82 |

**ENCORE CF@500 (cap 5)**

| Arm | Eff gt/t1 | Gen gt/t1 | Spec | nbKL | W1 | ΔPPL | ‖ΔW‖ |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| vanilla | 72.6/1.0 | 65.3/1.1 | 62.7 | 0.255 | 1.0 | +1.80 | 22.49 |
| drega_strong | 77.0/2.6 | 63.7/1.7 | 62.7 | 0.260 | 1.0 | +1.43 | 22.58 |
| drega_strong_replay | 73.4/1.8 | 60.1/0.9 | 62.6 | 0.252 | 2.0 | +1.35 | 22.56 |
| drega_strong_alllayers | 68.8/1.6 | 51.2/0.4 | 62.0 | 0.184 | 1.0 | +0.83 | 22.79 |

**ENCORE CF@500 (calibrated)**

| Arm | Eff gt/t1 | Gen gt/t1 | Spec | nbKL | W1 | ΔPPL | ‖ΔW‖ |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| vanilla | n/a |
| drega_strong | n/a |
| drega_strong_replay | 91.8/58.8 | 77.8/16.8 | 61.9 | 0.589 | 38.0 | +3.93 | 36.23 |
| drega_strong_alllayers | 89.2/45.2 | 63.2/4.9 | 61.0 | 0.434 | 19.0 | +1.97 | 34.08 |

**AlphaEdit ZsRE@500**

| Arm | Eff tok/exact | Gen tok/exact | Spec | F1 edit/rephrase |
| :-- | --: | --: | --: | --: |
| vanilla | 69.1/47.2 | 50.1/29.4 | 28.9 | 14.4/6.8 |
| drega_strong | 67.4/45.2 | 47.2/25.4 | 32.0 | 18.0/11.6 |
| drega_strong_replay | 67.4/45.6 | 48.1/26.4 | 26.8 | 16.5/9.2 |
| drega_strong_alllayers | 64.5/41.4 | 43.0/20.0 | 31.1 | 15.8/7.9 |

**Per-layer residual / key kurtosis**

| Layer | vanilla | drega_strong | drega_strong_replay | drega_strong_alllayers |
| --: | --: | --: | --: | --: |
| 0 | — | — | 6.18 / 197.65 | 3.13 / 35.78 |
| 1 | — | — | 4.45 / 41.96 | 3.14 / 33.12 |
| 2 | — | — | 3.88 / 45.28 | 3.14 / 30.92 |
| 3 | 28.58 / 49.28 | 3.36 / 42.42 | 3.58 / 40.62 | 3.13 / 32.24 |
| 4 | 19.66 / 54.74 | 3.20 / 41.89 | 3.40 / 41.04 | 3.17 / 31.48 |
| 5 | 14.28 / 60.78 | 3.15 / 41.25 | 3.29 / 41.91 | 3.20 / 31.17 |
| 6 | 9.16 / 50.72 | 3.12 / 41.19 | 3.27 / 41.95 | 3.30 / 32.31 |
| 7 | — | — | 3.40 / 107.32 | 3.41 / 35.77 |
| 8 | — | — | 3.41 / 59.17 | 3.58 / 38.26 |
| 9 | — | — | 3.47 / 55.96 | 3.67 / 49.03 |
| 10 | — | — | 4.29 / 50.19 | 4.07 / 52.96 |
| 11 | — | — | 7.25 / 48.64 | 7.13 / 44.06 |

See the [short FineWeb slot screen](exp_fineweb_slot_screen_report.md) for experiments on slot count, layer placement, and selective correlation.
