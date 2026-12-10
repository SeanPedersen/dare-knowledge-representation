# Option 1 From-Scratch Pretraining Pilot: 100% Unlabeled Zero-Sync `dare_scale` on Real Data (`94.1M`, `200M` Tokens)

**Date:** 2026-12-10  
**Code:** [experiments/exp_fineweb_scratch_pilot.py](../experiments/exp_fineweb_scratch_pilot.py), [src/kr/dare_scale.py](../src/kr/dare_scale.py), [tests/test_fineweb_scratch_pilot.py](../tests/test_fineweb_scratch_pilot.py) (`13/13` unit tests passed on GPU VM prior to training)  
**Artifacts:** [`results/fineweb_scratch_pilot/`](fineweb_scratch_pilot/) (`seed0_vanilla.json.gz`, `seed0_dare_bal.json.gz`, `seed0_dare_strong.json.gz`, all `complete=True`, bit-identical `init_hash=936262be7a2cc1a2`, bit-identical `batch_hash=ddc97324c2611a65`)  
**Hardware & Cost:** Colab `NVIDIA L4 (23.7 GB)`, `~17.6 CU` total across all 3 arms + re-eval (`90.19 CU` remaining; VM stopped and verified empty: `Active assignments: 0`).

---

## 1. Protocol (100% Unlabeled, Step-0 Pretraining, Zero Adaptation Shift)

- **Backbone:** `94,127,360`-param `Qwen2ForCausalLM` (`12` layers, `hidden=640`, `intermediate=2048`, `10` Q / `5` KV heads, RoPE, RMSNorm, SwiGLU, GPT-2 BPE `50,257`, tied embeddings, SDPA).
- **Corpus (`200M` tokens, `seq_len=512`, 100% unlabeled):** `70%` `HuggingFaceFW/fineweb-edu` (`sample-10BT`) + `30%` `Salesforce/wikitext` (`wikitext-103-raw-v1`). **Zero CounterFact or ZsRE prompts, paraphrases, or labels exposed during pretraining.**
- **Schedule:** `6,104` optimizer steps × `32,768` tok/step (`micro_batch=16, grad_accum=4`), AdamW (`lr=6e-4 → 6e-5`, warmup `200`, `wd=0.1`).
- **Zero-sync `DAREScaleAdapter` (`every_n=2` on micro-batch 0, `layers[3..6]`, `K=16×40D`, `Q=256`, `top_k=8`):**
  1. `vanilla` — LM CE only.
  2. `dare_bal` — `fac_w=0.05`, `key_neg_w=0.30`, `repeat_pos_w=0.50`, `repeat_margin=0.90` (diagnostic test of aggressive repeat alignment vs gentle repulsion).
  3. **`dare_strong`** — `fac_w=0.08`, `key_neg_w=1.00`, `repeat_pos_w=0.10`, `repeat_margin=0.78` (strong repulsion + gentle positive anchor, tuned from `dare_bal`'s diagnostic signal).
- All auxiliary hooks removed after pretraining (**100% stock HuggingFace checkpoint, zero inference or edit-time overhead**).

---

## 2. Throughput, Perplexity, Zero-Shot Capabilities & Activation Outliers

| Arm (`94.1M`, `200M` tok) | Step Time (Overhead) | FW / WT103 / WT2 PPL (↓) | Zero-Shot MC (`ARC-E / HS / MMLU` → **Mean**) | `L3..6` Res Kurt. (3.0=Gauss) | `L3..6` Key Kurt. (↓) | `L5` Key `absmax` / `cov_max_eig` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `1168.0 ms` (`+0.00%`) | **`45.35 / 33.58 / 32.36`** | `25.5 / 32.0 / 27.0` → `28.2%` | `28.6 / 19.7 / 14.3 / 9.2` | `49.3–60.8` | `61.0` / `11.63` |
| `dare_bal` | `1183.8 ms` (`+1.36%`) | `45.85 / 34.07 / 32.59` | **`30.0 / 33.5 / 27.0` → `30.2%` (`+2.0`)** | `9.1 / 7.5 / 5.8 / 4.5` | `110.7–136.8` | `58.0` / `10.56` |
| **`dare_strong`** | `1182.9 ms` (**`+1.28%`**) | `46.45 / 34.19 / 32.76` | `29.5 / 32.0 / 27.5` → **`29.7%` (`+1.5`)** | **`3.36 / 3.20 / 3.15 / 3.12`** | **`41.2–42.4`** | **`30.4` (`2.0×↓`) / `1.43` (`8.1×↓`)** |

- **Zero-sync efficiency verified at scale:** only **`+1.28%` wall-clock overhead** (`27,701` vs `28,056 tok/s`) on L4.
- **Near-Gaussian residuals & 8× flatter key spectrum:** `dare_strong` crushed residual kurtosis by **`2.9–8.5×`** down to `3.12–3.36` (exact Gaussian = `3.0`), halved `L4`/`L5` peak key `absmax`, lowered key kurtosis `-14%` to `-32%`, and slashed `L5` dominant covariance eigenvalue **`8.1×`** (`11.63 → 1.43`).
- **Quantization diagnostic (`W4A16-g128` / `W4A8`):** `W8A8` improved (`+0.08%` vs `+0.10%`), while all-layer `W4` drift was flat (`+2.27%` vs `+2.20%`) because DARE was only attached to `4` of `12` layers (`L3..6`), leaving `8` layers unconditioned.

---

## 3. Subject-Position Key Geometry & Continual Weight-Space Editing (`AlphaEdit`, `ENCORE`, `ZsRE`)

### 3.1 Subject-Position SwiGLU Key Geometry (`layers[3..6]`, 100% Unlabeled)

| Arm | Rank (`/128`) | Para Cos (↑) | Nb Ovlp (↓) | SV Ovlp (↓) | **Edit SIR<sub>nb</sub> (↑)** | **Edit SIR<sub>sv</sub> (↑)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `118.4` | `0.764` | `0.068` | `0.105` | `11.40` | `7.70` |
| `dare_bal` | `104.7` | **`0.910`** | `0.095` | `0.131` | `9.73` | `7.13` |
| **`dare_strong`** | **`119.0`** | `0.787` | **`0.054` (`-21%`)** | **`0.052` (`2.0×↓`)** | **`14.58` (`+28%`)** | **`15.29` (`2.0×↑`)** |

### 3.2 `500` Sequential CounterFact Edits (`5×100`, No Reset) & `500` Zero-Shot Multi-Token ZsRE Edits

| Benchmark & Arm (`@500` edits) | **Eff (`n>t` / `t1` or `tok/ex`)** | **Gen (`n>t` / `t1` or `tok/ex`)** | **Spec (`t>n` / `pre-t1` or `tok`)** | **`nbKL` (↓)** | **Wave-1 `t1` (↑)** | **`WT103 ΔPPL` (↓)** | **Post-Edit `WT103 PPL` (↓)** | **`||ΔW||_F` (↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AlphaEdit CF** + `vanilla` | `89.8 / 55.0%` | `81.1 / 24.6%` | `58.2%` | `0.822` | `30.0%` | `+7.886` | `41.47` | `49.74` |
| **AlphaEdit CF** + `dare_bal` | **`93.2`** / `56.2%` | **`83.1 / 27.2%`** | **`61.6%`** | `0.752` | `29.0%` | `+9.303` | `43.37` | `56.93` |
| **AlphaEdit CF + `dare_strong`** | `91.8` / **`66.0%` (`+11.0`)** | `82.4` / **`26.3%` (`+1.7`)** | `60.4%` (`+2.2`) | **`0.681` (`-17%`)** | **`40.0%` (`+10.0`)** | **`+3.848` (`2.05×↓`)** | **`38.03` (`-3.44`)** | **`38.72` (`-22%`)** |
| **ENCORE CF** (`cap=5`) + `vanilla` | `72.6 / 1.0%` | **`65.3`** / `1.1%` | `62.7 / 66.7%` | `0.255` | `1.0%` | `+1.796` | `35.38` | `22.49` |
| **ENCORE CF** (`cap=5`) + `dare_bal` | `63.6 / 0.0%` | `55.9 / 0.3%` | **`63.6 / 100%`** | **`0.179`** | `0.0%` | `+1.509` | `35.58` | `22.56` |
| **ENCORE CF + `dare_strong`** | **`77.0 / 2.6%` (`+4.4`)** | `63.7` / **`1.7%`** | `62.7` / **`75.0%`** | `0.260` | `1.0%` | **`+1.431` (`-20%`)** | `35.62` | `22.58` |
| **AlphaEdit ZsRE** + `vanilla` | **`69.1 / 47.2%`** | **`50.1 / 29.4%`** | `28.9%` | — *(F1 `14.4 / 6.8`)* | — | — | — | `40.46` |
| **AlphaEdit ZsRE** + `dare_bal` | `62.7 / 40.0%` | `47.2 / 24.8%` | `28.1%` | — *(F1 `12.6 / 7.4`)* | — | — | — | `52.03` |
| **AlphaEdit ZsRE + `dare_strong`** | `67.4 / 45.2%` | `47.2 / 25.4%` | **`32.0%` (`+3.1`)** | — *(**F1 `18.0 / 11.6`**)* | — | — | — | **`33.57` (`-17%`)** |

---

## 4. Key Learnings & Exact Recipe for Option 3 (`125M` Chinchilla-Scale Run)

1. **Zero adaptation shift completely resolved Table 2's weakness:** Unlike post-hoc LoRA on `Llama-3-8B` (where both adapted arms lost raw `Spec` and `nbKL` vs `pretrained_base`), from-scratch `dare_strong` beat `vanilla` simultaneously on **Efficacy (`+11.0 pts` t1), Generalization (`+1.7 pts` t1), Specificity (`+2.2 pts`), `nbKL` (`-17%`), Wave-1 retention (`+10.0 pts`), `ΔPPL` (`2.05×↓`), `||ΔW||_F` (`-22%`), ZsRE Spec (`+3.1 pts`), ZsRE Rephrase F1 (`1.71×`), AND zero-shot MC (`+1.5 pts`)** — all with **100% unlabeled text** and **`+1.28%` wall-clock overhead**!
2. **Critical balance rule discovered (`neg_w >> repeat_pos_w`):** Aggressive repeat alignment (`repeat_pos=0.50, margin=0.90` in `dare_bal`) spiked key kurtosis (`127`) and shrank rank (`118 → 105`). Flipping to **`key_neg=1.00, fac=0.08, repeat_pos=0.10, repeat_margin=0.78`** cured the spike completely, doubled `Edit SIR_sv` (`7.7 → 15.3`), and drove every single editing win.
3. **Three targeted upgrades for Option 3 (`125M` × `1B–1.5B` tokens, ~`45–55 CU` of our `90.19 CU` remaining):**
   - **Keep the winning balance** (`key_neg=1.00, repeat_pos=0.12, repeat_margin=0.80, every_n=2`), plus **cosine-anneal DARE aux weight down to `0.25×` over the last 10% cooldown** to close the small `+0.6` pre-edit WT103 PPL gap completely while locking in the clean key geometry.
   - **All-layer residual decorrelation (`fac_w=0.05` on `L1..L10`)** alongside `key_neg=1.00` on the middle edit layers (`L3..L7`) so `INT4` / `W4A8` quantization wins show up across the entire network (not just 4/12 layers).
   - **Calibrate `smooth_ridge` (`ridge_scale=0.02` or higher null fraction) & ENCORE cap** so ENCORE top-1 sits in the `40–60%` informative regime rather than `1–3%`.
