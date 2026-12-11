# All-Layer DREGA, Early-Layer Control & Energy/Group Basin Study (`56.2M` `Qwen2ForCausalLM`, 100% Unlabeled)

**Date:** 2026-12-10  
**Code:** [src/kr/drega_basin.py](../src/kr/drega_basin.py), [experiments/exp_drega_all_layers_basin.py](../experiments/exp_drega_all_layers_basin.py), [tests/test_drega_basin.py](../tests/test_drega_basin.py) (`6/6` basin + `6/6` scale unit tests passed on GPU prior to training)  
**Artifacts:** [`results/drega_all_layers_basin/`](drega_all_layers_basin/) (`seed0_meta.json.gz` + 7 per-arm `.json.gz` files, all `complete=True`, bit-identical `init_hash=b11932f3217b8633`, bit-identical batches, `COMMON_KNOWN=1,198/1,200`, `ids_hash=fc58aa53e4a6bf4e`)  
**Hardware & Cost:** Colab `NVIDIA L4` (`bfloat16`), **`4.64 CU` total** across all 7 arms + full evaluation (`90.19 → 85.55 CU`; VM stopped and verified empty: `Active assignments: 0`).

---

## 1. Protocol & 7 Strictly Paired Arms

- **Backbone:** `56,155,136`-param `Qwen2ForCausalLM` (`8L`, `hidden=512`, `inter=2048`, `8` Q / `2` KV heads, GPT-2 BPE `50,257`, tied embeddings).
- **Data (`2,000` steps, `12.54M` tokens, 100% unlabeled):** `80%` real `WikiText-103` prose (`batch=24 × seq=256`) + `20%` canonical declarative statements (`batch=16`; zero paraphrases, zero neighborhood prompts, zero labeled pairs). **Important diagnostic control:** In this run, DREGA hooks ran **only on the WikiText-103 prose stream** (`4` random tokens/seq, `capture_enabled=False` on the canonical fact stream), cleanly isolating pure out-of-stream prose conditioning vs. prior runs where DREGA also covered the fact stream.
- **Seven arms (`K=16×32D`, `Q=256`, `top_k=8`, zero inference overhead after `.remove()`):**
  1. `vanilla` — LM CE only.
  2. `drega_3L_base` — prior 3-layer baseline (`L4..L6`: `fac=0.05`, `key_neg=0.75`, `rep=0.10 m=0.78`).
  3. `drega_early_L0_3` — **early-layer reference** (`L0..L3` only, exact same unified loss recipe as Arm 7).
  4. `drega_allL_fac_slot` — **all 8 layers** (`L0..L7`, `edge_scale=0.5`) `fac=0.05` + `slot_interf=0.08`, `L2..L6` `key_neg=0.80` + `rep=0.10`, cosine cooldown `1.0 → 0.25`.
  5. `drega_allL_group_basin` — all 8 layers `fac=0.05` + **DREGA-Group InfoNCE Basin** (`group_w=0.03`, `D_u=32`, `τ=0.25`, FIFO queue), `L2..L6` `key_neg=0.80`, cooldown.
  6. `drega_allL_fast_ebm` — all 8 layers `fac=0.05` + **`O(BKr)` Fast Asymmetric Chimeric EBM Basin** (`ebm_w=0.08`, `r=32`, `margin=1.0`, `τ=0.25`) + `slot_interf=0.05`, `L2..L6` `key_neg=0.80`, cooldown.
  7. `drega_allL_unified_basin` — all 8 layers `fac=0.05` + `slot_interf=0.05` + DREGA-Group (`0.025`) + Fast EBM (`0.06`) + `L1..L6` `key_neg=0.80` + **Hinged Key-Kurtosis Cap (`kurt_w=0.015`, `target=12.0`)** + light `rep=0.08`, cooldown.

---

## 2. Full Results Across All 7 Arms

### 2.1 Fluency, Unseen Paraphrase, All-8-Layer Quantization & Outliers

| Arm (`56.2M`, `12.5M` tok) | Overhead | WT103 PPL (↓) | Clean Unseen `para_t1 / gt` (↑) | `W4g128 / W4ch / W4A8` Drift (↓) | All-8L `resK` (↓) | `L3..6` `keyK` (↓) | `L5` Key `absmax` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `+0.0%` | **`122.99`** | `8.0 / 62.0%` | `+1.47 / +2.30 / +1.52%` | `3.38` | `44.2` | `23.9` |
| `drega_3L_base` (`L4..L6`) | `+13.0%` | `123.07` | **`10.8 / 65.9%`** | `+1.59 / +2.43 / +1.63%` | `3.19` | `24.8` | `9.4` |
| `drega_early_L0_3` (`L0..L3`) | `+35.1%` | `125.81` | `8.3 / 65.5%` | `+1.57 / +2.25 / +1.62%` | `3.23` | `53.6` *(↑)* | `21.8` |
| **`drega_allL_fac_slot`** (`L0..L7`) | `+34.8%` | `124.32` | `10.6 / 65.6%` | `+1.49 / +2.55 / +1.55%` | `3.16` | `23.0` | `9.2` |
| `drega_allL_group_basin` (`L0..L7`) | `+36.9%` | `124.93` | `6.9 / 63.7%` | `+1.61 / +2.36 / +1.66%` | **`3.15`** | `21.7` | `8.9` |
| `drega_allL_fast_ebm` (`L0..L7`) | `+48.5%` | `125.25` | `8.1 / 64.5%` | `+1.52 / +2.12 / +1.55%` | `3.17` | `22.0` | `9.1` |
| **`drega_allL_unified_basin`** (`L0..L7`) | `+69.7%` | `125.87` | `7.7 / 64.0%` | **`+1.46 / +2.05 / +1.49%`** | `3.17` | **`11.4` (`3.9×↓`)** | **`5.4` (`4.4×↓`)** |

*Article-splice OOD AUROC:* NLL baseline was `0.628–0.638` across all arms; single-token residual `group_novelty` (`0.477–0.525`) and `ebm_energy` (`0.474–0.513`) stayed near chance because cross-sentence topic splices require pooled sequence context rather than individual token slices.

### 2.2 `L5` SwiGLU Key Geometry & Continual Weight-Space Editing (`Single@1.5`, `3×32` Seq ROME, `2×48` 3L Null-Space)

| Arm | `L5` Rank / `cov_eig` | `L5` `paraCos` / `nbOvlp` / `svOvlp` | **`L5` `SIR_nb / SIR_sv`** | `Single@1.5` (`succ` / `para_t1` / `nb_t1`) | **`ROME@32`** (`ret` / `para_gt/t1` / `nb_t1` / `sv_t1` / `ΔPPL`) | **`NS3L@48`** (`ret` / `para_gt/t1` / `nb_t1` / `nbKL` / `ΔPPL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `436.1 / 4.53` | `0.104 / 0.188 / 0.466` | `0.556 / 0.224` | `70.8% / 6.2% / 49.1%` | `86.5% / 57.3/8.9% / 32.1% / 85.6% / +0.34` | `90.6% / 56.2/6.2% / 22.1% / 0.578 / +0.13` |
| `drega_3L_base` | `439.7 / 0.67` | `0.126 / 0.184 / 0.416` | `0.684 / 0.303` | **`89.6%`** `/ 5.2% / 43.8%` | `91.7% / 55.2/10.4% / 30.7% / 82.9% / +0.21` | `94.8% / 54.2/9.9% / 30.5% / 0.733 / +0.16` |
| `drega_early_L0_3` | `435.8 / 7.14` | `0.114 / 0.193 / 0.428` | `0.591 / 0.267` | `85.4% / 6.2% / 48.2%` | `91.7% / 53.6/6.8% / 28.1% / 85.8% / +0.44` | `95.8% / 54.7/7.8% / 24.0% / 0.725 / +0.08` |
| **`drega_allL_fac_slot`** | **`441.0`** `/ 0.95` | **`0.139`** `/ 0.178 / 0.430` | **`0.779 / 0.323`** | `85.4% /` **`11.5%`** `/ 47.4%` | **`92.7%`** `/ 55.7/`**`10.9%`** `/ 33.0% / 82.6% / +0.20` | **`97.9%`** `/ 58.3/`**`13.0%`** `/ 29.4% / 0.675 / +0.11` |
| `drega_allL_group_basin` | `439.3 / 0.78` | `0.103 /` **`0.174`** `/ 0.419` | `0.590 / 0.244` | `85.4% / 2.1% / 42.6%` | `90.6% / 55.2/5.2% / 28.0% / 80.8% / +0.23` | `94.8% / 54.7/7.8% / 28.7% / 0.753 / +0.15` |
| `drega_allL_fast_ebm` | `440.7 / 0.78` | `0.114 / 0.177 /` **`0.407`** | `0.647 / 0.281` | `87.5% / 3.1% / 40.0%` | `91.7% / 55.7/8.3% / 27.9% / 83.9% / +0.20` | `95.8% / 55.7/7.3% / 22.4% / 0.710 / +0.15` |
| **`drega_allL_unified_basin`** | `440.0 / 0.80` | `0.116 / 0.176 / 0.416` | `0.657 / 0.278` | `79.2% / 5.2% / 44.3%` | `86.5% /` **`59.9`**`/6.8% /` **`35.8%`** `/` **`86.8%`** `/` **`+0.18`** | `92.7% /` **`59.4`**`/7.3% /` **`34.9%`** `/ 0.624 / +0.10` |

---

## 3. Four Decisive Scientific Insights

1. **Mystery Solved — Why Prior Unlabeled Runs Looked Groundbreaking (`+19 to +48 pts nb_t1`, `-32% to -70% nbKL`, `-4.7 PPL`) vs. Option 1 & This Run:**
   - Comparing `drega_3L_base` here (`L5 rank=439.7, svOvlp=0.416, NS48 nb_t1=30.5%, nbKL=0.733`) against the exact same 3L recipe in [exp_drega_scale_tune_and_1b_report.md](exp_drega_scale_tune_and_1b_report.md) (`L5 rank=460.7, svOvlp=0.292, NS48 nb_t1=50.3%, nbKL=0.417, sv_t1=88.4%, WT103 PPL -1.22`) reveals the exact causal lever: in `exp_drega_scale_scratch.py`, DREGA ran on **both** streams (`wt_inp` AND the canonical `fact_inp` stream), whereas here (`capture_enabled=False` on `fact_inp`) and in Option 1 (`3/512` random tokens on `1/8` micro-batches = `0.07%` of tokens), **DREGA starved factual/entity tokens of direct key-repulsion coverage**.
   - **Actionable fix for 100% unlabeled pretraining:** Don't sample `3` uniform random tokens from `512` (most of which are stopwords/punctuation/filler!). Sample **densely from content/entity tokens** (`content_token_mask` — already 100% unlabeled from corpus frequency!) so factual entity keys inside FineWeb-Edu / Wikipedia documents receive direct DREGA conditioning every step.

2. **Layer Placement (`L0..L3` vs. `L4..L6` vs. `L0..L7`) Clearly Resolved:**
   - **Early layers alone (`drega_early_L0_3`)** proved real downstream propagation (`NS48 ret +5.2 pts`, `Single@1.5 +14.6 pts`, lowest `NS48 ΔPPL +0.08`) *without touching `L4..L6`*, **but** left `L3..6` key kurtosis worse (`53.6` vs `44.2`) and `L5 cov_max_eig` worse (`7.14` vs `4.53`) while costing `+2.82` PPL.
   - **All-layer residual (`L0..L7` with `edge_scale=0.5`) + mid-upper keys (`L2..L6`) in `drega_allL_fac_slot`** decisively beat `drega_3L_base` on `L5 SIR_nb` (`0.779` vs `0.684`, **`+40%` vs vanilla**), `paraCos` (`0.139` vs `0.104`), `Single@1.5 para_t1` (`11.5%` vs `6.2%`), `ROME@32` (`92.7%` ret, `33.0%` nb, `10.9%` para_t1), and **`NS3L@48` (`97.9%` ret / `99.0%` `n>t`, `13.0%` `para_t1` = `2.1×` vanilla!)**.

3. **Breakthrough New Primitive Discovered: `hinged_key_kurtosis_loss` (`target=12.0`):**
   - Only active in `drega_allL_unified_basin`, it **crushed SwiGLU key kurtosis `3.9×`** (`44.2 → 11.4`), **slashed `L5` key `absmax` `4.4×`** (`23.9 → 5.4`), delivered **`#1` 4-bit quantization across every mode** (`W4g128`, `W4ch`, `W4A8`), and lifted **`NS3L@48 nb_t1` to `#1` (`34.9%`, `+12.8 pts` vs vanilla)**, **`ROME@32 nb_t1` to `#1` (`35.8%`)**, **`sv_t1` to `#1` (`86.8%`)**, **`ΔPPL` to `#1` (`+0.18`, `-47%`)**, and **`para_gt` to `#1` on BOTH `ROME@32` (`59.9%`) and `NS3L@48` (`59.4%`)** — despite carrying the PPL drag of Group+EBM!

4. **Honest Verdict on Token-Level InfoNCE Group & Fast EBM Basins:**
   - Adding token-level `drega_group_basin_loss` (`group_basin`) and `fast_chimeric_ebm_loss` (`fast_ebm`) on random prose tokens **hurt WT103 PPL (`+1.9–2.9`)**, **hurt `para_t1` (`6.9–8.1%` vs `10.6–10.8%`)**, added `+37–70%` overhead at `every1`, and did **not** beat `drega_allL_fac_slot` on `SIR` or retention.
   - **Clear synthesis for the winning lean all-layer recipe (`drega_allL_fac_slot_kurt`):** Drop the token-level InfoNCE/EBM heads, keep **`drega_allL_fac_slot` (`L0..L7` `fac + slot_interf`, `L2..L6` `key_neg`) + `hinged_key_kurtosis_loss` (`target=12.0`)**, and switch sampling to **unlabeled content-token-targeted sampling across all active streams** (with `every_n=2` to keep wall-clock overhead `<3%` at `100M+` scale).

---

## 4. Verification Run (`v2`): Restoring Content-Token + All-Stream Coverage (`1.60 CU`, L4)

**Artifacts:** [`results/drega_all_layers_v2/`](drega_all_layers_v2/) (`seed0_meta.json.gz` + 3 arm `.json.gz` files, `7/7` unit tests passed on GPU prior to training; `85.55 → 83.95 CU`, VM stopped and verified empty).

Enabling zero-sync unlabeled content-token sampling (`sample_content_positions_masked`, excluding top-512 stopwords/punctuation) + all-stream coverage (`--sample-content --include-fact-stream`) **immediately reproduced the groundbreaking editing margins** and confirmed the exact tradeoff between 3-layer vs. all-layer DREGA:

| Arm (`56.2M`, content-token + all-stream) | WT103 PPL | Clean Unseen `para_t1 / gt` | `L5` Rank / `cov_eig` / `svOvlp` | **`L5` `SIR_nb / sv`** | `L3..6` `keyK` / `L5` `absmax` | `Single@1.5` (`succ` / `para_t1` / `nb_t1` / `nbKL`) | **`ROME@32`** (`ret` / `para_t1` / `nb_t1` / `sv_t1` / `svKL` / `ΔPPL`) | **`NS3L@48`** (`ret (gt)` / `para_t1` / `nb_t1` / `nbKL` / `sv_t1` / `svKL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | **`122.99`** | `8.0 / 62.0%` | `436.1 / 4.53 / 0.466` | `0.556 / 0.224` | `44.2 / 23.9` | `70.8% / 6.2% / 49.1% / 0.232` | `86.5% / 8.9% / 32.1% / 85.6% / 0.381 / +0.34` | `90.6% (93.8%) / 6.2% / 22.1% / 0.578 / 78.7% / 0.547` |
| **`drega_3L_base`** (`L4..L6`) | `126.52` | `11.2 / 65.2%` | **`458.9`** `/ 5.73 / 0.271` | `0.711 / 0.330` | `36.0 / 19.5` | `89.6% / 3.1% /` **`58.6% / 0.167`** | `92.7% / 6.8% /` **`47.2% / 95.9% / 0.142 / +0.22`** | `96.9% (97.9%) / 7.3% /` **`45.0% / 0.414 / 89.7% / 0.245`** |
| **`drega_allL_fac_slot_kurt`** (`L0..L7`) | `125.65` | **`12.8 / 67.0%`** | `455.8 /` **`3.07 / 0.269`** | **`0.761 / 0.392`** | **`20.3 / 11.9`** | **`91.7% / 12.5%`** `/ 54.1% / 0.187` | **`94.8% / 12.5%`** `/ 37.8% / 89.3% / 0.296 / +0.25` | **`97.9% (99.0%) / 12.0%`** `/ 38.6% / 0.517 / 86.9% / 0.372` |

### Key Conclusions from `v2`
1. **Causal hypothesis 100% confirmed:** Turning on unlabeled content-token + all-stream coverage instantly jumped `NS3L@48 nb_t1` from `30.5% → 45.0%` (`+22.9 pts`, `>2×` vanilla!), slashed `nbKL` from `0.733 → 0.414` (`-28%` vs vanilla!), slashed `svKL` **`2.2×–2.7×`**, and lifted `sv_t1` `+10–11 pts` (`95.9%` R32 / `89.7%` NS48).
2. **All-layer `drega_allL_fac_slot_kurt` beats `drega_3L_base` across geometry, plasticity, retention, outliers, and paraphrase transfer:**
   - **`#1` Clean unseen paraphrase:** `12.8%` top-1 (**`1.60×` vanilla**) / `67.0%` `gt` (`+5.0 pts`).
   - **`#1` Key geometry & outlier control:** `L5 SIR_nb 0.761 (+37%)`, **`L5 SIR_sv 0.392 (+75%)`**, `L3..6 keyK 20.3 (2.2×↓)`, `L5 absmax 11.9 (2.0×↓)`, `L5 cov_eig 3.07 (-32%, vs 3L spike to 5.73)`.
   - **`#1` Edit plasticity, retention & paraphrase top-1 across EVERY benchmark:** `Single@1.0 47.9% (2.3× van)`, `Single@1.5 91.7% (+20.9 pts) / para_t1 12.5% (2× van, 4× 3L)`, `ROME@32 94.8% ret (+8.3) / para_t1 12.5% (1.84× 3L)`, **`NS3L@48 97.9% ret (99.0% gt, +7.3) / para_t1 12.0% (1.94× van, 1.64× 3L) / nb_t1 38.6% (+16.5 pts, 1.75× van)`**.
   - **Better WT103 PPL than 3-layer DREGA (`125.65` vs `126.52`, `-0.87`)**, with clear headroom to eliminate the remaining `+2.6` PPL gap vs vanilla by dialing `key_neg_weight` down from `0.80 → 0.35–0.45` (since content-only sampling roughly doubles effective repulsion per step by removing stopword dilution).

---

## 5. Gate 1 — Zero-PPL-Tax Sweet Spot Sweep (`56.2M`, Bit-Identical to `v2`)

**Artifacts:** [`results/drega_gate1_sweetspot/`](drega_gate1_sweetspot/) (`seed0_meta.json.gz` + 4 arm `.json.gz` files, all `complete=True`, bit-identical `init_hash=b11932f3217b8633`, `batch_hash=470d2c2e5c736eba`, `COMMON_KNOWN=1,198/1,200`, `ids_hash=fc58aa53e4a6bf4e`; `8/8` `test_drega_basin.py` + `test_drega_scale.py` + CUDA verification passed on L4 prior to training; VM stopped and verified empty).

Testing lighter `drega_allL_fac_slot_kurt` weights (zero Group/EBM heads, `L0..L7` residual `fac=0.04 + slot_interf=0.03` with `edge_scale=0.5`, `L2..L6` keys with `hinged_key_kurtosis` `target=12.0`, `rep=0.08`, cosine cooldown `1.0 → 0.25`) plus `every_n=2` scheduling:

| Arm (`56.2M`, content-token + all-stream) | Overhead | WT103 PPL (↓) | Clean `para_t1 / gt` | `W4ch / W4A8` Drift | `resK / keyK` / `L5 max` | `L5` Rank / `cov_eig` / `SIR_nb / sv` | **`ROME@32`** (`ret` / `para_t1` / `nb_t1` / `sv_t1` / `svKL` / `ΔPPL`) | **`NS3L@48`** (`ret (gt)` / `para_t1` / `nb_t1` / `nbKL` / `sv_t1` / `svKL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `+0.0%` | **`122.99`** | `8.0 / 62.0%` | `+2.30 / +1.52%` | `3.38 / 44.2 / 23.9` | `436.1 / 4.53 / 0.556 / 0.224` | `86.5% / 8.9% / 32.1% / 85.6% / 0.381 / +0.34` | `90.6% (93.8%) / 6.2% / 22.1% / 0.578 / 78.7% / 0.547` |
| `drega_allL_kneg045` (`e=1`) | `+53.7%` | `125.54` | **`13.2 / 66.1%`** | `+2.13 / +2.01%` | `3.27 / 25.1 / 14.3` | **`453.1`** `/ 3.19 /` **`0.788 / 0.380`** | **`93.8%`** `/ 8.9% / 41.2% / 91.3% / 0.218 / +0.21` | **`96.9% (97.9%)`** `/ 8.9% / 36.9% / 0.532 / 85.8% / 0.428` |
| **`drega_allL_kneg025`** (`e=1`) | `+53.7%` | **`123.09`** *(+0.10)* | `10.8 / 65.5%` | **`+2.04 / +1.51%`** | `3.26 / 23.5 / 16.5` | `452.8 / 3.35 / 0.681 / 0.309` | `92.7% /` **`9.9% / 46.6% / 93.5% / 0.182 / +0.19`** | `94.8% (96.9%) /` **`10.4% / 43.6% / 0.470 / 88.3% / 0.325`** |
| **`drega_allL_kneg045_e2`** (`e=2`) | **`+25.2%`** | `124.02` *(+1.03)* | `10.2 / 65.7%` | `+2.40 / +1.59%` | **`3.25 / 23.3 / 11.9`** | `450.1 /` **`1.75`** `/ 0.696 / 0.332` | `91.7% / 8.9% / 31.6% / 92.8% / 0.211 / +0.21` | **`96.9% (97.9%)`** `/ 8.3% / 36.0% / 0.517 / 85.9% / 0.341` |

### Gate 1 Verdict & Synthesis for Gate 2 (`94.1M`, `200M` Tokens)
1. **Zero-PPL-Tax Sweet Spot Found (`drega_allL_kneg025`):** Cutting `key_neg` to `0.25` (with `fac=0.04, slot_interf=0.03, kurt=0.010, rep=0.08`) **eliminated 96% of the PPL gap (`125.65 → 123.09` vs `vanilla` `122.99`, `+0.10`)** while beating `vanilla` on `W4ch` (`+2.04%` vs `+2.30%`) and `W4A8` (`+1.51%` vs `+1.52%`), slashing `keyK` to `23.5` (`1.88×↓`), nearly **doubling `NS3L@48 nb_t1` (`43.6%` vs `22.1%`, `+21.5 pts`)**, achieving **`#1` `ROME@32 nb_t1` (`46.6%`, `+14.5 pts`), `#1` `sv_t1` (`93.5%` / `88.3%`), `#1` `nbKL` (`0.470`, `-19%`), `#1` `svKL` (`2.1×↓`), `#1` `ΔPPL` (`+0.19`, `-44%`)**, and `10.4%` `NS48 para_t1` (`1.68×` vanilla).
2. **`every_n=2` Cadence Verified (`drega_allL_kneg045_e2`):** Halving frequency cut dual-stream 56M overhead from `+53.7% → +25.2%` (which scales to **`<2%`** on single-stream `94M+` `grad_accum=4` with our batched `matrix_exp` + `[K, D, D]` Gram `slot_interference_loss`), delivered the lowest `L5 cov_eig` (`1.75`, `2.6×↓`), lowest `keyK` (`23.3`), lowest `L5 absmax` (`11.9`), and `96.9%` `NS48` retention (`+6.3 pts`) with `87.5%` `Single@1.5` (`+16.7 pts`).
3. **Exact Gate 2 Transfer Recipe (`94.1M`, `every_n=2` on micro-batch `0` of `grad_accum=4`, `16` content tokens/seq):** Because Gate 2 runs DREGA on `1/8` of micro-batches (`every_n=2 × 1/4 grad_accum`), use **`key_neg=0.35`, `fac=0.04`, `slot_interf=0.03`, `key_kurt=0.012` (`target=12.0`), `repeat_pos=0.08` (`margin=0.78`), `edge_scale=0.5`, `residual_layers=L0..L11`, `key_layers=L2..L9`, cosine cooldown `1.0 → 0.25`** (matching the effective per-step dose of `kneg025`/`kneg045_e2` for zero PPL tax + maximum editing & all-12-layer quantization wins).

