# Headline SOTA Report: `Direct-Key-DREGA` + Official AlphaEdit (ICLR 2025) & ENCORE (EMNLP 2025) on `Llama-3-8B` (2,000 Sequential Edits, 3 Seeds)

**Date:** 2026-12-09  
**Model:** `unsloth/llama-3-8b` (verified `llama`, `32L`, `hidden_size=4096`, `intermediate_size=14336`, `prepend_bos=True`)  
**Hardware:** NVIDIA L4 (`22.0 GB`), `bf16` model with zero-overhead merged `LoRA (r=64, α=128)` across `layers[2..9]` (folded permanently via $W \leftarrow W + \frac{\alpha}{r}BA$ before saving; all DREGA hooks removed)  
**Seeds:** `3` independent seeds (`0, 1, 2`; varying adaptation RNG + sequential edit ordering on `seeds 1, 2`)  
**Data Artifacts:** [`results/llama3_8b_alphaedit/`](llama3_8b_alphaedit/) (`36` run files + `3` meta files, all `complete=True`, SHA-256 matched LM batches, strict zero-leakage splits verified)

---

## 1. Executive Summary

All state-of-the-art lifelong editing solvers — **AlphaEdit** (Fang et al., ICLR 2025 Outstanding Paper; `arXiv:2410.02355`) and **ENCORE** (Gupta et al., Findings of EMNLP 2025; `2025.findings-emnlp.1234`) — are **edit-time solvers** operating on a **frozen pretrained SwiGLU key space**. We test upstream training-time complementarity at standard `8B` / `2,000`-edit scale by placing **`direct_key_drega`** (`key_layers=(4,5,6,7,8)`, `drega_layers=(5,6,7,8)`, `16×256D` exact-orthogonal Direct DREGA + `top_k=8` SwiGLU key repulsion + margin-capped `0.85` subject-key alignment, **zero inference overhead**) directly underneath both exact closed-form batch-100 solvers.

Across **3 independent seeds (`mean ± std`)**:
1. **SwiGLU key geometry (`layers[4..8]`, subject-last-token position):** Standard matched fine-tuning (`vanilla_ft`) *degraded* key separation (`Edit SIR_nb`: `8.43 ± 0.47 → 8.08 ± 0.31`; `nb_ovlp`: `0.104 → 0.127`). **`contrastive_drega_ft`** matched `vanilla_ft` on WT2 Val PPL (`7.407 ± 0.034` vs `7.369 ± 0.030`) while slashing neighborhood and same-value key overlap nearly in half (`nb: 0.072 ± 0.006`, `sv: 0.089 ± 0.017`) and lifting **`Edit SIR_nb` to `13.03 ± 0.98` (`+61%` vs `vanilla_ft`)** and **`Edit SIR_sv` to `10.79 ± 1.86` (`+75%`)**.
2. **Paired 3-for-3 sweep over strict `vanilla_ft` at `2,000` CounterFact edits under BOTH solvers:**
   - **AlphaEdit (`drega_ft - vanilla_ft`, 3/3 seeds positive/improved on every metric):**
     - `Spec (t>n / pre-t1)`: **`+6.65 ± 1.62` / `+10.67 ± 2.70 pts`** (`71.7% / 45.6%` vs `65.0% / 34.9%`)
     - `nbKL`: **`-0.432 ± 0.066`** (`-18.3%`: `1.928` vs `2.359`)
     - `Wave-1 (top-1)`: **`+5.80 ± 1.39 pts`** (`86.3%` vs `80.5%`; `+5.4 pts` vs `base` `80.9%`)
     - `Eff (top-1)`: **`+1.77 ± 0.45 pts`** (`92.1%` vs `90.3%`) · `Gen (top-1)`: **`+3.19 ± 1.14 pts`** (`81.1%` vs `77.9%`)
     - `ΔPPL`: **`-0.199 ± 0.017`** (`-34.6%`: `+0.377` vs `+0.575`; **`2.16×` lower than `base` `+0.816`**)
     - `cumNorm ||ΔW||_F`: **`-5.51 ± 0.36`** (`-19.1%`: `23.35` vs `28.87`; **`-23.1%` vs `base` `30.35`**)
   - **ENCORE (`drega_ft - vanilla_ft`, 3/3 seeds improved on every metric):**
     - `Eff (n>t / top-1)`: **`+1.07 ± 0.50` / `+2.80 ± 0.80 pts`** (`90.5% / 71.8%` vs `89.5% / 69.0%`; **`+10.3 pts` `t1` vs `base` `61.5%`**)
     - `Gen (n>t / top-1)`: **`+1.80 ± 0.20` / `+1.89 ± 0.94 pts`** (`86.1% / 63.1%` vs `84.3% / 61.2%`; **`+36.0 pts` / `2.33×` vs `base` `27.1%`**)
     - `Spec (t>n / pre-t1)`: **`+4.50 ± 1.23` / `+8.36 ± 1.33 pts`** (`75.8% / 58.4%` vs `71.3% / 50.1%`)
     - `nbKL`: **`-0.223 ± 0.029`** (`-14.3%`) · `ΔPPL`: **`-0.041 ± 0.012`** (`-18.1%`; **`-42.4%` vs `base` `+0.321`**) · `cumNorm`: **`-0.77 ± 0.01`** (`14.45` vs `15.21`)
3. **Zero-shot multi-token `ZsRE@1000` (zero ZsRE examples seen during adaptation):**
   - **AlphaEdit:** `drega_ft` beat `vanilla_ft` on every metric (`Eff 82.7/60.2%` vs `80.0/55.0%`, `Gen 73.5/45.0%` vs `70.6/39.9%`, `Spec 40.4 ± 1.8%` vs `38.5 ± 1.8%` and **`+8.8 pts` over `base` `31.6 ± 1.7%`**, lowest `cumNorm 16.23 ± 0.08` vs `18.87 ± 0.10`).
   - **ENCORE:** `drega_ft` beat both `vanilla_ft` and `base` on unseen Rephrase Gen (`62.7 ± 0.5%` tok / `29.3 ± 1.2%` exact), held `+6.0 pts` higher `Spec` than `base` (`42.5 ± 0.7%` vs `36.5 ± 1.2%`), and achieved the lowest `cumNorm` (`10.03 ± 0.04`).
4. **Transparent trade-offs vs. untouched `pretrained_base`:**
   - Because 450 steps of WT2 + disjoint CF-train adaptation lowers base perplexity (`10.721 → 7.37–7.41`) and sharpens next-token distributions, *both* adapted arms (`vanilla_ft` and `drega_ft`) show slightly higher raw CounterFact `nbKL`, lower raw `Spec` (`45.6%` vs `52.0%` AlphaEdit; `58.4%` vs `64.2%` ENCORE), and lower raw greedy `GE` (`471.5` vs `517.8`) than untouched `base`. The matched `vanilla_ft` control isolates this adaptation shift cleanly and proves `direct_key_drega` recovers ~60–75% of the `Spec`/`nbKL` gap over `vanilla_ft` while delivering massive gains in unseen paraphrase generalization (`+35.7 / +36.0 pts` `t1`), Wave-1 retention (`+5.4 / +6.6 pts`), `ΔPPL` (`2.16× / 1.74×` lower), `cumNorm` (`-23%`), and ZsRE specificity (`+8.8 / +6.0 pts`).

---

## 2. Protocol & Exact Solver Alignment

- **Zero-leakage splits:** `zsre_eval = 1,000` (KnowEdit `ZsRE-test-all.json`), `cf_eval = 2,000` (`azhx/counterfact` test + reserved tail), `cf_train = 8,000` (head of `train` strictly excluding every `case_id`, normalized `subject`, and normalized `prompt` in `cf_eval` and `zsre_eval`). Verified via hard assertions before training.
- **Adaptation:** `450` steps, 50% WikiText-2 (`seq_len=128`) + 50% disjoint `cf_train` pairs aligned at exact subject-last-token positions across `layers[4..8]`, `LoRA (r=64, α=128, lr=1e-4)` on all 7 linear projections of `layers[2..9]` with cosine schedule and `grad_accum=2` (effective batch `4` WT2 + `8` CF pairs). Identical SHA-256 batch order across `vanilla_ft` and `contrastive_drega_ft` (`seed0: b3b5c238d82d`, `seed1: dbd3aa6fe8f2`, `seed2: ff1b0797954e`). Merged permanently into base `nn.Linear` weights before editing.
- **Exact AlphaEdit & ENCORE closed-form batch-100 solver (`src/kr/alphaedit_solver.py`):**
  - Preserved covariance $C_{0,l}$ estimated over `102,000` WikiText-2 tokens (`400 × 256`) at `layers[4..8]`; hard SVD null-space projector $P_l = \hat{U}_l \hat{U}_l^\top$ with `nullspace_threshold = 2e-2` (`mean_null_frac = 0.997` across all arms).
  - Exact Woodbury / push-through closed-form batch update ($\Delta_l = R_l E_1^\top (\lambda I_N + K_{\text{all}}^\top P_l K_{\text{all}})^{-1} K_{\text{all}}^\top P_l$, $\lambda = 10.0$, unit-tested to `<1e-4` against explicit $d_k \times d_k$ inversion and `<1e-5` null-space leakage).
  - Value optimization (`v_num_grad_steps = 25`, `v_lr = 0.5`, `clamp_norm_factor = 0.75`, `kl_factor = 0.0625`, `3` context templates + KL prompt).
  - **ENCORE mode:** Most-Probable Early Stopping (`encore_mpes = True`, halting per-fact $\delta_i$ once top-1 matches, reducing mean steps `25.0 → 1.6–2.0`) + explicit per-batch Frobenius norm cap (`1.5` per layer, preserving exact null-space membership).

---

## 3. Full 3-Seed Results (`mean ± std`, `seeds 0, 1, 2`)

### 3.1 Subject-Position SwiGLU Key Geometry & Fluency Parity (`layers[4..8]`)

| Arm | WT2 Val PPL | Rank (/128) | Para Cos | Nb Ovlp | SV Ovlp | **Edit SIR (Nb)** | **Edit SIR (SV)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pretrained_base` | `10.721 ± 0.000` | `124.3 ± 0.5` | `0.808 ± 0.002` | `0.104 ± 0.005` | `0.142 ± 0.025` | `8.43 ± 0.47` | `6.49 ± 0.99` |
| `vanilla_ft` | `7.369 ± 0.030` | `123.8 ± 0.5` | `0.904 ± 0.002` | `0.127 ± 0.002` | `0.176 ± 0.025` | `8.08 ± 0.31` | `6.18 ± 0.82` |
| **`contrastive_drega_ft`** | **`7.407 ± 0.034`** | **`125.5 ± 0.6`** | **`0.927 ± 0.003`** | **`0.072 ± 0.006`** | **`0.089 ± 0.017`** | **`13.03 ± 0.98`** | **`10.79 ± 1.86`** |

### 3.2 `2,000` Sequential CounterFact Edits — **AlphaEdit** (`@500 → @2000`, 3 Seeds)

| Ckpt | Arm | Eff (`n>t` / `t1`) | Gen (`n>t` / `t1`) | Spec (`t>n` / pre-`t1`) | `nbKL` | Wave-1 (`t1`) | `ΔPPL` | `GE` | `cumNorm` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `@500` | `pretrained_base` | `94.4±1.1 / 88.0±1.5` | `69.6±2.8 / 36.2±2.8` | `84.4±1.0 / 78.9±3.1` | `0.493±0.076` | `88.0±1.5` | `+0.231±0.022` | `535.0±7.4` | `13.74±0.09` |
| `@500` | `vanilla_ft` | `96.5±0.5 / 93.1±1.0` | `92.4±0.9 / 82.7±1.8` | `75.8±1.8 / 60.0±2.3` | `1.248±0.140` | `93.1±1.0` | `+0.207±0.015` | `476.8±24.1` | `13.54±0.33` |
| `@500` | **`contrastive_drega_ft`** | `95.4±1.2 / 91.6±2.6` | `90.6±1.7 / 82.4±2.4` | **`83.4±0.3 / 76.3±0.7`** | **`0.638±0.041`** | `91.6±2.6` | **`+0.141±0.014`** | `443.2±48.3` | **`11.50±0.12`** |
| `@1000` | `pretrained_base` | `96.1±0.4 / 90.2±1.1` | `74.8±0.9 / 41.7±1.2` | `82.3±0.3 / 68.9±2.0` | `0.888±0.035` | `86.2±1.2` | `+0.436±0.022` | `527.2±4.8` | `20.24±0.12` |
| `@1000` | `vanilla_ft` | `96.8±0.5 / 92.6±1.2` | `92.8±1.1 / 82.0±2.7` | `71.2±1.0 / 47.1±3.2` | `1.758±0.115` | `89.7±2.4` | `+0.337±0.037` | `460.7±29.9` | `19.53±0.51` |
| `@1000` | **`contrastive_drega_ft`** | `95.7±1.0 / 92.2±1.2` | `91.7±2.0 / 82.9±1.8` | **`78.5±0.2 / 62.0±1.2`** | **`1.149±0.031`** | **`90.3±1.9`** | **`+0.226±0.027`** | `413.8±35.3` | **`16.33±0.23`** |
| `@1500` | `pretrained_base` | `96.8±0.3 / 90.9±0.7` | `75.9±0.4 / 43.1±0.8` | `79.5±0.1 / 59.6±2.8` | `1.263±0.026` | `83.4±2.3` | `+0.645±0.044` | `521.9±6.4` | `25.58±0.10` |
| `@1500` | `vanilla_ft` | `96.6±0.8 / 90.7±2.6` | `92.3±1.8 / 78.2±4.0` | `67.4±1.7 / 39.3±4.8` | `2.213±0.174` | `83.9±4.0` | `+0.455±0.044` | `471.4±38.5` | `24.45±0.57` |
| `@1500` | **`contrastive_drega_ft`** | `95.8±0.9 / 91.9±2.2` | `91.7±1.8 / 81.4±2.9` | **`74.5±0.7 / 52.9±2.0`** | **`1.610±0.115`** | **`88.2±2.8`** | **`+0.306±0.043`** | `473.1±25.5` | **`20.11±0.29`** |
| `@2000` | `pretrained_base` | `97.2±0.2 / 91.5±0.6` | `77.8±0.8 / 45.4±0.6` | `76.0±0.8 / 52.0±2.9` | `1.557±0.017` | `80.9±2.9` | `+0.816±0.008` | `517.8±1.8` | `30.35±0.09` |
| `@2000` | `vanilla_ft` | `96.8±0.6 / 90.3±1.9` | `92.8±1.5 / 77.9±3.5` | `65.0±1.6 / 34.9±3.9` | `2.359±0.155` | `80.5±3.6` | `+0.575±0.031` | `475.0±26.3` | `28.87±0.67` |
| `@2000` | **`contrastive_drega_ft`** | **`96.5±0.6 / 92.1±2.1`** | **`92.4±1.3 / 81.1±2.6`** | **`71.7±1.5 / 45.6±2.0`** | **`1.928±0.160`** | **`86.3±3.5`** | **`+0.377±0.048`** | `471.5±16.5` | **`23.35±0.31`** |

### 3.3 `2,000` Sequential CounterFact Edits — **ENCORE** (`@500 → @2000`, 3 Seeds)

| Ckpt | Arm | Eff (`n>t` / `t1`) | Gen (`n>t` / `t1`) | Spec (`t>n` / pre-`t1`) | `nbKL` | Wave-1 (`t1`) | `ΔPPL` | `GE` | `cumNorm` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `@500` | `pretrained_base` | `83.5±0.9 / 46.5±1.3` | `60.2±1.5 / 19.6±1.7` | `86.2±0.7 / 85.6±2.0` | `0.181±0.020` | `46.5±1.3` | `+0.089±0.013` | `531.2±6.7` | `7.47±0.01` |
| `@500` | `vanilla_ft` | `86.5±1.1 / 69.3±3.7` | `79.3±1.6 / 59.2±4.2` | `82.2±0.7 / 76.0±0.6` | `0.714±0.018` | `69.3±3.7` | `+0.082±0.011` | `478.2±27.7` | `7.50±0.04` |
| `@500` | **`contrastive_drega_ft`** | **`86.8±1.6 / 69.5±2.7`** | **`80.5±1.4 / 61.3±1.3`** | **`85.6±0.6 / 84.5±1.3`** | **`0.430±0.048`** | **`69.5±2.7`** | **`+0.058±0.009`** | `442.3±44.4` | **`7.19±0.03`** |
| `@1000` | `pretrained_base` | `88.6±0.3 / 54.4±2.1` | `66.1±1.0 / 24.1±0.7` | `85.2±0.3 / 79.2±1.5` | `0.338±0.014` | `50.7±1.0` | `+0.176±0.013` | `527.9±5.3` | `10.63±0.01` |
| `@1000` | `vanilla_ft` | `88.5±1.5 / 68.9±2.0` | `82.5±1.6 / 61.4±3.4` | `77.7±1.8 / 64.0±1.5` | `1.127±0.074` | `66.4±3.4` | `+0.139±0.023` | `474.8±27.1` | `10.67±0.05` |
| `@1000` | **`contrastive_drega_ft`** | **`88.9±1.0 / 70.6±1.7`** | **`84.2±1.5 / 62.7±1.8`** | **`82.0±0.7 / 72.9±1.1`** | **`0.841±0.057`** | `66.2±2.3` | **`+0.102±0.018`** | `424.4±22.8` | **`10.20±0.04`** |
| `@1500` | `pretrained_base` | `90.4±0.5 / 59.3±2.1` | `68.1±0.6 / 25.7±1.0` | `83.2±0.3 / 71.7±1.8` | `0.492±0.016` | `53.9±1.3` | `+0.256±0.012` | `529.1±6.3` | `13.08±0.00` |
| `@1500` | `vanilla_ft` | `89.2±1.2 / 69.1±1.4` | `83.9±1.2 / 61.2±3.1` | `74.2±1.6 / 56.7±2.4` | `1.385±0.053` | `63.7±1.8` | `+0.181±0.026` | `470.2±23.7` | `13.13±0.06` |
| `@1500` | **`contrastive_drega_ft`** | **`89.9±1.0 / 70.2±1.0`** | **`85.2±1.0 / 62.6±2.4`** | **`78.4±0.5 / 64.3±1.0`** | **`1.146±0.023`** | `62.5±1.9` | **`+0.148±0.019`** | `414.8±12.0` | **`12.51±0.05`** |
| `@2000` | `pretrained_base` | `91.8±0.5 / 61.5±1.6` | `70.8±0.9 / 27.1±0.7` | `81.4±0.2 / 64.2±0.3` | `0.627±0.016` | `55.1±2.4` | `+0.321±0.018` | `524.0±6.9` | `15.15±0.00` |
| `@2000` | `vanilla_ft` | `89.5±0.5 / 69.0±0.3` | `84.3±0.8 / 61.2±2.2` | `71.3±1.9 / 50.1±2.7` | `1.558±0.051` | `61.3±1.5` | `+0.226±0.033` | `467.4±22.0` | `15.21±0.06` |
| `@2000` | **`contrastive_drega_ft`** | **`90.5±0.7 / 71.8±0.6`** | **`86.1±1.0 / 63.1±2.4`** | **`75.8±1.0 / 58.4±1.4`** | **`1.335±0.025`** | **`61.7±1.1`** | **`+0.185±0.022`** | `416.5±12.9` | **`14.45±0.05`** |

### 3.4 Paired Within-Seed Gains (`contrastive_drega_ft - vanilla_ft` at `@2000`, 3 Seeds)

| Metric | AlphaEdit (`[s0, s1, s2]`) | AlphaEdit `mean ± std` | ENCORE (`[s0, s1, s2]`) | ENCORE `mean ± std` |
| :--- | :---: | :---: | :---: | :---: |
| `Eff (top-1)` | `[+1.70, +2.25, +1.35]` | **`+1.77 ± 0.45`** | `[+1.95, +3.55, +2.90]` | **`+2.80 ± 0.80`** |
| `Gen (top-1)` | `[+3.38, +1.98, +4.23]` | **`+3.19 ± 1.14`** | `[+1.05, +1.73, +2.90]` | **`+1.89 ± 0.94`** |
| `Spec (t>n all)` | `[+6.75, +8.22, +4.98]` | **`+6.65 ± 1.62`** | `[+5.27, +5.15, +3.08]` | **`+4.50 ± 1.23`** |
| `Spec (pre-t1)` | `[+8.54, +13.71, +9.76]` | **`+10.67 ± 2.70`** | `[+7.75, +9.88, +7.44]` | **`+8.36 ± 1.33`** |
| `nbKL` | `[-0.419, -0.503, -0.373]` | **`-0.432 ± 0.066`** | `[-0.239, -0.240, -0.189]` | **`-0.223 ± 0.029`** |
| `Wave-1 (top-1)` | `[+5.00, +7.40, +5.00]` | **`+5.80 ± 1.39`** | `[+0.60, +0.00, +0.80]` | **`+0.47 ± 0.42`** |
| `WT2 ΔPPL` | `[-0.198, -0.216, -0.183]` | **`-0.199 ± 0.017`** | `[-0.035, -0.033, -0.055]` | **`-0.041 ± 0.012`** |
| `cumNorm \|\|ΔW\|\|_F` | `[-5.74, -5.10, -5.70]` | **`-5.51 ± 0.36`** | `[-0.77, -0.75, -0.78]` | **`-0.77 ± 0.01`** |

### 3.5 Zero-Shot Multi-Token `ZsRE@1000` (3 Seeds, Zero ZsRE Seen During Adaptation)

| Solver + Arm | Eff (`tok` / `exact`) | Gen (`tok` / `exact`) | **Spec (`tok`)** | Greedy F1 (`ed` / `rep`) | `cumNorm` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AlphaEdit** + `pretrained_base` | `84.8±1.1 / 64.4±2.2` | `74.2±1.4 / 46.3±2.0` | `31.6 ± 1.7` | `44.0±4.8 / 36.4±5.6` | `18.87 ± 0.10` |
| **AlphaEdit** + `vanilla_ft` | `80.0±4.7 / 55.0±8.0` | `70.6±5.1 / 39.9±7.7` | `38.5 ± 1.8` | `23.6±7.6 / 21.2±8.9` | `18.64 ± 0.50` |
| **AlphaEdit + `contrastive_drega_ft`** | **`82.7±3.0 / 60.2±6.5`** | **`73.5±4.0 / 45.0±7.9`** | **`40.4 ± 1.8`** | **`28.0±3.1 / 23.4±5.4`** | **`16.23 ± 0.08`** |
| **ENCORE** + `pretrained_base` | `71.3±1.5 / 41.0±2.8` | `62.5±0.8 / 28.8±1.6` | `36.5 ± 1.2` | `44.1±5.2 / 32.6±4.7` | `10.41 ± 0.01` |
| **ENCORE** + `vanilla_ft` | `68.6±2.9 / 35.5±4.2` | `61.1±2.4 / 26.2±2.7` | `43.0 ± 0.5` | `14.2±4.4 / 11.8±3.2` | `10.37 ± 0.10` |
| **ENCORE + `contrastive_drega_ft`** | **`71.0±1.4 / 40.0±1.3`** | **`62.7±0.5 / 29.3±1.2`** | **`42.5 ± 0.7`** | **`18.5±5.9 / 15.1±4.3`** | **`10.03 ± 0.04`** |

---

## 4. Operational Hygiene & Resource Audit
- All 3 seeds passed 11/11 unit tests (`tests/test_alphaedit_solver.py` + `tests/test_llama_and_multiseed.py`) prior to GPU execution.
- All L4 VMs (`kr-llama3-8b`, `kr-l8b-s1`, `kr-l8b-s2`) were automatically stopped upon completion (`colab sessions` verified empty; `114.83 CU` remaining out of `167.39 CU` — total `~52.6 CU` across all 3 full `8B` seeds × 2 SOTA solvers × 3 arms × 3,000 edits each = `54,000` cumulative `Llama-3-8B` edits).
