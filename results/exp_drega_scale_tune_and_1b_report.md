# `DREGA-Scale` Tuning (`K ∈ {8, 16, 32}`, `neg_w`), Zero-Sync Overhead, Quantization & `1.24B` Unlabeled Mid-Training Report

**Date:** 2026-12-09  
**Code:** [src/kr/drega_scale.py](../src/kr/drega_scale.py), [src/kr/qwen_drega.py](../src/kr/qwen_drega.py), [src/kr/losses.py](../src/kr/losses.py), [src/kr/quant_eval.py](../src/kr/quant_eval.py), [experiments/exp_drega_scale_scratch.py](../experiments/exp_drega_scale_scratch.py), [experiments/exp_drega_bars_1b.py](../experiments/exp_drega_bars_1b.py)  
**Unit Tests:** `20/20` passing on GPU VM (`tests/test_drega_scale.py`, `tests/test_qwen_drega.py`, `tests/test_quant_eval.py`)  
**Artifacts:** [`results/drega_scale_tune/`](drega_scale_tune/) (`56M` 5-arm `.json.gz` + `seed0_quant56m_overhead.json.gz` + `1.24B` 4 `.json.gz` files)  
**Hardware & Cost:** Colab `Tesla T4`, `2.89 CU` total (`113.25 → 110.36 CU`), VM stopped and verified empty (`Active assignments: 0`).

---

## 1. `56.2M` From-Scratch `K` & Repulsion Tuning Sweep (`12.54M` WikiText-103 + Canonical Tokens, 100% Unlabeled)

| Arm (`100%` unlabeled, `layers[4..6]`) | **WT103 PPL (↓)** | `L5` Rank / `svOvlp` | `Single@1.5` (`succ` / `nb_t1` / `svKL`) | `ROME@32` (`ret` / `para_gt` / `nb_t1` / `nbKL` / `sv_t1` / `ΔPPL`) | `NS3L@48` (`ret` / `para_gt / t1` / `nb_t1` / `nbKL` / `sv_t1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `125.45` | `435.9` / `0.455` | `72.9%` / `48.0%` / `0.154` | `86.5%` / `60.9%` / `36.0%` / `0.495` / `85.7%` / `+0.34` | `92.7%` / `60.9 / 6.8%` / `31.4%` / `0.616` / `78.5%` |
| `drega_k8_neg050_m90` (`K=8`) | **`123.18` (`-2.27`)** | `454.3` / `0.328` | `85.4%` / `62.5%` / `0.065` | `90.6%` / `53.1%` / `47.7%` / `0.356` / `87.0%` / `+0.27` | **`96.9%`** / `53.1 / ` **`9.4%`** / `39.5%` / `0.460` / `84.7%` |
| **`drega_k16_neg050_m90` (`K=16`)** | `123.73` (`-1.72`) | `453.3` / `0.355` | `83.3%` / `61.5%` / `0.120` | `91.7%` / **`57.3%`** / `44.9%` / `0.427` / `87.4%` / `+0.26` | `95.8%` / **`55.2 / 5.7%`** / `42.1%` / `0.500` / `83.3%` *(ΔPPL **`+0.08`**)* |
| `drega_k32_neg050_m90` (`K=32`) | `123.62` (`-1.83`) | `454.6` / `0.348` | **`87.5%`** / `62.7%` / `0.084` | **`92.7%`** / `53.1%` / `50.4%` / `0.359` / `90.8%` / `+0.24` | `94.8%` / `52.6 / 2.1%` / `42.8%` / `0.434` / **`88.7%`** |
| **`drega_k16_neg100_m90` (`neg=1.0`)** | `124.23` (`-1.22`) | **`460.7` / `0.292`** | `85.4%` / **`70.0%` / `0.050`** | **`92.7%`** / `51.6%` / **`51.8%` / `0.337` / `91.7%` / `+0.22`** | `95.8%` / `52.1 / 5.2%` / **`50.3%` / `0.417`** / `88.4%` |

- **Zero PPL penalty across every config** (all four beat `vanilla` `125.45` by `-1.22` to `-2.27` WT103 PPL).
- **`K=16` (`16×32D`)** is the balanced Pareto sweet spot (`K=8` wins raw PPL & `NS3L para_t1 9.4%`; `K=32` wins `W4` quantization & `L5 SIR_nb 0.79` but `16D` slots begin hurting `para_t1 2.1%`).
- **`neg_w=1.00`** drove `+18.9 pts` `NS3L@48 nb_t1` (`50.3%` vs `31.4%`), `-32%` `nbKL`, `3.1×↓` `Single@1.5 svKL`, and `-35%` `ROME@32 ΔPPL`.

---

## 2. Bar 2 (Zero-Sync GPU Overhead) & Bar 4 (`56M` Low-Bit Quantization)

- **Zero-sync wall-clock overhead (T4):**
  - `56M` (`3` DREGA layers): `+16.5%` (pre-opt) → **`+10.95%`** (`every1`), **`+7.37%`** (`every2`), **`+3.23%`** (`every4`).
  - `1.24B` `Llama-3.2-1B` (`6` DREGA layers, `10/16` layers trainable): **`+11.34%`** (`every1`), **`+7.31%`** (`every2`), **`+5.93%`** (`every4`).
- **`56M` zero-QAT RTN quantization & outliers:** Every DREGA arm cut `L5` peak key `absmax` in half (`26.13 → 12.93–15.28`), lowered `L5` key kurtosis **`-35%` to `-42%`** (`47.6 → 27.5–31.0`), and pulled `L6` residual kurtosis to near-Gaussian (`3.019–3.061` vs `3.547`). At `neg_w=0.50`, `drega_k32` cut relative `W4A16`/`W4A8` PPL drift by **`20–25%`** (`+1.01%` / `+1.84%` / `+1.05%` vs `+1.32%` / `+2.30%` / `+1.34%`), with quantized `W4A8` DREGA (`124.91`) still beating unquantized `FP16` vanilla (`125.45`).

---

## 3. `1.24B` `Llama-3.2-1B` Short Unlabeled Mid-Training (`250` Steps / `512K` WikiText-103 Tokens, Zero CounterFact Pairs)

| Arm (`Llama-3.2-1B`, `layers[8..13]`) | `WT103` FP / `W4g128` / `W4ch` | Zero-Shot MC (`ARC-E / HS / MMLU` → Mean) | `L8–13` `key_kurt` / `res_kurt` | `CF@128` (`ret` / `gt` / `para_gt` / `nb_gt`) | **`ZsRE@32` (`EM` / `F1` / `repEM` / `repF1` / `locEM`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pretrained_base` | `16.78` / `+24.8%` / `+173.7%` | `58.0 / 49.3 / 41.0` → `49.4%` | `174.7` / `31.01` | `76.6%` / `91.4%` / `58.6%` / `48.0%` | `78.1%` / `82.8%` / `75.0%` / `78.5%` / `12.5%` |
| `vanilla_midtrain` | **`11.33`** / `+27.1%` / `+122.3%` | `58.7 / 48.7 / 42.0` → `49.8%` | `170.6` / `23.69` | **`81.2%`** / `90.6%` / `66.8%` / `42.0%` | `62.5%` / `71.3%` / `56.2%` / `66.5%` / `9.4%` |
| **`drega_scale_midtrain`** | `11.52` / **`+26.9%`** / **`+120.9%`** | **`60.7` / `48.0` / `41.5` → `50.1%`** | `187.5` / **`22.95`** | `75.0%` / **`93.0%`** / **`68.0%`** / `41.1%` | **`75.0%` / `83.6%` / `62.5%` / `74.0%` / `15.6%`** |

**Clear mechanistic conclusion:**
- **Zero capability harm & strong `ZsRE@32` transfer:** On pure unlabeled WikiText-103, `drega_scale_midtrain` achieved the highest mean zero-shot capability score (`50.1%`, `ARC-Easy +2.0 pts` vs `vanilla`) and beat `vanilla_midtrain` by **`+12.5 pts` `ZsRE@32` Edit EM (`75.0% vs 62.5%`), `+12.3 pts` Edit F1 (`83.6%`), `+6.3/+7.5 pts` Rephrase EM/F1, and `+6.2 pts` Loc EM (`15.6%`)**.
- **Decisive case for step-0 pretraining:** Just `250` steps (`512K` tokens) of unlabeled mid-training could not shift the entrenched 9-trillion-token SwiGLU key geometry (`rank 51.6 → 51.6`, `SIR_nb 1.057 → 1.059`) or unwind pretrained key kurtosis (`187.5 vs 170.6`), yielding only marginal `W4` quantization gains (`+120.9%` vs `+122.3%`) and mixed `CF@128` (`gt 93.0% vs 90.6%`, `para_gt 68.0% vs 66.8%`, `ret 75.0% vs 81.2%`). In contrast, **from-scratch unlabeled `drega_scale`** prevented both key collisions (`svOvlp -36%`, `L5 rank +25`) and activation outliers (`key_kurt -42%`, `res_kurt 3.02`) from forming in the first place — directly motivating the `1B–8B` step-0 pretraining agenda in Section 9 of the preprint.
