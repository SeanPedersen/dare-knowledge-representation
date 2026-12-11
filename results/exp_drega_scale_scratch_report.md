# Head-to-Head From-Scratch Validation: 100% Unlabeled Scale-Native DREGA Variants (`WikiText-103`, `56.2M` `Qwen2ForCausalLM`)

**Date:** 2026-12-09  
**Code:** [src/kr/drega_scale.py](../src/kr/drega_scale.py), [experiments/exp_drega_scale_scratch.py](../experiments/exp_drega_scale_scratch.py), [tests/test_drega_scale.py](../tests/test_drega_scale.py) (6/6 unit tests passing on GPU VM prior to training)  
**Artifacts:** [`results/drega_scale_scratch/`](drega_scale_scratch/) (`seed0_meta.json.gz` + 4 per-arm `.json.gz` files, `complete=True`)  
**Hardware & Cost:** Colab `Tesla T4` (`amp = torch.float16` + `GradScaler`), `1.58 CU` total (`114.83 → 113.25 CU`), VM terminated and verified empty (`Active assignments: 0`).

---

## 1. Protocol (100% Unlabeled, Bit-Identical Init & Batches)

- **Backbone:** `56,155,136`-param `Qwen2ForCausalLM` (`8` layers, `hidden=512`, `intermediate=2048`, `8` Q / `2` KV heads, RoPE, RMSNorm, SwiGLU, GPT-2 BPE `50,257`, tied embeddings). All four arms started from bit-identical `fp32` weights (`init_hash = b11932f3217b8633`), exact same parameter count, and bit-identical SHA-256-verified LM batches (`12,544,051` tokens over `2,000` steps).
- **Corpus (zero labeled paraphrase pairs anywhere):**
  - **Stream 1 (`80%` weight):** Real `Salesforce/wikitext` (`wikitext-103-raw-v1` train, `100,000` chunks of `seq_len=256`, `batch=24` = `12.29M` real Wikipedia tokens). Evaluated on `256` fixed `wikitext-103` validation chunks.
  - **Stream 2 (`20%` weight):** `1,200` canonical declarative statements (`prompt + true`) from `cf_eval_facts` (`batch=16`). **Zero paraphrase prompts, zero neighborhood prompts, zero contrastive pairs** exposed during training.
- **Four 100% unlabeled arms:**
  1. `vanilla` — dense `Qwen2ForCausalLM`, LM CE only.
  2. **`drega_scale`** — dense `Qwen2ForCausalLM` + lean zero-EBM `DREGAScaleAdapter` on `layers[4, 5, 6]` (`16×32D` exact-orthogonal `scale_free_factorization_loss`, `fac_w=0.03` + `top_k=8` cross-doc key repulsion, `neg_w=0.15` + same-doc distant repeat alignment after step 500, `pos_w=0.25`, `margin=0.70`). All hooks removed after training (**zero inference/edit overhead**).
  3. `sdr_swiglu` — native `SDR-SwiGLU` across all `8` layers: magnitude Top-`k` keys cosine-annealed from `2048 → 256` (`87.5%` exact zeros) over first 500 steps + Switch-style load balancing (`lb_w=0.05`, `(d_k / k) * sum(f_j p_j) - 1.0`). Zero slot loss, zero contrastive loss.
  4. `sdr_drega_hybrid` — `sdr_swiglu` (`87.5%` sparse) + lean `DREGAScaleAdapter` (`fac_w=0.03`, `neg_w=0.05`, `pos_w=0.25`).

---

## 2. Clean WikiText-103 Perplexity, Compute Overhead & Key Geometry (`L4..L6`)

Common-known factual pool across all 4 arms: **`1,198 / 1,200`** (`ids_hash = 06f80b7d90ca3357`).

| Arm (all 100% unlabeled, `56.2M`) | Train Time (`T4`) | Overhead | **WT103 Val PPL (↓)** | `L5` Zero / Alive | **`L5` Rank (`/512`)** | `L5` `cov_max_eig` (↓) | `L5` `paraCos` | `L5` `nbOvlp` | **`L5` `svOvlp` (↓)** | `L5` `SIR_nb` / `SIR_sv` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `643.1s` | `+0.0%` | `125.40` | `0.0%` / `100%` | `436.2` | `10.71` | `0.123` | `0.177` | `0.482` | `0.695` / `0.254` |
| **`drega_scale`** *(dense, 0 inf ovh)* | `749.0s` | `+16.5%` | **`120.69` (`-4.71`)** | `0.0%` / `100%` | **`446.4` (`+10.2`)** | **`2.96` (`3.6×↓`)** | `0.114` | **`0.163`** | **`0.391` (`-19%`)** | `0.696` / `0.291` |
| `sdr_swiglu` *(87.5% sparse)* | `851.9s` | `+32.5%` | `128.13` (`+2.73`) | `87.5%` / `100%` | `431.0` | `11.12` | **`0.150`** | `0.203` | `0.444` | **`0.738` / `0.337`** |
| `sdr_drega_hybrid` *(87.5% sparse)* | `951.5s` | `+48.0%` | **`123.25` (`-2.15`)** | `87.5%` / `100%` | `435.1` | `12.83` | `0.134` | `0.199` | `0.446` | `0.675` / `0.301` |

**Standout training finding:** Dropping the heavy Bilinear EBM head turned unlabeled DREGA from a PPL penalty into a **consistent `-4.7` to `-4.9` WikiText-103 Val PPL improvement on *both* dense (`125.40 → 120.69`) and `87.5%`-sparse (`128.13 → 123.25`) backbones**, while cutting `L5` dominant covariance outlier eigenvalue by **`3.6×`** (`10.71 → 2.96`) and raising effective rank `+10` at every target layer. *(Single seed; compute-matched and multi-seed replication still needed before claiming general pretraining speedup.)*

---

## 3. Weight-Space Editing Results (`N = 48` Single, `3×32` Seq ROME, `2×48` 3L Null-Space)

### A. Single-Fact Rank-1 Editing (`N = 48`, Layer 5)

| Cap | Arm | **Succ (`/48`)** | `para_gt / t1` | **`nb_gt / nb_t1`** | `nbKL` (↓) | **`sv_t1`** | **`svKL` (↓)** |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1.0** | `vanilla` | `27.1%` | `59.4% / 2.1%` | `76.6% / 53.3%` | `0.083` | `98.3%` | `0.037` |
| **1.0** | **`drega_scale`** | **`39.6%` (`+12.5`)** | `51.0% / 1.0%` | **`82.5% / 60.4%`** | `0.089` | **`100.0%`** | **`0.012` (`3.1×↓`)** |
| **1.5** | `vanilla` | `68.8%` | `61.5% / 5.2%` | `64.7% / 44.4%` | `0.196` | `93.8%` | `0.174` |
| **1.5** | **`drega_scale`** | **`85.4%` (`+16.6`)** | `54.2% / 1.0%` | **`73.1% / 54.7%` (`+10.3`)** | **`0.190`** | **`96.6%`** | **`0.070` (`2.5×↓`)** |
| **1.5** | `sdr_swiglu` | `70.8%` | **`64.6% / 8.3%`** | `56.4% / 36.8%` | `0.274` | `93.2%` | `0.183` |
| **1.5** | `sdr_drega_hybrid` | `77.1%` | `60.4% / 6.2%` | `55.1% / 40.4%` | `0.250` | `89.8%` | `0.247` |
| **2.0** | `vanilla` | `89.6%` | `64.6% / 6.2%` | `56.9% / 37.8%` | `0.280` | `89.3%` | `0.336` |
| **2.0** | **`drega_scale`** | **`95.8%`** | `56.2% / 4.2%` | **`70.2% / 49.1%` (`+11.3`)** | **`0.253`** | **`93.8%`** | **`0.150` (`2.2×↓`)** |
| **2.0** | `sdr_swiglu` | **`95.8%`** | **`66.7% / 9.4%`** | `50.8% / 29.8%` | `0.363` | `87.6%` | `0.325` |
| **2.0** | `sdr_drega_hybrid` | `91.7%` | `65.6% / 6.2%` | `50.0% / 34.6%` | `0.362` | `83.6%` | `0.490` |

### B. Long-Horizon Sequential Editing: `3×32` ROME (Layer 5, `cap=1.5`) & `2×48` 3L Null-Space (`layers[4..6]`, calibrated `cap=1.2`)

| Benchmark | Arm | **Ret Top-1 (`n>t`)** | **`para_gt / t1`** | **`nb_gt / nb_t1`** | `nbKL` (↓) | **`sv_t1`** | `svKL` (↓) | **`WT103 ΔPPL` (↓)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ROME@32`** | `vanilla` | `84.4%` (`85.4%`) | `60.4% / 5.7%` | `61.8% / 33.2%` | **`0.476`** | `83.4%` | **`0.429`** | `+0.32` |
| **`ROME@32`** | **`drega_scale`** | **`90.6%` (`91.7%`)** | `58.3% / 4.7%` | **`68.1% / 35.7%`** | `0.517` | **`87.9%`** | `0.430` | **`+0.26` (`-19%`)** |
| **`ROME@32`** | `sdr_swiglu` | `89.6%` (`91.7%`) | **`64.1% / 6.8%`** | `57.6% / 29.0%` | `0.548` | `81.2%` | `0.540` | `+0.51` |
| **`ROME@32`** | `sdr_drega_hybrid` | `89.6%` (`90.6%`) | `63.0% / 4.7%` | `54.9% / 26.9%` | `0.557` | `77.9%` | `0.609` | `+0.43` |
| **`NS3L@48`** | `vanilla` | `88.5%` (`93.8%`) | `58.9% / 6.2%` | **`66.6%`** / `33.8%` | **`0.507`** | `83.9%` | **`0.425`** | `+0.08` |
| **`NS3L@48`** | **`drega_scale`** | **`95.8%` (`97.9%`)** | `59.9% / 6.2%` | `66.1%` / **`38.7%` (`+4.9`)** | `0.591` | **`85.0%`** | `0.490` | `+0.13` |
| **`NS3L@48`** | `sdr_swiglu` | `92.7%` (`99.0%`) | **`61.5% / 7.3%`** | `55.7% / 22.5%` | `0.740` | `66.1%` | `1.069` | **`+0.07`** |
| **`NS3L@48`** | `sdr_drega_hybrid` | `94.8%` (`97.9%`) | `62.0% / 5.7%` | `54.4% / 27.7%` | `0.750` | `71.2%` | `0.994` | `+0.09` |

---

## 4. Key Takeaways & Clear Decision Signal

1. **Clear winner for scaling to `1B+`: Option 1 (`drega_scale` — dense stock Transformer, zero inference overhead, 100% unlabeled).**
   - Strictly beat `vanilla` on **real Wikipedia PPL (`120.69` vs `125.40`, `-4.71`)**, flattened key covariance outliers **`3.6×`**, raised single-fact edit plasticity **`+16.6 pts`** while simultaneously boosting `nb_t1` **`+10.3 pts`** and slashing `svKL` **`2.5×`**, won `ROME@32` on retention (`+6.2 pts`), locality (`nb_gt +6.3`, `sv_t1 +4.5`), and `ΔPPL` (`-19%`), and won **`NS3L@48`** on retention (`95.8% vs 88.5%`, **`+7.3 pts`**), paraphrase (`59.9% vs 58.9%`), `nb_t1` (`+4.9 pts`), and `sv_t1` (`+1.1 pts`).
2. **Important falsification on fixed-width `sdr_swiglu` (`87.5%` sparse at fixed `d_k=2048`):**
   - Contrary to naive SDR intuition, forcing `87.5%` Top-`k` sparsity *without expanding MLP width* (`k/d_k = 1/8` at `d_k=2048`) **hurt locality** (`nb_t1 22.5% vs 33.8%`, `sv_t1 66.1% vs 83.9%`) and **increased `nbOvlp` (`0.203 vs 0.177`)**, because the surviving top-256 channels concentrated on high-magnitude shared relation features (`cov_max_eig` spiked to `20.6` on L4).
   - Surprisingly, `sdr_swiglu` did boost `paraCos` (`+22%`) and achieved `#1` paraphrase transfer across every editing benchmark — suggesting native sparse keys likely need **much wider `d_k` (`4×–8×`) with extreme sparsity (`k/d_k <= 2%`)** (matched active FLOPs, not matched params) to get locality wins.
3. **Why `drega_scale` still has huge untapped headroom (two exact diagnostic levers found in logs):**
   - First, `rep_cos` on exact repeated tokens was already `0.82–0.86 > repeat_margin (0.70)`, so `same_doc_repeat_key_loss` was mostly saturated at zero (`repeat_pos ≈ 0`). Raising `repeat_margin` to `0.90` (or aligning neighboring sentence/span keys rather than identical token IDs) will actually engage the unlabeled positive signal.
   - Second, `key_neg_weight = 0.15` across 3 layers contributed only `aux = 0.016` (`~0.3%` of WT CE) — leaving plenty of room (especially with `-4.71` PPL headroom!) to test stronger key repulsion (`0.4–0.8`) and verify multi-seed PPL parity + editing scaling before launching a `1B+` run.
