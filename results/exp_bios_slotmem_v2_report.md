# BioS v2 On-Path Slot Memory, DREGA Attribution & Wider-UFO Report

Completed two-seed paired evaluation (`results/slotmem_v2/`, 7 arms, 64 common-known facts/seed = **128 paired edits per arm/target**) plus the wider-bottleneck UFO validation (`results/ufo_wider/`, 5 arms, 64 paired edits). Every Colab session was stopped after compact artifact collection; checkpoints were discarded.

## 1. Pre-run bug audit (why the first v2 run in `results/slotmem/` failed)

The prior v2 prototype failed its `0.85` quality gate (`onpath_dense: 0.09`, `onpath_top1: 0.0925`). Code audit uncovered seven defects, all repaired and regression-tested before running `results/slotmem_v2/`:

1. **Causal future-token leakage (root cause of 9% collapse):** `SlotMemoryReadout` attended non-causally over the entire non-pad training sequence, reading the ground-truth answer at `colon + 1` and injecting it back into `colon`. At eval time prefixes stop at `Answer :`, collapsing accuracy to chance.
2. **Shared rank-32 bottleneck + biography gradient starvation:** Funneling all 16 slots through one shared `32 -> 512` linear layer capped rank below 32 (violating our `D >= 64` `K`-sweep finding), while injecting only at `Answer :` starved biographies of memory gradients and required an asymmetric `memory_answer_loss`.
   - **Architectural fix (`src/kr/slot_routing.py`):** Replaced `blocks[-1].mlp` with a strictly token-wise **`SlotMemoryFFN`** (`K = 16`, wide `D = 64`, per-slot `GELU` + `up_w[k]`, fused gate contraction). Strictly causal by construction, trains on all biography and QA tokens under the identical primary LM objective, and preserves bit-for-bit single-slot edit isolation at `blocks.3.mlp.up_w.<slot>` (verified by `test_memory_is_strictly_causal_and_matches_eval_prefix` and `test_keyed_slot_edit_only_touches_the_routed_slot`, 25/25 pytest passing + GPU smoke `causal_non_leakage: True`).
3. **Bio vs. QA load-balance dilution:** Balanced routing on both all valid tokens and QA readout tokens (`0.5/0.5`), lifting QA slot usage from `4/16` template buckets to `16/16` evenly populated slots.
4. **Software-emulated `bfloat16` on T4:** Gated `bf16` on compute capability `>= 8` and wired `GradScaler` for `fp16` (~3× T4 speedup).
5. **1D broadcast init bug in `direct_fixed`:** Fixed `torch.randn(8)` → `torch.randn(8, 8)`.
6. **Attribution confound & unused parameters:** Dropped `memory_ebm` on `*_nodrega` controls and kept identical `routing_balance_loss` on both DREGA and `*_nodrega` arms so attribution isolates DREGA's geometric losses (`fac + EBM + interference`) rather than load-balancing hygiene.
7. **Collector mismatch & late quality gate:** Dynamic arm discovery in `collect_bios_ufo_v2.py` and pre-edit `--min-accuracy 0.85` gate in `exp_bios_ufo_v2.py`.

## 2. Two-seed clean accuracy & readout geometry (all 800 test facts/seed)

| Arm | Canonical Acc (s0 / s1) | Held-out Acc (s0 / s1) | Known Both (s0 / s1) | Eff. Rank (s0 / s1) | Overlap (s0 / s1) | Slots | Paraphrase Route Agree |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 96.62% / 96.38% | 96.38% / 96.25% | 764 / 759 | 245.7 / 248.0 | 0.092 / 0.092 | — | — |
| `side_drega` | 97.50% / 98.12% | 96.88% / 97.88% | 770 / 777 | 245.9 / 204.9 | 0.093 / 0.117 | — | — |
| **`direct_fixed`** | **98.38% / 97.38%** | **97.75% / 95.75%** | **780 / 758** | **312.7 / 296.5** | **0.066 / 0.071** | — | — |
| `onpath_dense` | 97.88% / 97.75% | 97.50% / 97.50% | 776 / 777 | 314.2 / 314.7 | 0.384 / 0.362 | 16 / 16 | 50.6% / 49.6% |
| `onpath_dense_nodrega` | 97.12% / 98.00% | 96.75% / 96.88% | 766 / 773 | 202.8 / 214.0 | 0.291 / 0.286 | 16 / 16 | 58.4% / 59.2% |
| **`onpath_top1`** | **97.50% / 96.50%** | **96.25% / 96.50%** | **767 / 765** | **389.0 / 392.7** | **0.044 / 0.043** | **16 / 16** | **49.5% / 53.1%** |
| `onpath_top1_nodrega` | 95.88% / 97.75% | 95.88% / 96.88% | 757 / 769 | 356.0 / 349.1 | 0.046 / 0.046 | 16 / 16 | 43.6% / 47.9% |

## 3. Two-seed weight-space editing & locality (N = 128 paired edits)

Shared target: `blocks.2.mlp.2.weight` (`512×2048`, exact v1 caps `0.1–1.0`, step `0.2`).
Slot target: `blocks.3.mlp.up_w.<slot>` (`512×64`, calibrated caps `1.0–8.0`, step `0.5` to match the `√(2048/64) ≈ 5.7×` smaller input activation norm).

### Matched-success comparison (primary verdict table)

| Arm : Target | Cap | Success (s0+s1) | S&H (Paraphrase) | Old-Value Preserved (`\|succ`) | Old-Value KL | Same-Entity (`\|succ`) |
|---|---:|---:|---:|---:|---:|---:|
| `vanilla:shared` | 0.7 | 53/128 (29+24) | 45 | 93.7% (296/316) | 0.129 | 98.6% |
| `vanilla:shared` | 1.0 | 112/128 (58+54) | 103 | 85.3% (570/668) | 0.343 | 99.3% |
| `side_drega:shared` | 0.7 | 79/128 (40+39) | 43 | 74.8% (350/468) | 0.747 | 99.7% |
| `side_drega:shared` | 1.0 | 125/128 (63+62) | 101 | 70.2% (541/771) | 1.305 | 99.8% |
| **`direct_fixed:shared`** | **0.7** | **113/128 (56+57)** | **100** | **92.3% (639/692)** | **0.179** | **100.0%** |
| `direct_fixed:shared` | 1.0 | 127/128 (63+64) | 124 | 79.8% (633/793) | 0.569 | 99.6% |
| `onpath_dense:shared` | 1.0 | 126/128 (63+63) | 125 | 67.5% (527/781) | 0.800 | 100.0% |
| `onpath_dense:slot` | 8.0 | 0/128 (0+0) | 0 | n/a | 0.000 | n/a |
| `onpath_dense_nodrega:slot` | 8.0 | 59/128 (32+27) | 44 | 50.3% (174/346) | 1.677 | 99.6% |
| `onpath_top1_nodrega:slot` | 5.0 | 67/128 (34+33) | 25 | 95.8% (392/409) | 0.084 | 99.6% |
| `onpath_top1_nodrega:slot` | 8.0 | 114/128 (57+57) | 49 | 95.2% (658/691) | 0.099 | 99.8% |
| **`onpath_top1:slot` (DREGA)** | **8.0** | **78/128 (35+43)** | **30** | **98.1% (455/464)** | **0.046** | **100.0%** |

## 4. Adjudication of pre-registered predictions (`exp_bios_ufo_analysis.md` §7 & §7.1)

1. **Keyed top-1 addressing drives high locality — CONFIRMED.** `onpath_top1_nodrega:slot` jumps old-value preservation from `85.3%` (`vanilla:shared`) and `50.3%` (`onpath_dense_nodrega:slot`) to **`95.2–95.8%`** (`ovKL = 0.084–0.099`). Dense softmax slot edits fail (`50.3%` or `0/128`), confirming hard sparse routing is mandatory.
2. **DREGA attribution on top of top-1 addressing — CONFIRMED (§7.1 Prediction #3, narrower win).** Comparing identical `SlotMemoryFFN` + load-balanced architectures (`onpath_top1` vs `onpath_top1_nodrega`), DREGA consistently raises effective rank (`389–393` vs `349–356`), lowers overlap (`0.043–0.044` vs `0.046`), raises paraphrase route agreement (`+5.6 pts`, `51.3%` vs `45.8%`), and cuts collateral old-value KL nearly in half at matched success (`98.1%` / KL `0.046` vs `95.8%` / KL `0.084`), while trading lower per-cap plasticity (`78` vs `114` at cap `8`).
3. **Paraphrase transfer of slot edits is bounded by route stability — CONFIRMED (§7 Prediction #3).** `onpath_top1:slot` transfers `30/78` (`38.5%`) and `onpath_top1_nodrega:slot` transfers `49/114` (`43.0%`) to the held-out question phrasing, matching their `~46–53%` canonical-vs-alternate route agreement.
4. **Repaired `direct_fixed` — EXCEEDED PREDICTION.** Not only did partition-then-mix readout DREGA at `λ = 0.05` completely recover held-out accuracy (`96.75%` mean vs v1's `0.72–0.81` collapse, beating vanilla `96.32%`), it **dominated `vanilla:shared` at matched `~112/128` (`88%`) edit success** (`92.3%` vs `85.3%` old-value preservation = **+7.0 pts**, KL `0.179` vs `0.343` = **1.9× lower**, `100.0%` same-entity preservation, `100/128` paraphrase transfer) while raising readout effective rank `+23%` (`304.6` vs `246.9`) and cutting per-fact overlap `-26%` (`0.0685` vs `0.092`).
5. **Off-path `side_drega` — NEGATIVE REPLICATED.** Consistently leakier than vanilla (`70.2%` vs `85.3%` at cap `1.0`, KL `1.305` vs `0.343`).

## 5. Wider-bottleneck UFO validation (`results/ufo_wider/`, Seed 0, N = 64)

To verify v1's UFO failure was not solely due to copying a 2-d modular-arithmetic bottleneck at weight `1.0`, we tested selective intercomponent UFO at bottlenecks `16, 32, 64` with 10× lighter weight `0.1`:

| Arm | Can Acc | Held-out Acc | Eff. Rank | Overlap | Cap `0.5` Succ / OldVal | Cap `0.7` Succ / OldVal | Cap `0.7` ovKL | Cap `1.0` Succ / OldVal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 97.25% | 95.88% | 243.7 | 0.0904 | 6/64 (97.1%) | 26/64 (94.0%) | 0.155 | 59/64 (84.2%) |
| `ufo_b2_w1` | 95.38% | 94.75% | 240.7 | 0.1145 | 64/64 (0.0%) | 64/64 (0.0%) | 20.451 | 64/64 (0.0%) |
| `ufo_b16_w01` | 96.62% | 95.75% | 272.8 | 0.0967 | 63/64 (0.3%) | 64/64 (0.0%) | 11.932 | 64/64 (0.0%) |
| `ufo_b32_w01` | 97.00% | 95.38% | 279.6 | 0.0928 | 28/64 (44.0%) | 52/64 (17.3%) | 3.802 | 63/64 (3.5%) |
| `ufo_b64_w01` | 95.25% | 93.75% | 258.2 | 0.1252 | 64/64 (0.0%) | 64/64 (0.0%) | 21.223 | 64/64 (0.0%) |

**Verdict on UFO:** Even with 16–32× wider bottlenecks (`16, 32, 64`) and 10× lighter weight (`0.1`), **every UFO arm** degraded clean/held-out accuracy, increased per-fact overlap over vanilla (`0.093–0.125` vs `0.090`), and suffered catastrophic old-value collapse (`0.0%–17.3%` preservation at cap `0.7`, `ovKL = 3.8–21.2`). By contrast, `direct_fixed` achieved higher edit success (`56.5/64`) with **`92.3%` preservation (`+75 pts` over best UFO, `21×` lower KL)**. Compression onto a shared autoencoder manifold is structurally opposed to non-interfering factual storage.

## 6. Next directions to improve DREGA further

1. **Upgrade `direct_fixed` → `direct_drega_v2`:** Add explicit readout `slot_interference_loss` and orthogonal parameterization of `direct_mix` (`matrix_exp(A - A.T)`), and evaluate under **ROME-style rank-one edits (`rank_one=True`)** and **sequential multi-fact edits** (10–20 consecutive edits without reset).
2. **Fix paraphrase routing in `onpath_top1`:** Route on an entity/subject representation or add a mild routing-consistency regularizer across paraphrases so `onpath_top1:slot`'s `98.1%` locality pairs with `>85%` paraphrase transfer.
3. **Scale `direct_fixed` to a real LLM:** Test lightweight direct readout-level DREGA during fine-tuning/LoRA adaptation on a pretrained model (e.g., `Qwen2.5-0.5B`) with standard factual editing benchmarks (CounterFact / ZsRE).
