# DARE: Modular, Robust Parametric Knowledge Representations for Continual Learning

**DARE (Decorrelated Associative Relational Energy)** is a representation-geometry framework designed to structure neural network parameters into **modular, robust knowledge representations** that unlock true **continual learning**:

1. **Continual Weight-Space Editing (WSE):** Updating and adding facts directly in model weights across hundreds to thousands of sequential edits without catastrophic forgetting, collateral leakage, or fluency drift.
2. **Atomic Knowledge Transfer:** Organizing internal manifolds (residual streams and SwiGLU MLP keys) into clean, low-interference coordinates so learned memories — and ultimately coupled circuits — can be aligned and transplanted across models without retraining.

All training-time DARE hooks are removed after training, leaving a **100% standard Transformer checkpoint (`Qwen2` / `Llama`) with zero inference or edit-time overhead**.

- **Preprint (source of truth):** [`preprint/drega_continual_editing_preprint.html`](preprint/drega_continual_editing_preprint.html) ([read online](https://seanpedersen.github.io/drega-knowledge-representation/))
- **8B SOTA Complementarity (AlphaEdit & ENCORE, 3 seeds):** [`results/exp_llama3_8b_alphaedit_sota_report.md`](results/exp_llama3_8b_alphaedit_sota_report.md)
- **100% Unlabeled From-Scratch Scale-Native Study (`WikiText-103`):** [`results/exp_dare_scale_scratch_report.md`](results/exp_dare_scale_scratch_report.md)
- **94M FineWeb-Edu From-Scratch Pilot (`200M` tokens, `+1.28%` overhead):** [`results/exp_fineweb_scratch_pilot_report.md`](results/exp_fineweb_scratch_pilot_report.md)
- **All-Layer DARE, Early-Layer Control & Energy/Group Basin Study (`56.2M`):** [`results/exp_dare_all_layers_basin_report.md`](results/exp_dare_all_layers_basin_report.md)
- **Full Research Summary:** [`results/DARE_intermediate_summary.md`](results/DARE_intermediate_summary.md)

## Repository Structure

- `src/kr/losses.py` — Vectorized DARE / factorization / energy objectives.
- `src/kr/dare_scale.py` — Lean, zero-EBM, 100% unlabeled scale-native DARE (`DAREScaleAdapter`, same-document repeat alignment, and `SDR-SwiGLU`).
- `src/kr/dare_basin.py` — All-layer zero-sync DARE adapter (`DAREBasinAdapter`), content-token sampler, hinged SwiGLU key-kurtosis outlier cap, DARE-Group InfoNCE basin, and $O(BKr)$ factorized chimeric EBM.
- `src/kr/qwen_dare.py` — General-text `DirectKeyDAREAdapter`, FIFO `FeatureQueue`, and hard-collision SwiGLU key repulsion.
- `src/kr/nullspace_edit.py` & `src/kr/alphaedit_solver.py` — Multi-layer null-space projection and exact Woodbury closed-form AlphaEdit / ENCORE solvers.
- `experiments/` — Reproducible training and evaluation runners (`exp_dare_scale_scratch.py`, `exp_llama3_8b_alphaedit.py`, etc.).
- `tests/` — Unit tests covering loss exactness, zero-leakage splits, Woodbury solver accuracy, and sync-free GPU helpers.

---

## Addendum: Efficient Zero-Sync GPU Implementation

The core DARE math adds `<2%` FLOPs, so naive implementations are bottlenecked by **CPU↔GPU pipeline synchronizations** (`.item()`, `.any()`, `.nonzero()`, and CPU index loops) rather than compute. Our implementation eliminates these stalls on the hot training path:

1. **Single-GEMM Cross-Slot Decorrelation (`src/kr/losses.py`):** `scale_free_factorization_loss` replaces the 4D `einsum("bid,bje->ijde")` with one contiguous `[K·D, K·D]` cuBLAS GEMM (`flat.T @ flat`) minus `K` small `[D, D]` diagonal `bmm` blocks — mathematically identical (`<1e-5`), with zero 4D tensor allocation.
2. **Sync-Free FIFO Queues (`src/kr/qwen_dare.py`):** `FeatureQueue` mirrors `count` and `ptr` as plain Python `int`s (restored in `_load_from_state_dict`), avoiding GPU→CPU `.item()` syncs on `valid()` and `enqueue()`.
3. **Sync-Free Cross-Document Top-`k` Mining (`src/kr/qwen_dare.py`):** When `queue_n >= top_k` (every step after warmup), `cross_doc_key_interference` bypasses `.any()` and `.min().item()` checks directly into `topk(..., sorted=False)`.
4. **GPU-Native & Static-Shape Samplers (`src/kr/qwen_dare.py`, `src/kr/dare_scale.py`):** `sample_content_positions_fast` samples interior positions purely on GPU (no Python loops or host→device transfers), and `find_same_doc_repeat_pairs_static` uses fixed-shape per-row `topk` with random tie-breaking instead of `.nonzero()`.
5. **Lazy Diagnostics (`src/kr/dare_scale.py`):** `DAREScaleAdapter.compute_loss(..., collect_stats=False)` skips all `.detach().item()` transfers on non-logging steps.
