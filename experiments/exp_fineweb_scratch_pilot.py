"""Option 1 From-Scratch Pretraining Pilot: 100% Unlabeled Zero-Sync DREGA-Scale on Real Data.

Trains strictly paired ~94M-parameter Qwen2ForCausalLM models from step 0 on 200M tokens
of 100% unlabeled natural text (70% FineWeb-Edu + 30% WikiText-103; zero CounterFact or
ZsRE prompts/paraphrases exposed during pretraining):

1. ``vanilla``      Dense Qwen2ForCausalLM (LM CE only).
2. ``drega_bal``     Zero-sync DREGAScaleAdapter on layers[3..6] (K=16, fac=0.05, neg=0.30,
                    repeat_pos=0.50, repeat_margin=0.90, every_n=2).
3. ``drega_strong``  Zero-sync DREGAScaleAdapter on layers[3..6] (K=16, fac=0.08, neg=1.00,
                    repeat_pos=0.10, repeat_margin=0.78, every_n=2).
4. ``drega_allL_kneg035``  Gate 2: all-12-layer DREGABasinAdapter (Gate 1 zero-PPL-tax recipe;
                    residual L0..L11 fac+slot_interf, hinged-kurtosis + repulsion keys L2..L9,
                    16 masked content tokens/seq, ramp + cosine cooldown, every_n=2).

All auxiliary hooks are removed after pretraining (100% stock HuggingFace checkpoint, zero
inference or edit-time overhead). Evaluates every arm identically on:
- Held-out FineWeb-Edu, WikiText-103, and WikiText-2 perplexity
- Zero-shot multiple-choice benchmarks (ARC-Easy, HellaSwag, MMLU)
- Zero-QAT RTN quantization (W8A8, W4A16-g128, W4A16-perch, W4A8-g128) & all-layer outlier kurtosis
- Subject-position SwiGLU key geometry (Rank, Para Cos, Nb/SV Overlap, Edit SIR)
- Exact subject-position AlphaEdit (5x100 = 500 CF edits) & ENCORE (5x100 = 500 CF edits) at the
  Option 1 cap plus a calibrated ENCORE run (``cf_encore_cal``)
- Zero-shot multi-token ZsRE (5x100 = 500 edits under AlphaEdit)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from kr.alphaedit_solver import (  # noqa: E402
    AlphaEditConfig,
    AlphaEditSolver,
    build_alphaedit_projectors,
    evaluate_counterfact_checkpoint,
    evaluate_zsre_checkpoint,
    load_alphaedit_counterfact_splits,
    load_alphaedit_zsre_eval,
    measure_subject_key_geometry,
    precompute_cf_neighborhood_baseline,
    precompute_zsre_locality_targets,
)
from kr.drega_basin import (  # noqa: E402
    BasinArmConfig,
    DREGABasinAdapter,
    aux_ramp_cooldown,
    sample_content_positions_masked,
)
from kr.drega_scale import (  # noqa: E402
    DREGAScaleAdapter,
    build_content_token_mask,
    find_same_doc_repeat_pairs_static,
)
from kr.quant_eval import (  # noqa: E402
    evaluate_quantization_suite,
    load_standard_mc_suite,
    score_mc_examples,
)
from kr.qwen_drega import sample_content_positions_fast  # noqa: E402
from kr.qwen_scratch import (  # noqa: E402
    amp_dtype_safe,
    atomic_json_gz,
    evaluate_wikitext_ppl_safe,
    lr_with_warmup_cosine,
)

PILOT_NUM_LAYERS = 12
PILOT_HIDDEN_SIZE = 640
PILOT_INTERMEDIATE_SIZE = 2048
PILOT_NUM_HEADS = 10
PILOT_NUM_KV_HEADS = 5
PILOT_TARGET_LAYERS: tuple[int, ...] = (3, 4, 5, 6)
PILOT_SEQ_LEN = 512
FINEWEB_FRACTION = 0.70
MIN_DOC_CHARS = 80
FINEWEB_VAL_CHUNKS = 256
WT103_VAL_CHUNKS = 256
WT2_VAL_CHUNKS = 128
BATCH_SEED_MULTIPLIER = 10007
BATCH_SEED_OFFSET = 42
HASHED_PREFIX_STEPS = 50
HASHED_STEP_STRIDE = 500


@dataclass(frozen=True)
class PilotArmSpec:
    """Hyperparameters for a single from-scratch pretraining arm."""

    name: str
    use_drega: bool = False
    num_groups: int = 16
    fac_weight: float = 0.05
    key_neg_weight: float = 0.30
    repeat_pos_weight: float = 0.50
    repeat_margin: float = 0.90
    every_n_steps: int = 2
    queue_size: int = 256
    key_top_k: int = 8
    ramp_steps: int = 400
    repeat_start_step: int = 400
    tokens_per_seq: int = 3
    basin: BasinArmConfig | None = None  # set => all-layer DREGABasinAdapter path
    training_layers: tuple[int, ...] | None = None  # optional override for the scale adapter
    measure_slot_correlations: bool = False


GATE2_ARM_NAME = "drega_allL_kneg035"
GATE2_BASIN_CONFIG = BasinArmConfig(
    name=GATE2_ARM_NAME,
    use_drega=True,
    residual_layers=tuple(range(PILOT_NUM_LAYERS)),
    key_layers=(2, 3, 4, 5, 6, 7, 8, 9),
    basin_layers=(),
    edge_scale=0.5,
    fac_weight=0.04,
    slot_interf_weight=0.03,
    key_neg_weight=0.35,
    key_kurt_weight=0.012,
    key_kurt_target=12.0,
    repeat_pos_weight=0.08,
    repeat_margin=0.78,
    repeat_start_frac=0.065,
    ramp_steps=400,
    cooldown_frac=0.15,
    cooldown_min_scale=0.25,
    every_n_steps=2,
)

# Keep the original per-layer key coefficients when their mean spans all 12 layers.
ALL_KEYS_BASIN_CONFIG = replace(
    GATE2_BASIN_CONFIG,
    name="drega_allL_allkeys",
    key_layers=GATE2_BASIN_CONFIG.residual_layers,
    key_neg_weight=0.525,
    key_kurt_weight=0.018,
    repeat_pos_weight=0.12,
)

# Restore the nominal 0.08 / 4 factorization coefficient on the edit layers.
# The remaining layers keep the Gate 2 coefficients, including the half-weight edges.
EDIT_FAC_BASIN_CONFIG = replace(
    ALL_KEYS_BASIN_CONFIG,
    name="drega_allL_allkeys_editfac",
    fac_weight=GATE2_BASIN_CONFIG.fac_weight * (7.0 + 4 * 5.5) / 11.0,
    fac_layer_scales=tuple((layer, 5.5) for layer in PILOT_TARGET_LAYERS),
)
OUTLIER_BASIN_CONFIG = replace(
    GATE2_BASIN_CONFIG,
    name="drega_allL_outlier",
    extra_key_kurt_layers=(0, 1, 10, 11),
    res_kurt_weight=0.012,
)


PILOT_ARMS: dict[str, PilotArmSpec] = {
    "vanilla": PilotArmSpec(name="vanilla", use_drega=False),
    "drega_bal": PilotArmSpec(
        name="drega_bal",
        use_drega=True,
        num_groups=16,
        fac_weight=0.05,
        key_neg_weight=0.30,
        repeat_pos_weight=0.50,
        repeat_margin=0.90,
        every_n_steps=2,
    ),
    "drega_strong": PilotArmSpec(
        name="drega_strong",
        use_drega=True,
        num_groups=16,
        fac_weight=0.08,
        key_neg_weight=1.00,
        repeat_pos_weight=0.10,
        repeat_margin=0.78,
        every_n_steps=2,
    ),
    GATE2_ARM_NAME: PilotArmSpec(
        name=GATE2_ARM_NAME,
        use_drega=True,
        every_n_steps=GATE2_BASIN_CONFIG.every_n_steps,
        ramp_steps=GATE2_BASIN_CONFIG.ramp_steps,
        tokens_per_seq=16,
        basin=GATE2_BASIN_CONFIG,
    ),
}
for basin in (ALL_KEYS_BASIN_CONFIG, EDIT_FAC_BASIN_CONFIG, OUTLIER_BASIN_CONFIG):
    PILOT_ARMS[basin.name] = replace(PILOT_ARMS[GATE2_ARM_NAME], name=basin.name, basin=basin)

strong = PILOT_ARMS["drega_strong"]
PILOT_ARMS["drega_strong_replay"] = replace(strong, name="drega_strong_replay")
# Keep the edit layers first so their adapter parameters receive the same initial draws.
all_training_layers = PILOT_TARGET_LAYERS + tuple(
    layer for layer in range(PILOT_NUM_LAYERS) if layer not in PILOT_TARGET_LAYERS
)
layer_count_ratio = len(all_training_layers) / len(PILOT_TARGET_LAYERS)
PILOT_ARMS["drega_strong_alllayers"] = replace(
    strong,
    name="drega_strong_alllayers",
    training_layers=all_training_layers,
    # The scale adapter takes a mean over layers. Preserve each existing coefficient.
    fac_weight=strong.fac_weight * layer_count_ratio,
    key_neg_weight=strong.key_neg_weight * layer_count_ratio,
    repeat_pos_weight=strong.repeat_pos_weight * layer_count_ratio,
)

for combined_name in ("drega_strong_replay", "drega_strong_alllayers"):
    combined = PILOT_ARMS[combined_name]
    fac_only_name = f"{combined_name}_fac_only"
    PILOT_ARMS[fac_only_name] = replace(
        combined, name=fac_only_name, key_neg_weight=0.0, repeat_pos_weight=0.0,
    )
    relations_only_name = f"{combined_name}_relations_only"
    PILOT_ARMS[relations_only_name] = replace(combined, name=relations_only_name, fac_weight=0.0)

# Short screens use only residual factorization so the key objectives do not confound placement.
SLOT_SCREEN_CONFIG = BasinArmConfig(
    name="slots_all_k16",
    use_drega=True,
    residual_layers=tuple(range(PILOT_NUM_LAYERS)),
    fac_weight=0.08,
    ramp_steps=80,
    cooldown_frac=0.0,
    every_n_steps=2,
)
for basin in (
    SLOT_SCREEN_CONFIG,
    replace(SLOT_SCREEN_CONFIG, name="slots_all_k4", num_groups=4),
    replace(SLOT_SCREEN_CONFIG, name="slots_all_k8", num_groups=8),
    replace(SLOT_SCREEN_CONFIG, name="slots_all_k32", num_groups=32),
    replace(SLOT_SCREEN_CONFIG, name="slots_edit_k16", residual_layers=PILOT_TARGET_LAYERS),
    replace(SLOT_SCREEN_CONFIG, name="slots_spread_k16", residual_layers=(0, 3, 7, 11)),
    replace(SLOT_SCREEN_CONFIG, name="slots_all_k16_same_per_layer", fac_weight=0.24),
    replace(SLOT_SCREEN_CONFIG, name="slots_all_k16_exempt_one", fac_exempt_slots=1),
    replace(SLOT_SCREEN_CONFIG, name="slots_all_k16_weaker", fac_corr_weight=14 / 16),
):
    PILOT_ARMS[basin.name] = PilotArmSpec(
        name=basin.name,
        use_drega=True,
        every_n_steps=basin.every_n_steps,
        ramp_steps=basin.ramp_steps,
        tokens_per_seq=16,
        basin=basin,
        measure_slot_correlations=True,
    )

DEFAULT_ARM_ORDER: tuple[str, ...] = ("vanilla", "drega_bal", "drega_strong")


def build_pilot_qwen_model(
    vocab_size: int,
    eos_token_id: int,
    seed: int = 0,
    num_layers: int = PILOT_NUM_LAYERS,
    hidden_size: int = PILOT_HIDDEN_SIZE,
    intermediate_size: int = PILOT_INTERMEDIATE_SIZE,
    num_heads: int = PILOT_NUM_HEADS,
    num_kv_heads: int = PILOT_NUM_KV_HEADS,
    max_position_embeddings: int = 1024,
) -> torch.nn.Module:
    """Instantiate a reproducible ~94M-param Qwen2ForCausalLM with tied embeddings and SDPA."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = Qwen2Config(
        vocab_size=int(vocab_size),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_hidden_layers=int(num_layers),
        num_attention_heads=int(num_heads),
        num_key_value_heads=int(num_kv_heads),
        max_position_embeddings=int(max_position_embeddings),
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=int(eos_token_id),
        eos_token_id=int(eos_token_id),
        pad_token_id=int(eos_token_id),
        use_cache=False,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg)
    model.tie_weights()
    return model


def hash_model_weights(model: torch.nn.Module) -> str:
    """Return a deterministic SHA-256 prefix over all parameter tensors (fp32)."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        digest.update(name.encode("utf-8"))
        digest.update(param.detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()[:16]


def new_batch_generator(seed: int) -> torch.Generator:
    """CPU generator driving the per-step batch index order shared by every arm."""
    return torch.Generator(device="cpu").manual_seed(seed * BATCH_SEED_MULTIPLIER + BATCH_SEED_OFFSET)


def is_hashed_step(step: int) -> bool:
    return step <= HASHED_PREFIX_STEPS or step % HASHED_STEP_STRIDE == 0


def compute_batch_hash(n_chunks: int, total_steps: int, micro_batch_size: int, grad_accum: int, seed: int) -> str:
    """Replay the full training batch index stream without training (pre-flight hash check)."""
    gen = new_batch_generator(seed)
    digest = hashlib.sha256()
    for step in range(1, total_steps + 1):
        for _ in range(grad_accum):
            idx = torch.randint(0, n_chunks, (micro_batch_size,), generator=gen).numpy()
            if is_hashed_step(step):
                digest.update(idx.astype(np.int64).tobytes())
    return digest.hexdigest()[:16]


def _pack_docs_to_chunks(
    texts: list[str],
    tokenizer,
    eos_id: int,
    seq_len: int,
    target_chunks: int,
    batch_size: int = 1024,
) -> np.ndarray:
    """Tokenize text documents into packed contiguous ``[N, seq_len + 1]`` uint16 chunks."""
    stride = seq_len + 1
    need_tokens = target_chunks * stride
    buf = np.empty(need_tokens, dtype=np.uint16)
    filled = 0

    for start in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[start : start + batch_size],
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        for seq in enc:
            if not seq:
                continue
            n_seq = len(seq)
            take = min(n_seq, need_tokens - filled)
            if take > 0:
                buf[filled : filled + take] = np.asarray(seq[:take], dtype=np.uint16)
                filled += take
            if filled < need_tokens:
                buf[filled] = eos_id
                filled += 1
            if filled >= need_tokens:
                return buf.reshape(target_chunks, stride)

    n_complete = filled // stride
    if n_complete == 0:
        raise RuntimeError("No complete chunks built from input texts")
    return buf[: n_complete * stride].reshape(n_complete, stride).copy()


def _stream_fineweb_edu_chunks(
    tokenizer,
    eos_id: int,
    seq_len: int,
    val_chunks: int,
    train_chunks: int,
    batch_docs: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream HuggingFaceFW/fineweb-edu (sample-10BT) into disjoint uint16 val & train chunks."""
    from datasets import load_dataset

    stride = seq_len + 1
    val_need = val_chunks * stride
    train_need = train_chunks * stride
    val_buf = np.empty(val_need, dtype=np.uint16)
    train_buf = np.empty(train_need, dtype=np.uint16)
    val_filled = 0
    train_filled = 0

    stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    pending: list[str] = []

    def _flush(docs: list[str]) -> bool:
        nonlocal val_filled, train_filled
        enc = tokenizer(docs, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        for seq in enc:
            if not seq:
                continue
            if val_filled < val_need:
                take = min(len(seq), val_need - val_filled)
                val_buf[val_filled : val_filled + take] = np.asarray(seq[:take], dtype=np.uint16)
                val_filled += take
                if val_filled < val_need:
                    val_buf[val_filled] = eos_id
                    val_filled += 1
                continue
            if train_filled < train_need:
                take = min(len(seq), train_need - train_filled)
                train_buf[train_filled : train_filled + take] = np.asarray(seq[:take], dtype=np.uint16)
                train_filled += take
                if train_filled < train_need:
                    train_buf[train_filled] = eos_id
                    train_filled += 1
                if train_filled >= train_need:
                    return True
        return train_filled >= train_need

    t0 = time.perf_counter()
    for row in stream:
        txt = row.get("text", "")
        if not isinstance(txt, str) or len(txt) < MIN_DOC_CHARS:
            continue
        pending.append(txt.strip())
        if len(pending) >= batch_docs:
            done = _flush(pending)
            pending.clear()
            if train_filled > 0 and (train_filled // stride) % 40000 == 0:
                print(
                    f"TOKENIZE_FW chunks={train_filled // stride}/{train_chunks} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
            if done:
                break

    if pending and train_filled < train_need:
        _flush(pending)
    if val_filled < val_need or train_filled < train_need:
        raise RuntimeError(
            f"FineWeb-Edu stream ended early: val={val_filled}/{val_need}, train={train_filled}/{train_need}"
        )
    return val_buf.reshape(val_chunks, stride), train_buf.reshape(train_chunks, stride)


def build_or_load_corpus_cache(
    cache_dir: Path,
    tokenizer,
    total_train_tokens: int,
    seq_len: int = PILOT_SEQ_LEN,
    fineweb_fraction: float = FINEWEB_FRACTION,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Build or load a cached uint16 memmap of 70% FineWeb-Edu + 30% WikiText-103 chunks."""
    from datasets import load_dataset

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "corpus_meta.json"
    train_path = cache_dir / "train_chunks.npy"
    fw_val_path = cache_dir / "fineweb_val.npy"
    wt103_val_path = cache_dir / "wt103_val.npy"
    wt2_val_path = cache_dir / "wt2_val.npy"

    total_chunks = max(64, int(math.ceil(total_train_tokens / float(seq_len))))
    if meta_path.exists() and train_path.exists() and fw_val_path.exists() and wt103_val_path.exists() and wt2_val_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("seq_len") == seq_len
            and meta.get("total_chunks") == total_chunks
            and abs(float(meta.get("fineweb_fraction", -1.0)) - fineweb_fraction) < 1e-6
        ):
            print(f"CORPUS_CACHE hit: {cache_dir} ({total_chunks} train chunks x {seq_len})", flush=True)
            return {
                "train": np.load(train_path),
                "fineweb_val": np.load(fw_val_path),
                "wt103_val": np.load(wt103_val_path),
                "wt2_val": np.load(wt2_val_path),
            }

    eos_id = int(tokenizer.eos_token_id)
    fw_chunks_n = int(round(total_chunks * fineweb_fraction))
    wt_chunks_n = total_chunks - fw_chunks_n
    t0 = time.perf_counter()

    print(
        f"CORPUS_BUILD building {total_chunks} chunks ({fw_chunks_n} FineWeb-Edu + {wt_chunks_n} WikiText-103, seq={seq_len})",
        flush=True,
    )
    fw_val, fw_train = _stream_fineweb_edu_chunks(
        tokenizer,
        eos_id=eos_id,
        seq_len=seq_len,
        val_chunks=FINEWEB_VAL_CHUNKS,
        train_chunks=fw_chunks_n,
    )

    wt_train_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    wt_train_texts = [
        row["text"].strip()
        for row in wt_train_ds
        if isinstance(row.get("text"), str) and len(row["text"].strip()) >= MIN_DOC_CHARS
    ]
    wt_train = _pack_docs_to_chunks(wt_train_texts, tokenizer, eos_id, seq_len, target_chunks=wt_chunks_n)
    if wt_train.shape[0] < wt_chunks_n:
        reps = int(math.ceil(wt_chunks_n / float(wt_train.shape[0])))
        wt_train = np.tile(wt_train, (reps, 1))[:wt_chunks_n]

    wt103_val_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    wt103_val_texts = [
        row["text"].strip()
        for row in wt103_val_ds
        if isinstance(row.get("text"), str) and len(row["text"].strip()) >= 40
    ]
    wt103_val = _pack_docs_to_chunks(wt103_val_texts, tokenizer, eos_id, seq_len, target_chunks=WT103_VAL_CHUNKS)

    wt2_val_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_val_texts = [
        row["text"].strip()
        for row in wt2_val_ds
        if isinstance(row.get("text"), str) and len(row["text"].strip()) >= 40
    ]
    wt2_val = _pack_docs_to_chunks(wt2_val_texts, tokenizer, eos_id, seq_len, target_chunks=WT2_VAL_CHUNKS)

    combined = np.concatenate([fw_train, wt_train], axis=0)
    rng = np.random.default_rng(seed + 17)
    perm = rng.permutation(combined.shape[0])
    combined = combined[perm]

    np.save(train_path, combined)
    np.save(fw_val_path, fw_val)
    np.save(wt103_val_path, wt103_val)
    np.save(wt2_val_path, wt2_val)
    meta_path.write_text(
        json.dumps(
            {
                "seq_len": seq_len,
                "total_chunks": int(combined.shape[0]),
                "fineweb_chunks": int(fw_train.shape[0]),
                "wt103_chunks": int(wt_train.shape[0]),
                "fineweb_fraction": fineweb_fraction,
                "build_seconds": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"CORPUS_BUILD done in {time.perf_counter() - t0:.1f}s ({combined.shape})", flush=True)
    return {
        "train": combined,
        "fineweb_val": fw_val,
        "wt103_val": wt103_val,
        "wt2_val": wt2_val,
    }


def _build_adamw(model: torch.nn.Module, adapter: torch.nn.Module | None, lr: float, weight_decay: float, device: torch.device):
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    if adapter is not None:
        for param in adapter.parameters():
            if param.requires_grad:
                no_decay.append(param)
    kwargs = {"lr": lr, "betas": (0.9, 0.95)}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        **kwargs,
    )


def _build_drega_adapter(
    model: torch.nn.Module, arm: PilotArmSpec, target_layers: tuple[int, ...], device: torch.device
) -> torch.nn.Module | None:
    if not arm.use_drega:
        return None
    if arm.basin is not None:
        return DREGABasinAdapter(model, arm.basin).to(device)
    return DREGAScaleAdapter(
        model,
        target_layers=arm.training_layers if arm.training_layers is not None else target_layers,
        num_groups=arm.num_groups,
        queue_size=arm.queue_size,
        key_top_k=arm.key_top_k,
        fac_weight=arm.fac_weight,
        key_neg_weight=arm.key_neg_weight,
        repeat_pos_weight=arm.repeat_pos_weight,
        repeat_margin=arm.repeat_margin,
    ).to(device)


def _drega_aux_loss(
    adapter: torch.nn.Module,
    arm: PilotArmSpec,
    inp: torch.Tensor,
    content_mask_dev: torch.Tensor,
    pairs_per_seq: int,
    scale: float,
    repeat_active: bool,
    collect_stats: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sample positions and compute the arm's auxiliary loss from the hooks' captured activations."""
    if arm.basin is not None:
        rows, cols, docs = sample_content_positions_masked(inp, content_mask_dev, tokens_per_seq=arm.tokens_per_seq)
    else:
        rows, cols, docs = sample_content_positions_fast(
            torch.ones_like(inp), tokens_per_seq=arm.tokens_per_seq, all_valid=True
        )
    rep = (
        find_same_doc_repeat_pairs_static(inp, content_mask_dev, min_distance=16, pairs_per_seq=pairs_per_seq)
        if repeat_active
        else None
    )
    loss_kwargs = {"scale": scale} if arm.basin is not None else {"ramp": scale}
    return adapter.compute_loss(
        rows,
        cols,
        docs,
        repeat_triples=rep,
        repeat_active=repeat_active,
        update_queues=True,
        collect_stats=collect_stats,
        **loss_kwargs,
    )


def _aux_schedule(arm: PilotArmSpec, step: int, total_steps: int) -> tuple[float, bool]:
    """Return ``(aux_scale, repeat_active)`` for this optimizer step."""
    if not arm.use_drega:
        return 0.0, False
    if arm.basin is None:
        return min(1.0, step / float(max(1, arm.ramp_steps))), step >= arm.repeat_start_step
    cfg = arm.basin
    scale = aux_ramp_cooldown(
        step,
        total_steps,
        ramp_steps=cfg.ramp_steps,
        cooldown_frac=cfg.cooldown_frac,
        min_scale=cfg.cooldown_min_scale,
    )
    repeat_start = int(round(total_steps * cfg.repeat_start_frac))
    return scale, cfg.repeat_pos_weight > 0.0 and step >= repeat_start


def train_pilot_arm(
    model: torch.nn.Module,
    arm: PilotArmSpec,
    train_chunks: np.ndarray,
    val_sets: dict[str, torch.Tensor],
    content_mask: torch.Tensor,
    target_layers: tuple[int, ...],
    total_steps: int,
    micro_batch_size: int,
    grad_accum: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    weight_decay: float,
    seed: int,
    device: torch.device,
    log_every: int = 250,
    eval_every: int = 1000,
    eval_at_end: bool = True,
    ppl_batch_size: int = 16,
) -> dict:
    """Train one arm from scratch with a zero-sync DREGA adapter and SHA-256 matched batches."""
    model.to(device)
    model.train()
    dtype = amp_dtype_safe(device)
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    adapter = _build_drega_adapter(model, arm, target_layers, device)
    optimizer = _build_adamw(model, adapter, lr=lr, weight_decay=weight_decay, device=device)
    clip_params = list(model.parameters()) + (list(adapter.parameters()) if adapter is not None else [])
    content_mask_dev = content_mask.to(device)
    pairs_per_seq = max(1, (64 + micro_batch_size - 1) // micro_batch_size)

    n_chunks = int(train_chunks.shape[0])
    seq_len = int(train_chunks.shape[1]) - 1
    tokens_per_step = micro_batch_size * grad_accum * seq_len

    # Deterministic per-step batch index order identical across every arm.
    gen = new_batch_generator(seed)
    batch_digest = hashlib.sha256()
    history: list[dict] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    timing_start = started
    warmup_timing_steps = min(20, max(1, total_steps // 10))

    for step in range(1, total_steps + 1):
        if step == warmup_timing_steps + 1:
            if device.type == "cuda":
                torch.cuda.synchronize()
            timing_start = time.perf_counter()

        cur_lr = lr * lr_with_warmup_cosine(step, total_steps, warmup_steps, min_ratio=min_lr / max(1e-12, lr))
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        is_log_step = (step % log_every == 0) or (step == total_steps)
        # Active on steps divisible by every_n so log steps (multiples of log_every) capture live aux stats.
        drega_step_active = (adapter is not None) and (step % max(1, arm.every_n_steps) == 0)
        aux_scale, repeat_active = _aux_schedule(arm, step, total_steps)

        ce_accum = 0.0
        aux_stats: dict[str, float] = {}

        for micro in range(grad_accum):
            idx = torch.randint(0, n_chunks, (micro_batch_size,), generator=gen).numpy()
            if is_hashed_step(step):
                batch_digest.update(idx.astype(np.int64).tobytes())

            batch_np = np.asarray(train_chunks[idx], dtype=np.int64)
            batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]

            capture_now = drega_step_active and (micro == 0)
            if adapter is not None:
                adapter.capture_enabled = capture_now

            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                logits = model(input_ids=inp, use_cache=False).logits
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))

            loss = ce.float() / float(grad_accum)
            if capture_now and adapter is not None:
                aux_loss, stats = _drega_aux_loss(
                    adapter,
                    arm,
                    inp,
                    content_mask_dev,
                    pairs_per_seq=pairs_per_seq,
                    scale=aux_scale,
                    repeat_active=repeat_active,
                    collect_stats=is_log_step,
                )
                adapter.capture_enabled = False
                loss = loss + aux_loss
                if is_log_step:
                    aux_stats = stats

            scaler.scale(loss).backward()
            if is_log_step:
                ce_accum += float(ce.detach().item()) / float(grad_accum)

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        scaler.step(optimizer)
        scaler.update()

        if is_log_step:
            elapsed = time.perf_counter() - started
            tok_s = (step * tokens_per_step) / max(1e-6, elapsed)
            row = {
                "step": step,
                "tokens": step * tokens_per_step,
                "lr": round(cur_lr, 7),
                "ce": round(ce_accum, 4),
                "tok_per_s": round(tok_s, 1),
                **{k: round(v, 5) for k, v in aux_stats.items()},
            }
            if step % eval_every == 0 or (eval_at_end and step == total_steps):
                fw_ppl = evaluate_wikitext_ppl_safe(model, val_sets["fineweb_val"], device, batch_size=ppl_batch_size)
                wt_ppl = evaluate_wikitext_ppl_safe(model, val_sets["wt103_val"], device, batch_size=ppl_batch_size)
                model.train()
                row["fineweb_val_ppl"] = round(fw_ppl, 3)
                row["wt103_val_ppl"] = round(wt_ppl, 3)
            history.append(row)
            extra = (
                f" fw_ppl={row['fineweb_val_ppl']:.2f} wt_ppl={row['wt103_val_ppl']:.2f}"
                if "fineweb_val_ppl" in row
                else ""
            )
            aux_str = (
                f" fac={aux_stats.get('fac', 0):.4f} slot={aux_stats.get('slot_interf', 0):.4f} "
                f"neg={aux_stats.get('key_neg', 0):.4f} kurt={aux_stats.get('key_kurt', 0):.4f} "
                f"rep={aux_stats.get('repeat_pos', 0):.4f} rcos={aux_stats.get('repeat_cos', 0):.3f}"
                if aux_stats
                else ""
            )
            print(
                f"TRAIN [{arm.name}] step={step}/{total_steps} tok={step * tokens_per_step / 1e6:.1f}M "
                f"ce={ce_accum:.4f} tok/s={tok_s:.0f}{aux_str}{extra}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - started
    steady_steps = max(1, total_steps - warmup_timing_steps)
    steady_elapsed = time.perf_counter() - timing_start
    ms_per_step = 1000.0 * steady_elapsed / float(steady_steps)

    model.eval()
    slot_correlations = None
    if arm.measure_slot_correlations and isinstance(adapter, DREGABasinAdapter):
        heldout = val_sets["wt103_val"][:8, :-1].to(device)
        adapter.capture_enabled = True
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            model.model(input_ids=heldout, use_cache=False)
        rows, cols = torch.meshgrid(
            torch.arange(heldout.shape[0], device=device),
            torch.arange(0, heldout.shape[1], 8, device=device),
            indexing="ij",
        )
        slot_correlations = adapter.measure_slot_correlations(rows.flatten(), cols.flatten())
    if adapter is not None:
        adapter.remove()
    del adapter, optimizer, clip_params
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": asdict(arm),
        "total_steps": total_steps,
        "total_tokens": total_steps * tokens_per_step,
        "train_seconds": round(total_elapsed, 2),
        "steady_ms_per_step": round(ms_per_step, 3),
        "steady_tok_per_s": round((steady_steps * tokens_per_step) / max(1e-6, steady_elapsed), 1),
        "batch_hash": batch_digest.hexdigest()[:16],
        "history": history,
        **({"slot_correlations": slot_correlations} if slot_correlations is not None else {}),
    }


def _cumulative_delta_norm(model: torch.nn.Module, originals: dict[int, torch.Tensor]) -> float:
    sq_sum = 0.0
    for layer_idx, orig in originals.items():
        w = model.model.layers[layer_idx].mlp.down_proj.weight.detach()
        norm_val = float((w.float() - orig.to(device=w.device, dtype=torch.float32)).norm().item())
        sq_sum += norm_val * norm_val
    return math.sqrt(sq_sum)


def _restore_down_proj(model: torch.nn.Module, originals: dict[int, torch.Tensor]) -> None:
    with torch.no_grad():
        for layer_idx, orig in originals.items():
            w = model.model.layers[layer_idx].mlp.down_proj.weight
            w.copy_(orig.to(device=w.device, dtype=w.dtype))


def run_cf_solver_suite(
    model: torch.nn.Module,
    tokenizer,
    cf_cases: list[dict],
    projectors: dict[int, torch.Tensor],
    cfg: AlphaEditConfig,
    val_chunks: torch.Tensor,
    base_ppl: float,
    pad_id: int,
    device: torch.device,
    batch_size: int = 100,
    checkpoints: tuple[int, ...] = (100, 300, 500),
    label: str = "alphaedit",
    ppl_batch_size: int = 16,
) -> dict:
    """Run sequential CounterFact editing without reset and restore original weights on exit."""
    originals = {
        l: model.model.layers[l].mlp.down_proj.weight.detach().cpu().clone() for l in cfg.edit_layers
    }
    pre_nb = precompute_cf_neighborhood_baseline(
        model, cf_cases, pad_id, device, batch_size=64, kl_subset=min(500, len(cf_cases))
    )
    solver = AlphaEditSolver(model, tokenizer, projectors, cfg, device, prepend_bos=False)
    ckpt_rows: list[dict] = []
    batch_diags: list[dict] = []
    started = time.perf_counter()

    try:
        n_total = len(cf_cases)
        for b_start in range(0, n_total, batch_size):
            b_end = min(n_total, b_start + batch_size)
            b_info = solver.apply_batch_edit(cf_cases[b_start:b_end])
            cum_norm = _cumulative_delta_norm(model, originals)
            b_info["cum_edits"] = b_end
            b_info["cumulative_delta_norm"] = round(cum_norm, 4)
            batch_diags.append(b_info)

            if b_end in checkpoints or b_end == n_total:
                metrics = evaluate_counterfact_checkpoint(
                    model=model,
                    cases_so_far=cf_cases[:b_end],
                    pre_nb=pre_nb,
                    val_chunks=val_chunks,
                    eval_ppl_fn=lambda m, ch, dev: evaluate_wikitext_ppl_safe(m, ch, dev, batch_size=ppl_batch_size),
                    base_ppl=base_ppl,
                    tokenizer=tokenizer,
                    pad_id=pad_id,
                    device=device,
                    prepend_bos=False,
                    batch_size=64,
                    wave_size=100,
                    gen_n=min(64, b_end),
                    compute_fluency=True,
                )
                metrics["cumulative_delta_norm"] = round(cum_norm, 4)
                ckpt_rows.append(metrics)
                w1 = metrics["wave_retention"].get("wave_1", {}).get("efficacy_top1", 0.0)
                print(
                    f"CF_{label.upper()} @{b_end}: eff={100*metrics['efficacy_gt']:.1f}/{100*metrics['efficacy_top1']:.1f} "
                    f"gen={100*metrics['generalization_gt']:.1f}/{100*metrics['generalization_top1']:.1f} "
                    f"spec={100*metrics['specificity_gt_all']:.1f}/{100*metrics['specificity_top1_pre']:.1f} "
                    f"nbKL={metrics['nb_mean_kl']:.3f} W1={100*w1:.1f} dPPL={metrics['delta_ppl']:+.3f} "
                    f"GE={metrics['fluency_ge_100']:.1f} ||dW||={cum_norm:.2f}",
                    flush=True,
                )
    finally:
        _restore_down_proj(model, originals)
        del solver, pre_nb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "solver": label,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "checkpoints": ckpt_rows,
        "final": ckpt_rows[-1] if ckpt_rows else {},
        "batch_norms": [d["cumulative_delta_norm"] for d in batch_diags],
    }


def run_zsre_solver_suite(
    model: torch.nn.Module,
    tokenizer,
    zsre_cases: list[dict],
    projectors: dict[int, torch.Tensor],
    cfg: AlphaEditConfig,
    pad_id: int,
    device: torch.device,
    batch_size: int = 100,
    checkpoints: tuple[int, ...] = (200, 500),
    label: str = "alphaedit",
) -> dict:
    """Run sequential multi-token ZsRE editing without reset and restore original weights."""
    originals = {
        l: model.model.layers[l].mlp.down_proj.weight.detach().cpu().clone() for l in cfg.edit_layers
    }
    pre_loc = precompute_zsre_locality_targets(model, zsre_cases, pad_id, device, batch_size=64)
    solver = AlphaEditSolver(model, tokenizer, projectors, cfg, device, prepend_bos=False)
    ckpt_rows: list[dict] = []
    started = time.perf_counter()

    try:
        n_total = len(zsre_cases)
        for b_start in range(0, n_total, batch_size):
            b_end = min(n_total, b_start + batch_size)
            solver.apply_batch_edit(zsre_cases[b_start:b_end])
            cum_norm = _cumulative_delta_norm(model, originals)
            if b_end in checkpoints or b_end == n_total:
                metrics = evaluate_zsre_checkpoint(
                    model=model,
                    cases_so_far=zsre_cases[:b_end],
                    pre_loc_preds=pre_loc,
                    tokenizer=tokenizer,
                    pad_id=pad_id,
                    device=device,
                    batch_size=64,
                    gen_subset=min(100, b_end),
                )
                metrics["cumulative_delta_norm"] = round(cum_norm, 4)
                ckpt_rows.append(metrics)
                print(
                    f"ZSRE_{label.upper()} @{b_end}: eff={100*metrics['efficacy_tok']:.1f}/{100*metrics['efficacy_exact']:.1f} "
                    f"gen={100*metrics['generalization_tok']:.1f}/{100*metrics['generalization_exact']:.1f} "
                    f"spec={100*metrics['specificity_tok']:.1f} F1={100*metrics['gen_edit_f1']:.1f}/{100*metrics['gen_rephrase_f1']:.1f} "
                    f"||dW||={cum_norm:.2f}",
                    flush=True,
                )
    finally:
        _restore_down_proj(model, originals)
        del solver, pre_loc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "solver": label,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "checkpoints": ckpt_rows,
        "final": ckpt_rows[-1] if ckpt_rows else {},
    }


def evaluate_pilot_arm(
    model: torch.nn.Module,
    tokenizer,
    val_sets: dict[str, torch.Tensor],
    cov_chunks: torch.Tensor,
    cf_cases: list[dict],
    zsre_cases: list[dict],
    mc_suite: dict[str, list[dict]],
    target_layers: tuple[int, ...],
    device: torch.device,
    cf_batch_size: int = 100,
    zsre_batch_size: int = 100,
    encore_norm_cap: float = 0.75,
    skip_mc: bool = False,
    quant_layers: tuple[int, ...] | None = None,
    encore_cal_norm_cap: float | None = 10.0,
    encore_cal_target_prob: float = 0.5,
    run_encore_cal: bool = True,
    ppl_batch_size: int = 16,
) -> dict:
    """Run the full PPL, MC, PTQ, key-geometry, AlphaEdit, ENCORE, and ZsRE evaluation suite.

    ``target_layers`` drives key geometry, projectors and edits (kept on the Option 1 layers for
    apples-to-apples comparisons); ``quant_layers`` only selects where activation outliers are logged.
    """
    model.to(device)
    model.eval()
    pad_id = int(tokenizer.pad_token_id)

    fw_ppl = evaluate_wikitext_ppl_safe(model, val_sets["fineweb_val"], device, batch_size=ppl_batch_size)
    wt103_ppl = evaluate_wikitext_ppl_safe(model, val_sets["wt103_val"], device, batch_size=ppl_batch_size)
    wt2_ppl = evaluate_wikitext_ppl_safe(model, val_sets["wt2_val"], device, batch_size=ppl_batch_size)
    print(f"EVAL_PPL fineweb={fw_ppl:.3f} wt103={wt103_ppl:.3f} wt2={wt2_ppl:.3f}", flush=True)

    mc_scores: dict[str, float] = {}
    if not skip_mc and mc_suite:
        for bench_name, examples in mc_suite.items():
            mc_scores[bench_name] = round(
                score_mc_examples(model, tokenizer, examples, device, prepend_bos=False), 4
            )
        mc_scores["mean"] = round(sum(mc_scores.values()) / max(1, len(mc_scores)), 4)
        print(f"EVAL_MC {mc_scores}", flush=True)

    quant_res = evaluate_quantization_suite(
        model, val_sets["wt103_val"], layer_indices=quant_layers or target_layers, device=device, batch_size=ppl_batch_size
    )
    print(
        f"EVAL_QUANT fp={quant_res['quant_ppl']['fp']['ppl']:.2f} "
        f"w4g128={quant_res['quant_ppl']['w4a16_g128']['rel_pct']:+.2f}% "
        f"w4ch={quant_res['quant_ppl']['w4a16_perch']['rel_pct']:+.2f}% "
        f"w4a8={quant_res['quant_ppl']['w4a8_g128']['rel_pct']:+.2f}%",
        flush=True,
    )

    geom = measure_subject_key_geometry(
        model,
        cf_cases[: min(128, len(cf_cases))],
        layer_indices=target_layers,
        tokenizer=tokenizer,
        pad_id=pad_id,
        device=device,
        prepend_bos=False,
        batch_size=32,
    )
    print(
        f"EVAL_GEOM rank={geom['mean_rank']:.1f} para={geom['mean_para_cos']:.3f} "
        f"nbOvlp={geom['mean_nb_overlap']:.3f} svOvlp={geom['mean_sv_overlap']:.3f} "
        f"SIR_nb={geom['mean_sir_neighborhood']:.2f} SIR_sv={geom['mean_sir_same_value']:.2f}",
        flush=True,
    )

    # Scale-invariant smooth_ridge projector guarantees fair protection across arms with
    # different covariance eigenvalue scales (e.g., DREGA's flatter spectra).
    projectors, proj_stats = build_alphaedit_projectors(
        model=model,
        token_chunks=cov_chunks,
        layer_indices=target_layers,
        device=device,
        projector_mode="smooth_ridge",
        ridge_scale=0.10,
        batch_size=16,
        max_chunks=min(200, len(cov_chunks)),
        store_on_cpu=False,
    )

    ae_cfg = AlphaEditConfig(
        edit_layers=target_layers,
        alphaedit_lambda=10.0,
        v_num_grad_steps=25,
        v_lr=0.5,
        clamp_norm_factor=0.75,
        kl_factor=0.0625,
        z_batch_size=16,
        encore_mpes=False,
        encore_max_batch_norm=None,
    )
    encore_cfg = AlphaEditConfig(
        edit_layers=target_layers,
        alphaedit_lambda=10.0,
        v_num_grad_steps=25,
        v_lr=0.5,
        clamp_norm_factor=0.75,
        kl_factor=0.0625,
        z_batch_size=16,
        encore_mpes=True,
        encore_max_batch_norm=encore_norm_cap,
    )
    encore_cal_cfg = AlphaEditConfig(
        edit_layers=target_layers,
        alphaedit_lambda=10.0,
        v_num_grad_steps=25,
        v_lr=0.5,
        clamp_norm_factor=0.75,
        kl_factor=0.0625,
        z_batch_size=16,
        encore_mpes=True,
        encore_target_prob=encore_cal_target_prob,
        encore_max_batch_norm=encore_cal_norm_cap,
    )

    cf_ckpts = tuple(sorted({min(len(cf_cases), c) for c in (100, 300, len(cf_cases)) if c > 0}))
    zsre_ckpts = tuple(sorted({min(len(zsre_cases), c) for c in (200, len(zsre_cases)) if c > 0}))

    cf_alphaedit = run_cf_solver_suite(
        model,
        tokenizer,
        cf_cases,
        projectors,
        ae_cfg,
        val_chunks=val_sets["wt103_val"],
        base_ppl=wt103_ppl,
        pad_id=pad_id,
        device=device,
        batch_size=cf_batch_size,
        checkpoints=cf_ckpts,
        label="alphaedit",
        ppl_batch_size=ppl_batch_size,
    )
    cf_encore = run_cf_solver_suite(
        model,
        tokenizer,
        cf_cases,
        projectors,
        encore_cfg,
        val_chunks=val_sets["wt103_val"],
        base_ppl=wt103_ppl,
        pad_id=pad_id,
        device=device,
        batch_size=cf_batch_size,
        checkpoints=cf_ckpts,
        label="encore",
        ppl_batch_size=ppl_batch_size,
    )
    cf_encore_cal = (
        run_cf_solver_suite(
            model,
            tokenizer,
            cf_cases,
            projectors,
            encore_cal_cfg,
            val_chunks=val_sets["wt103_val"],
            base_ppl=wt103_ppl,
            pad_id=pad_id,
            device=device,
            batch_size=cf_batch_size,
            checkpoints=cf_ckpts,
            label="encore_cal",
            ppl_batch_size=ppl_batch_size,
        )
        if run_encore_cal
        else None
    )
    zsre_alphaedit = run_zsre_solver_suite(
        model,
        tokenizer,
        zsre_cases,
        projectors,
        ae_cfg,
        pad_id=pad_id,
        device=device,
        batch_size=zsre_batch_size,
        checkpoints=zsre_ckpts,
        label="alphaedit",
    )

    del projectors
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "ppl": {
            "fineweb_val": round(fw_ppl, 4),
            "wt103_val": round(wt103_ppl, 4),
            "wt2_val": round(wt2_ppl, 4),
        },
        "mc_benchmarks": mc_scores,
        "quantization": quant_res,
        "subject_key_geometry": geom,
        "projector_stats": {str(k): v for k, v in proj_stats.items()},
        "cf_alphaedit": cf_alphaedit,
        "cf_encore": cf_encore,
        **({"cf_encore_cal": cf_encore_cal} if cf_encore_cal is not None else {}),
        "zsre_alphaedit": zsre_alphaedit,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Option 1 From-Scratch FineWeb-Edu + WikiText-103 DREGA Pilot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arms", type=str, default=",".join(DEFAULT_ARM_ORDER))
    parser.add_argument("--total-tokens", type=int, default=200_000_000)
    parser.add_argument("--train-steps", type=int, help="Override the training length while retaining the configured corpus")
    parser.add_argument("--seq-len", type=int, default=PILOT_SEQ_LEN)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--ppl-batch-size", type=int, default=16)
    parser.add_argument("--n-cf-eval", type=int, default=500)
    parser.add_argument("--n-zsre-eval", type=int, default=500)
    parser.add_argument("--cf-batch-size", type=int, default=100)
    parser.add_argument("--zsre-batch-size", type=int, default=100)
    parser.add_argument("--encore-norm-cap", type=float, default=0.75)
    parser.add_argument(
        "--encore-cal-norm-cap", type=float, default=10.0, help="Calibrated ENCORE batch-norm cap (<= 0 disables the cap)"
    )
    parser.add_argument("--encore-cal-target-prob", type=float, default=0.5)
    parser.add_argument("--skip-encore-cal", action="store_true")
    parser.add_argument(
        "--preflight-steps",
        type=int,
        default=0,
        help="> 0: print init/full-run batch hashes, time this many steps per arm, then exit without eval",
    )
    parser.add_argument("--mc-max-per-task", type=int, default=200)
    parser.add_argument("--skip-mc", action="store_true")
    parser.add_argument("--expected-init-hash")
    parser.add_argument("--expected-batch-hash")
    parser.add_argument("--cache-dir", type=str, default="/content/fineweb_pilot_cache")
    parser.add_argument("--ckpt-dir", type=str, default="/content/fineweb_pilot_ckpts")
    parser.add_argument("--out-dir", type=str, default="results/fineweb_scratch_pilot")
    return parser.parse_args()


def run_preflight(
    args: argparse.Namespace,
    arm_names: list[str],
    init_state: dict[str, torch.Tensor],
    train_chunks: np.ndarray,
    val_sets: dict[str, torch.Tensor],
    content_mask: torch.Tensor,
    vocab_size: int,
    eos_id: int,
    device: torch.device,
) -> None:
    """Time ``args.preflight_steps`` steps per arm from the shared init (no checkpoint, no eval)."""
    timings: dict[str, float] = {}
    for name in arm_names:
        model = build_pilot_qwen_model(vocab_size=vocab_size, eos_token_id=eos_id, seed=args.seed)
        model.load_state_dict(init_state, strict=True)
        info = train_pilot_arm(
            model=model,
            arm=PILOT_ARMS[name],
            train_chunks=train_chunks,
            val_sets=val_sets,
            content_mask=content_mask,
            target_layers=PILOT_TARGET_LAYERS,
            total_steps=args.preflight_steps,
            micro_batch_size=args.micro_batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=min(args.warmup_steps, args.preflight_steps),
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=device,
            log_every=max(1, args.preflight_steps // 3),
            eval_every=10 * args.preflight_steps,
            eval_at_end=False,
        )
        timings[name] = info["steady_ms_per_step"]
        print(f"PREFLIGHT [{name}] steady_ms_per_step={timings[name]:.1f}", flush=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if "vanilla" in timings:
        for name, ms in timings.items():
            print(f"PREFLIGHT overhead [{name}] {100.0 * (ms / timings['vanilla'] - 1.0):+.2f}%", flush=True)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"DEVICE {torch.cuda.get_device_name(0)} VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB", flush=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    eos_id = int(tokenizer.eos_token_id)
    vocab_size = int(tokenizer.vocab_size)

    corpus = build_or_load_corpus_cache(
        cache_dir=Path(args.cache_dir),
        tokenizer=tokenizer,
        total_train_tokens=args.total_tokens,
        seq_len=args.seq_len,
        fineweb_fraction=FINEWEB_FRACTION,
        seed=args.seed,
    )
    val_sets = {
        "fineweb_val": torch.from_numpy(np.asarray(corpus["fineweb_val"], dtype=np.int64)),
        "wt103_val": torch.from_numpy(np.asarray(corpus["wt103_val"], dtype=np.int64)),
        "wt2_val": torch.from_numpy(np.asarray(corpus["wt2_val"], dtype=np.int64)),
    }
    cov_chunks = torch.from_numpy(np.asarray(corpus["train"][:200], dtype=np.int64))
    # Build content mask from a 20k-chunk sample (10M tokens) for exact empirical stopword frequencies.
    sample_for_mask = torch.from_numpy(np.asarray(corpus["train"][: min(20000, len(corpus["train"]))], dtype=np.int64))
    content_mask = build_content_token_mask(
        sample_for_mask, vocab_size=vocab_size, top_stopword_count=512, excluded_ids=(eos_id,)
    )
    del sample_for_mask

    _, cf_cases = load_alphaedit_counterfact_splits(
        tokenizer, n_eval=args.n_cf_eval, max_train_pairs=1, prepend_bos=False
    )
    zsre_cases = load_alphaedit_zsre_eval(tokenizer, n_eval=args.n_zsre_eval, prepend_bos=False)
    mc_suite = (
        {}
        if args.skip_mc
        else load_standard_mc_suite(
            arc_n=args.mc_max_per_task,
            hellaswag_n=args.mc_max_per_task,
            mmlu_n=args.mc_max_per_task,
        )
    )

    tokens_per_step = args.micro_batch_size * args.grad_accum * args.seq_len
    total_steps = (
        args.train_steps if args.train_steps is not None
        else max(1, int(math.ceil(args.total_tokens / float(tokens_per_step))))
    )
    if total_steps < 1:
        raise ValueError("--train-steps must be positive")

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save canonical bit-identical initial state once so every arm starts identically.
    init_model = build_pilot_qwen_model(vocab_size=vocab_size, eos_token_id=eos_id, seed=args.seed)
    n_params = sum(p.numel() for p in init_model.parameters())
    init_hash = hash_model_weights(init_model)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    del init_model
    print(f"PILOT_INIT params={n_params:,} init_hash={init_hash} steps={total_steps} tok/step={tokens_per_step}", flush=True)

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    for name in arm_names:
        if name not in PILOT_ARMS:
            raise ValueError(f"Unknown arm={name!r}; expected one of {tuple(PILOT_ARMS)}")

    full_batch_hash = compute_batch_hash(
        int(corpus["train"].shape[0]), total_steps, args.micro_batch_size, args.grad_accum, args.seed
    )
    print(f"PILOT_BATCH_HASH full_run={full_batch_hash}", flush=True)
    if args.expected_init_hash is not None and init_hash != args.expected_init_hash:
        raise ValueError(f"Init hash {init_hash} differs from expected {args.expected_init_hash}")
    if args.expected_batch_hash is not None and full_batch_hash != args.expected_batch_hash:
        raise ValueError(f"Batch hash {full_batch_hash} differs from expected {args.expected_batch_hash}")
    if args.preflight_steps > 0:
        run_preflight(args, arm_names, init_state, corpus["train"], val_sets, content_mask, vocab_size, eos_id, device)
        return

    summary_rows: dict[str, dict] = {}
    for name in arm_names:
        spec = PILOT_ARMS[name]
        arm_out_path = out_dir / f"seed{args.seed}_{name}.json.gz"
        ckpt_path = ckpt_dir / f"seed{args.seed}_{name}.pt"

        model = build_pilot_qwen_model(vocab_size=vocab_size, eos_token_id=eos_id, seed=args.seed)
        model.load_state_dict(init_state, strict=True)
        assert hash_model_weights(model) == init_hash, "Bit-identical init verification failed"

        if ckpt_path.exists():
            print(f"CKPT_RESUME loading {ckpt_path}", flush=True)
            ckpt_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt_payload["state_dict"], strict=True)
            train_info = ckpt_payload["train_info"]
        else:
            train_info = train_pilot_arm(
                model=model,
                arm=spec,
                train_chunks=corpus["train"],
                val_sets=val_sets,
                content_mask=content_mask,
                target_layers=PILOT_TARGET_LAYERS,
                total_steps=total_steps,
                micro_batch_size=args.micro_batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                min_lr=args.min_lr,
                warmup_steps=args.warmup_steps,
                weight_decay=args.weight_decay,
                seed=args.seed,
                device=device,
                log_every=args.log_every,
                eval_every=args.eval_every,
                ppl_batch_size=args.ppl_batch_size,
            )
            torch.save(
                {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "train_info": train_info},
                ckpt_path,
            )

        eval_info = evaluate_pilot_arm(
            model=model,
            tokenizer=tokenizer,
            val_sets=val_sets,
            cov_chunks=cov_chunks,
            cf_cases=cf_cases,
            zsre_cases=zsre_cases,
            mc_suite=mc_suite,
            target_layers=PILOT_TARGET_LAYERS,
            device=device,
            cf_batch_size=args.cf_batch_size,
            zsre_batch_size=args.zsre_batch_size,
            encore_norm_cap=args.encore_norm_cap,
            skip_mc=args.skip_mc,
            quant_layers=tuple(range(model.config.num_hidden_layers)),
            encore_cal_norm_cap=args.encore_cal_norm_cap if args.encore_cal_norm_cap > 0 else None,
            encore_cal_target_prob=args.encore_cal_target_prob,
            run_encore_cal=not args.skip_encore_cal,
            ppl_batch_size=args.ppl_batch_size,
        )

        payload = {
            "complete": True,
            "seed": args.seed,
            "arm": name,
            "n_params": n_params,
            "init_hash": init_hash,
            "target_layers": list(PILOT_TARGET_LAYERS),
            "quant_layers": list(range(model.config.num_hidden_layers)),
            "train": train_info,
            "eval": eval_info,
        }
        atomic_json_gz(arm_out_path, payload)
        summary_rows[name] = {
            "train_seconds": train_info["train_seconds"],
            "steady_ms_per_step": train_info["steady_ms_per_step"],
            "batch_hash": train_info["batch_hash"],
            "ppl": eval_info["ppl"],
            "mc": eval_info["mc_benchmarks"],
            "sir_nb": round(eval_info["subject_key_geometry"]["mean_sir_neighborhood"], 3),
            "cf_ae": eval_info["cf_alphaedit"]["final"],
            "cf_encore": eval_info["cf_encore"]["final"],
            "cf_encore_cal": eval_info.get("cf_encore_cal", {}).get("final", {}),
            "zsre_ae": eval_info["zsre_alphaedit"]["final"],
        }

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta_payload = {
        "complete": True,
        "seed": args.seed,
        "n_params": n_params,
        "init_hash": init_hash,
        "total_tokens": total_steps * tokens_per_step,
        "total_steps": total_steps,
        "arms": arm_names,
        "summary": summary_rows,
    }
    atomic_json_gz(out_dir / f"seed{args.seed}_meta.json.gz", meta_payload)
    print(f"PILOT_COMPLETE saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
