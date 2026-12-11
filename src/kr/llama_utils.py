"""Cross-family model presets, gated/ungated loading, SSD slice checkpointing, and cap selection.

Supports ``Qwen/Qwen2.5-0.5B`` (24L, 896D, 4864 inter), ``Llama-3.2-1B``
(16L, 2048D, 8192 inter), and ``Llama-3-8B`` (32L, 4096D, 14336 inter) with
zero-inference-overhead ``direct_key_drega`` adaptation and memory-lean SSD
trainable-slice checkpointing.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .qwen_scratch import amp_dtype_safe


@dataclass(frozen=True)
class ModelPreset:
    name: str
    primary_id: str
    fallback_id: str | None
    expected_model_type: str
    expected_layers: int
    expected_hidden_size: int
    expected_intermediate_size: int
    key_layers: tuple[int, ...]
    drega_layers: tuple[int, ...]
    num_groups: int
    trainable_start_layer: int
    default_calibrated_cap: float
    calibration_caps: tuple[float, ...]
    mt_budget: float
    trainable_layers: tuple[int, ...] | None = None
    include_final_norm: bool = True

    def resolved_trainable_layers(self) -> tuple[int, ...]:
        if self.trainable_layers is not None:
            return self.trainable_layers
        return tuple(range(self.trainable_start_layer, self.expected_layers))


MODEL_PRESETS: dict[str, ModelPreset] = {
    "qwen25_05b": ModelPreset(
        name="qwen25_05b",
        primary_id="Qwen/Qwen2.5-0.5B",
        fallback_id=None,
        expected_model_type="qwen2",
        expected_layers=24,
        expected_hidden_size=896,
        expected_intermediate_size=4864,
        key_layers=(13, 14, 15, 16, 17, 18),
        drega_layers=(14, 15, 16, 17, 18),
        num_groups=14,
        trainable_start_layer=8,
        default_calibrated_cap=0.5,
        calibration_caps=(0.3, 0.5, 0.7),
        mt_budget=1.2,
    ),
    "llama32_1b": ModelPreset(
        name="llama32_1b",
        primary_id="meta-llama/Llama-3.2-1B",
        fallback_id="unsloth/Llama-3.2-1B",
        expected_model_type="llama",
        expected_layers=16,
        expected_hidden_size=2048,
        expected_intermediate_size=8192,
        key_layers=(8, 9, 10, 11, 12, 13),
        drega_layers=(9, 10, 11, 12, 13),
        num_groups=16,
        trainable_start_layer=6,
        default_calibrated_cap=0.5,
        calibration_caps=(0.3, 0.5, 0.7),
        mt_budget=1.2,
    ),
    "llama3_8b": ModelPreset(
        name="llama3_8b",
        primary_id="meta-llama/Meta-Llama-3-8B",
        fallback_id="unsloth/llama-3-8b",
        expected_model_type="llama",
        expected_layers=32,
        expected_hidden_size=4096,
        expected_intermediate_size=14336,
        key_layers=(4, 5, 6, 7, 8),
        drega_layers=(5, 6, 7, 8),
        num_groups=16,
        trainable_start_layer=2,
        default_calibrated_cap=0.5,
        calibration_caps=(0.3, 0.5, 0.7),
        mt_budget=1.2,
        trainable_layers=(2, 3, 4, 5, 6, 7, 8, 9),
        include_final_norm=False,
    ),
}


def resolve_candidate_model_ids(preset: ModelPreset, hf_token: str | None = None) -> list[str]:
    """Return ordered HF repo IDs: primary gated repo only when token is set, else fallback first."""
    token = hf_token if hf_token is not None else (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if token and preset.fallback_id:
        return [preset.primary_id, preset.fallback_id]
    if preset.fallback_id:
        return [preset.fallback_id, preset.primary_id]
    return [preset.primary_id]


def verify_model_architecture(config, preset: ModelPreset) -> None:
    """Assert loaded HF config matches expected cross-family architecture and clean DREGA partition."""
    model_type = str(getattr(config, "model_type", "")).lower()
    num_layers = int(getattr(config, "num_hidden_layers", -1))
    hidden_size = int(getattr(config, "hidden_size", -1))
    inter_size = int(getattr(config, "intermediate_size", -1))

    if model_type != preset.expected_model_type:
        raise ValueError(f"Expected model_type={preset.expected_model_type!r}, got {model_type!r}")
    if num_layers != preset.expected_layers:
        raise ValueError(f"Expected num_hidden_layers={preset.expected_layers}, got {num_layers}")
    if hidden_size != preset.expected_hidden_size:
        raise ValueError(f"Expected hidden_size={preset.expected_hidden_size}, got {hidden_size}")
    if inter_size != preset.expected_intermediate_size:
        raise ValueError(f"Expected intermediate_size={preset.expected_intermediate_size}, got {inter_size}")
    if hidden_size % preset.num_groups != 0:
        raise ValueError(f"hidden_size={hidden_size} not divisible by num_groups={preset.num_groups}")


def load_preset_model_and_tokenizer(
    preset: ModelPreset,
    device: torch.device,
    model_dtype: torch.dtype = torch.float32,
):
    """Load tokenizer + CausalLM for ``preset`` with automatic ungated fallback and arch verification."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    candidates = resolve_candidate_model_ids(preset, hf_token=token)
    last_err: Exception | None = None

    for repo_id in candidates:
        try:
            tok_kwargs = {"token": token} if (token and repo_id == preset.primary_id) else {}
            tokenizer = AutoTokenizer.from_pretrained(repo_id, **tok_kwargs)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            model = AutoModelForCausalLM.from_pretrained(
                repo_id, dtype=model_dtype, low_cpu_mem_usage=True, **tok_kwargs
            )
            verify_model_architecture(model.config, preset)
            model = model.to(device)
            return model, tokenizer, repo_id
        except Exception as err:
            last_err = err
            print(f"MODEL_LOAD_FALLBACK repo={repo_id} err={err!r}", flush=True)
    raise RuntimeError(f"Failed to load any repo for {preset.name}: {candidates}") from last_err


def choose_projector_dtype(device: torch.device, intermediate_size: int) -> torch.dtype:
    """Use fp32 projectors on L4 (>=20 GB VRAM) and bf16/fp16 on T4 (<=16 GB) for 8192x8192 matrices."""
    if device.type != "cuda" or intermediate_size <= 5120:
        return torch.float32
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    if total_gb >= 20.0:
        return torch.float32
    return amp_dtype_safe(device)


def is_low_vram_gpu(device: torch.device, threshold_gb: float = 20.0) -> bool:
    """Return True on <=16 GB GPUs (e.g. Tesla T4) where memory-saving training flags are needed."""
    if device.type != "cuda":
        return False
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    return total_gb < threshold_gb


def trainable_slice_keys(
    state_dict: dict[str, torch.Tensor],
    trainable_start_layer: int,
    num_layers: int,
    trainable_layers: tuple[int, ...] | None = None,
    include_final_norm: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract only adaptable layer weights (and optionally ``model.norm``) for compact SSD checkpointing."""
    layer_ids = trainable_layers if trainable_layers is not None else tuple(range(trainable_start_layer, num_layers))
    prefixes = tuple(f"model.layers.{i}." for i in layer_ids)
    return {
        k: v.detach().cpu()
        for k, v in state_dict.items()
        if (include_final_norm and k.startswith("model.norm.")) or k.startswith(prefixes)
    }


def save_trainable_slice(
    model: nn.Module,
    path: Path,
    trainable_start_layer: int,
    trainable_layers: tuple[int, ...] | None = None,
    include_final_norm: bool = True,
) -> None:
    """Persist only the adaptable weight slice on SSD (e.g., ~3.5 GB in bf16 for Llama-3-8B layers[2..9])."""
    path.parent.mkdir(parents=True, exist_ok=True)
    num_layers = int(model.config.num_hidden_layers)
    slc = trainable_slice_keys(
        model.state_dict(),
        trainable_start_layer,
        num_layers,
        trainable_layers=trainable_layers,
        include_final_norm=include_final_norm,
    )
    torch.save(slc, path)
    del slc
    gc.collect()


def load_trainable_slice(model: nn.Module, path: Path) -> None:
    """Reload an adaptable weight slice from SSD via mmap without touching frozen layers."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except TypeError:
        state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state
    if unexpected:
        raise RuntimeError(f"Unexpected keys while loading slice {path}: {unexpected[:4]}")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gc.collect()


def select_calibrated_cap(
    cal_by_cap: dict[str, dict[str, float]],
    caps: tuple[float, ...] = (0.3, 0.5, 0.7),
    min_success: float = 0.85,
    min_para_gt: float = 0.75,
) -> float:
    """Deterministically pick the cleanest non-over-editing 6L Frobenius cap.

    Picks the smallest cap achieving strong single-edit plasticity (``success_rate >= min_success``
    and ``para_gt >= min_para_gt``), preventing multi-layer over-editing and minimizing ``nb_kl``.
    Falls back cleanly to smallest cap with ``success_rate >= 0.75``, then best composite score.
    """
    ordered = sorted(float(c) for c in caps)
    qualifying = [
        c
        for c in ordered
        if str(c) in cal_by_cap
        and float(cal_by_cap[str(c)]["success_rate"]) >= min_success
        and float(cal_by_cap[str(c)]["para_gt"]) >= min_para_gt
    ]
    if qualifying:
        return qualifying[0]

    fallback = [
        c
        for c in ordered
        if str(c) in cal_by_cap and float(cal_by_cap[str(c)]["success_rate"]) >= 0.75
    ]
    if fallback:
        return fallback[0]

    best_cap = ordered[0]
    best_score = -1e9
    for c in ordered:
        row = cal_by_cap.get(str(c))
        if not row:
            continue
        score = float(row["success_rate"]) + 0.5 * float(row["para_gt"]) + 0.5 * float(row["nb_top1"]) - 0.1 * float(row["nb_kl"])
        if score > best_score:
            best_score = score
            best_cap = c
    return best_cap


def build_wikitext_chunks_for_tokenizer(
    tokenizer,
    split: str,
    seq_len: int,
    max_chunks: int,
    prepend_bos: bool = False,
) -> torch.Tensor:
    """Pack non-empty WikiText-2 lines into fixed-length blocks with optional BOS at chunk starts."""
    import datasets

    ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    token_buf: list[int] = []
    eos_id = int(tokenizer.eos_token_id)
    bos_id = int(tokenizer.bos_token_id) if (prepend_bos and tokenizer.bos_token_id is not None) else None
    body_len = seq_len - 1 if bos_id is not None else seq_len
    chunks: list[list[int]] = []
    for row in ds:
        text = row["text"].strip()
        if not text or text.startswith("="):
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        token_buf.extend(ids)
        token_buf.append(eos_id)
        while len(token_buf) >= body_len:
            body = token_buf[:body_len]
            token_buf = token_buf[body_len:]
            chunks.append(([bos_id] + body) if bos_id is not None else body)
            if len(chunks) >= max_chunks:
                return torch.tensor(chunks, dtype=torch.long)
    return torch.tensor(chunks, dtype=torch.long)
