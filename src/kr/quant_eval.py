"""Post-training quantization (W8A8 / W4A16 / W4A8), outlier diagnostics, and MC benchmarks.

Provides zero-dependency fake-quantization evaluators for Transformer linear layers
(preserving original weights cleanly on exit), SwiGLU key outlier kurtosis/max-to-RMS
measurements, and length-normalized log-likelihood multiple-choice evaluation for
ARC-Easy, HellaSwag, and MMLU.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .qwen_scratch import amp_dtype_safe, evaluate_wikitext_ppl_safe


def quantize_weight_symmetric(weight: Tensor, bits: int, group_size: int | None = None) -> Tensor:
    """Symmetric RTN fake-quantization for a 2D Linear weight ``[out, in]``."""
    w = weight.detach().float()
    qmax = float((1 << (bits - 1)) - 1)  # 127 for int8, 7 for int4
    out_f, in_f = w.shape
    if group_size is not None and group_size > 0 and in_f % group_size == 0:
        w_g = w.reshape(out_f, in_f // group_size, group_size)
        scale = w_g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        q = torch.clamp(torch.round(w_g / scale), -qmax, qmax) * scale
        return q.reshape(out_f, in_f).to(dtype=weight.dtype)
    scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    return q.to(dtype=weight.dtype)


def quantize_activation_per_token(x: Tensor, bits: int = 8) -> Tensor:
    """Symmetric per-token RTN fake-quantization along the last feature dimension."""
    qmax = float((1 << (bits - 1)) - 1)
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(xf / scale), -qmax, qmax) * scale
    return q.to(dtype=x.dtype)


def _iter_transformer_linears(model: nn.Module) -> list[nn.Linear]:
    """Return all ``nn.Linear`` projections inside ``model.model.layers`` (excluding embeddings/lm_head)."""
    linears: list[nn.Linear] = []
    for layer in model.model.layers:
        for mod in layer.modules():
            if isinstance(mod, nn.Linear):
                linears.append(mod)
    return linears


@contextmanager
def quantized_model_context(
    model: nn.Module,
    w_bits: int | None = None,
    w_group_size: int | None = None,
    a_bits: int | None = None,
) -> Iterator[None]:
    """Temporarily apply RTN weight and/or per-token activation quantization, restoring exact weights on exit."""
    linears = _iter_transformer_linears(model)
    originals: list[Tensor] = []
    handles = []
    try:
        if w_bits is not None:
            with torch.no_grad():
                for lin in linears:
                    originals.append(lin.weight.detach().clone())
                    lin.weight.copy_(quantize_weight_symmetric(lin.weight, bits=w_bits, group_size=w_group_size))
        if a_bits is not None:
            def _act_pre_hook(_mod, inputs):
                if not inputs:
                    return inputs
                return (quantize_activation_per_token(inputs[0], bits=a_bits), *inputs[1:])

            for lin in linears:
                handles.append(lin.register_forward_pre_hook(_act_pre_hook))
        yield
    finally:
        for h in handles:
            h.remove()
        if originals:
            with torch.no_grad():
                for lin, orig in zip(linears, originals):
                    lin.weight.copy_(orig)


@torch.no_grad()
def measure_activation_outliers(
    model: nn.Module,
    val_chunks: Tensor,
    layer_indices: tuple[int, ...],
    device: torch.device,
    max_chunks: int = 32,
    batch_size: int = 8,
) -> dict[str, dict[str, float]]:
    """Measure SwiGLU key and residual activation outlier statistics (max/RMS ratio & excess kurtosis)."""
    model.eval()
    dtype = amp_dtype_safe(device)
    cap_k: dict[int, Tensor] = {}
    cap_h: dict[int, Tensor] = {}
    handles = []
    for l in layer_indices:
        def _kh(_m, inp, idx=l):
            cap_k[idx] = inp[0]

        def _hh(_m, _inp, out, idx=l):
            cap_h[idx] = out[0] if isinstance(out, tuple) else out

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_kh))
        handles.append(model.model.layers[l].register_forward_hook(_hh))

    stats_acc = {
        l: {"k_ratio": [], "k_kurt": [], "k_absmax": [], "h_ratio": [], "h_kurt": []}
        for l in layer_indices
    }
    try:
        n_chunks = min(len(val_chunks), max_chunks)
        for start in range(0, n_chunks, batch_size):
            batch = val_chunks[start : start + batch_size].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                model(input_ids=batch[:, :-1], use_cache=False)
            for l in layer_indices:
                k = cap_k[l].detach().float().reshape(-1, cap_k[l].shape[-1])
                h = cap_h[l].detach().float().reshape(-1, cap_h[l].shape[-1])
                k_rms = k.square().mean(dim=-1).sqrt().clamp_min(1e-6)
                k_max = k.abs().amax(dim=-1)
                k_m2 = k.square().mean(dim=-1).clamp_min(1e-8)
                k_m4 = k.pow(4).mean(dim=-1)
                stats_acc[l]["k_ratio"].append(float((k_max / k_rms).mean().item()))
                stats_acc[l]["k_kurt"].append(float((k_m4 / (k_m2 * k_m2)).mean().item()))
                stats_acc[l]["k_absmax"].append(float(k_max.amax().item()))

                h_rms = h.square().mean(dim=-1).sqrt().clamp_min(1e-6)
                h_max = h.abs().amax(dim=-1)
                h_m2 = h.square().mean(dim=-1).clamp_min(1e-8)
                h_m4 = h.pow(4).mean(dim=-1)
                stats_acc[l]["h_ratio"].append(float((h_max / h_rms).mean().item()))
                stats_acc[l]["h_kurt"].append(float((h_m4 / (h_m2 * h_m2)).mean().item()))
            cap_k.clear()
            cap_h.clear()
    finally:
        for h in handles:
            h.remove()

    out: dict[str, dict[str, float]] = {}
    for l, acc in stats_acc.items():
        n = max(1, len(acc["k_ratio"]))
        out[str(l)] = {
            "key_max_to_rms": round(sum(acc["k_ratio"]) / n, 3),
            "key_kurtosis": round(sum(acc["k_kurt"]) / n, 3),
            "key_absmax": round(max(acc["k_absmax"]) if acc["k_absmax"] else 0.0, 3),
            "res_max_to_rms": round(sum(acc["h_ratio"]) / n, 3),
            "res_kurtosis": round(sum(acc["h_kurt"]) / n, 3),
        }
    return out


@torch.no_grad()
def evaluate_quantization_suite(
    model: nn.Module,
    val_chunks: Tensor,
    layer_indices: tuple[int, ...],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, object]:
    """Evaluate FP16/BF16 baseline plus W8A8, W4A16 (g128 & per-ch), and W4A8 PPL & outliers."""
    base_ppl = evaluate_wikitext_ppl_safe(model, val_chunks, device, batch_size=batch_size)
    outliers = measure_activation_outliers(model, val_chunks, layer_indices, device, max_chunks=min(32, len(val_chunks)), batch_size=min(8, batch_size))

    configs = (
        ("w8a8", 8, None, 8),
        ("w4a16_g128", 4, 128, None),
        ("w4a16_perch", 4, None, None),
        ("w4a8_g128", 4, 128, 8),
    )
    ppls: dict[str, dict[str, float]] = {"fp": {"ppl": round(base_ppl, 4), "delta_ppl": 0.0, "rel_pct": 0.0}}
    for name, wb, gs, ab in configs:
        with quantized_model_context(model, w_bits=wb, w_group_size=gs, a_bits=ab):
            qppl = evaluate_wikitext_ppl_safe(model, val_chunks, device, batch_size=batch_size)
        delta = qppl - base_ppl
        ppls[name] = {
            "ppl": round(qppl, 4),
            "delta_ppl": round(delta, 4),
            "rel_pct": round(100.0 * delta / max(1e-6, base_ppl), 2),
        }
    return {"quant_ppl": ppls, "outliers": outliers}


@torch.no_grad()
def score_mc_examples(
    model: nn.Module,
    tokenizer,
    examples: list[dict],
    device: torch.device,
    prepend_bos: bool = True,
) -> float:
    """Zero-shot length-normalized log-likelihood multiple-choice accuracy.

    Each item in ``examples`` has ``{"prompt": str, "choices": list[str], "label": int}``.
    """
    model.eval()
    dtype = amp_dtype_safe(device)
    bos = [int(tokenizer.bos_token_id)] if (prepend_bos and tokenizer.bos_token_id is not None) else []
    correct = 0
    total = 0

    for ex in examples:
        prompt_ids = bos + tokenizer.encode(ex["prompt"], add_special_tokens=False)
        if not prompt_ids:
            continue
        best_score = float("-inf")
        best_idx = 0
        for idx, choice in enumerate(ex["choices"]):
            c_ids = tokenizer.encode(choice, add_special_tokens=False)
            if not c_ids:
                continue
            seq = prompt_ids + c_ids
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=inp, use_cache=False).logits[0]
            start = len(prompt_ids) - 1
            choice_logits = logits[start : start + len(c_ids)].float()
            choice_tgt = tgt[start : start + len(c_ids)]
            log_probs = F.log_softmax(choice_logits, dim=-1)
            score = float(log_probs[torch.arange(len(c_ids), device=device), choice_tgt].mean().item())
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx == int(ex["label"]):
            correct += 1
        total += 1
    return correct / max(1, total)


def load_standard_mc_suite(
    arc_n: int = 200,
    hellaswag_n: int = 200,
    mmlu_n: int = 300,
) -> dict[str, list[dict]]:
    """Load deterministic subsets of ARC-Easy, HellaSwag, and MMLU for fast capability parity checks."""
    from datasets import load_dataset

    suite: dict[str, list[dict]] = {}

    # 1. ARC-Easy (validation)
    try:
        ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
        arc_ex: list[dict] = []
        for row in ds_arc:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans = row["answerKey"]
            if ans not in labels:
                continue
            arc_ex.append(
                {
                    "prompt": f"Question: {row['question'].strip()}\nAnswer:",
                    "choices": [" " + t.strip() for t in texts],
                    "label": labels.index(ans),
                }
            )
            if len(arc_ex) >= arc_n:
                break
        suite["arc_easy"] = arc_ex
    except Exception as exc:
        print(f"WARN: failed to load ARC-Easy: {exc}", flush=True)

    # 2. HellaSwag (validation)
    try:
        ds_hs = load_dataset("Rowan/hellaswag", split="validation")
        hs_ex: list[dict] = []
        for row in ds_hs:
            lbl = row.get("label", "")
            if lbl not in ("0", "1", "2", "3", 0, 1, 2, 3):
                continue
            hs_ex.append(
                {
                    "prompt": row["ctx"].strip(),
                    "choices": [" " + e.strip() for e in row["endings"]],
                    "label": int(lbl),
                }
            )
            if len(hs_ex) >= hellaswag_n:
                break
        suite["hellaswag"] = hs_ex
    except Exception as exc:
        print(f"WARN: failed to load HellaSwag: {exc}", flush=True)

    # 3. MMLU (cais/mmlu all validation/test)
    try:
        ds_mmlu = load_dataset("cais/mmlu", "all", split="validation")
        step = max(1, len(ds_mmlu) // max(1, mmlu_n))
        mmlu_ex: list[dict] = []
        letters = ("A", "B", "C", "D")
        for idx in range(0, len(ds_mmlu), step):
            row = ds_mmlu[idx]
            opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
            mmlu_ex.append(
                {
                    "prompt": f"Question: {row['question'].strip()}\n{opts}\nAnswer:",
                    "choices": [f" {letters[i]}" for i in range(len(row["choices"]))],
                    "label": int(row["answer"]),
                }
            )
            if len(mmlu_ex) >= mmlu_n:
                break
        suite["mmlu"] = mmlu_ex
    except Exception as exc:
        print(f"WARN: failed to load MMLU: {exc}", flush=True)

    return suite
