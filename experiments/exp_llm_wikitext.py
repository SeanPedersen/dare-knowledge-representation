"""81M-Param Modern RoPE+SwiGLU Causal LLM with DREGA on Real Open-Domain Wikipedia (WikiText-103).

Downloads & BPE-tokenizes real Wikipedia articles strictly inside the remote Colab VM (zero local
transfers), then compares Vanilla 81M LLM vs. Factorization-only vs. Full DREGA (K=8x64D on
layers 4 & 5) across:
  1. Per-step learning speed, held-out WikiText validation PPL, and exact wall-clock overhead %
  2. Prompt/embedding perturbation robustness (PPL degradation + residual-stream drift)
  3. Real-text intrinsic incoherence & chimera detection (Article-Splice Chimera, 4-Chunk Shuffled
     Paragraph, Unigram Word-Salad) pitting DREGA single-pass energy against Perplexity/NLL, MSP, & kNN.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kr.llm import ModernDREGALLM, attention_diversity_loss
from kr.losses import (
    drega_ebm_loss,
    projection_orthogonality_loss,
    scale_free_factorization_loss,
)
from kr.metrics import auroc, knn_ood_scores, representation_diagnostics


@dataclass(frozen=True)
class LLMSpec:
    name: str
    drega_layers: tuple[int, ...] = ()
    num_slots: int = 8
    slot_dim: int = 64
    use_ebm: bool = False
    lambda_fac: float = 0.03
    lambda_ortho: float = 0.02
    lambda_div: float = 0.15
    lambda_rel: float = 0.05
    warmup_steps: int = 200
    dropout: float = 0.0


LLM_METHODS: tuple[LLMSpec, ...] = (
    LLMSpec(name="A_vanilla_81M"),
    # Regularized baseline for the data-constrained multi-epoch regime.
    LLMSpec(name="A_vanilla_drop01", dropout=0.1),
    LLMSpec(name="C0_fac_81M_v2", drega_layers=(4, 5), use_ebm=False),
    LLMSpec(
        name="C4_drega_81M_v2",
        drega_layers=(4, 5),
        num_slots=8,
        use_ebm=True,
        lambda_fac=0.03,
        lambda_ortho=0.02,
        lambda_div=0.15,
        lambda_rel=0.05,
    ),
    LLMSpec(
        name="C4b_drega_81M_mod",
        drega_layers=(4, 5),
        num_slots=8,
        use_ebm=True,
        lambda_fac=0.08,
        lambda_ortho=0.03,
        lambda_div=0.20,
        lambda_rel=0.10,
    ),
    LLMSpec(
        name="C4_k16_l2",
        drega_layers=(4, 5),
        num_slots=16,
        slot_dim=64,
        use_ebm=True,
        lambda_fac=0.03,
        lambda_ortho=0.02,
        lambda_div=0.15,
        lambda_rel=0.05,
    ),
    LLMSpec(
        name="C4_k16_all6",
        drega_layers=(0, 1, 2, 3, 4, 5),
        num_slots=16,
        slot_dim=64,
        use_ebm=True,
        lambda_fac=0.03,
        lambda_ortho=0.02,
        lambda_div=0.15,
        lambda_rel=0.05,
    ),
    LLMSpec(
        name="C4_k8_all6",
        drega_layers=(0, 1, 2, 3, 4, 5),
        num_slots=8,
        slot_dim=64,
        use_ebm=True,
        lambda_fac=0.03,
        lambda_ortho=0.02,
        lambda_div=0.15,
        lambda_rel=0.05,
    ),
)


def load_wikitext_tokens(cache_dir: Path, max_train_tokens: int = 20_000_000, full_validation: bool = False) -> tuple[Tensor, Tensor, int]:
    """Download & GPT-2 BPE tokenize WikiText-103 inside Colab VM; cache packed int32 tensors."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"wt103_gpt2_{max_train_tokens // 1_000_000}m{'_fullval' if full_validation else ''}.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        return blob["train"], blob["val"], int(blob["vocab_size"])

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    eos_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size

    print("Loading Salesforce/wikitext (wikitext-103-raw-v1) inside Colab VM...", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    def tokenize_split(split_name: str, limit: int | None) -> Tensor:
        ids: list[int] = []
        batch_texts: list[str] = []
        for row in ds[split_name]:
            txt = row["text"].strip()
            if len(txt) < 40:
                continue
            batch_texts.append(txt)
            if len(batch_texts) >= 256:
                encoded = tokenizer(batch_texts, add_special_tokens=False)["input_ids"]
                for seq in encoded:
                    ids.extend(seq)
                    ids.append(eos_id)
                batch_texts.clear()
                if limit is not None and len(ids) >= limit:
                    break
        if batch_texts and (limit is None or len(ids) < limit):
            encoded = tokenizer(batch_texts, add_special_tokens=False)["input_ids"]
            for seq in encoded:
                ids.extend(seq)
                ids.append(eos_id)
        if limit is not None:
            ids = ids[:limit]
        return torch.tensor(ids, dtype=torch.int32)

    train_toks = tokenize_split("train", max_train_tokens)
    val_toks = tokenize_split("validation", None if full_validation else 400_000)
    torch.save({"train": train_toks, "val": val_toks, "vocab_size": vocab_size}, cache_file)
    return train_toks, val_toks, vocab_size


def pack_blocks(tokens: Tensor, seq_len: int) -> Tensor:
    """Reshape flat 1D token stream into non-overlapping [N, seq_len] int64 blocks."""
    n_blocks = tokens.numel() // seq_len
    return tokens[: n_blocks * seq_len].view(n_blocks, seq_len).long()


def build_real_text_ood_splits(val_blocks: Tensor, seed: int = 42) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build 4 real-English 256-token evaluation sets from held-out WikiText validation articles:
      1. id_blocks: real contiguous 256-token Wikipedia passages
      2. chimera_splice: 128 tokens from article A + 128 tokens from distant article B
      3. chunk_shuffle: same 4 x 64-token chunks of an article in deranged order
      4. word_salad: unigram-sampled real WikiText tokens (exact same vocab freq, no structure)
    """
    gen = torch.Generator().manual_seed(seed)
    n, seq_len = val_blocks.shape
    half = seq_len // 2

    # Pick a distant partner (offset >= n//3) so spliced halves come from completely different articles.
    partner = (torch.arange(n) + max(1, n // 2)) % n
    chimera_splice = torch.cat([val_blocks[:, :half], val_blocks[partner, half:]], dim=1)

    # 4-chunk derangement (chunk order [2, 0, 3, 1] moves every chunk).
    q = seq_len // 4
    chunks = val_blocks.view(n, 4, q)
    chunk_shuffle = chunks[:, [2, 0, 3, 1], :].reshape(n, seq_len)

    # Unigram word salad drawn from the exact validation token pool.
    flat = val_blocks.reshape(-1)
    salad_idx = torch.randint(0, flat.numel(), (n, seq_len), generator=gen)
    word_salad = flat[salad_idx]
    return val_blocks, chimera_splice, chunk_shuffle, word_salad


@torch.no_grad()
def evaluate_val_ppl(model: ModernDREGALLM, val_blocks: Tensor, batch_size: int, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, val_blocks.shape[0], batch_size):
        batch = val_blocks[start : start + batch_size].to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _, _, _ = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += tgt.numel()
    return math.exp(min(20.0, total_loss / max(1, total_tokens)))


@torch.no_grad()
def score_passages(
    model: ModernDREGALLM,
    blocks: Tensor,
    ref_stats: dict[int, tuple[Tensor, Tensor]] | None,
    batch_size: int,
    device: torch.device,
) -> dict[str, Tensor]:
    """Return per-passage NLL (perplexity), MSP, pooled latent, and DREGA multi-layer energy."""
    model.eval()
    nll_l, msp_l, pool_l = [], [], []
    energy_by_layer: dict[int, list[Tensor]] = {l: [] for l in model.drega_layers}

    for start in range(0, blocks.shape[0], batch_size):
        batch = blocks[start : start + batch_size].to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, drega_slots, _, h_final = model(inp)
        logits_f = logits.float()
        tok_nll = F.cross_entropy(
            logits_f.reshape(-1, logits_f.shape[-1]),
            tgt.reshape(-1),
            reduction="none",
        ).view(batch.shape[0], -1)
        nll_l.append(tok_nll.mean(dim=-1))
        msp_l.append(-F.softmax(logits_f, dim=-1).max(dim=-1).values.mean(dim=-1))

        if model.drega_layers:
            pool_l.append(drega_slots[model.drega_layers[-1]].float().reshape(batch.shape[0], -1))
            if model.use_ebm:
                for l_idx in model.drega_layers:
                    e = model.drega_taps[str(l_idx)].ebm(drega_slots[l_idx].float())
                    energy_by_layer[l_idx].append(e)
        else:
            pool_l.append(h_final.float().mean(dim=1))

    out: dict[str, Tensor] = {
        "nll": torch.cat(nll_l),
        "msp": torch.cat(msp_l),
        "pooled": torch.cat(pool_l),
    }
    if model.drega_layers and model.use_ebm:
        z_terms = []
        for l_idx in model.drega_layers:
            e_all = torch.cat(energy_by_layer[l_idx])
            out[f"drega_E{l_idx}"] = e_all
            if ref_stats is not None:
                mu, sd = ref_stats[l_idx]
                z_terms.append((e_all - mu) / sd)
            else:
                z_terms.append(e_all)
        out["drega_energy"] = torch.stack(z_terms, dim=0).mean(dim=0)
    return out


@torch.no_grad()
def evaluate_embedding_noise(
    model: ModernDREGALLM,
    val_blocks: Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Measure WikiText PPL degradation & residual-stream drift under embedding perturbations."""
    model.eval()
    eval_blocks = val_blocks[:256]
    gen = torch.Generator(device=device).manual_seed(77)

    ppls, drifts = [], []
    for rel_sigma in (0.10, 0.20, 0.35):
        total_loss = 0.0
        total_tok = 0
        drift_vals = []
        for start in range(0, eval_blocks.shape[0], batch_size):
            batch = eval_blocks[start : start + batch_size].to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            base_emb = model.tok_emb(inp)
            emb_std = base_emb.std().clamp_min(1e-6)
            noisy_emb = base_emb + rel_sigma * emb_std * torch.randn(base_emb.shape, generator=gen, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, _, _, h_base = model.forward_from_embeddings(base_emb)
                logits_n, _, _, h_noisy = model.forward_from_embeddings(noisy_emb)
                loss = F.cross_entropy(logits_n.reshape(-1, logits_n.shape[-1]), tgt.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_tok += tgt.numel()
            drift = (1.0 - F.cosine_similarity(h_base.float(), h_noisy.float(), dim=-1)).mean().item()
            drift_vals.append(drift)

        ppls.append(math.exp(min(20.0, total_loss / max(1, total_tok))))
        drifts.append(sum(drift_vals) / len(drift_vals))

    return {
        "noise_ppl_010": ppls[0],
        "noise_ppl_020": ppls[1],
        "noise_ppl_035": ppls[2],
        "noise_drift_mean": sum(drifts) / len(drifts),
    }


def train_and_evaluate_seed(
    train_tokens: Tensor,
    val_blocks: Tensor,
    vocab_size: int,
    spec: LLMSpec,
    seed: int,
    total_steps: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_every: int = 300,
) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = ModernDREGALLM(
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        d_model=768,
        n_layer=6,
        n_head=12,
        mlp_hidden=2048,
        num_slots=spec.num_slots,
        slot_dim=spec.slot_dim,
        drega_layers=spec.drega_layers,
        use_ebm=spec.use_ebm,
        dropout=spec.dropout,
    ).to(device)

    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6

    # Standard modern LLM optimizer: weight decay on 2D weights, no decay on norms/biases/embeddings/DREGA heads.
    decay_params, nodecay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name and "drega_taps" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.01},
        ],
        lr=6e-4,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    lr_warmup = 100
    def lr_lambda(step: int) -> float:
        if step < lr_warmup:
            return (step + 1) / lr_warmup
        progress = (step - lr_warmup) / max(1, total_steps - lr_warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    max_start = train_tokens.numel() - (seq_len + 1)
    offsets = torch.arange(seq_len + 1, dtype=torch.long)
    num_drega = max(1, len(spec.drega_layers))

    milestones = set(range(eval_every, total_steps + 1, eval_every)) | {total_steps}
    curve: dict[int, tuple[float, float]] = {}
    train_probe_blocks = pack_blocks(train_tokens[: 512 * seq_len], seq_len)
    t_train_start = time.time()

    for step in range(1, total_steps + 1):
        model.train()
        starts = torch.randint(0, max_start, (batch_size,))
        batch = train_tokens[starts[:, None] + offsets[None, :]].long().to(device, non_blocking=True)
        inp, tgt = batch[:, :-1], batch[:, 1:]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, drega_slots, drega_attns, _ = model(inp)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))

        loss = ce_loss.float()
        if spec.drega_layers:
            ramp = 1.0 if spec.warmup_steps <= 0 else min(1.0, step / spec.warmup_steps)
            fac_sum = loss.new_tensor(0.0)
            ortho_sum = loss.new_tensor(0.0)
            div_sum = loss.new_tensor(0.0)
            rel_sum = loss.new_tensor(0.0)
            for l_idx in spec.drega_layers:
                live_slots = drega_slots[l_idx].float()  # [B, 8, 64]
                tap = model.drega_taps[str(l_idx)]
                # Combine live batch with detached FIFO queue (B_eff = 256 = 4*D) for low-noise stats.
                eff_slots = tap.slots_with_queue(live_slots)
                fac_sum = fac_sum + scale_free_factorization_loss(eff_slots)
                ortho_sum = ortho_sum + projection_orthogonality_loss(tap.proj_w.float())
                div_sum = div_sum + attention_diversity_loss(drega_attns[l_idx])
                if spec.use_ebm:
                    rel_l, _ = drega_ebm_loss(tap.ebm, eff_slots, margin=1.0)
                    rel_sum = rel_sum + rel_l
                tap.enqueue(live_slots)
            loss = loss + ramp * (
                spec.lambda_fac * (fac_sum / num_drega)
                + spec.lambda_ortho * (ortho_sum / num_drega)
                + spec.lambda_div * (div_sum / num_drega)
                + (spec.lambda_rel * (rel_sum / num_drega) if spec.use_ebm else 0.0)
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step in milestones:
            # Full validation set + fixed train probe: train-val gap exposes multi-epoch memorization.
            step_val = evaluate_val_ppl(model, val_blocks, batch_size=32, device=device)
            step_train = evaluate_val_ppl(model, train_probe_blocks, batch_size=32, device=device)
            curve[step] = (step_val, step_train)
            ppl_msg = f"      [{spec.name} s{step:04d}] val_ppl={step_val:.2f} train_ppl={step_train:.2f}"
            if spec.drega_layers:
                last_l = spec.drega_layers[-1]
                live_cka = representation_diagnostics(drega_slots[last_l].detach().float())["mean_inter_slot_cka"]
                live_div = attention_diversity_loss(drega_attns[last_l].detach()).item()
                ppl_msg += f" batch_cka={live_cka:.3f} attn_overlap={live_div:.3f}"
            print(ppl_msg, flush=True)

    train_seconds = time.time() - t_train_start

    # Full held-out evaluation.
    val_ppl = evaluate_val_ppl(model, val_blocks, batch_size=32, device=device)
    noise_metrics = evaluate_embedding_noise(model, val_blocks, batch_size=32, device=device)

    # Real-text OOD & chimeric incoherence detection on 512 held-out WikiText passages.
    eval_blocks = val_blocks[:512]
    id_b, splice_b, shuffle_b, salad_b = build_real_text_ood_splits(eval_blocks, seed=42)

    # Reference train passages (512 non-overlapping blocks from train) for z-scoring & kNN.
    ref_blocks = pack_blocks(train_tokens[: 512 * seq_len], seq_len)

    ref_stats = None
    if spec.drega_layers and spec.use_ebm:
        raw_ref = score_passages(model, ref_blocks, None, batch_size=32, device=device)
        ref_stats = {
            l_idx: (raw_ref[f"drega_E{l_idx}"].mean(), raw_ref[f"drega_E{l_idx}"].std().clamp_min(1e-6))
            for l_idx in spec.drega_layers
        }

    s_ref = score_passages(model, ref_blocks, ref_stats, batch_size=32, device=device)
    s_id = score_passages(model, id_b, ref_stats, batch_size=32, device=device)
    s_splice = score_passages(model, splice_b, ref_stats, batch_size=32, device=device)
    s_shuffle = score_passages(model, shuffle_b, ref_stats, batch_size=32, device=device)
    s_salad = score_passages(model, salad_b, ref_stats, batch_size=32, device=device)

    # Representation diagnostics on final layer slots.
    if spec.drega_layers:
        diag_slots = s_id["pooled"].view(id_b.shape[0], model.num_slots, model.slot_dim)
    else:
        diag_slots = s_id["pooled"].view(id_b.shape[0], 8, model.d_model // 8)
    diag = representation_diagnostics(diag_slots)

    knn_id = knn_ood_scores(s_ref["pooled"], s_id["pooled"], k=10)
    knn_sp = knn_ood_scores(s_ref["pooled"], s_splice["pooled"], k=10)
    knn_sh = knn_ood_scores(s_ref["pooled"], s_shuffle["pooled"], k=10)
    knn_sa = knn_ood_scores(s_ref["pooled"], s_salad["pooled"], k=10)

    best_step = min(curve, key=lambda s: curve[s][0])
    metrics: dict[str, float] = {
        "params_m": n_params_m,
        "train_sec": train_seconds,
        "val_ppl": val_ppl,
        "best_val_ppl": curve[best_step][0],
        "best_step": float(best_step),
        "final_train_ppl": curve[total_steps][1],
        "ppl_s300": curve.get(300, (float("nan"), 0.0))[0],
        "ppl_s600": curve.get(600, (float("nan"), 0.0))[0],
        "ppl_s900": curve.get(900, (float("nan"), 0.0))[0],
        **{f"val_ppl_s{s}": v for s, (v, _) in sorted(curve.items())},
        **{f"train_ppl_s{s}": t for s, (_, t) in sorted(curve.items())},
        **noise_metrics,
        **diag,
        "splice_nll": auroc(s_id["nll"], s_splice["nll"]),
        "splice_msp": auroc(s_id["msp"], s_splice["msp"]),
        "splice_knn": auroc(knn_id, knn_sp),
        "shuffle_nll": auroc(s_id["nll"], s_shuffle["nll"]),
        "shuffle_msp": auroc(s_id["msp"], s_shuffle["msp"]),
        "shuffle_knn": auroc(knn_id, knn_sh),
        "salad_nll": auroc(s_id["nll"], s_salad["nll"]),
        "salad_knn": auroc(knn_id, knn_sa),
    }
    if "drega_energy" in s_id:
        metrics["splice_drega"] = auroc(s_id["drega_energy"], s_splice["drega_energy"])
        metrics["shuffle_drega"] = auroc(s_id["drega_energy"], s_shuffle["drega_energy"])
        metrics["salad_drega"] = auroc(s_id["drega_energy"], s_salad["drega_energy"])
    return metrics


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        k: {
            "mean": statistics.mean(r[k] for r in runs),
            "std": statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0,
        }
        for k in runs[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="81M RoPE+SwiGLU LLM DREGA on WikiText-103")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--methods", type=str, default="", help="Optional comma-separated subset of method names")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/data/wt103"))
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp_llm_wikitext_results.json"))
    parser.add_argument("--train-tokens", type=int, default=20_000_000, help="Unique train tokens (subset => multi-epoch)")
    parser.add_argument("--eval-every", type=int, default=300)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"81M Modern LLM DREGA on WikiText-103 | device={device} seeds={args.seeds} "
        f"steps={args.steps} bs={args.batch_size} seq={args.seq_len} "
        f"({args.steps * args.batch_size * args.seq_len / 1e6:.1f}M tokens/run)",
        flush=True,
    )
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    train_tokens, val_tokens, vocab_size = load_wikitext_tokens(args.cache_dir, max_train_tokens=20_000_000)
    train_tokens = train_tokens[: args.train_tokens]
    val_blocks = pack_blocks(val_tokens, args.seq_len)
    epochs = args.steps * args.batch_size * args.seq_len / train_tokens.numel()
    print(
        f"Ready in {time.time() - t0:.1f}s | vocab={vocab_size} "
        f"train_toks={train_tokens.numel()/1e6:.1f}M (~{epochs:.1f} epochs) val_blocks={val_blocks.shape[0]}",
        flush=True,
    )

    selected = LLM_METHODS
    if args.methods.strip():
        wanted = [m.strip() for m in args.methods.split(",") if m.strip()]
        by_name = {m.name: m for m in LLM_METHODS}
        selected = tuple(by_name[name] for name in wanted if name in by_name)

    all_results: dict[str, dict[str, dict[str, float]]] = {}
    for spec in selected:
        t_m = time.time()
        runs = []
        for seed in range(args.seeds):
            res = train_and_evaluate_seed(
                train_tokens=train_tokens,
                val_blocks=val_blocks,
                vocab_size=vocab_size,
                spec=spec,
                seed=seed,
                total_steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                device=device,
                eval_every=args.eval_every,
            )
            runs.append(res)
            print(
                f"    [{spec.name}] seed={seed} ({res['train_sec']:.1f}s) | "
                f"ppl={res['val_ppl']:.2f} best={res['best_val_ppl']:.2f}@s{res['best_step']:.0f} "
                f"train={res['final_train_ppl']:.2f} "
                f"n020={res['noise_ppl_020']:.2f} drift={res['noise_drift_mean']:.3f} "
                f"cka={res['mean_inter_slot_cka']:.3f} "
                f"spD={res.get('splice_drega', float('nan')):.3f} spN={res['splice_nll']:.3f} "
                f"shD={res.get('shuffle_drega', float('nan')):.3f} shN={res['shuffle_nll']:.3f}",
                flush=True,
            )
        s = summarize(runs)
        all_results[spec.name] = s
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "device": str(device),
                    "seeds": args.seeds,
                    "steps": args.steps,
                    "batch_size": args.batch_size,
                    "seq_len": args.seq_len,
                    "train_tokens": int(train_tokens.numel()),
                    "methods": [asdict(m) for m in LLM_METHODS],
                    "results": all_results,
                },
                indent=2,
            )
        )
        print(
            f"  done {spec.name:<15} ({time.time() - t_m:5.1f}s) | "
            f"params={s['params_m']['mean']:.1f}M time={s['train_sec']['mean']:.1f}s "
            f"valPPL={s['val_ppl']['mean']:.2f} n020={s['noise_ppl_020']['mean']:.2f} "
            f"spD={s.get('splice_drega', {}).get('mean', float('nan')):.3f} spN={s['splice_nll']['mean']:.3f} "
            f"shD={s.get('shuffle_drega', {}).get('mean', float('nan')):.3f} shN={s['shuffle_nll']['mean']:.3f}",
            flush=True,
        )

    print(f"\nFinished 81M LLM WikiText-103 in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
