"""Transformer DREGA Transfer: 4-Layer Causal GPT on Factual Biography/QA Corpus.

Evaluates Vanilla GPT vs. Multi-Layer ANNA vs. Factorization-only vs. DREGA (L2_last_two, K=8x64D)
vs. DREGA + ANNA across all 3 pillars:
  1. Learning speed & held-out factual QA generalization (unseen QA prompts on trained bios)
  2. Perturbation robustness (embedding noise AURC + residual-stream drift)
  3. Intrinsic hallucination / chimeric-fact detection (True vs. Full Chimera, Subtle 2-Attr Swap,
     and Unknown Entity statements — comparing DREGA energy vs. Perplexity/NLL, MSP, and Latent kNN).
"""

from __future__ import annotations

import argparse
import json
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

from kr.lm import DREGAGPT, FactualLMCorpus, build_factual_lm_corpus
from kr.losses import (
    anna_loss,
    drega_ebm_loss,
    projection_orthogonality_loss,
    scale_free_factorization_loss,
)
from kr.metrics import auroc, knn_ood_scores, representation_diagnostics


@dataclass(frozen=True)
class LMSpec:
    name: str
    drega_layers: tuple[int, ...] = ()
    use_ebm: bool = False
    use_anna: bool = False
    lambda_anna: float = 0.05
    lambda_fac: float = 0.2
    lambda_ortho: float = 0.05
    lambda_rel: float = 0.15
    warmup_steps: int = 200


LM_METHODS: tuple[LMSpec, ...] = (
    LMSpec(name="A_vanilla_gpt"),
    LMSpec(name="B_ml_anna_gpt", use_anna=True),
    LMSpec(name="C0_fac_l2_k8", drega_layers=(2, 3), use_ebm=False),
    LMSpec(name="C4_drega_l2_k8", drega_layers=(2, 3), use_ebm=True),
    LMSpec(name="D_drega_plus_anna", drega_layers=(2, 3), use_ebm=True, use_anna=True),
)


@torch.no_grad()
def eval_qa_accuracy(model: DREGAGPT, corpus: FactualLMCorpus, device: torch.device) -> float:
    """Accuracy of next-token prediction at the exact answer slot of held-out QA prompts."""
    model.eval()
    ids = corpus.val_qa_ids.to(device)
    ans_pos = corpus.val_qa_ans_pos.to(device)
    ans_tok = corpus.val_qa_ans_tok.to(device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, _, _ = model(ids)
    # Predict token at ans_pos from logits at ans_pos - 1.
    row_idx = torch.arange(ids.shape[0], device=device)
    pred = logits[row_idx, ans_pos - 1].float().argmax(dim=-1)
    return (pred == ans_tok).float().mean().item()


@torch.no_grad()
def eval_lm_perturbation_robustness(
    model: DREGAGPT,
    corpus: FactualLMCorpus,
    device: torch.device,
) -> dict[str, float]:
    """Measure held-out QA accuracy retention and final-layer drift under input embedding noise."""
    model.eval()
    ids = corpus.val_qa_ids.to(device)
    ans_pos = corpus.val_qa_ans_pos.to(device)
    ans_tok = corpus.val_qa_ans_tok.to(device)
    row_idx = torch.arange(ids.shape[0], device=device)

    base_emb = model.embed_inputs(ids)
    emb_std = base_emb.std().clamp_min(1e-6)
    _, _, base_h = model.forward_from_embeddings(base_emb)
    base_ans_h = base_h[-1][row_idx, ans_pos - 1].float()

    gen = torch.Generator(device=device).manual_seed(77)
    accs, drifts = [], []
    for rel_sigma in (0.15, 0.30, 0.50):
        noisy_emb = base_emb + rel_sigma * emb_std * torch.randn(base_emb.shape, generator=gen, device=device)
        logits, _, h_list = model.forward_from_embeddings(noisy_emb)
        pred = logits[row_idx, ans_pos - 1].float().argmax(dim=-1)
        accs.append((pred == ans_tok).float().mean().item())
        drift = (1.0 - F.cosine_similarity(base_ans_h, h_list[-1][row_idx, ans_pos - 1].float(), dim=-1)).mean().item()
        drifts.append(drift)

    return {
        "qa_noise_aurc": sum(accs) / len(accs),
        "qa_latent_drift": sum(drifts) / len(drifts),
    }


@torch.no_grad()
def score_fact_statements(
    model: DREGAGPT,
    seq_ids: Tensor,
    score_mask: Tensor,
    ref_energy_stats: dict[int, tuple[Tensor, Tensor]] | None,
    device: torch.device,
) -> dict[str, Tensor]:
    """Compute per-statement NLL (perplexity), MSP, final pooled hidden, and DREGA multi-layer energy."""
    model.eval()
    ids = seq_ids.to(device)
    mask = score_mask.to(device)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, drega_slots, h_list = model(ids)
    logits_f = logits.float()

    # Next-token NLL & negative max softmax prob averaged over the predicate/attribute positions.
    shift_logits = logits_f[:, :-1, :]
    shift_targets = ids[:, 1:]
    shift_mask = mask[:, 1:].float()
    tok_nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_targets.reshape(-1),
        reduction="none",
    ).view(ids.shape[0], -1)
    nll_score = (tok_nll * shift_mask).sum(dim=-1) / shift_mask.sum(dim=-1).clamp_min(1.0)

    probs = F.softmax(shift_logits, dim=-1).max(dim=-1).values
    msp_score = (-probs * shift_mask).sum(dim=-1) / shift_mask.sum(dim=-1).clamp_min(1.0)

    # Masked mean pooled final hidden vector for latent kNN baseline.
    m3 = mask.unsqueeze(-1).float()
    pooled_h = (h_list[-1].float() * m3).sum(dim=1) / m3.sum(dim=1).clamp_min(1.0)

    out: dict[str, Tensor] = {
        "nll": nll_score,
        "msp": msp_score,
        "pooled_h": pooled_h,
    }

    if model.drega_layers and model.use_ebm:
        per_layer_e: dict[int, Tensor] = {}
        z_terms: list[Tensor] = []
        for layer_idx in model.drega_layers:
            slots = drega_slots[layer_idx].float()  # [B, T, K, D]
            b, t, k, d = slots.shape
            tok_e = model.drega_taps[str(layer_idx)].ebm(slots.reshape(b * t, k, d)).view(b, t)
            stmt_e = (tok_e * mask.float()).sum(dim=-1) / mask.float().sum(dim=-1).clamp_min(1.0)
            per_layer_e[layer_idx] = stmt_e
            if ref_energy_stats is not None:
                mu, sd = ref_energy_stats[layer_idx]
                z_terms.append((stmt_e - mu) / sd)
            else:
                z_terms.append(stmt_e)
        out["drega_energy"] = torch.stack(z_terms, dim=0).mean(dim=0)
        for layer_idx, e_val in per_layer_e.items():
            out[f"drega_E{layer_idx}"] = e_val

    return out


def train_and_evaluate_seed(
    corpus: FactualLMCorpus,
    spec: LMSpec,
    seed: int,
    total_steps: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = DREGAGPT(
        vocab_size=len(corpus.vocab),
        max_seq_len=corpus.seq_len,
        d_model=512,
        n_layer=4,
        n_head=8,
        num_slots=8,
        drega_layers=spec.drega_layers,
        use_ebm=spec.use_ebm,
        ebm_normalize=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=3e-5)

    train_ids = corpus.train_ids.to(device)
    n_train = train_ids.shape[0]
    pad_id = corpus.pad_id
    use_bf16 = device.type == "cuda"

    milestones = {400: 0.0, 800: 0.0, 1200: 0.0, total_steps: 0.0}
    num_drega = max(1, len(spec.drega_layers))

    for step in range(1, total_steps + 1):
        model.train()
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        batch = train_ids[idx]
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        valid_mask = inp != pad_id

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, drega_slots, h_list = model(inp)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=pad_id)

        loss = ce_loss.float()
        ramp = 1.0 if spec.warmup_steps <= 0 else min(1.0, step / spec.warmup_steps)

        # Subsample 256 valid non-pad tokens per step for fast, scale-invariant DREGA & ANNA ops.
        flat_valid = valid_mask.reshape(-1).nonzero(as_tuple=True)[0]
        if flat_valid.numel() > 256:
            sel = flat_valid[torch.randperm(flat_valid.numel(), device=device)[:256]]
        else:
            sel = flat_valid

        if spec.use_anna and spec.lambda_anna > 0.0 and sel.numel() > 16:
            a_losses = []
            for layer_idx, k_nn in ((1, 16), (2, 8), (3, 4)):
                if layer_idx in drega_slots:
                    s_flat = drega_slots[layer_idx].float().reshape(-1, model.num_slots, model.slot_dim)[sel]
                    a_losses.append(anna_loss(s_flat, k_neighbors=k_nn))
                else:
                    h_flat = h_list[layer_idx].float().reshape(-1, model.d_model)[sel]
                    a_losses.append(anna_loss(h_flat, k_neighbors=k_nn))
            loss = loss + (ramp * spec.lambda_anna) * (sum(a_losses) / len(a_losses))

        if spec.drega_layers and sel.numel() > 16:
            fac_sum = loss.new_tensor(0.0)
            ortho_sum = loss.new_tensor(0.0)
            rel_sum = loss.new_tensor(0.0)
            for layer_idx in spec.drega_layers:
                s_tok = drega_slots[layer_idx].float().reshape(-1, model.num_slots, model.slot_dim)[sel]
                tap = model.drega_taps[str(layer_idx)]
                fac_sum = fac_sum + scale_free_factorization_loss(s_tok)
                if tap.latent.weight is not None:
                    ortho_sum = ortho_sum + projection_orthogonality_loss(tap.latent.weight.float())
                if spec.use_ebm:
                    rel_l, _ = drega_ebm_loss(tap.ebm, s_tok, margin=1.0)
                    rel_sum = rel_sum + rel_l
            loss = loss + ramp * (
                spec.lambda_fac * (fac_sum / num_drega)
                + spec.lambda_ortho * (ortho_sum / num_drega)
                + (spec.lambda_rel * (rel_sum / num_drega) if spec.use_ebm else 0.0)
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step in milestones:
            milestones[step] = eval_qa_accuracy(model, corpus, device)

    # Final evaluation: QA recall, perturbation robustness, representation diagnostics, & hallucination OOD.
    qa_acc = milestones[total_steps]
    robust = eval_lm_perturbation_robustness(model, corpus, device)

    # Compute reference stats on true facts for z-scoring DREGA layers & kNN reference.
    model.eval()
    with torch.no_grad():
        _, true_slots, true_h = model(corpus.fact_true_ids.to(device))
        mask_f = corpus.fact_score_mask.to(device)
        if spec.drega_layers:
            last_drega = spec.drega_layers[-1]
            diag_slots = true_slots[last_drega].float()[mask_f]
        else:
            diag_slots = true_h[-1].float()[mask_f].view(-1, model.num_slots, model.slot_dim)
        # Subsample 2,000 token states for fast SVD/CKA diagnostics.
        diag_sub = diag_slots[: min(2000, diag_slots.shape[0])]
        diag = representation_diagnostics(diag_sub)

        ref_stats: dict[int, tuple[Tensor, Tensor]] | None = None
        if spec.drega_layers and spec.use_ebm:
            ref_stats = {}
            raw_true = score_fact_statements(model, corpus.fact_true_ids, corpus.fact_score_mask, None, device)
            for layer_idx in spec.drega_layers:
                e = raw_true[f"drega_E{layer_idx}"]
                ref_stats[layer_idx] = (e.mean(), e.std().clamp_min(1e-6))

        s_true = score_fact_statements(model, corpus.fact_true_ids, corpus.fact_score_mask, ref_stats, device)
        s_chim_full = score_fact_statements(model, corpus.fact_chimera_full_ids, corpus.fact_score_mask, ref_stats, device)
        s_chim_swap = score_fact_statements(model, corpus.fact_chimera_swap_ids, corpus.fact_score_mask, ref_stats, device)
        s_unknown = score_fact_statements(model, corpus.fact_unknown_ids, corpus.fact_score_mask, ref_stats, device)

        # Leave-one-out kNN reference from true pooled statement embeddings (first half ref, second half eval
        # — or use training biographies as reference so zero self-match bias!).
        train_bio_ids = corpus.train_ids[::8]  # subsample ~300 training sequences
        train_bio_mask = train_bio_ids != pad_id
        s_ref = score_fact_statements(model, train_bio_ids, train_bio_mask, ref_stats, device)

        knn_true = knn_ood_scores(s_ref["pooled_h"], s_true["pooled_h"], k=5)
        knn_cf = knn_ood_scores(s_ref["pooled_h"], s_chim_full["pooled_h"], k=5)
        knn_cs = knn_ood_scores(s_ref["pooled_h"], s_chim_swap["pooled_h"], k=5)
        knn_unk = knn_ood_scores(s_ref["pooled_h"], s_unknown["pooled_h"], k=5)

    metrics: dict[str, float] = {
        "qa_acc": qa_acc,
        "qa_s400": milestones[400],
        "qa_s800": milestones[800],
        "qa_s1200": milestones[1200],
        **robust,
        **diag,
        "chim_full_nll": auroc(s_true["nll"], s_chim_full["nll"]),
        "chim_full_msp": auroc(s_true["msp"], s_chim_full["msp"]),
        "chim_full_knn": auroc(knn_true, knn_cf),
        "chim_swap_nll": auroc(s_true["nll"], s_chim_swap["nll"]),
        "chim_swap_msp": auroc(s_true["msp"], s_chim_swap["msp"]),
        "chim_swap_knn": auroc(knn_true, knn_cs),
        "unknown_nll": auroc(s_true["nll"], s_unknown["nll"]),
        "unknown_msp": auroc(s_true["msp"], s_unknown["msp"]),
        "unknown_knn": auroc(knn_true, knn_unk),
    }
    if "drega_energy" in s_true:
        metrics["chim_full_drega"] = auroc(s_true["drega_energy"], s_chim_full["drega_energy"])
        metrics["chim_swap_drega"] = auroc(s_true["drega_energy"], s_chim_swap["drega_energy"])
        metrics["unknown_drega"] = auroc(s_true["drega_energy"], s_unknown["drega_energy"])
    return metrics


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        k: {
            "mean": statistics.mean(r[k] for r in runs),
            "std": statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0,
        }
        for k in runs[0]
    }


def print_table(results: dict[str, dict[str, dict[str, float]]]) -> None:
    print("\n=== Transformer (4-Layer Causal GPT) DREGA Transfer — Factual LM ===")
    header = (
        f"{'Method':<18} | {'QA':>5} {'s400':>5} {'s800':>5} {'s1200':>5} | {'CKA':>5} | "
        f"{'Nois':>5} {'Drft':>5} | {'CF_D':>5} {'CF_N':>5} {'CF_k':>5} | "
        f"{'SW_D':>5} {'SW_N':>5} | {'UK_D':>5} {'UK_N':>5}"
    )
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        def f5(k: str) -> str: return f"{s[k]['mean']:5.3f}" if k in s else f"{'---':>5}"
        print(
            f"{name:<18} | {s['qa_acc']['mean']:5.3f} {s['qa_s400']['mean']:5.3f} "
            f"{s['qa_s800']['mean']:5.3f} {s['qa_s1200']['mean']:5.3f} | "
            f"{s['mean_inter_slot_cka']['mean']:5.3f} | "
            f"{s['qa_noise_aurc']['mean']:5.3f} {s['qa_latent_drift']['mean']:5.3f} | "
            f"{f5('chim_full_drega')} {s['chim_full_nll']['mean']:5.3f} {s['chim_full_knn']['mean']:5.3f} | "
            f"{f5('chim_swap_drega')} {s['chim_swap_nll']['mean']:5.3f} | "
            f"{f5('unknown_drega')} {s['unknown_nll']['mean']:5.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Transformer DREGA Factual LM experiment")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp_lm_drega_results.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Transformer DREGA LM on device={device} (seeds={args.seeds}, steps={args.steps})", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    corpus = build_factual_lm_corpus(num_known_people=320, num_unknown_people=60, seed=42)
    print(
        f"Built factual corpus: vocab={len(corpus.vocab)} seq_len={corpus.seq_len} "
        f"train={corpus.train_ids.shape[0]} val_qa={corpus.val_qa_ids.shape[0]}",
        flush=True,
    )

    all_results: dict[str, dict[str, dict[str, float]]] = {}
    for spec in LM_METHODS:
        t_m = time.time()
        runs = [
            train_and_evaluate_seed(
                corpus=corpus,
                spec=spec,
                seed=seed,
                total_steps=args.steps,
                batch_size=args.batch_size,
                device=device,
            )
            for seed in range(args.seeds)
        ]
        summary = summarize(runs)
        all_results[spec.name] = summary
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "device": str(device),
                    "seeds": args.seeds,
                    "steps": args.steps,
                    "vocab_size": len(corpus.vocab),
                    "methods": [asdict(m) for m in LM_METHODS],
                    "results": all_results,
                },
                indent=2,
            )
        )
        print(
            f"  done {spec.name:<18} ({time.time() - t_m:5.1f}s) | "
            f"qa={summary['qa_acc']['mean']:.3f} s800={summary['qa_s800']['mean']:.3f} "
            f"cka={summary['mean_inter_slot_cka']['mean']:.3f} "
            f"noise={summary['qa_noise_aurc']['mean']:.3f} drift={summary['qa_latent_drift']['mean']:.3f} "
            f"CF_D={summary.get('chim_full_drega', {}).get('mean', float('nan')):.3f} "
            f"CF_N={summary['chim_full_nll']['mean']:.3f} "
            f"SW_D={summary.get('chim_swap_drega', {}).get('mean', float('nan')):.3f} "
            f"UK_D={summary.get('unknown_drega', {}).get('mean', float('nan')):.3f}",
            flush=True,
        )

    print_table(all_results)
    print(f"\nFinished Transformer DREGA LM in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
