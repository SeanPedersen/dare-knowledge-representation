"""Transformer DREGA V2: Residual-Preserving Sequence-Attention Slots on Factual Causal GPT.

Fixes V1's residual-stream overwrite bug by using pure end-to-end SequenceSlotDREGATap
(the exact 1D sequence analog of CNN Pre-GAP Spatial Attention Slots) on layers (2, 3),
so each of K=8 slots pools distinct semantic spans (entity, profession, city, tool, work)
while leaving the Transformer residual highway intact.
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

from kr.lm import FactualLMCorpus, SequenceDREGAGPT, build_factual_lm_corpus
from kr.losses import (
    anna_loss,
    drega_ebm_loss,
    projection_orthogonality_loss,
    scale_free_factorization_loss,
)
from kr.metrics import auroc, knn_ood_scores, representation_diagnostics


@dataclass(frozen=True)
class LMV2Spec:
    name: str
    drega_layers: tuple[int, ...] = ()
    use_ebm: bool = False
    use_anna: bool = False
    lambda_anna: float = 0.05
    lambda_fac: float = 0.2
    lambda_ortho: float = 0.05
    lambda_rel: float = 0.15
    warmup_steps: int = 200


LM_V2_METHODS: tuple[LMV2Spec, ...] = (
    LMV2Spec(name="A_vanilla_gpt"),
    LMV2Spec(name="C0_seqslot_fac", drega_layers=(2, 3), use_ebm=False),
    LMV2Spec(name="C4_seqslot_drega", drega_layers=(2, 3), use_ebm=True),
    LMV2Spec(name="D_seqslot_drega_anna", drega_layers=(2, 3), use_ebm=True, use_anna=True),
)


@torch.no_grad()
def eval_qa_accuracy(model: SequenceDREGAGPT, corpus: FactualLMCorpus, device: torch.device) -> float:
    model.eval()
    ids = corpus.val_qa_ids.to(device)
    valid = ids != corpus.pad_id
    ans_pos = corpus.val_qa_ans_pos.to(device)
    ans_tok = corpus.val_qa_ans_tok.to(device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, _, _ = model(ids, valid)
    row_idx = torch.arange(ids.shape[0], device=device)
    pred = logits[row_idx, ans_pos - 1].float().argmax(dim=-1)
    return (pred == ans_tok).float().mean().item()


@torch.no_grad()
def eval_lm_robustness(model: SequenceDREGAGPT, corpus: FactualLMCorpus, device: torch.device) -> dict[str, float]:
    model.eval()
    ids = corpus.val_qa_ids.to(device)
    valid = ids != corpus.pad_id
    ans_pos = corpus.val_qa_ans_pos.to(device)
    ans_tok = corpus.val_qa_ans_tok.to(device)
    row_idx = torch.arange(ids.shape[0], device=device)

    base_emb = model.embed_inputs(ids)
    emb_std = base_emb.std().clamp_min(1e-6)
    _, _, base_h = model.forward_from_embeddings(base_emb, valid)
    base_ans_h = base_h[-1][row_idx, ans_pos - 1].float()

    gen = torch.Generator(device=device).manual_seed(77)
    accs, drifts = [], []
    for rel_sigma in (0.15, 0.30, 0.50):
        noisy_emb = base_emb + rel_sigma * emb_std * torch.randn(base_emb.shape, generator=gen, device=device)
        logits, _, h_list = model.forward_from_embeddings(noisy_emb, valid)
        pred = logits[row_idx, ans_pos - 1].float().argmax(dim=-1)
        accs.append((pred == ans_tok).float().mean().item())
        drift = (1.0 - F.cosine_similarity(base_ans_h, h_list[-1][row_idx, ans_pos - 1].float(), dim=-1)).mean().item()
        drifts.append(drift)

    return {"qa_noise_aurc": sum(accs) / len(accs), "qa_latent_drift": sum(drifts) / len(drifts)}


@torch.no_grad()
def score_statements(
    model: SequenceDREGAGPT,
    seq_ids: Tensor,
    pad_id: int,
    score_mask: Tensor,
    ref_stats: dict[int, tuple[Tensor, Tensor]] | None,
    device: torch.device,
) -> dict[str, Tensor]:
    model.eval()
    ids = seq_ids.to(device)
    valid = ids != pad_id
    mask = score_mask.to(device)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, drega_slots, h_list = model(ids, valid)
    logits_f = logits.float()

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

    if model.drega_layers:
        pooled_h = drega_slots[model.drega_layers[-1]].float().reshape(ids.shape[0], -1)
    else:
        m3 = valid.unsqueeze(-1).float()
        pooled_h = (h_list[-1].float() * m3).sum(dim=1) / m3.sum(dim=1).clamp_min(1.0)

    out: dict[str, Tensor] = {"nll": nll_score, "msp": msp_score, "pooled_h": pooled_h}

    if model.drega_layers and model.use_ebm:
        z_terms = []
        for layer_idx in model.drega_layers:
            slots = drega_slots[layer_idx].float()  # [B, K, D]
            e = model.drega_taps[str(layer_idx)].ebm(slots)
            out[f"drega_E{layer_idx}"] = e
            if ref_stats is not None:
                mu, sd = ref_stats[layer_idx]
                z_terms.append((e - mu) / sd)
            else:
                z_terms.append(e)
        out["drega_energy"] = torch.stack(z_terms, dim=0).mean(dim=0)

    return out


def train_and_evaluate_seed(
    corpus: FactualLMCorpus,
    spec: LMV2Spec,
    seed: int,
    total_steps: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = SequenceDREGAGPT(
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
        valid = inp != pad_id

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, drega_slots, h_list = model(inp, valid)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=pad_id)

        loss = ce_loss.float()
        ramp = 1.0 if spec.warmup_steps <= 0 else min(1.0, step / spec.warmup_steps)

        if spec.use_anna and spec.lambda_anna > 0.0 and spec.drega_layers:
            # Apply per-slot ANNA on the sequence-level DREGA slots (aligns similar entities/domains).
            a_sum = sum(anna_loss(drega_slots[l].float(), k_neighbors=4) for l in spec.drega_layers)
            loss = loss + (ramp * spec.lambda_anna) * (a_sum / num_drega)

        if spec.drega_layers:
            fac_sum = loss.new_tensor(0.0)
            ortho_sum = loss.new_tensor(0.0)
            rel_sum = loss.new_tensor(0.0)
            for layer_idx in spec.drega_layers:
                slots = drega_slots[layer_idx].float()  # [B, K, D]
                tap = model.drega_taps[str(layer_idx)]
                fac_sum = fac_sum + scale_free_factorization_loss(slots)
                ortho_sum = ortho_sum + projection_orthogonality_loss(tap.proj_w.float())
                if spec.use_ebm:
                    rel_l, _ = drega_ebm_loss(tap.ebm, slots, margin=1.0)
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

    qa_acc = milestones[total_steps]
    robust = eval_lm_robustness(model, corpus, device)

    model.eval()
    with torch.no_grad():
        true_ids = corpus.fact_true_ids.to(device)
        true_valid = true_ids != pad_id
        _, true_slots, true_h = model(true_ids, true_valid)
        if spec.drega_layers:
            diag_slots = true_slots[spec.drega_layers[-1]].float()
        else:
            m3 = true_valid.unsqueeze(-1).float()
            pooled = (true_h[-1].float() * m3).sum(dim=1) / m3.sum(dim=1).clamp_min(1.0)
            diag_slots = pooled.view(true_ids.shape[0], model.num_slots, model.slot_dim)
        diag = representation_diagnostics(diag_slots)

        ref_stats = None
        if spec.drega_layers and spec.use_ebm:
            ref_stats = {}
            raw_true = score_statements(model, corpus.fact_true_ids, pad_id, corpus.fact_score_mask, None, device)
            for l in spec.drega_layers:
                e = raw_true[f"drega_E{l}"]
                ref_stats[l] = (e.mean(), e.std().clamp_min(1e-6))

        s_true = score_statements(model, corpus.fact_true_ids, pad_id, corpus.fact_score_mask, ref_stats, device)
        s_cf = score_statements(model, corpus.fact_chimera_full_ids, pad_id, corpus.fact_score_mask, ref_stats, device)
        s_cs = score_statements(model, corpus.fact_chimera_swap_ids, pad_id, corpus.fact_score_mask, ref_stats, device)
        s_unk = score_statements(model, corpus.fact_unknown_ids, pad_id, corpus.fact_score_mask, ref_stats, device)

        # Reference training biographies (template 2, distinct syntax from canonical_fact!) for kNN.
        ref_bio_ids = corpus.train_ids[1::8]
        ref_bio_mask = ref_bio_ids != pad_id
        s_ref = score_statements(model, ref_bio_ids, pad_id, ref_bio_mask, ref_stats, device)

        knn_true = knn_ood_scores(s_ref["pooled_h"], s_true["pooled_h"], k=5)
        knn_cf = knn_ood_scores(s_ref["pooled_h"], s_cf["pooled_h"], k=5)
        knn_cs = knn_ood_scores(s_ref["pooled_h"], s_cs["pooled_h"], k=5)
        knn_unk = knn_ood_scores(s_ref["pooled_h"], s_unk["pooled_h"], k=5)

    metrics: dict[str, float] = {
        "qa_acc": qa_acc,
        "qa_s400": milestones[400],
        "qa_s800": milestones[800],
        "qa_s1200": milestones[1200],
        **robust,
        **diag,
        "chim_full_nll": auroc(s_true["nll"], s_cf["nll"]),
        "chim_full_msp": auroc(s_true["msp"], s_cf["msp"]),
        "chim_full_knn": auroc(knn_true, knn_cf),
        "chim_swap_nll": auroc(s_true["nll"], s_cs["nll"]),
        "chim_swap_msp": auroc(s_true["msp"], s_cs["msp"]),
        "chim_swap_knn": auroc(knn_true, knn_cs),
        "unknown_nll": auroc(s_true["nll"], s_unk["nll"]),
        "unknown_msp": auroc(s_true["msp"], s_unk["msp"]),
        "unknown_knn": auroc(knn_true, knn_unk),
    }
    if "drega_energy" in s_true:
        metrics["chim_full_drega"] = auroc(s_true["drega_energy"], s_cf["drega_energy"])
        metrics["chim_swap_drega"] = auroc(s_true["drega_energy"], s_cs["drega_energy"])
        metrics["unknown_drega"] = auroc(s_true["drega_energy"], s_unk["drega_energy"])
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("/content/results/exp_lm_drega_v2_results.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Transformer DREGA V2 (Sequence-Attention Slots) on {device} (seeds={args.seeds}, steps={args.steps})", flush=True)
    t0 = time.time()
    corpus = build_factual_lm_corpus(num_known_people=320, num_unknown_people=60, seed=42)

    all_results: dict[str, dict[str, dict[str, float]]] = {}
    for spec in LM_V2_METHODS:
        t_m = time.time()
        runs = [
            train_and_evaluate_seed(corpus, spec, seed=seed, total_steps=args.steps, batch_size=args.batch_size, device=device)
            for seed in range(args.seeds)
        ]
        s = summarize(runs)
        all_results[spec.name] = s
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"seeds": args.seeds, "steps": args.steps, "results": all_results}, indent=2))
        print(
            f"  done {spec.name:<20} ({time.time() - t_m:5.1f}s) | "
            f"qa={s['qa_acc']['mean']:.3f} s400={s['qa_s400']['mean']:.3f} s800={s['qa_s800']['mean']:.3f} "
            f"cka={s['mean_inter_slot_cka']['mean']:.3f} noise={s['qa_noise_aurc']['mean']:.3f} "
            f"drift={s['qa_latent_drift']['mean']:.3f} | "
            f"CF_D={s.get('chim_full_drega', {}).get('mean', float('nan')):.3f} CF_k={s['chim_full_knn']['mean']:.3f} | "
            f"SW_D={s.get('chim_swap_drega', {}).get('mean', float('nan')):.3f} SW_k={s['chim_swap_knn']['mean']:.3f} | "
            f"UK_D={s.get('unknown_drega', {}).get('mean', float('nan')):.3f} UK_k={s['unknown_knn']['mean']:.3f}",
            flush=True,
        )

    print(f"\nFinished Transformer DREGA V2 in {time.time() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
