"""Real-LLM DREGA-Edit benchmark on pretrained Qwen/Qwen2.5-0.5B + CounterFact + WikiText-2.

Zero train/test leakage protocol:
- Stage 1 (Continual Adaptation): Adapts layers 12..23 + final norm on pure unlabeled
  WikiText-2 train text (NO CounterFact examples seen) under four paired regimes:
    1. ``pretrained_base``     untouched Qwen2.5-0.5B
    2. ``vanilla_ft``          WikiText-2 LM cross-entropy only
    3. ``key_interf_only_ft``  LM CE + cross-document SwiGLU key interference (layer 15)
    4. ``direct_key_drega_ft``  LM CE + exact-orthogonal Direct DREGA (layers 15-16)
                               + cross-document SwiGLU key interference (layer 15)
- Stage 2 (Unseen Real-World CounterFact Editing + General Fluency Retention):
  Evaluates on unseen CounterFact test facts answered correctly by all arms:
    - Key-space geometry (effective rank, paraphrase key cosine, neighborhood key overlap, SIR)
    - Single-fact ROME-style rank-1 editing on ``model.layers[15].mlp.down_proj.weight``
    - Sequential 16-fact editing without reset (3 sequences x 16 edits = 48 edits),
      scoring edit retention, paraphrase transfer, neighborhood specificity, AND
      WikiText-2 validation perplexity drift (catastrophic forgetting).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_bios_editing import atomic_json  # noqa: E402
from exp_bios_ufo_v2 import amp_dtype  # noqa: E402
from kr.metrics import effective_rank  # noqa: E402
from kr.qwen_drega import (  # noqa: E402
    DirectKeyDREGAAdapter,
    edit_qwen_mlp_weight,
    next_token_logits_batch,
    sample_content_positions,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B"
DREGA_LAYERS = (15, 16)
KEY_LAYER = 15
EDIT_LAYER = 15
TRAINABLE_START_LAYER = 12
SEQ_CHECKPOINTS = (1, 4, 8, 12, 16)
DEFAULT_ARMS = ("pretrained_base", "vanilla_ft", "key_interf_only_ft", "direct_key_drega_ft")
ARM_TO_MODE = {
    "vanilla_ft": "vanilla",
    "key_interf_only_ft": "key_interf_only",
    "direct_orth_interf_ft": "direct_orth_interf",
    "direct_key_drega_ft": "direct_key_drega",
}


def build_wikitext_chunks(tokenizer, split: str, seq_len: int, max_chunks: int) -> torch.Tensor:
    """Pack non-empty WikiText-2 lines into fixed-length token blocks."""
    import datasets

    ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    token_buf: list[int] = []
    eos_id = tokenizer.eos_token_id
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
        while len(token_buf) >= seq_len:
            chunks.append(token_buf[:seq_len])
            token_buf = token_buf[seq_len:]
            if len(chunks) >= max_chunks:
                return torch.tensor(chunks, dtype=torch.long)
    return torch.tensor(chunks, dtype=torch.long)


@torch.no_grad()
def evaluate_wikitext_ppl(model, val_chunks: torch.Tensor, device: torch.device, batch_size: int = 8) -> float:
    """Validation perplexity over fixed WikiText-2 blocks."""
    model.eval()
    dtype = amp_dtype(device)
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(val_chunks), batch_size):
        batch = val_chunks[start : start + batch_size].to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits = model(input_ids=inp, use_cache=False).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        total_loss += float(loss)
        total_tokens += int(tgt.numel())
    return math.exp(total_loss / max(1, total_tokens))


def load_counterfact_candidates(tokenizer, max_candidates: int = 400) -> list[dict]:
    """Load unseen CounterFact test split filtered to clean single-token target objects."""
    import datasets

    ds = datasets.load_dataset("azhx/counterfact", split="test")
    candidates = []
    for row in ds:
        rw = row["requested_rewrite"]
        prompt = rw["prompt"].format(rw["subject"])
        true_str = " " + rw["target_true"]["str"].strip()
        new_str = " " + rw["target_new"]["str"].strip()
        true_ids = tokenizer.encode(true_str, add_special_tokens=False)
        new_ids = tokenizer.encode(new_str, add_special_tokens=False)
        if len(true_ids) != 1 or len(new_ids) != 1 or true_ids[0] == new_ids[0]:
            continue
        paraphrases = [p for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and len(p.strip()) > 3][:3]
        neighbors = [p for p in row.get("neighborhood_prompts", []) if isinstance(p, str) and len(p.strip()) > 3][:6]
        if not paraphrases or len(neighbors) < 2:
            continue
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        para_ids = [tokenizer.encode(p, add_special_tokens=False) for p in paraphrases]
        nb_ids = [tokenizer.encode(p, add_special_tokens=False) for p in neighbors]
        if not prompt_ids or any(not x for x in para_ids) or any(not x for x in nb_ids):
            continue
        candidates.append(
            {
                "case_id": int(row["case_id"]),
                "relation_id": rw["relation_id"],
                "subject": rw["subject"],
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "true_id": int(true_ids[0]),
                "new_id": int(new_ids[0]),
                "paraphrase_ids": para_ids,
                "neighborhood_ids": nb_ids,
            }
        )
        if len(candidates) >= max_candidates:
            break
    return candidates


@torch.no_grad()
def filter_known_cases(model, candidates: list[dict], pad_id: int, device: torch.device, batch_size: int = 32) -> list[int]:
    """Indices of CounterFact candidates where ``argmax == true_id``."""
    model.eval()
    known = []
    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start : start + batch_size]
        logits = next_token_logits_batch(model, [c["prompt_ids"] for c in chunk], pad_id, device)
        preds = logits.argmax(dim=-1).tolist()
        for offset, (pred, case) in enumerate(zip(preds, chunk)):
            if pred == case["true_id"]:
                known.append(start + offset)
    return known


@torch.no_grad()
def measure_counterfact_key_geometry(model, cases: list[dict], pad_id: int, device: torch.device) -> dict:
    """Measure MLP-15 key effective rank, paraphrase alignment, neighborhood overlap, and SIR."""
    model.eval()
    captured: dict[str, torch.Tensor] = {}

    def _pre_hook(_mod, inputs):
        captured["keys"] = inputs[0]

    handle = model.model.layers[KEY_LAYER].mlp.down_proj.register_forward_pre_hook(_pre_hook)
    try:
        def extract_keys(seq_lists: list[list[int]]) -> torch.Tensor:
            out_vecs = []
            for start in range(0, len(seq_lists), 32):
                chunk = seq_lists[start : start + 32]
                max_len = max(len(s) for s in chunk)
                ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
                last = torch.empty(len(chunk), dtype=torch.long, device=device)
                for idx, seq in enumerate(chunk):
                    ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    mask[idx, : len(seq)] = 1
                    last[idx] = len(seq) - 1
                model(input_ids=ids, attention_mask=mask, use_cache=False)
                rows = torch.arange(len(chunk), device=device)
                out_vecs.append(captured["keys"][rows, last].float())
            return torch.cat(out_vecs, dim=0)

        main_keys = extract_keys([c["prompt_ids"] for c in cases])
        main_norm = F.normalize(main_keys, p=2, dim=-1, eps=1e-6)

        para_cos_vals = []
        nb_overlap_vals = []
        for idx, case in enumerate(cases):
            pk = F.normalize(extract_keys(case["paraphrase_ids"]), p=2, dim=-1, eps=1e-6)
            nk = F.normalize(extract_keys(case["neighborhood_ids"]), p=2, dim=-1, eps=1e-6)
            para_cos_vals.append(float((pk @ main_norm[idx]).mean()))
            nb_overlap_vals.append(float((nk @ main_norm[idx]).abs().mean()))

        gram = (main_norm @ main_norm.T).abs()
        n = gram.shape[0]
        off_diag = ~torch.eye(n, dtype=torch.bool, device=device)
        all_overlap = float(gram[off_diag].mean()) if n > 1 else 0.0
        true_ids = torch.tensor([c["true_id"] for c in cases], device=device)
        same_val = (true_ids.unsqueeze(0) == true_ids.unsqueeze(1)) & off_diag
        same_val_overlap = float(gram[same_val].mean()) if bool(same_val.any()) else 0.0
    finally:
        handle.remove()

    para_cos = sum(para_cos_vals) / max(1, len(para_cos_vals))
    nb_overlap = sum(nb_overlap_vals) / max(1, len(nb_overlap_vals))
    return {
        "mlp15_key_effective_rank": effective_rank(main_keys),
        "paraphrase_key_cosine": para_cos,
        "neighborhood_key_overlap": nb_overlap,
        "same_value_key_overlap": same_val_overlap,
        "all_pair_key_overlap": all_overlap,
        "edit_sir_neighborhood": para_cos / max(nb_overlap, 1e-6),
        "edit_sir_same_value": para_cos / max(same_val_overlap, 1e-6),
    }


def adapt_qwen_arm(
    base_state: dict[str, torch.Tensor],
    model,
    arm: str,
    train_chunks: torch.Tensor,
    args,
    device: torch.device,
) -> tuple[float, dict, str]:
    """Continually adapt layers 12..23 + norm on unlabeled WikiText-2 text."""
    model.load_state_dict(base_state, strict=True)
    if arm == "pretrained_base":
        model.eval()
        return 0.0, {}, ""

    mode = ARM_TO_MODE[arm]
    for p in model.parameters():
        p.requires_grad_(False)
    for idx in range(TRAINABLE_START_LAYER, len(model.model.layers)):
        for p in model.model.layers[idx].parameters():
            p.requires_grad_(True)
    for p in model.model.norm.parameters():
        p.requires_grad_(True)

    torch.manual_seed(args.seed + 303)
    adapter = DirectKeyDREGAAdapter(
        model,
        mode=mode,
        drega_layers=DREGA_LAYERS,
        key_layer=KEY_LAYER,
        queue_size=args.queue_size,
        direct_weight=args.direct_weight,
        readout_interf_weight=args.readout_interf_weight,
        key_interf_weight=args.key_interf_weight,
        key_top_k=args.key_top_k,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad] + list(adapter.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 7819)
    pos_gen = torch.Generator(device="cpu").manual_seed(args.seed + 9911)
    sampling = hashlib.sha256()

    torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    adapter.train()
    last_stats = {}
    diagnostics = {}

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ramp = min(1.0, step / max(1, min(50, args.steps // 4)))
        step_ce = 0.0
        step_aux = 0.0

        for _ in range(args.grad_accum):
            row_idx = torch.randint(0, len(train_chunks), (args.batch_size,), generator=gen)
            if step in (1, args.steps):
                sampling.update(row_idx.numpy().tobytes())
            batch = train_chunks[row_idx].to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            mask = torch.ones_like(inp)

            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))

            rows, cols, docs = sample_content_positions(mask, tokens_per_seq=args.tokens_per_seq, generator=pos_gen)
            aux, last_stats = adapter.compute_loss(rows, cols, docs, ramp=ramp, update_queues=True)
            loss = (ce.float() + aux) / args.grad_accum
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite loss for {arm} at step {step}")
            scaler.scale(loss).backward()
            step_ce += float(ce.detach()) / args.grad_accum
            step_aux += float(aux.detach()) / args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            schedule.step()

        if step in (1, args.steps):
            diagnostics[str(step)] = {"ce": step_ce, "aux": step_aux, **last_stats}
        if step % 100 == 0 or step == args.steps:
            print("QWEN_ADAPT", arm, step, "ce", round(step_ce, 4), "aux", round(step_aux, 4), flush=True)

    adapter.remove()
    del adapter, optimizer, schedule
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    model.eval()
    return elapsed, diagnostics, sampling.hexdigest()


@torch.no_grad()
def eval_case_controls(model, case: dict, pad_id: int, device: torch.device) -> dict:
    """Log-probs & correctness on CounterFact paraphrase & neighborhood prompts."""
    nb_logits = next_token_logits_batch(model, case["neighborhood_ids"], pad_id, device)
    nb_probs = nb_logits.softmax(dim=-1)
    nb_logp = nb_probs.clamp_min(1e-12).log()
    nb_true_gt_new = (nb_logits[:, case["true_id"]] > nb_logits[:, case["new_id"]]).cpu()
    nb_argmax_true = (nb_logits.argmax(dim=-1) == case["true_id"]).cpu()

    para_logits = next_token_logits_batch(model, case["paraphrase_ids"], pad_id, device)
    para_new_gt_true = (para_logits[:, case["new_id"]] > para_logits[:, case["true_id"]]).cpu()
    para_argmax_new = (para_logits.argmax(dim=-1) == case["new_id"]).cpu()
    return {
        "nb_logp": nb_logp.cpu(),
        "nb_true_gt_new": nb_true_gt_new,
        "nb_argmax_true": nb_argmax_true,
        "para_new_gt_true": para_new_gt_true,
        "para_argmax_new": para_argmax_new,
    }


def run_single_counterfact_edits(model, cases: list[dict], pad_id: int, args, device: torch.device) -> list[dict]:
    """Single-fact ROME-style rank-1 edits on CounterFact test cases."""
    param = model.model.layers[EDIT_LAYER].mlp.down_proj.weight
    original = param.detach().clone()
    budgets = list(map(float, args.budgets.split(",")))
    results = []

    for idx, case in enumerate(cases):
        with torch.no_grad():
            param.copy_(original)
        pre = eval_case_controls(model, case, pad_id, device)

        for budget in budgets:
            with torch.no_grad():
                param.copy_(original)
            edit = edit_qwen_mlp_weight(
                model, EDIT_LAYER, case["prompt_ids"], case["new_id"], pad_id, device,
                max_norm=budget, step_size=args.edit_step_size, max_steps=args.edit_steps,
                rank_one=True, target_probability=0.8,
            )
            post = eval_case_controls(model, case, pad_id, device)
            kl = (pre["nb_logp"].exp() * (pre["nb_logp"] - post["nb_logp"])).sum(dim=-1)
            pre_nb_ok = pre["nb_true_gt_new"]
            pre_nb_top1 = pre["nb_argmax_true"]
            results.append(
                {
                    "case_index": idx,
                    "case_id": case["case_id"],
                    "budget": budget,
                    **edit,
                    "para_n": int(post["para_new_gt_true"].numel()),
                    "para_new_gt_true": int(post["para_new_gt_true"].sum()),
                    "para_argmax_new": int(post["para_argmax_new"].sum()),
                    "nb_n": int(pre_nb_ok.numel()),
                    "nb_pre_true_gt_new": int(pre_nb_ok.sum()),
                    "nb_preserved_true_gt_new": int(post["nb_true_gt_new"][pre_nb_ok].sum()),
                    "nb_pre_top1": int(pre_nb_top1.sum()),
                    "nb_preserved_top1": int(post["nb_argmax_true"][pre_nb_top1].sum()),
                    "nb_mean_kl": float(kl.mean()),
                }
            )
    with torch.no_grad():
        param.copy_(original)
    return results


def run_sequential_counterfact_edits(
    model,
    sequences: list[list[dict]],
    val_chunks: torch.Tensor,
    pad_id: int,
    args,
    device: torch.device,
) -> list[dict]:
    """Sequential 16-fact ROME rank-1 editing without reset + WikiText-2 PPL drift."""
    param = model.model.layers[EDIT_LAYER].mlp.down_proj.weight
    original = param.detach().clone()
    reports = []

    for seq_id, seq_cases in enumerate(sequences):
        with torch.no_grad():
            param.copy_(original)
        pre_nb = [eval_case_controls(model, c, pad_id, device) for c in seq_cases]
        checkpoints = []

        for step_num, case in enumerate(seq_cases, start=1):
            step_res = edit_qwen_mlp_weight(
                model, EDIT_LAYER, case["prompt_ids"], case["new_id"], pad_id, device,
                max_norm=args.seq_budget, step_size=args.edit_step_size, max_steps=args.edit_steps,
                rank_one=True, target_probability=0.8,
            )
            if step_num in SEQ_CHECKPOINTS or step_num == len(seq_cases):
                with torch.no_grad():
                    ed_logits = next_token_logits_batch(
                        model, [c["prompt_ids"] for c in seq_cases[:step_num]], pad_id, device
                    )
                    ed_top1 = sum(
                        int(ed_logits[k].argmax()) == seq_cases[k]["new_id"] for k in range(step_num)
                    )
                    ed_gt = sum(
                        float(ed_logits[k, seq_cases[k]["new_id"]]) > float(ed_logits[k, seq_cases[k]["true_id"]])
                        for k in range(step_num)
                    )
                    para_ok = para_tot = nb_pre = nb_pres = nb_top1_pre = nb_top1_pres = 0
                    kl_sum = 0.0
                    for k in range(step_num):
                        post = eval_case_controls(model, seq_cases[k], pad_id, device)
                        para_tot += int(post["para_new_gt_true"].numel())
                        para_ok += int(post["para_new_gt_true"].sum())
                        mask_gt = pre_nb[k]["nb_true_gt_new"]
                        mask_t1 = pre_nb[k]["nb_argmax_true"]
                        nb_pre += int(mask_gt.sum())
                        nb_pres += int(post["nb_true_gt_new"][mask_gt].sum())
                        nb_top1_pre += int(mask_t1.sum())
                        nb_top1_pres += int(post["nb_argmax_true"][mask_t1].sum())
                        kl = (pre_nb[k]["nb_logp"].exp() * (pre_nb[k]["nb_logp"] - post["nb_logp"])).sum(dim=-1)
                        kl_sum += float(kl.mean())

                ppl = evaluate_wikitext_ppl(model, val_chunks, device) if step_num in (8, len(seq_cases)) else None
                checkpoints.append(
                    {
                        "step": step_num,
                        "last_edit_success": bool(step_res["success"]),
                        "edited_top1_retention": ed_top1 / step_num,
                        "edited_gt_retention": ed_gt / step_num,
                        "paraphrase_gt_retention": para_ok / max(1, para_tot),
                        "nb_gt_preservation": nb_pres / max(1, nb_pre),
                        "nb_top1_preservation": nb_top1_pres / max(1, nb_top1_pre),
                        "nb_mean_kl": kl_sum / step_num,
                        "wikitext2_val_ppl": ppl,
                        "cumulative_weight_delta_norm": float((param - original).detach().float().norm()),
                    }
                )
        reports.append({"sequence_id": seq_id, "budget": args.seq_budget, "checkpoints": checkpoints})

    with torch.no_grad():
        param.copy_(original)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--tokens-per-seq", type=int, default=4)
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--direct-weight", type=float, default=0.15)
    parser.add_argument("--readout-interf-weight", type=float, default=0.25)
    parser.add_argument("--key-interf-weight", type=float, default=2.0)
    parser.add_argument("--key-top-k", type=int, default=8)
    parser.add_argument("--max-edits", type=int, default=48)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--edit-step-size", type=float, default=0.15)
    parser.add_argument("--budgets", default="0.3,0.5,0.7,1.0")
    parser.add_argument("--seq-budget", type=float, default=0.7)
    parser.add_argument("--seq-edit-len", type=int, default=16)
    parser.add_argument("--seq-count", type=int, default=3)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/qwen_drega"))
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    selected = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    train_chunks = build_wikitext_chunks(tokenizer, "train", args.seq_len, max_chunks=2500)
    val_chunks = build_wikitext_chunks(tokenizer, "validation", args.seq_len, max_chunks=128)
    candidates = load_counterfact_candidates(tokenizer, max_candidates=2200)
    print(f"Loaded WikiText-2 train={len(train_chunks)} val={len(val_chunks)} CounterFact candidates={len(candidates)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_down_norm = float(model.model.layers[EDIT_LAYER].mlp.down_proj.weight.detach().norm())
    print(f"Qwen2.5-0.5B loaded | layers[{EDIT_LAYER}].mlp.down_proj norm = {base_down_norm:.3f}", flush=True)

    if args.calibrate:
        ppl = evaluate_wikitext_ppl(model, val_chunks, device)
        known = filter_known_cases(model, candidates, pad_id, device)
        print(f"CALIBRATE base_ppl={ppl:.3f} known_top1={len(known)}/{len(candidates)}", flush=True)
        sample_cases = [candidates[i] for i in known[:8]]
        geom = measure_counterfact_key_geometry(model, [candidates[i] for i in known[:64]], pad_id, device)
        print("CALIBRATE base_geom:", geom, flush=True)
        param = model.model.layers[EDIT_LAYER].mlp.down_proj.weight
        orig = param.detach().clone()
        for cap in (0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5):
            succ = 0
            probs = []
            for case in sample_cases:
                with torch.no_grad():
                    param.copy_(orig)
                res = edit_qwen_mlp_weight(model, EDIT_LAYER, case["prompt_ids"], case["new_id"], pad_id, device, cap, 0.15, 25, rank_one=True)
                succ += int(res["success"])
                probs.append(round(res["target_probability"], 3))
            print(f"CALIBRATE cap={cap}: succ={succ}/{len(sample_cases)} probs={probs}", flush=True)
        with torch.no_grad():
            param.copy_(orig)
        print("CALIBRATE_DONE", flush=True)
        return

    # Pass 1: Adapt each arm, save adapted layers 12..23 + norm in CPU RAM (small ~800 MB) to find common known facts.
    adapted_slices: dict[str, dict[str, torch.Tensor]] = {}
    known_sets: dict[str, set[int]] = {}
    meta = {
        "model_id": MODEL_ID,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype(device)),
        "edit_layer": EDIT_LAYER,
        "drega_layers": list(DREGA_LAYERS),
        "key_layer": KEY_LAYER,
        "base_down_proj_norm": base_down_norm,
        "budgets": args.budgets,
        "seq_budget": args.seq_budget,
        "arms": list(selected),
        "methods": {},
        "geometry": {},
    }

    fp = None
    for arm in selected:
        elapsed, diag, local_fp = adapt_qwen_arm(base_state, model, arm, train_chunks, args, device)
        if local_fp:
            if fp is not None and local_fp != fp:
                raise RuntimeError("WikiText sampling mismatch")
            fp = local_fp
        val_ppl = evaluate_wikitext_ppl(model, val_chunks, device)
        known = filter_known_cases(model, candidates, pad_id, device)
        known_sets[arm] = set(known)
        meta["methods"][arm] = {
            "train_seconds": elapsed,
            "wikitext2_val_ppl": val_ppl,
            "counterfact_known_top1": len(known),
            "counterfact_candidates": len(candidates),
            "diagnostics": diag,
        }
        # Save only the modified upper layers in CPU RAM (~800 MB per arm, well within Colab 12-50 GB RAM).
        adapted_slices[arm] = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if k.startswith("model.norm.") or any(k.startswith(f"model.layers.{i}.") for i in range(TRAINABLE_START_LAYER, len(model.model.layers)))
        }
        print(f"ARM_ADAPTED {arm} ppl={val_ppl:.3f} known={len(known)}/{len(candidates)} time={elapsed:.1f}s", flush=True)
        atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    common_indices = sorted(set.intersection(*(known_sets[a] for a in selected)))
    if len(common_indices) < args.seq_edit_len:
        raise RuntimeError(f"Too few common known CounterFact cases: {len(common_indices)}")
    order = torch.randperm(len(common_indices), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
    chosen_indices = [common_indices[i] for i in order[: args.max_edits]]
    chosen_cases = [candidates[i] for i in chosen_indices]
    sequences = [
        chosen_cases[s * args.seq_edit_len : (s + 1) * args.seq_edit_len]
        for s in range(args.seq_count)
        if (s + 1) * args.seq_edit_len <= len(chosen_cases)
    ]
    meta["common_known_cases"] = len(common_indices)
    meta["selected_cases"] = len(chosen_cases)
    meta["num_sequences"] = len(sequences)
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)

    # Pass 2: Reload each arm cleanly, measure CounterFact key geometry, single-fact & sequential editing.
    for arm in selected:
        model.load_state_dict(base_state, strict=True)
        model.load_state_dict(adapted_slices[arm], strict=False)
        model.eval()
        meta["geometry"][arm] = measure_counterfact_key_geometry(model, chosen_cases, pad_id, device)
        single = run_single_counterfact_edits(model, chosen_cases, pad_id, args, device)
        atomic_json(
            args.output_dir / f"seed{args.seed}_{arm}_single.json",
            {"seed": args.seed, "arm": arm, "edits": single, "complete": True},
        )
        seq = run_sequential_counterfact_edits(model, sequences, val_chunks, pad_id, args, device)
        atomic_json(
            args.output_dir / f"seed{args.seed}_{arm}_seq.json",
            {"seed": args.seed, "arm": arm, "sequences": seq, "complete": True},
        )
        atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)
        print("QWEN_EDIT_DONE", arm, "SIR_nb=", round(meta["geometry"][arm]["edit_sir_neighborhood"], 3), flush=True)

    meta["complete"] = True
    atomic_json(args.output_dir / f"seed{args.seed}_meta.json", meta)
    print("QWEN_DREGA_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
