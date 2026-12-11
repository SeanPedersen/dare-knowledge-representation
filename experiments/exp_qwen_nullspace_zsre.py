"""Real-LLM Qwen2.5-0.5B Null-Space (MEMIT/AlphaEdit) Stacking + 48-Edit + Zero-Shot ZsRE Study.

Tests the two strongest remaining questions for real pretrained LLMs (``Qwen/Qwen2.5-0.5B``):
1. Does ``contrastive_drega_ft`` (zero inference overhead) **amplify** state-of-the-art
   null-space / covariance-projected editing (``P = lambda * (C_WT2 + lambda * I)^{-1}``)
   over **long-horizon 48-fact sequential CounterFact editing without reset**
   (``2 x 48 = 96`` consecutive edits, checkpoints ``1, 8, 16, 24, 32, 48``)?
2. Does ``contrastive_drega_ft`` (adapted strictly on WikiText-2 + disjoint CounterFact-train;
   **ZERO ZsRE data seen**) transfer **zero-shot** to a completely different real-world
   natural-language QA editing benchmark (**ZsRE**)?

Protocol:
- 3 core strictly paired arms: ``pretrained_base``, ``vanilla_ft``, ``contrastive_drega_ft``
  (optionally ``contrastive_key_only_ft`` via ``--arms``).
- Identical adaptation batches (SHA-256 verified), zero CounterFact-test or ZsRE leakage.
- Incremental per-arm ``<50 KB`` ``.json.gz`` artifact saving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp_qwen_contrastive_drega import (  # noqa: E402
    DREGA_LAYERS,
    TRAINABLE_START_LAYER,
    adapt_contrastive_arm,
    filter_disjoint_train_pairs,
)
from exp_qwen_drega_edit import (  # noqa: E402
    EDIT_LAYER,
    KEY_LAYER,
    MODEL_ID,
    build_wikitext_chunks,
    eval_case_controls,
    evaluate_wikitext_ppl,
    filter_known_cases,
    load_counterfact_candidates,
    measure_counterfact_key_geometry,
)
from kr.metrics import effective_rank  # noqa: E402
from kr.nullspace_edit import (  # noqa: E402
    build_nullspace_projector,
    edit_qwen_mlp_nullspace,
    estimate_key_covariance,
)
from kr.qwen_drega import next_token_logits_batch  # noqa: E402
from kr.qwen_scratch import amp_dtype_safe, atomic_json_gz  # noqa: E402

DEFAULT_ARMS = ("pretrained_base", "vanilla_ft", "contrastive_drega_ft")
CF_SEQ_CHECKPOINTS = (1, 8, 16, 24, 32, 48)
ZSRE_SEQ_CHECKPOINTS = (1, 4, 8, 16)
ZSRE_RAW_URL = "https://huggingface.co/datasets/zjunlp/KnowEdit/resolve/main/benchmark/ZsRE/ZsRE-test-all.json"


def _extract_zsre_rows() -> list[dict]:
    """Load ZsRE test rows cleanly from HuggingFace (KnowEdit JSON or datasets mirror)."""
    import datasets

    # Primary: ZJUNLP KnowEdit official ZsRE-test-all.json
    try:
        with urllib.request.urlopen(ZSRE_RAW_URL, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, list) and len(data) > 100:
            return data
    except Exception as err:
        print(f"KnowEdit ZsRE JSON fetch fallback ({err!r})", flush=True)

    for ds_name in ("wangzn2001/zsre", "mungg/zsre"):
        try:
            ds = datasets.load_dataset(ds_name, split="validation" if "validation" in datasets.get_dataset_split_names(ds_name) else "test")
            return list(ds)
        except Exception as err:
            print(f"ZsRE dataset {ds_name} fallback ({err!r})", flush=True)
    raise RuntimeError("Could not load any ZsRE benchmark dataset")


def load_zsre_candidates(tokenizer, max_candidates: int = 800) -> list[dict]:
    """Parse ZsRE QA rows into clean single-token (prompt, rephrase, locality, true, new) cases."""
    raw = _extract_zsre_rows()
    candidates: list[dict] = []

    for idx, row in enumerate(raw):
        prompt = (row.get("prompt") or row.get("src") or "").strip()
        rephrase = (row.get("rephrase") or row.get("rephrase_prompt") or "").strip()
        ground_truth = row.get("ground_truth") or row.get("answers") or row.get("alt")
        target_new = row.get("target_new") or row.get("alt") or ""
        if isinstance(ground_truth, list):
            ground_truth = ground_truth[0] if ground_truth else ""
        if isinstance(target_new, list):
            target_new = target_new[0] if target_new else ""
        ground_truth = str(ground_truth).strip()
        target_new = str(target_new).strip()

        # Locality prompt + answer (KnowEdit schema: loc / loc_ans or locality.Neighborhood)
        loc_prompt = (row.get("loc") or row.get("locality_prompt") or "").strip()
        loc_ans = row.get("loc_ans") or row.get("locality_ground_truth") or ""
        if not loc_prompt and isinstance(row.get("locality"), dict):
            for vals in row["locality"].values():
                if isinstance(vals, list) and vals and isinstance(vals[0], dict):
                    loc_prompt = str(vals[0].get("prompt", "")).strip()
                    la = vals[0].get("ground_truth", "")
                    loc_ans = la[0] if isinstance(la, list) and la else str(la)
                    break
        if isinstance(loc_ans, list):
            loc_ans = loc_ans[0] if loc_ans else ""
        loc_ans = str(loc_ans).strip()
        if loc_prompt.lower().startswith("nq question:"):
            loc_prompt = loc_prompt[len("nq question:") :].strip()

        if not (prompt and rephrase and ground_truth and target_new and loc_prompt and loc_ans):
            continue
        if ground_truth.lower() == target_new.lower():
            continue

        # Format as clean QA completion prompt so base Qwen2.5-0.5B answers directly.
        q_main = f"Question: {prompt}\nAnswer:"
        q_para = f"Question: {rephrase}\nAnswer:"
        q_loc = f"Question: {loc_prompt}\nAnswer:"

        true_ids = tokenizer.encode(" " + ground_truth, add_special_tokens=False)
        new_ids = tokenizer.encode(" " + target_new, add_special_tokens=False)
        loc_true_ids = tokenizer.encode(" " + loc_ans, add_special_tokens=False)
        if not true_ids or not new_ids or not loc_true_ids:
            continue
        # Use first answer token (standard ZsRE single-token accuracy when exact token differs).
        tid, nid, ltid = int(true_ids[0]), int(new_ids[0]), int(loc_true_ids[0])
        if tid == nid:
            continue

        p_ids = tokenizer.encode(q_main, add_special_tokens=False)
        r_ids = tokenizer.encode(q_para, add_special_tokens=False)
        l_ids = tokenizer.encode(q_loc, add_special_tokens=False)
        if not p_ids or not r_ids or not l_ids or max(len(p_ids), len(r_ids), len(l_ids)) > 96:
            continue

        candidates.append(
            {
                "case_id": idx,
                "subject": str(row.get("subject", "")).strip(),
                "prompt": q_main,
                "prompt_ids": p_ids,
                "true_id": tid,
                "new_id": nid,
                "paraphrase_ids": [r_ids],
                "neighborhood_ids": [l_ids],
                "loc_true_id": ltid,
            }
        )
        if len(candidates) >= max_candidates:
            break
    return candidates


@torch.no_grad()
def eval_zsre_controls(model, case: dict, pad_id: int, device: torch.device) -> dict:
    """Evaluate ZsRE rephrase transfer & locality preservation (using locality's own true token)."""
    loc_logits = next_token_logits_batch(model, case["neighborhood_ids"], pad_id, device)
    loc_logp = loc_logits.softmax(dim=-1).clamp_min(1e-12).log()
    loc_argmax_true = (loc_logits.argmax(dim=-1) == case["loc_true_id"]).cpu()
    loc_pred = loc_logits.argmax(dim=-1).cpu()

    para_logits = next_token_logits_batch(model, case["paraphrase_ids"], pad_id, device)
    para_new_gt_true = (para_logits[:, case["new_id"]] > para_logits[:, case["true_id"]]).cpu()
    para_argmax_new = (para_logits.argmax(dim=-1) == case["new_id"]).cpu()
    return {
        "loc_logp": loc_logp.cpu(),
        "loc_argmax_true": loc_argmax_true,
        "loc_pred": loc_pred,
        "para_new_gt_true": para_new_gt_true,
        "para_argmax_new": para_argmax_new,
    }


def run_sequential_cf_with_editor(
    model,
    sequences: list[list[dict]],
    val_chunks: torch.Tensor,
    pad_id: int,
    projector: torch.Tensor | None,
    seq_budget: float,
    edit_step_size: float,
    edit_steps: int,
    device: torch.device,
    checkpoints: tuple[int, ...] = CF_SEQ_CHECKPOINTS,
) -> list[dict]:
    """Long-horizon sequential CounterFact editing (up to 48 consecutive edits) with ROME or Null-Space."""
    param = model.model.layers[EDIT_LAYER].mlp.down_proj.weight
    original = param.detach().clone()
    reports: list[dict] = []

    for seq_id, seq_cases in enumerate(sequences):
        with torch.no_grad():
            param.copy_(original)
        pre_nb = [eval_case_controls(model, c, pad_id, device) for c in seq_cases]
        ckpt_rows: list[dict] = []

        for step_num, case in enumerate(seq_cases, start=1):
            step_res = edit_qwen_mlp_nullspace(
                model,
                EDIT_LAYER,
                case["prompt_ids"],
                case["new_id"],
                pad_id,
                device,
                projector=projector,
                max_norm=seq_budget,
                step_size=edit_step_size,
                max_steps=edit_steps,
                target_probability=0.8,
            )
            if step_num in checkpoints or step_num == len(seq_cases):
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
                    para_ok = para_t1 = para_tot = nb_pre = nb_pres = nb_t1_pre = nb_t1_pres = 0
                    kl_sum = 0.0
                    for k in range(step_num):
                        post = eval_case_controls(model, seq_cases[k], pad_id, device)
                        para_tot += int(post["para_new_gt_true"].numel())
                        para_ok += int(post["para_new_gt_true"].sum())
                        para_t1 += int(post["para_argmax_new"].sum())
                        m_gt = pre_nb[k]["nb_true_gt_new"]
                        m_t1 = pre_nb[k]["nb_argmax_true"]
                        nb_pre += int(m_gt.sum())
                        nb_pres += int(post["nb_true_gt_new"][m_gt].sum())
                        nb_t1_pre += int(m_t1.sum())
                        nb_t1_pres += int(post["nb_argmax_true"][m_t1].sum())
                        kl = (pre_nb[k]["nb_logp"].exp() * (pre_nb[k]["nb_logp"] - post["nb_logp"])).sum(dim=-1)
                        kl_sum += float(kl.mean())

                ppl = evaluate_wikitext_ppl(model, val_chunks, device) if step_num in (16, 32, len(seq_cases)) else None
                ckpt_rows.append(
                    {
                        "step": step_num,
                        "last_edit_success": bool(step_res["success"]),
                        "edited_top1_retention": ed_top1 / step_num,
                        "edited_gt_retention": ed_gt / step_num,
                        "paraphrase_gt_retention": para_ok / max(1, para_tot),
                        "paraphrase_top1_retention": para_t1 / max(1, para_tot),
                        "nb_gt_preservation": nb_pres / max(1, nb_pre),
                        "nb_top1_preservation": nb_t1_pres / max(1, nb_t1_pre),
                        "nb_pre_gt_count": nb_pre,
                        "nb_pre_top1_count": nb_t1_pre,
                        "nb_mean_kl": kl_sum / step_num,
                        "wikitext2_val_ppl": ppl,
                        "cumulative_weight_delta_norm": float((param - original).detach().float().norm()),
                    }
                )
        reports.append({"sequence_id": seq_id, "budget": seq_budget, "checkpoints": ckpt_rows})

    with torch.no_grad():
        param.copy_(original)
    return reports


def run_zsre_eval_with_editor(
    model,
    single_cases: list[dict],
    sequences: list[list[dict]],
    pad_id: int,
    projector: torch.Tensor | None,
    budget: float,
    edit_step_size: float,
    edit_steps: int,
    device: torch.device,
) -> dict:
    """Zero-shot ZsRE single-fact + sequential 16-fact editing under ROME or Null-Space."""
    param = model.model.layers[EDIT_LAYER].mlp.down_proj.weight
    original = param.detach().clone()

    # Single-fact ZsRE edits
    s_succ = s_para_gt = s_para_t1 = s_loc_same = s_loc_true_pre = s_loc_true_pres = 0
    s_kl_sum = 0.0
    for case in single_cases:
        with torch.no_grad():
            param.copy_(original)
        pre = eval_zsre_controls(model, case, pad_id, device)
        res = edit_qwen_mlp_nullspace(
            model, EDIT_LAYER, case["prompt_ids"], case["new_id"], pad_id, device,
            projector=projector, max_norm=budget, step_size=edit_step_size, max_steps=edit_steps,
        )
        post = eval_zsre_controls(model, case, pad_id, device)
        s_succ += int(res["success"])
        s_para_gt += int(post["para_new_gt_true"].sum())
        s_para_t1 += int(post["para_argmax_new"].sum())
        s_loc_same += int((post["loc_pred"] == pre["loc_pred"]).sum())
        m_t = pre["loc_argmax_true"]
        s_loc_true_pre += int(m_t.sum())
        s_loc_true_pres += int(post["loc_argmax_true"][m_t].sum())
        kl = (pre["loc_logp"].exp() * (pre["loc_logp"] - post["loc_logp"])).sum(dim=-1)
        s_kl_sum += float(kl.mean())

    n_s = max(1, len(single_cases))
    single_summary = {
        "n": len(single_cases),
        "budget": budget,
        "success_rate": s_succ / n_s,
        "paraphrase_gt_rate": s_para_gt / n_s,
        "paraphrase_top1_rate": s_para_t1 / n_s,
        "locality_unchanged_top1": s_loc_same / n_s,
        "locality_true_pre": s_loc_true_pre,
        "locality_true_preserved": s_loc_true_pres / max(1, s_loc_true_pre),
        "locality_mean_kl": s_kl_sum / n_s,
    }

    # Sequential ZsRE edits (no reset)
    seq_reports = []
    for seq_id, seq_cases in enumerate(sequences):
        with torch.no_grad():
            param.copy_(original)
        pre_list = [eval_zsre_controls(model, c, pad_id, device) for c in seq_cases]
        ckpts = []
        for step_num, case in enumerate(seq_cases, start=1):
            step_res = edit_qwen_mlp_nullspace(
                model, EDIT_LAYER, case["prompt_ids"], case["new_id"], pad_id, device,
                projector=projector, max_norm=budget, step_size=edit_step_size, max_steps=edit_steps,
            )
            if step_num in ZSRE_SEQ_CHECKPOINTS or step_num == len(seq_cases):
                with torch.no_grad():
                    ed_logits = next_token_logits_batch(
                        model, [c["prompt_ids"] for c in seq_cases[:step_num]], pad_id, device
                    )
                    ed_t1 = sum(int(ed_logits[k].argmax()) == seq_cases[k]["new_id"] for k in range(step_num))
                    ed_gt = sum(
                        float(ed_logits[k, seq_cases[k]["new_id"]]) > float(ed_logits[k, seq_cases[k]["true_id"]])
                        for k in range(step_num)
                    )
                    p_gt = p_t1 = loc_same = loc_pre = loc_pres = 0
                    kl_sum = 0.0
                    for k in range(step_num):
                        post = eval_zsre_controls(model, seq_cases[k], pad_id, device)
                        p_gt += int(post["para_new_gt_true"].sum())
                        p_t1 += int(post["para_argmax_new"].sum())
                        loc_same += int((post["loc_pred"] == pre_list[k]["loc_pred"]).sum())
                        m_t = pre_list[k]["loc_argmax_true"]
                        loc_pre += int(m_t.sum())
                        loc_pres += int(post["loc_argmax_true"][m_t].sum())
                        kl = (pre_list[k]["loc_logp"].exp() * (pre_list[k]["loc_logp"] - post["loc_logp"])).sum(dim=-1)
                        kl_sum += float(kl.mean())
                ckpts.append(
                    {
                        "step": step_num,
                        "last_edit_success": bool(step_res["success"]),
                        "edited_top1_retention": ed_t1 / step_num,
                        "edited_gt_retention": ed_gt / step_num,
                        "paraphrase_gt_retention": p_gt / step_num,
                        "paraphrase_top1_retention": p_t1 / step_num,
                        "locality_unchanged_top1": loc_same / step_num,
                        "locality_true_pre": loc_pre,
                        "locality_true_preserved": loc_pres / max(1, loc_pre),
                        "locality_mean_kl": kl_sum / step_num,
                    }
                )
        seq_reports.append({"sequence_id": seq_id, "checkpoints": ckpts})

    with torch.no_grad():
        param.copy_(original)
    return {"single": single_summary, "sequences": seq_reports}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--direct-weight", type=float, default=0.10)
    parser.add_argument("--readout-interf-weight", type=float, default=0.15)
    parser.add_argument("--key-interf-weight", type=float, default=2.0)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--key-top-k", type=int, default=8)
    parser.add_argument("--ridge-scale", type=float, default=0.05)
    parser.add_argument("--edit-steps", type=int, default=25)
    parser.add_argument("--edit-step-size", type=float, default=0.15)
    parser.add_argument("--cf-seq-budget", type=float, default=0.7)
    parser.add_argument("--cf-seq-len", type=int, default=48)
    parser.add_argument("--cf-seq-count", type=int, default=2)
    parser.add_argument("--zsre-budget", type=float, default=0.7)
    parser.add_argument("--zsre-single-n", type=int, default=32)
    parser.add_argument("--zsre-seq-len", type=int, default=16)
    parser.add_argument("--zsre-seq-count", type=int, default=2)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/results/qwen_nullspace_zsre"))
    args = parser.parse_args()

    import datasets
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
    cf_candidates = load_counterfact_candidates(tokenizer, max_candidates=2200)
    test_case_ids = {c["case_id"] for c in cf_candidates}
    test_subjects = {c["subject"].strip().lower() for c in cf_candidates}

    raw_cf_train = datasets.load_dataset("azhx/counterfact", split="train")
    train_pairs = filter_disjoint_train_pairs(raw_cf_train, test_case_ids, test_subjects, tokenizer, max_pairs=5000)
    assert not ({p["case_id"] for p in train_pairs} & test_case_ids), "case_id leakage!"
    assert not ({p["subject"].lower() for p in train_pairs} & test_subjects), "subject leakage!"

    zsre_candidates = load_zsre_candidates(tokenizer, max_candidates=800)
    print(
        f"Loaded WT2 train={len(train_chunks)} val={len(val_chunks)} | "
        f"CF disjoint train_pairs={len(train_pairs)} test_cands={len(cf_candidates)} | "
        f"ZsRE cands={len(zsre_candidates)} (ZERO ZsRE seen in training)",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    meta = {
        "complete": False,
        "model_id": MODEL_ID,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "device": torch.cuda.get_device_name(),
        "amp_dtype": str(amp_dtype_safe(device)),
        "drega_layers": list(DREGA_LAYERS),
        "key_layer": KEY_LAYER,
        "edit_layer": EDIT_LAYER,
        "ridge_scale": args.ridge_scale,
        "cf_seq_budget": args.cf_seq_budget,
        "cf_seq_len": args.cf_seq_len,
        "cf_seq_count": args.cf_seq_count,
        "zsre_budget": args.zsre_budget,
        "zsre_single_n": args.zsre_single_n,
        "zsre_seq_len": args.zsre_seq_len,
        "zsre_seq_count": args.zsre_seq_count,
        "disjoint_verified": True,
        "arms": list(selected),
        "completed_arms": [],
        "methods": {},
        "geometry_cf": {},
        "geometry_zsre": {},
        "nullspace_stats": {},
    }

    # Pass 1: Adapt arms and determine common-known CounterFact and ZsRE pools.
    adapted_slices: dict[str, dict[str, torch.Tensor]] = {}
    cf_known_sets: dict[str, set[int]] = {}
    zsre_known_sets: dict[str, set[int]] = {}
    fp = None

    for arm in selected:
        elapsed, diag, local_fp = adapt_contrastive_arm(
            base_state, model, arm, train_chunks, train_pairs, pad_id, args, device
        )
        if local_fp:
            if fp is not None and local_fp != fp:
                raise RuntimeError("Sampling order mismatch across arms")
            fp = local_fp
        val_ppl = evaluate_wikitext_ppl(model, val_chunks, device)
        cf_known = filter_known_cases(model, cf_candidates, pad_id, device)
        zsre_known = filter_known_cases(model, zsre_candidates, pad_id, device)
        cf_known_sets[arm] = set(cf_known)
        zsre_known_sets[arm] = set(zsre_known)
        meta["methods"][arm] = {
            "train_seconds": elapsed,
            "wikitext2_val_ppl": val_ppl,
            "cf_known_top1": len(cf_known),
            "zsre_known_top1": len(zsre_known),
            "diagnostics": diag,
        }
        adapted_slices[arm] = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if k.startswith("model.norm.")
            or any(k.startswith(f"model.layers.{i}.") for i in range(TRAINABLE_START_LAYER, len(model.model.layers)))
        }
        print(
            f"ARM_ADAPTED {arm} ppl={val_ppl:.3f} cf_known={len(cf_known)}/{len(cf_candidates)} "
            f"zsre_known={len(zsre_known)}/{len(zsre_candidates)} time={elapsed:.1f}s",
            flush=True,
        )
        atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

    cf_common = sorted(set.intersection(*(cf_known_sets[a] for a in selected)))
    zsre_common = sorted(set.intersection(*(zsre_known_sets[a] for a in selected)))
    meta["cf_common_known"] = len(cf_common)
    meta["zsre_common_known"] = len(zsre_common)
    print(f"COMMON_POOLS cf_common={len(cf_common)} zsre_common={len(zsre_common)}", flush=True)

    cf_order = torch.randperm(len(cf_common), generator=torch.Generator().manual_seed(args.seed + 9191)).tolist()
    cf_chosen = [cf_candidates[cf_common[i]] for i in cf_order[: args.cf_seq_count * args.cf_seq_len]]
    cf_sequences = [
        cf_chosen[s * args.cf_seq_len : (s + 1) * args.cf_seq_len]
        for s in range(args.cf_seq_count)
        if (s + 1) * args.cf_seq_len <= len(cf_chosen)
    ]

    z_order = torch.randperm(len(zsre_common), generator=torch.Generator().manual_seed(args.seed + 7171)).tolist()
    z_needed = max(args.zsre_single_n, args.zsre_seq_count * args.zsre_seq_len)
    z_chosen = [zsre_candidates[zsre_common[i]] for i in z_order[: min(len(zsre_common), z_needed)]]
    z_single = z_chosen[: min(len(z_chosen), args.zsre_single_n)]
    z_sequences = [
        z_chosen[s * args.zsre_seq_len : (s + 1) * args.zsre_seq_len]
        for s in range(args.zsre_seq_count)
        if (s + 1) * args.zsre_seq_len <= len(z_chosen)
    ]
    meta["cf_num_sequences"] = len(cf_sequences)
    meta["zsre_single_cases"] = len(z_single)
    meta["zsre_num_sequences"] = len(z_sequences)
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)

    # Pass 2: Evaluate each arm incrementally under BOTH ROME rank-1 AND Null-Space (MEMIT/AlphaEdit) rank-1!
    for arm in selected:
        model.load_state_dict(base_state, strict=True)
        model.load_state_dict(adapted_slices[arm], strict=False)
        model.eval()

        # Geometry on unseen CounterFact & zero-shot ZsRE
        meta["geometry_cf"][arm] = measure_counterfact_key_geometry(model, cf_chosen[:64], pad_id, device)
        if len(z_chosen) >= 8:
            meta["geometry_zsre"][arm] = measure_counterfact_key_geometry(model, z_chosen[:48], pad_id, device)

        # Estimate WikiText-2 SwiGLU key covariance & Tikhonov null-space projector
        cov = estimate_key_covariance(model, train_chunks, EDIT_LAYER, device, batch_size=8, max_chunks=24)
        projector, ns_stats = build_nullspace_projector(cov, ridge_scale=args.ridge_scale)
        meta["nullspace_stats"][arm] = ns_stats
        del cov

        cf_rome = run_sequential_cf_with_editor(
            model, cf_sequences, val_chunks, pad_id, None,
            args.cf_seq_budget, args.edit_step_size, args.edit_steps, device,
        )
        cf_null = run_sequential_cf_with_editor(
            model, cf_sequences, val_chunks, pad_id, projector,
            args.cf_seq_budget, args.edit_step_size, args.edit_steps, device,
        )
        zsre_rome = run_zsre_eval_with_editor(
            model, z_single, z_sequences, pad_id, None,
            args.zsre_budget, args.edit_step_size, args.edit_steps, device,
        ) if z_single else {}
        zsre_null = run_zsre_eval_with_editor(
            model, z_single, z_sequences, pad_id, projector,
            args.zsre_budget, args.edit_step_size, args.edit_steps, device,
        ) if z_single else {}
        del projector
        torch.cuda.empty_cache()

        arm_payload = {
            "complete": True,
            "seed": args.seed,
            "arm": arm,
            "cf_seq_rome": cf_rome,
            "cf_seq_nullspace": cf_null,
            "zsre_rome": zsre_rome,
            "zsre_nullspace": zsre_null,
        }
        arm_sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_{arm}_eval.json.gz", arm_payload)
        meta["completed_arms"].append(arm)
        meta_sz = atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
        print(
            f"ARM_EVAL_READY {arm} cf_SIR_nb={meta['geometry_cf'][arm]['edit_sir_neighborhood']:.3f} "
            f"zsre_SIR_nb={meta['geometry_zsre'].get(arm, {}).get('edit_sir_neighborhood', 0.0):.3f} "
            f"null_frac={ns_stats['null_fraction']:.3f} sizes=({arm_sz},{meta_sz})",
            flush=True,
        )

    meta["complete"] = True
    atomic_json_gz(args.output_dir / f"seed{args.seed}_meta.json.gz", meta)
    print("QWEN_NULLSPACE_ZSRE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
