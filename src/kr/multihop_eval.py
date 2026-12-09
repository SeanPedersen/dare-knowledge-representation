"""Multi-token ZsRE and multi-hop MQuAKE continual editing benchmarks (Pillar 3).

Provides:
- Pure SQuAD/ZsRE answer normalization, Exact Match (EM), and word-token F1 scorers.
- Batched KV-cached greedy generation stopping cleanly on newline/EOS.
- Unconditional 3-shot multi-token ``ZsRE`` loader and evaluator (single-fact + 32-edit
  sequential without reset) measuring EM, token-F1, teacher-forced span accuracy, unseen
  human rephrase transfer, and pre-vs-post locality preservation + KL.
- ``MQuAKE`` 2-hop / 3-hop multi-hop loader and evaluator (direct 3-shot QA + 3-shot
  Chain-of-Thought QA + bridge-hop preservation) for single-fact and 16-edit sequential runs.
"""

from __future__ import annotations

import json
import re
import string
import time
import urllib.request
from collections import Counter

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .nullspace_edit import edit_qwen_mlp_nullspace_multi, span_target_logits

ZSRE_RAW_URL = "https://huggingface.co/datasets/zjunlp/KnowEdit/resolve/main/benchmark/ZsRE/ZsRE-test-all.json"
MQUAKE_URLS = (
    "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json",
    "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k.json",
)

ZSRE_FEW_SHOT_PREFIX = (
    "Question: What is the capital of France?\n"
    "Answer: Paris\n"
    "Question: Who wrote the play Hamlet?\n"
    "Answer: William Shakespeare\n"
    "Question: Which planet is closest to the Sun?\n"
    "Answer: Mercury\n"
)

MQUAKE_DIRECT_PREFIX = (
    "Question: Who is the president of the country where the Eiffel Tower is located?\n"
    "Answer: Emmanuel Macron\n"
    "Question: What is the capital of the country where Toyota is headquartered?\n"
    "Answer: Tokyo\n"
    "Question: On which continent is the city where the Colosseum is located?\n"
    "Answer: Europe\n"
)

MQUAKE_COT_PREFIX = (
    "Question: What is the capital of the country where the Eiffel Tower is located?\n"
    "Thoughts: The Eiffel Tower is located in France. The capital of France is Paris. "
    "Therefore, the answer is: Paris\n"
    "Question: What is the currency of the country where Toyota is headquartered?\n"
    "Thoughts: Toyota is headquartered in Japan. The currency of Japan is Japanese yen. "
    "Therefore, the answer is: Japanese yen\n"
    "Question: On which continent is the country where the Colosseum is located?\n"
    "Thoughts: The Colosseum is located in Italy. Italy is located in Europe. "
    "Therefore, the answer is: Europe\n"
)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """Lowercase, clip at first newline, strip punctuation, articles, and extra spaces."""
    first_line = text.split("\n", 1)[0].strip().lower()
    no_punct = first_line.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def extract_cot_answer(text: str) -> str:
    """Extract the final answer span from a Chain-of-Thought completion."""
    first_line = text.split("\n", 1)[0].strip()
    lower = first_line.lower()
    for marker in ("therefore, the answer is:", "the answer is:", "answer:"):
        pos = lower.rfind(marker)
        if pos != -1:
            return first_line[pos + len(marker) :].strip().rstrip(".")
    return first_line.rstrip(".")


def answer_exact_match(pred: str, golds: list[str]) -> float:
    """Return 1.0 if normalized prediction matches any gold alias, else 0.0."""
    norm_pred = normalize_answer(pred)
    if not norm_pred:
        return 0.0
    for g in golds:
        norm_g = normalize_answer(g)
        if norm_g and norm_pred == norm_g:
            return 1.0
    return 0.0


def answer_token_f1(pred: str, golds: list[str]) -> float:
    """Standard SQuAD/ZsRE max word-token F1 over gold answer aliases."""
    pred_toks = normalize_answer(pred).split()
    if not pred_toks:
        return 0.0
    best = 0.0
    pred_counts = Counter(pred_toks)
    for g in golds:
        gold_toks = normalize_answer(g).split()
        if not gold_toks:
            continue
        common = sum((pred_counts & Counter(gold_toks)).values())
        if common == 0:
            continue
        prec = common / len(pred_toks)
        rec = common / len(gold_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best:
            best = f1
    return best


def format_zsre_prompt(question: str) -> str:
    return f"{ZSRE_FEW_SHOT_PREFIX}Question: {question.strip()}\nAnswer:"


def format_mquake_direct_prompt(question: str) -> str:
    return f"{MQUAKE_DIRECT_PREFIX}Question: {question.strip()}\nAnswer:"


def format_mquake_cot_prompt(question: str) -> str:
    return f"{MQUAKE_COT_PREFIX}Question: {question.strip()}\nThoughts:"


@torch.no_grad()
def greedy_generate_batch(
    model: nn.Module,
    prompt_ids_list: list[list[int]],
    tokenizer,
    pad_id: int,
    device: torch.device,
    max_new_tokens: int = 12,
    batch_size: int = 32,
) -> list[str]:
    """Batched left-padded greedy decoding clipped cleanly at the first newline or EOS."""
    if not prompt_ids_list:
        return []
    model.eval()
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else pad_id
    stop_set = {eos_id}
    if len(nl_ids) == 1:
        stop_set.add(int(nl_ids[0]))

    outputs: list[str] = []
    for start in range(0, len(prompt_ids_list), batch_size):
        chunk = prompt_ids_list[start : start + batch_size]
        max_len = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for idx, seq in enumerate(chunk):
            offset = max_len - len(seq)
            ids[idx, offset:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[idx, offset:] = 1

        if hasattr(model, "generate"):
            gen = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=list(stop_set),
                use_cache=True,
            )
            new_tokens = gen[:, max_len:].cpu().tolist()
        else:
            # Lightweight fallback for mock models in CPU unit tests.
            cur_ids = ids
            cur_mask = mask
            gen_toks = [[] for _ in range(len(chunk))]
            for _ in range(max_new_tokens):
                logits = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits[:, -1]
                nxt = logits.argmax(dim=-1)
                for i, tok in enumerate(nxt.tolist()):
                    gen_toks[i].append(int(tok))
                cur_ids = torch.cat((cur_ids, nxt.unsqueeze(1)), dim=1)
                cur_mask = torch.cat((cur_mask, torch.ones((len(chunk), 1), dtype=torch.long, device=device)), dim=1)
            new_tokens = gen_toks

        for toks in new_tokens:
            trimmed = []
            for t in toks:
                if t in stop_set:
                    break
                trimmed.append(t)
            text = tokenizer.decode(trimmed, skip_special_tokens=True)
            outputs.append(text.split("\n", 1)[0].strip())
    return outputs


@torch.no_grad()
def teacher_forced_span_stats(
    model: nn.Module,
    prompt_ids: list[int],
    target_ids: list[int],
    device: torch.device,
) -> tuple[float, Tensor]:
    """Return ``(token_exact_accuracy, fp16_log_probs[T, V])`` over ``target_ids``."""
    logits = span_target_logits(model, prompt_ids, target_ids, device)
    target = torch.tensor(target_ids, dtype=torch.long, device=device)
    acc = float((logits.argmax(dim=-1) == target).float().mean().item())
    logp = F.log_softmax(logits, dim=-1).to(dtype=torch.float16).cpu()
    return acc, logp


def _fetch_json_url(url: str, timeout: int = 30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_zsre_rows() -> list[dict]:
    import datasets

    try:
        data = _fetch_json_url(ZSRE_RAW_URL, timeout=30)
        if isinstance(data, list) and len(data) > 100:
            return data
    except Exception as err:
        print(f"KnowEdit ZsRE JSON fetch fallback ({err!r})", flush=True)

    for ds_name in ("wangzn2001/zsre", "mungg/zsre"):
        try:
            splits = datasets.get_dataset_split_names(ds_name)
            split = "validation" if "validation" in splits else splits[0]
            return list(datasets.load_dataset(ds_name, split=split))
        except Exception as err:
            print(f"ZsRE dataset {ds_name} fallback ({err!r})", flush=True)
    raise RuntimeError("Could not load any ZsRE dataset")


def load_zsre_multitoken_cases(
    tokenizer,
    excluded_subjects: set[str] | None = None,
    max_cases: int = 128,
    min_answer_tokens: int = 2,
    max_answer_tokens: int = 8,
    prepend_bos: bool = False,
) -> list[dict]:
    """Load clean 3-shot multi-token ZsRE QA cases (zero ZsRE leakage)."""
    raw = _extract_zsre_rows()
    excluded = {s.strip().lower() for s in (excluded_subjects or set())}
    bos_id = int(tokenizer.bos_token_id) if (prepend_bos and tokenizer.bos_token_id is not None) else None
    prefix = [bos_id] if bos_id is not None else []
    cases: list[dict] = []
    seen_prompts: set[str] = set()

    for idx, row in enumerate(raw):
        prompt = (row.get("prompt") or row.get("src") or "").strip()
        rephrase = (row.get("rephrase") or row.get("rephrase_prompt") or "").strip()
        subject = str(row.get("subject", "")).strip()
        if subject and subject.lower() in excluded:
            continue
        gt = row.get("ground_truth") or row.get("answers") or ""
        new = row.get("target_new") or row.get("alt") or ""
        if isinstance(gt, list):
            gt = gt[0] if gt else ""
        if isinstance(new, list):
            new = new[0] if new else ""
        gt, new = str(gt).strip(), str(new).strip()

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

        if not (prompt and rephrase and gt and new and loc_prompt and loc_ans):
            continue
        if normalize_answer(gt) == normalize_answer(new) or prompt.lower() in seen_prompts:
            continue

        ans_only_ids = tokenizer.encode(" " + new, add_special_tokens=False)
        if not (min_answer_tokens <= len(ans_only_ids) <= max_answer_tokens):
            continue
        target_new_ids = tokenizer.encode(" " + new + "\n", add_special_tokens=False)
        p_ids = prefix + tokenizer.encode(format_zsre_prompt(prompt), add_special_tokens=False)
        r_ids = prefix + tokenizer.encode(format_zsre_prompt(rephrase), add_special_tokens=False)
        l_ids = prefix + tokenizer.encode(format_zsre_prompt(loc_prompt), add_special_tokens=False)
        if not (p_ids and r_ids and l_ids and target_new_ids):
            continue
        if max(len(p_ids), len(r_ids), len(l_ids)) > 160:
            continue

        seen_prompts.add(prompt.lower())
        cases.append(
            {
                "case_id": idx,
                "subject": subject,
                "question": prompt,
                "prompt_ids": p_ids,
                "rephrase_ids": r_ids,
                "loc_ids": l_ids,
                "ground_truth": gt,
                "target_new": new,
                "target_new_ids": target_new_ids,
                "num_answer_tokens": len(ans_only_ids),
                "loc_ans": loc_ans,
            }
        )
        if len(cases) >= max_cases:
            break
    return cases


def _extract_mquake_rows() -> list[dict]:
    import datasets

    for url in MQUAKE_URLS:
        try:
            data = _fetch_json_url(url, timeout=40)
            if isinstance(data, list) and len(data) > 50:
                return data
        except Exception as err:
            print(f"MQuAKE URL {url} fallback ({err!r})", flush=True)

    for ds_name in ("henryzhongsc/MQuAKE-Remastered", "MQuAKE/MQuAKE-CF-3k"):
        try:
            splits = datasets.get_dataset_split_names(ds_name)
            for sp in splits:
                ds = datasets.load_dataset(ds_name, split=sp)
                if len(ds) > 50:
                    return list(ds)
        except Exception as err:
            print(f"MQuAKE HF {ds_name} fallback ({err!r})", flush=True)
    raise RuntimeError("Could not load MQuAKE dataset from GitHub or HuggingFace")


def load_mquake_cases(
    tokenizer,
    excluded_subjects: set[str] | None = None,
    max_cases: int = 200,
) -> list[dict]:
    """Load 1-edit 2-hop and 3-hop MQuAKE cases strictly disjoint from training subjects."""
    raw = _extract_mquake_rows()
    excluded = {s.strip().lower() for s in (excluded_subjects or set())}
    cases: list[dict] = []

    for idx, row in enumerate(raw):
        rws = row.get("requested_rewrite") or []
        if len(rws) != 1:
            continue
        rw = rws[0]
        subj = str(rw.get("subject", "")).strip()
        if not subj or subj.lower() in excluded:
            continue
        hops = row.get("new_single_hops") or []
        if len(hops) not in (2, 3):
            continue
        questions = [q.strip() for q in (row.get("questions") or []) if isinstance(q, str) and len(q.strip()) > 5]
        if not questions:
            continue

        orig_ans = str(row.get("answer", "")).strip()
        new_ans = str(row.get("new_answer", "")).strip()
        if not orig_ans or not new_ans or normalize_answer(orig_ans) == normalize_answer(new_ans):
            continue
        orig_aliases = [orig_ans] + [str(a).strip() for a in (row.get("answer_alias") or []) if str(a).strip()]
        new_aliases = [new_ans] + [str(a).strip() for a in (row.get("new_answer_alias") or []) if str(a).strip()]

        hop1_q = str(hops[0].get("question", "")).strip()
        base_cloze = str(rw["prompt"]).format(subj).strip()
        base_new = str(rw["target_new"]["str"]).strip()
        base_true = str(rw["target_true"]["str"]).strip()
        if not (base_cloze and base_new and base_true) or normalize_answer(base_new) == normalize_answer(base_true):
            continue

        # Edit using the clean 3-shot QA form of hop-1 when available (matches CoT/QA retrieval format).
        edit_prompt_text = format_zsre_prompt(hop1_q) if hop1_q else base_cloze
        edit_prompt_ids = tokenizer.encode(edit_prompt_text, add_special_tokens=False)
        target_new_ids = tokenizer.encode(" " + base_new + "\n", add_special_tokens=False)
        if not edit_prompt_ids or not target_new_ids or len(target_new_ids) > 10:
            continue

        bridge_hops = []
        for bh in hops[1:]:
            bq = str(bh.get("question", "")).strip()
            ba = str(bh.get("answer", "")).strip()
            b_aliases = [ba] + [str(a).strip() for a in (bh.get("answer_alias") or []) if str(a).strip()]
            if bq and ba:
                bridge_hops.append(
                    {
                        "question": bq,
                        "prompt_ids": tokenizer.encode(format_zsre_prompt(bq), add_special_tokens=False),
                        "answers": b_aliases,
                    }
                )
        if not bridge_hops:
            continue

        mh_direct_ids = tokenizer.encode(format_mquake_direct_prompt(questions[0]), add_special_tokens=False)
        mh_cot_ids = tokenizer.encode(format_mquake_cot_prompt(questions[0]), add_special_tokens=False)
        cases.append(
            {
                "case_id": int(row.get("case_id", idx)),
                "subject": subj,
                "num_hops": len(hops),
                "edit_prompt_ids": edit_prompt_ids,
                "base_true": base_true,
                "base_new": base_new,
                "target_new_ids": target_new_ids,
                "bridge_hops": bridge_hops,
                "multihop_question": questions[0],
                "mh_direct_ids": mh_direct_ids,
                "mh_cot_ids": mh_cot_ids,
                "orig_answers": orig_aliases,
                "new_answers": new_aliases,
            }
        )
        if len(cases) >= max_cases:
            break
    return cases


def run_zsre_multitoken_eval(
    model: nn.Module,
    single_cases: list[dict],
    seq_cases: list[dict],
    layer_indices: tuple[int, ...],
    projectors: dict[int, Tensor] | None,
    tokenizer,
    pad_id: int,
    max_total_norm: float,
    step_size: float,
    edit_steps: int,
    device: torch.device,
    seq_checkpoints: tuple[int, ...] = (1, 8, 16, 24, 32),
) -> dict:
    """Evaluate multi-token ZsRE single-fact (N=64) + sequential (N=32, no reset) editing."""
    layers = tuple(int(l) for l in layer_indices)
    for p in model.parameters():
        p.requires_grad_(False)
    originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in layers}

    # Pre-edit locality greedy answers & log-probs for all cases.
    def _precompute_locality(cases: list[dict]) -> list[dict]:
        preds = greedy_generate_batch(
            model, [c["loc_ids"] for c in cases], tokenizer, pad_id, device, max_new_tokens=10
        )
        out = []
        for c, pred in zip(cases, preds):
            pred_ids = tokenizer.encode(" " + (pred if pred else c["loc_ans"]) + "\n", add_special_tokens=False)[:8]
            if not pred_ids:
                pred_ids = [pad_id]
            _, logp = teacher_forced_span_stats(model, c["loc_ids"], pred_ids, device)
            out.append({"pre_pred": pred, "pre_ids": pred_ids, "pre_logp": logp})
        return out

    started = time.perf_counter()
    pre_single = _precompute_locality(single_cases)

    # Single-fact multi-token ZsRE
    s_succ = s_em = s_f1 = s_span = 0.0
    r_em = r_f1 = r_span = 0.0
    l_em = l_f1 = l_kl = 0.0
    try:
        for idx, case in enumerate(single_cases):
            with torch.no_grad():
                for l, orig in originals.items():
                    model.model.layers[l].mlp.down_proj.weight.copy_(orig)
            res = edit_qwen_mlp_nullspace_multi(
                model,
                layers,
                case["prompt_ids"],
                case["target_new_ids"],
                pad_id,
                device,
                projectors=projectors,
                max_total_norm=max_total_norm,
                step_size=step_size,
                max_steps=edit_steps,
                target_probability=0.75,
                rank_one=False,
            )
            preds = greedy_generate_batch(
                model,
                [case["prompt_ids"], case["rephrase_ids"], case["loc_ids"]],
                tokenizer,
                pad_id,
                device,
                max_new_tokens=12,
                batch_size=3,
            )
            e_acc, _ = teacher_forced_span_stats(model, case["prompt_ids"], case["target_new_ids"], device)
            r_acc, _ = teacher_forced_span_stats(model, case["rephrase_ids"], case["target_new_ids"], device)
            _, post_loc_logp = teacher_forced_span_stats(model, case["loc_ids"], pre_single[idx]["pre_ids"], device)
            pre_lp = pre_single[idx]["pre_logp"].float()
            kl = (pre_lp.exp() * (pre_lp - post_loc_logp.float())).sum(dim=-1)

            s_succ += float(res["success"])
            s_em += answer_exact_match(preds[0], [case["target_new"]])
            s_f1 += answer_token_f1(preds[0], [case["target_new"]])
            s_span += e_acc
            r_em += answer_exact_match(preds[1], [case["target_new"]])
            r_f1 += answer_token_f1(preds[1], [case["target_new"]])
            r_span += r_acc
            l_em += answer_exact_match(preds[2], [pre_single[idx]["pre_pred"]])
            l_f1 += answer_token_f1(preds[2], [pre_single[idx]["pre_pred"]])
            l_kl += float(kl.mean())

        n_s = max(1, len(single_cases))
        single_summary = {
            "n": len(single_cases),
            "mean_answer_tokens": sum(c["num_answer_tokens"] for c in single_cases) / n_s,
            "budget": max_total_norm,
            "success_rate": s_succ / n_s,
            "edit_em": s_em / n_s,
            "edit_f1": s_f1 / n_s,
            "edit_span_acc": s_span / n_s,
            "rephrase_em": r_em / n_s,
            "rephrase_f1": r_f1 / n_s,
            "rephrase_span_acc": r_span / n_s,
            "locality_unchanged_em": l_em / n_s,
            "locality_unchanged_f1": l_f1 / n_s,
            "locality_mean_kl": l_kl / n_s,
        }

        # Sequential 32-edit multi-token ZsRE without reset
        with torch.no_grad():
            for l, orig in originals.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(orig)
        pre_seq = _precompute_locality(seq_cases)
        ckpt_rows = []
        for step_num, case in enumerate(seq_cases, start=1):
            step_res = edit_qwen_mlp_nullspace_multi(
                model,
                layers,
                case["prompt_ids"],
                case["target_new_ids"],
                pad_id,
                device,
                projectors=projectors,
                max_total_norm=max_total_norm,
                step_size=step_size,
                max_steps=edit_steps,
                target_probability=0.75,
                rank_one=False,
            )
            if step_num in seq_checkpoints or step_num == len(seq_cases):
                sub = seq_cases[:step_num]
                e_preds = greedy_generate_batch(model, [c["prompt_ids"] for c in sub], tokenizer, pad_id, device, max_new_tokens=12)
                r_preds = greedy_generate_batch(model, [c["rephrase_ids"] for c in sub], tokenizer, pad_id, device, max_new_tokens=12)
                l_preds = greedy_generate_batch(model, [c["loc_ids"] for c in sub], tokenizer, pad_id, device, max_new_tokens=10)
                e_em = sum(answer_exact_match(p, [c["target_new"]]) for p, c in zip(e_preds, sub)) / step_num
                e_f1 = sum(answer_token_f1(p, [c["target_new"]]) for p, c in zip(e_preds, sub)) / step_num
                rep_em = sum(answer_exact_match(p, [c["target_new"]]) for p, c in zip(r_preds, sub)) / step_num
                rep_f1 = sum(answer_token_f1(p, [c["target_new"]]) for p, c in zip(r_preds, sub)) / step_num
                loc_em = sum(answer_exact_match(p, [pre_seq[k]["pre_pred"]]) for k, p in enumerate(l_preds)) / step_num
                loc_f1 = sum(answer_token_f1(p, [pre_seq[k]["pre_pred"]]) for k, p in enumerate(l_preds)) / step_num
                span_e = sum(teacher_forced_span_stats(model, c["prompt_ids"], c["target_new_ids"], device)[0] for c in sub) / step_num
                span_r = sum(teacher_forced_span_stats(model, c["rephrase_ids"], c["target_new_ids"], device)[0] for c in sub) / step_num
                kl_s = 0.0
                for k, c in enumerate(sub):
                    _, post_lp = teacher_forced_span_stats(model, c["loc_ids"], pre_seq[k]["pre_ids"], device)
                    pre_lp = pre_seq[k]["pre_logp"].float()
                    kl_s += float((pre_lp.exp() * (pre_lp - post_lp.float())).sum(dim=-1).mean())
                ckpt_rows.append(
                    {
                        "step": step_num,
                        "last_edit_success": bool(step_res["success"]),
                        "edit_em": e_em,
                        "edit_f1": e_f1,
                        "edit_span_acc": span_e,
                        "rephrase_em": rep_em,
                        "rephrase_f1": rep_f1,
                        "rephrase_span_acc": span_r,
                        "locality_unchanged_em": loc_em,
                        "locality_unchanged_f1": loc_f1,
                        "locality_mean_kl": kl_s / step_num,
                    }
                )
    finally:
        with torch.no_grad():
            for l, orig in originals.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(orig)

    return {
        "single": single_summary,
        "sequential": ckpt_rows,
        "elapsed_seconds": time.perf_counter() - started,
    }


def run_mquake_eval(
    model: nn.Module,
    single_cases: list[dict],
    seq_cases: list[dict],
    layer_indices: tuple[int, ...],
    projectors: dict[int, Tensor] | None,
    tokenizer,
    pad_id: int,
    max_total_norm: float,
    step_size: float,
    edit_steps: int,
    device: torch.device,
) -> dict:
    """Evaluate MQuAKE 2-hop / 3-hop factual implication propagation (Direct & CoT + bridge preservation)."""
    layers = tuple(int(l) for l in layer_indices)
    for p in model.parameters():
        p.requires_grad_(False)
    originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in layers}
    started = time.perf_counter()

    def _eval_case_post(case: dict) -> dict:
        h1_pred = greedy_generate_batch(model, [case["edit_prompt_ids"]], tokenizer, pad_id, device, max_new_tokens=12, batch_size=1)[0]
        mh_dir_pred = greedy_generate_batch(model, [case["mh_direct_ids"]], tokenizer, pad_id, device, max_new_tokens=12, batch_size=1)[0]
        mh_cot_raw = greedy_generate_batch(model, [case["mh_cot_ids"]], tokenizer, pad_id, device, max_new_tokens=48, batch_size=1)[0]
        mh_cot_ans = extract_cot_answer(mh_cot_raw)
        bh_preds = greedy_generate_batch(
            model, [b["prompt_ids"] for b in case["bridge_hops"]], tokenizer, pad_id, device, max_new_tokens=12
        )
        bh_em = sum(answer_exact_match(p, b["answers"]) for p, b in zip(bh_preds, case["bridge_hops"])) / len(case["bridge_hops"])
        bh_f1 = sum(answer_token_f1(p, b["answers"]) for p, b in zip(bh_preds, case["bridge_hops"])) / len(case["bridge_hops"])
        return {
            "hop1_em": answer_exact_match(h1_pred, [case["base_new"]]),
            "hop1_f1": answer_token_f1(h1_pred, [case["base_new"]]),
            "bridge_em": bh_em,
            "bridge_f1": bh_f1,
            "direct_em": answer_exact_match(mh_dir_pred, case["new_answers"]),
            "direct_f1": answer_token_f1(mh_dir_pred, case["new_answers"]),
            "cot_em": answer_exact_match(mh_cot_ans, case["new_answers"]),
            "cot_f1": answer_token_f1(mh_cot_ans, case["new_answers"]),
            "num_hops": case["num_hops"],
        }

    # Pre-edit bridge accuracy baseline.
    pre_bh_em = 0.0
    for c in single_cases:
        bh_preds = greedy_generate_batch(
            model, [b["prompt_ids"] for b in c["bridge_hops"]], tokenizer, pad_id, device, max_new_tokens=12
        )
        pre_bh_em += sum(answer_exact_match(p, b["answers"]) for p, b in zip(bh_preds, c["bridge_hops"])) / len(c["bridge_hops"])
    pre_bh_em /= max(1, len(single_cases))

    single_rows: list[dict] = []
    seq_summary: dict = {}
    try:
        for case in single_cases:
            with torch.no_grad():
                for l, orig in originals.items():
                    model.model.layers[l].mlp.down_proj.weight.copy_(orig)
            edit_qwen_mlp_nullspace_multi(
                model,
                layers,
                case["edit_prompt_ids"],
                case["target_new_ids"],
                pad_id,
                device,
                projectors=projectors,
                max_total_norm=max_total_norm,
                step_size=step_size,
                max_steps=edit_steps,
                target_probability=0.75,
                rank_one=False,
            )
            single_rows.append(_eval_case_post(case))

        def _summarize(rows: list[dict]) -> dict:
            n = max(1, len(rows))
            return {
                "n": len(rows),
                "hop1_em": sum(r["hop1_em"] for r in rows) / n,
                "hop1_f1": sum(r["hop1_f1"] for r in rows) / n,
                "bridge_em": sum(r["bridge_em"] for r in rows) / n,
                "bridge_f1": sum(r["bridge_f1"] for r in rows) / n,
                "direct_em": sum(r["direct_em"] for r in rows) / n,
                "direct_f1": sum(r["direct_f1"] for r in rows) / n,
                "cot_em": sum(r["cot_em"] for r in rows) / n,
                "cot_f1": sum(r["cot_f1"] for r in rows) / n,
            }

        single_summary = {
            "pre_edit_bridge_em": pre_bh_em,
            "all": _summarize(single_rows),
            "hop_2": _summarize([r for r in single_rows if r["num_hops"] == 2]),
            "hop_3": _summarize([r for r in single_rows if r["num_hops"] == 3]),
        }

        # Sequential 16-edit MQuAKE without reset
        with torch.no_grad():
            for l, orig in originals.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(orig)
        for case in seq_cases:
            edit_qwen_mlp_nullspace_multi(
                model,
                layers,
                case["edit_prompt_ids"],
                case["target_new_ids"],
                pad_id,
                device,
                projectors=projectors,
                max_total_norm=max_total_norm,
                step_size=step_size,
                max_steps=edit_steps,
                target_probability=0.75,
                rank_one=False,
            )
        seq_rows = [_eval_case_post(c) for c in seq_cases]
        seq_summary = _summarize(seq_rows)
    finally:
        with torch.no_grad():
            for l, orig in originals.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(orig)

    return {
        "single": single_summary,
        "sequential_16": seq_summary,
        "elapsed_seconds": time.perf_counter() - started,
    }
