"""CPU unit tests for Milestone 2 (Pillar 3 multi-token ZsRE/MQuAKE + Pillar 4 closed-loop E(Z))."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.closed_loop import (  # noqa: E402
    calibrate_gate_thresholds,
    evaluate_detection_aurocs,
    run_closed_loop_stream,
    score_statement_batch,
)
from kr.multihop_eval import (  # noqa: E402
    answer_exact_match,
    answer_token_f1,
    extract_cot_answer,
    normalize_answer,
    run_mquake_eval,
    run_zsre_multitoken_eval,
)
from kr.nullspace_edit import build_nullspace_projectors_multi, estimate_key_covariances_multi  # noqa: E402
from kr.qwen_drega import DirectKeyDREGAAdapter  # noqa: E402


class _TinyTokenizer:
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "\n":
            return [2]
        return [3 + (ord(ch) % 25) for ch in text[:12]]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{i}" for i in ids)


class _MockSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockBlock(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.mlp = _MockSwiGLU(hidden, inter)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + self.mlp(self.ln(x)),)


class _MockLM(nn.Module):
    def __init__(self, vocab: int = 40, hidden: int = 32, inter: int = 64, n_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=n_layers
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_MockBlock(hidden, inter) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)[0]
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))


def test_answer_normalization_em_f1_and_cot_extraction():
    assert normalize_answer("The Eiffel Tower.\nExtra") == "eiffel tower"
    assert answer_exact_match("The United States!", ["United States", "USA"]) == 1.0
    assert abs(answer_token_f1("New York City", ["New York"]) - 0.8) < 1e-6
    cot = "X is in France. Capital of France is Paris. Therefore, the answer is: Paris.\nQuestion: next"
    assert extract_cot_answer(cot) == "Paris"


def test_zsre_and_mquake_multitoken_eval_smoke():
    torch.manual_seed(0)
    device = torch.device("cpu")
    model = _MockLM()
    tok = _TinyTokenizer()
    layers = (1, 2)
    chunks = torch.randint(3, 35, (6, 10))
    covs = estimate_key_covariances_multi(model, chunks, layers, device, batch_size=3, max_chunks=6)
    projs, _ = build_nullspace_projectors_multi(covs, ridge_scale=0.05)

    zsre_cases = [
        {
            "case_id": i,
            "prompt_ids": [4 + i, 6, 8, 10],
            "rephrase_ids": [5 + i, 6, 8, 10],
            "loc_ids": [12 + i, 14, 16],
            "target_new": f"w{20 + i} w{21 + i}",
            "target_new_ids": [20 + i, 21 + i, 2],
            "num_answer_tokens": 2,
            "loc_ans": "w7",
        }
        for i in range(3)
    ]
    z_res = run_zsre_multitoken_eval(
        model, zsre_cases, zsre_cases[:2], layers, projs, tok, pad_id=0,
        max_total_norm=0.5, step_size=0.2, edit_steps=3, device=device, seq_checkpoints=(1, 2),
    )
    assert z_res["single"]["n"] == 3
    assert len(z_res["sequential"]) == 2

    mq_cases = [
        {
            "case_id": i,
            "num_hops": 2 + (i % 2),
            "edit_prompt_ids": [4 + i, 7, 9],
            "base_true": "w10",
            "base_new": "w18 w19",
            "target_new_ids": [18, 19, 2],
            "bridge_hops": [{"question": "q", "prompt_ids": [11, 13, 15], "answers": ["w12"]}],
            "mh_direct_ids": [5, 8, 12],
            "mh_cot_ids": [6, 9, 14],
            "orig_answers": ["w10"],
            "new_answers": ["w22"],
        }
        for i in range(2)
    ]
    m_res = run_mquake_eval(
        model, mq_cases, mq_cases, layers, projs, tok, pad_id=0,
        max_total_norm=0.5, step_size=0.2, edit_steps=2, device=device,
    )
    assert m_res["single"]["all"]["n"] == 2
    assert m_res["sequential_16"]["n"] == 2


def test_closed_loop_energy_scoring_zero_logit_perturbation_and_gating():
    torch.manual_seed(5)
    device = torch.device("cpu")
    model = _MockLM()
    adapter = DirectKeyDREGAAdapter(model, mode="direct_key_drega", drega_layers=(2, 3), key_layers=(1, 2), queue_size=8)

    # Verify read-only monitoring probe causes EXACTLY zero logit perturbation.
    test_ids = torch.tensor([[4, 5, 6, 7]])
    with torch.no_grad():
        logits_with = model(input_ids=test_ids).logits.clone()
    # Also verify unsupervised statement EBM loss differentiates cleanly and updates statement_queues.
    model(input_ids=torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11]]))
    ebm_loss = adapter.compute_statement_ebm_loss(
        torch.tensor([0, 1]), torch.tensor([3, 3]), update_queues=True, clear_captures=True
    )
    assert torch.isfinite(ebm_loss) and ebm_loss.requires_grad
    assert adapter.statement_queues["2"].valid().shape[0] == 2
    adapter.remove()
    with torch.no_grad():
        logits_without = model(input_ids=test_ids).logits.clone()
    assert torch.equal(logits_with, logits_without)

    events = []
    cats = ["known_consistent", "known_consistent", "conflicting", "conflicting", "novel_unknown", "novel_unknown"]
    for i, cat in enumerate(cats):
        events.append(
            {
                "case_id": i,
                "category": cat,
                "prompt_ids": [4 + i, 7, 9, 11],
                "proposed_id": 15 + i,
                "alt_id": 25 + i,
                "true_id": 15 + i if cat != "conflicting" else 25 + i,
                "new_id": 25 + i if cat != "conflicting" else 15 + i,
                "paraphrase_ids": [[5 + i, 7, 9, 11]],
                "neighborhood_ids": [[10 + i, 12, 14]],
            }
        )

    adapter._attach(model)
    scores = score_statement_batch(model, adapter, events, pad_id=0, device=device, batch_size=3)
    adapter.remove()
    assert len(scores["drega_energy"]) == len(events)
    assert len(scores["token_nll"]) == len(events)

    aurocs = evaluate_detection_aurocs(scores, cats)
    assert "overall_auroc" in aurocs["drega_energy"]
    assert "conflict_auroc" in aurocs["token_nll"]

    thresh = calibrate_gate_thresholds(scores, cats)
    chunks = torch.randint(3, 35, (4, 10))
    covs = estimate_key_covariances_multi(model, chunks, (1, 2), device, batch_size=2, max_chunks=4)
    projs, _ = build_nullspace_projectors_multi(covs, ridge_scale=0.05)

    for pol in ("always_write", "oracle_gate", "nll_gate", "drega_energy_gate", "drega_plus_nll_gate"):
        res = run_closed_loop_stream(
            model,
            adapter,
            events,
            policy=pol,
            thresholds=thresh,
            layer_indices=(1, 2),
            projectors=projs,
            val_chunks=chunks[:2],
            eval_ppl_fn=lambda _m, _c, _d: 10.0,
            pad_id=0,
            max_total_norm=0.4,
            step_size=0.15,
            edit_steps=2,
            device=device,
        )
        assert res["stream_len"] == 6
        if pol == "always_write":
            assert res["writes_total"] == 6
        if pol == "oracle_gate":
            assert res["writes_total"] == 4 and res["false_write_rate_known"] == 0.0
