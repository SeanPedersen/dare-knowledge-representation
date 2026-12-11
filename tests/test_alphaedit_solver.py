"""CPU unit tests for AlphaEdit/ENCORE solver, Woodbury equivalence, null-space invariance, and BF16MasterAdamW."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.alphaedit_solver import (  # noqa: E402
    AlphaEditConfig,
    AlphaEditSolver,
    BF16MasterAdamW,
    LoRALinear,
    attach_lora_to_llama_layers,
    build_alphaedit_projectors,
    compute_alphaedit_layer_delta,
    compute_ngram_entropy,
    find_subject_last_token_idx,
    merge_and_remove_lora,
)
from kr.llama_utils import (  # noqa: E402
    MODEL_PRESETS,
    load_trainable_slice,
    resolve_candidate_model_ids,
    save_trainable_slice,
    verify_model_architecture,
)


class _MockSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockLlamaBlock(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.causal_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = _MockSwiGLU(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Lightweight causal cross-token mixing so subject-position edits propagate to later readout tokens.
        t = x.shape[1]
        tril = torch.tril(torch.ones((t, t), device=x.device, dtype=x.dtype))
        tril = tril / tril.sum(dim=-1, keepdim=True)
        x = x + 0.25 * self.causal_proj(torch.matmul(tril, self.ln(x)))
        return x + self.mlp(self.ln(x))


class _MockLlamaLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 48, inter: int = 96, n_layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="llama",
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=n_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_MockLlamaBlock(hidden, inter) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))


class _WordTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for word in text.strip().split():
            if word not in self._vocab:
                self._vocab[word] = 3 + (len(self._vocab) % 55)
            ids.append(self._vocab[word])
        return ids


@pytest.mark.parametrize("projector_mode", ["hard", "smooth"])
def test_woodbury_matches_naive_alphaedit_across_sequential_batches(projector_mode: str):
    torch.manual_seed(42)
    d_h, d_k, b = 16, 48, 6
    lam = 2.5

    # Build a rank-12 preserved key matrix K_0 so null space has dimension 36.
    k0 = torch.randn(d_k, 12)
    cov = (k0 @ k0.T) / 12.0
    eigvals, eigvecs = torch.linalg.eigh(0.5 * (cov + cov.T))
    eigvals = eigvals.clamp_min(0.0)
    if projector_mode == "hard":
        u_null = eigvecs[:, eigvals < 1e-3]
        proj = u_null @ u_null.T
    else:
        alpha = 0.05 * float(eigvals.mean())
        proj = (eigvecs * (alpha / (eigvals + alpha)).unsqueeze(0)) @ eigvecs.T

    k_all_state = q_all_state = gram_state = None
    kp_cov = torch.zeros(d_k, d_k)

    for step in range(3):
        r = torch.randn(d_h, b)
        k1 = torch.randn(d_k, b)

        # Naive O(d_k^3) official AlphaEdit formula:
        # Delta = R K_1^T P (K_p K_p^T P + K_1 K_1^T P + lam I)^{-1}
        m_mat = kp_cov + (k1 @ k1.T)
        lhs = m_mat @ proj + lam * torch.eye(d_k)
        rhs = r @ k1.T @ proj
        delta_naive = torch.linalg.solve(lhs.T, rhs.T).T

        delta_wb, k_all_state, q_all_state, gram_state, diag = compute_alphaedit_layer_delta(
            residual=r,
            k1=k1,
            projector=proj,
            lam=lam,
            prev_k_all=k_all_state,
            prev_q_all=q_all_state,
            prev_gram=gram_state,
        )
        assert torch.allclose(delta_wb, delta_naive, atol=1e-4, rtol=1e-4)
        assert int(diag["cum_keys"]) == (step + 1) * b

        if projector_mode == "hard":
            # Exact null-space invariance: Delta @ K_0 == 0.
            leak = float((delta_wb @ k0).norm() / delta_wb.norm().clamp_min(1e-8))
            assert leak < 1e-5

        kp_cov = m_mat


def test_encore_norm_cap_preserves_exact_nullspace_invariance():
    torch.manual_seed(7)
    d_h, d_k, b = 12, 40, 5
    k0 = torch.randn(d_k, 10)
    cov = (k0 @ k0.T) / 10.0
    eigvals, eigvecs = torch.linalg.eigh(0.5 * (cov + cov.T))
    u_null = eigvecs[:, eigvals < 1e-3]
    proj = u_null @ u_null.T

    r = 5.0 * torch.randn(d_h, b)
    k1 = torch.randn(d_k, b)
    cap = 0.25
    delta, _, _, _, diag = compute_alphaedit_layer_delta(
        residual=r, k1=k1, projector=proj, lam=0.5, max_batch_norm=cap
    )
    assert diag["clipped"] == 1.0
    assert float(delta.norm()) <= cap + 1e-5
    leak = float((delta @ k0).norm() / delta.norm().clamp_min(1e-8))
    assert leak < 1e-5


def test_bf16_master_adamw_tracks_fp32_adamw_without_stalling():
    torch.manual_seed(123)
    w_init = torch.randn(64, 64) * 0.5
    w_fp32 = nn.Parameter(w_init.clone())
    w_bf16 = nn.Parameter(w_init.to(torch.bfloat16).clone())
    w_naive_bf16 = nn.Parameter(w_init.to(torch.bfloat16).clone())

    opt_fp32 = torch.optim.AdamW([w_fp32], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)
    opt_master = BF16MasterAdamW([w_bf16], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)
    opt_naive = torch.optim.AdamW([w_naive_bf16], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)

    for step in range(25):
        g = torch.randn(64, 64) * 0.1
        w_fp32.grad = g.clone()
        w_bf16.grad = g.to(torch.bfloat16)
        w_naive_bf16.grad = g.to(torch.bfloat16)
        opt_fp32.step()
        opt_master.step()
        opt_naive.step()
        opt_fp32.zero_grad()
        opt_master.zero_grad()
        opt_naive.zero_grad()

    delta_fp32 = (w_fp32.detach() - w_init).norm().item()
    delta_master = (w_bf16.detach().float() - w_init.to(torch.bfloat16).float()).norm().item()
    # Master optimizer must actually move weights at lr=2e-5 and stay close to fp32 AdamW.
    assert delta_master > 0.3 * delta_fp32
    assert (w_bf16.detach().float() - w_fp32.detach()).abs().mean().item() < 3e-3


def test_alphaedit_solver_batched_z_equals_serial_and_encore_mpes_stops_early():
    torch.manual_seed(9)
    device = torch.device("cpu")
    model = _MockLlamaLM(vocab=64, hidden=32, inter=64, n_layers=6)
    tok = _WordTokenizer()

    chunks = torch.randint(3, 50, (8, 12))
    projs, stats = build_alphaedit_projectors(
        model,
        chunks,
        layer_indices=(2, 3, 4),
        device=device,
        nullspace_threshold=0.05,
        projector_mode="hard_threshold",
        batch_size=4,
        max_chunks=8,
        store_on_cpu=True,
    )
    assert set(projs.keys()) == {2, 3, 4}
    assert all(st["null_fraction"] >= 0.05 for st in stats.values())

    cases = [
        {
            "prompt": "The capital of Alpha is",
            "subject": "Alpha",
            "target_new_ids": [14],
        },
        {
            "prompt": "The founder of Beta was",
            "subject": "Beta",
            "target_new_ids": [21, 22],
        },
        {
            "prompt": "The river of Gamma flows",
            "subject": "Gamma",
            "target_new_ids": [33],
        },
    ]

    cfg_serial = AlphaEditConfig(
        edit_layers=(2, 3, 4),
        alphaedit_lambda=1.0,
        v_num_grad_steps=6,
        v_lr=0.4,
        z_batch_size=1,
        encore_mpes=False,
    )
    cfg_batched = AlphaEditConfig(
        edit_layers=(2, 3, 4),
        alphaedit_lambda=1.0,
        v_num_grad_steps=6,
        v_lr=0.4,
        z_batch_size=3,
        encore_mpes=False,
    )
    z_serial, _ = AlphaEditSolver(model, tok, projs, cfg_serial, device).compute_batch_zs(cases)
    z_batched, _ = AlphaEditSolver(model, tok, projs, cfg_batched, device).compute_batch_zs(cases)
    assert torch.allclose(z_serial, z_batched, atol=1e-4, rtol=1e-4)

    # Run full AlphaEdit batch update and verify layer-0 (untargeted) is untouched while layer-4 changes.
    orig_l0 = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    orig_l4 = model.model.layers[4].mlp.down_proj.weight.detach().clone()
    solver = AlphaEditSolver(model, tok, projs, cfg_batched, device)
    info = solver.apply_batch_edit(cases)
    assert info["batch_size"] == 3
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, orig_l0)
    assert float((model.model.layers[4].mlp.down_proj.weight - orig_l4).norm()) > 0.0

    # Test ENCORE MPES stops strictly before v_num_grad_steps on an already-top-1 target.
    p_ids = [1] + tok.encode("The capital of Alpha is")
    with torch.no_grad():
        top1_tok = int(model(torch.tensor([p_ids])).logits[0, -1].argmax().item())
    cfg_encore = AlphaEditConfig(
        edit_layers=(2, 3, 4),
        alphaedit_lambda=1.0,
        v_num_grad_steps=8,
        v_lr=0.4,
        z_batch_size=2,
        encore_mpes=True,
        encore_target_prob=0.0,
        encore_max_batch_norm=0.2,
    )
    encore_solver = AlphaEditSolver(model, tok, projs, cfg_encore, device)
    _, estats = encore_solver.compute_batch_zs(
        [{"prompt": "The capital of Alpha is", "subject": "Alpha", "target_new_ids": [top1_tok]}]
    )
    assert estats["mean_z_steps"] == 0.0
    assert estats["mpes_early_stopped_frac"] == 1.0


def test_llama3_8b_preset_localized_slice_and_ngram_entropy(tmp_path):
    preset = MODEL_PRESETS["llama3_8b"]
    assert preset.key_layers == (4, 5, 6, 7, 8)
    assert preset.drega_layers == (5, 6, 7, 8)
    assert preset.resolved_trainable_layers() == (2, 3, 4, 5, 6, 7, 8, 9)
    assert resolve_candidate_model_ids(preset, hf_token="") == [
        "unsloth/llama-3-8b",
        "meta-llama/Meta-Llama-3-8B",
    ]
    verify_model_architecture(
        SimpleNamespace(model_type="llama", num_hidden_layers=32, hidden_size=4096, intermediate_size=14336),
        preset,
    )

    model = _MockLlamaLM(vocab=32, hidden=16, inter=32, n_layers=6)
    slice_path = tmp_path / "local_slice.pt"
    save_trainable_slice(model, slice_path, trainable_start_layer=2, trainable_layers=(2, 3), include_final_norm=False)
    saved = torch.load(slice_path, map_location="cpu", weights_only=True)
    assert all(k.startswith(("model.layers.2.", "model.layers.3.")) for k in saved.keys())

    orig_l2 = model.model.layers[2].mlp.down_proj.weight.detach().clone()
    orig_l5 = model.model.layers[5].mlp.down_proj.weight.detach().clone()
    with torch.no_grad():
        model.model.layers[2].mlp.down_proj.weight.add_(1.0)
        model.model.layers[5].mlp.down_proj.weight.add_(2.0)
    load_trainable_slice(model, slice_path)
    assert torch.allclose(model.model.layers[2].mlp.down_proj.weight, orig_l2)
    assert torch.allclose(model.model.layers[5].mlp.down_proj.weight, orig_l5 + 2.0)

    tok = _WordTokenizer()
    p_ids = [1] + tok.encode("The mother tongue of Danielle Darrieux is")
    s_pos = find_subject_last_token_idx(tok, "The mother tongue of Danielle Darrieux is", "Danielle Darrieux", p_ids, True)
    assert s_pos == 6  # [BOS, The, mother, tongue, of, Danielle, Darrieux, is] -> index 6

    low_ent = compute_ngram_entropy("the the the the the the the the the the the the")
    high_ent = compute_ngram_entropy(
        "Scientists discovered an unusual exoplanet orbiting a distant red dwarf star in the constellation Cygnus yesterday."
    )
    assert low_ent < 0.2
    assert high_ent > 3.5


def test_lora_attach_merge_equivalence_and_streaming_cpu_projectors():
    torch.manual_seed(17)
    model = _MockLlamaLM(vocab=32, hidden=16, inter=32, n_layers=4)
    x = torch.randint(1, 30, (2, 6))
    lora_params = attach_lora_to_llama_layers(model, (1, 2), rank=4, alpha=8.0)
    assert len(lora_params) == 12  # 2 layers * 3 MLP linears * (A, B)
    assert isinstance(model.model.layers[1].mlp.down_proj, LoRALinear)

    with torch.no_grad():
        for p in lora_params:
            p.normal_(0.0, 0.05)
        out_wrapped = model(x).logits.clone()

    merged_count = merge_and_remove_lora(model, (1, 2))
    assert merged_count == 6
    assert isinstance(model.model.layers[1].mlp.down_proj, nn.Linear)
    with torch.no_grad():
        out_merged = model(x).logits
    assert torch.allclose(out_wrapped, out_merged, atol=1e-5, rtol=1e-5)

    # Verify streaming CPU covariance builder produces exact match to standard builder.
    chunks = torch.randint(2, 30, (6, 8))
    p_std, _ = build_alphaedit_projectors(
        model, chunks, (1, 2), torch.device("cpu"), nullspace_threshold=0.05, batch_size=3, max_chunks=6
    )
    p_cpu, _ = build_alphaedit_projectors(
        model,
        chunks,
        (1, 2),
        torch.device("cpu"),
        nullspace_threshold=0.05,
        batch_size=3,
        max_chunks=6,
        stream_cov_to_cpu=True,
    )
    assert torch.allclose(p_std[1], p_cpu[1], atol=1e-5, rtol=1e-5)
    assert torch.allclose(p_std[2], p_cpu[2], atol=1e-5, rtol=1e-5)
