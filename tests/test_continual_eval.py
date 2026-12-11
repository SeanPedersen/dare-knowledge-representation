"""CPU unit tests for multi-layer continual editing, batched controls, and sleep loops."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kr.continual_eval import (  # noqa: E402
    eval_controls_batched,
    measure_multilayer_key_geometry,
    run_multiwave_sleep_loop,
    run_sequential_cf_multi,
)
from kr.nullspace_edit import build_nullspace_projectors_multi, estimate_key_covariances_multi  # noqa: E402


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockLayer(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.mlp = _MockSwiGLUMLP(hidden, inter)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + self.mlp(self.ln(x)),)


class _MockQwenDeep(nn.Module):
    def __init__(self, vocab: int = 48, hidden: int = 32, inter: int = 64, n_layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=n_layers
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_MockLayer(hidden, inter) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)[0]
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))


def _fake_cases(n: int = 6) -> list[dict]:
    cases = []
    for i in range(n):
        base = 2 + (i * 3) % 30
        cases.append(
            {
                "case_id": i,
                "subject": f"subj_{i}",
                "prompt": f"p_{i}",
                "prompt_ids": [base, base + 1, base + 2, base + 3],
                "true_id": (i % 10) + 1,
                "new_id": ((i + 5) % 10) + 11,
                "paraphrase_ids": [[base, base + 2, base + 3], [base + 1, base + 2, base + 3]],
                "neighborhood_ids": [[base + 4, base + 5, base + 6], [base + 5, base + 6, base + 7]],
            }
        )
    return cases


def _dummy_ppl(_model, _chunks, _device) -> float:
    return 10.0


def test_batched_controls_and_multilayer_geometry():
    torch.manual_seed(0)
    model = _MockQwenDeep()
    cases = _fake_cases(6)
    ctrl = eval_controls_batched(model, cases, pad_id=0, device=torch.device("cpu"), batch_size=3)
    assert len(ctrl) == 6
    assert ctrl[0]["nb_logp"].shape == (2, 48)
    assert ctrl[0]["para_argmax_new"].shape == (2,)

    geom = measure_multilayer_key_geometry(model, cases, (2, 3, 4), pad_id=0, device=torch.device("cpu"), batch_size=3)
    assert set(geom["per_layer"].keys()) == {"2", "3", "4"}
    assert geom["mean_rank"] > 0.0 and geom["mean_sir_neighborhood"] >= 0.0


def test_sequential_multi_and_sleep_loop_smoke(monkeypatch):
    import kr.continual_eval as ce

    monkeypatch.setattr(ce, "SLEEP_TRAINABLE_LAYERS", (2, 3, 4))
    torch.manual_seed(1)
    device = torch.device("cpu")
    model = _MockQwenDeep(n_layers=6)
    chunks = torch.randint(1, 48, (8, 12))
    cases = _fake_cases(8)
    layers = (2, 3, 4)

    covs = estimate_key_covariances_multi(model, chunks, layers, device, batch_size=4, max_chunks=8)
    projs, _ = build_nullspace_projectors_multi(covs, ridge_scale=0.05)

    w_before = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in layers}
    seq_res = run_sequential_cf_multi(
        model,
        cases[:4],
        layers,
        projs,
        chunks[:2],
        _dummy_ppl,
        pad_id=0,
        max_total_norm=0.4,
        step_size=0.15,
        edit_steps=3,
        device=device,
        checkpoints=(1, 4),
        ppl_checkpoints=(4,),
    )
    assert len(seq_res["checkpoints"]) == 2
    # Must restore exact original weights after run_sequential_cf_multi.
    for l in layers:
        assert torch.allclose(model.model.layers[l].mlp.down_proj.weight, w_before[l])

    waves = [cases[:4], cases[4:8]]
    for cond in ("no_sleep", "cov_refresh_only", "drega_sleep_zero_replay", "drega_sleep_light_replay"):
        m_copy = _MockQwenDeep(n_layers=6)
        m_copy.load_state_dict(model.state_dict())
        res = run_multiwave_sleep_loop(
            m_copy,
            waves,
            chunks,
            chunks[:2],
            _dummy_ppl,
            pad_id=0,
            condition=cond,
            layer_indices=layers,
            drega_layers=(3, 4),
            max_total_norm=0.4,
            step_size=0.15,
            edit_steps=2,
            sleep_steps=2,
            sleep_lr=1e-4,
            replay_fraction=0.5,
            device=device,
            seed=0,
        )
        assert res["total_edits"] == 8
        expected_stages = 2 if cond == "no_sleep" else 3
        assert len(res["stages"]) == expected_stages
        last = res["stages"][-1]
        assert "wave_1" in last["per_wave_retention"]
        assert "wave_2" in last["per_wave_retention"]
