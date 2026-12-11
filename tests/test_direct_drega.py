"""Behavioral checks for direct residual partitioning and causal LM outputs."""
import torch
from kr.direct import DirectDREGALLM
from kr.llm import ModernDREGALLM


def test_direct_objectives_preserve_causality_and_backpropagate():
    cfg = dict(vocab_size=128, max_seq_len=16, d_model=48, n_layer=2, n_head=4, mlp_hidden=96)
    torch.manual_seed(5)
    base = ModernDREGALLM(**cfg)
    torch.manual_seed(6)
    direct = DirectDREGALLM(**cfg, num_slots=12, slot_dim=4, direct_layers=(0, 1), use_ebm=True)
    missing, unexpected = direct.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('direct_energies.') for k in missing)
    tokens = torch.randint(0, 128, (4, 16))
    changed = tokens.clone()
    changed[:, 8:] = torch.randint(0, 128, (4, 8))
    base.eval(); direct.eval()
    with torch.no_grad():
        expected = base(tokens)[0]
        actual = direct(tokens)[0]
        assert torch.equal(actual, expected)
        assert torch.allclose(actual[:, :8], direct(changed)[0][:, :8], atol=1e-6)
    direct.train()
    _, slots, _, _ = direct(tokens)
    assert all(value.shape == (4, 4, 12, 4) for value in slots.values())
    fac, rel = direct.direct_losses(slots)
    for loss in (fac, rel):
        grad = torch.autograd.grad(loss, direct.blocks[-1].mlp.down.weight, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0


def test_factorization_only_has_no_energy_parameters():
    model = DirectDREGALLM(vocab_size=32, max_seq_len=8, d_model=24, n_layer=1, n_head=4,
                          mlp_hidden=48, num_slots=12, slot_dim=2, direct_layers=(0,), use_ebm=False)
    model.train()
    _, slots, _, _ = model(torch.randint(0, 32, (3, 8)))
    fac, rel = model.direct_losses(slots)
    assert torch.isfinite(fac) and rel.item() == 0
    assert not list(model.direct_energies.parameters())


def test_direct_position_sampling_independent_of_negative_rng():
    cfg = dict(vocab_size=32, max_seq_len=8, d_model=24, n_layer=1, n_head=4,
               mlp_hidden=48, num_slots=12, slot_dim=2, direct_layers=(0,), use_ebm=True)
    torch.manual_seed(7)
    first = DirectDREGALLM(**cfg)
    second = DirectDREGALLM(**cfg)
    second.load_state_dict(first.state_dict())
    first.train(); second.train()
    tokens = torch.randint(0, 32, (3, 8))
    _, sampled, _, _ = first(tokens)
    first.direct_losses(sampled)  # consumes RNG to construct shuffled negatives
    _, _, _, _ = second(tokens)
    _, a, _, _ = first(tokens)
    _, b, _, _ = second(tokens)
    assert torch.equal(a[0], b[0])
    changed = tokens.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 32
    assert torch.allclose(first(tokens)[0][:, :4], first(changed)[0][:, :4], atol=1e-6)
