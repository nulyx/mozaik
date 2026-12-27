import pytest
import torch

from mozaik.inference import Generator
from mozaik.model import MozaikModel, get_config

CFG = get_config("mozaik-tiny")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = MozaikModel(CFG).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


@pytest.mark.parametrize("prefill_len", [0, 1, 3, 4, 5, 15, 16, 17, 33, 48, 64])
@torch.no_grad()
def test_cached_generation_matches_full_forward(model, prefill_len):
    torch.manual_seed(prefill_len)
    n = 70
    ids = torch.randint(0, 256, (1, n))
    padded = torch.cat([ids, torch.zeros(1, 80 - n, dtype=torch.long)], dim=1)
    full = model(padded)[0]

    gen = Generator(model)
    state = gen.new_state()
    gen.prefill(state, ids[0, :prefill_len].tolist())
    for t in range(prefill_len, n):
        logits = gen.next_logits(state)
        assert torch.allclose(logits, full[t], atol=1e-4), f"mismatch at position {t}"
        gen.feed(state, int(ids[0, t]))
    assert state.t == n
    assert state.n_blocks == n // 16


def test_next_logits_requires_feed(model):
    gen = Generator(model)
    state = gen.new_state()
    gen.next_logits(state)
    with pytest.raises(RuntimeError):
        gen.next_logits(state)


def test_prefill_requires_fresh_state(model):
    gen = Generator(model)
    state = gen.new_state()
    gen.prefill(state, [1, 2, 3])
    with pytest.raises(ValueError):
        gen.prefill(state, [4])


def test_state_memory_is_small(model):
    gen = Generator(model)
    state = gen.new_state()
    gen.prefill(state, list(range(40)))
    assert 0 < state.memory_bytes() < 1_000_000
