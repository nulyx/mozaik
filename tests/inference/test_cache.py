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


@torch.no_grad()
def test_batched_generation_matches_full_forward_mixed_lengths(model):
    """Batched state with arbitrary prompt lengths matches exact full forward at every position."""
    torch.manual_seed(11)
    lengths = [0, 3, 16, 21]
    n_total = 40
    seqs = [torch.randint(0, 256, (1, n_total)) for _ in lengths]
    fulls = []
    for s in seqs:
        padded = torch.cat([s, torch.zeros(1, 48 - n_total, dtype=torch.long)], dim=1)
        fulls.append(model(padded)[0])

    gen = Generator(model)
    prompts = [s[0, :ln].tolist() for s, ln in zip(seqs, lengths, strict=True)]
    state = gen.prefill_batch(prompts)
    assert state.memory_bytes() > 0
    for _ in range(n_total):
        active = state.t < n_total
        if not active.any():
            break
        logits = gen.next_logits_batch(state, active)
        next_toks = torch.zeros(len(lengths), dtype=torch.long)
        for i in range(len(lengths)):
            if active[i]:
                t = int(state.t[i].item())
                assert torch.allclose(logits[i], fulls[i][t], atol=1e-4), (i, t)
                next_toks[i] = seqs[i][0, t]
        gen.feed_batch(state, next_toks, active)
    assert (state.t == n_total).all()


def test_complete_batch_matches_single_complete(model):
    gen = Generator(model)
    prompts = ["Merhaba", "Once upon a time, there was a cat", "x"]
    batched = gen.complete_batch(prompts, max_bytes=20, seed=5, temperature=0.8)
    singles = [gen.complete(p, max_bytes=20, seed=5, temperature=0.8) for p in prompts]
    assert batched == singles
    assert len(gen.last_stops) == len(prompts)


def test_compiled_generator_matches_eager(model):
    eager = Generator(model)
    compiled = Generator(model).compile(mode="default")
    assert compiled.compiled
    a = eager.complete("Bugün hava", max_bytes=20, seed=3, temperature=0.0)
    b = compiled.complete("Bugün hava", max_bytes=20, seed=3, temperature=0.0)
    assert a == b


@torch.no_grad()
def test_legacy_shared_projection_cache_matches_full_forward():
    """split_projections=False (legacy checkpoints) keeps exact cache equivalence."""
    torch.manual_seed(7)
    m = MozaikModel(get_config("mozaik-tiny", split_projections=False)).eval()
    ids = torch.randint(0, 256, (1, 40))
    padded = torch.cat([ids, torch.zeros(1, 48 - 40, dtype=torch.long)], dim=1)
    full = m(padded)[0]
    gen = Generator(m)
    state = gen.new_state()
    gen.prefill(state, ids[0, :17].tolist())
    for t in range(17, 40):
        assert torch.allclose(gen.next_logits(state), full[t], atol=1e-4)
        gen.feed(state, int(ids[0, t]))
