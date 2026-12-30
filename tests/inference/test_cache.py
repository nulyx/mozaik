import pytest
import torch

from block_modes import MODES, check_cached_matches_full, full_logits, perturbed, text_like, tiny
from mozaik.inference import Generator
from mozaik.model import MozaikModel, get_config
from mozaik.tokenizer import PAD_ID

CFG = get_config("mozaik-tiny")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = MozaikModel(CFG).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


@pytest.fixture(scope="module", params=MODES)
def mode_model(request):
    return perturbed(tiny(request.param))


@pytest.mark.parametrize("prefill_len", [0, 1, 3, 4, 5, 15, 16, 17, 23, 24, 25, 33, 48, 64])
@torch.no_grad()
def test_cached_generation_matches_full_forward(mode_model, prefill_len):
    """Every position, pads included (word-bounded blocks), equals one full forward."""
    raw = text_like(100, seed=prefill_len)
    state, laid = check_cached_matches_full(mode_model, raw, prefill_len)
    assert state.t == len(laid)
    assert state.n_blocks == len(laid) // mode_model.cfg.block_size
    if mode_model.cfg.block_mode == "word":
        assert (laid == PAD_ID).any()  # the spaces did close blocks early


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
def test_batched_generation_matches_full_forward_mixed_lengths(mode_model):
    """Batched state with arbitrary prompt lengths matches exact full forward at every position;
    each sequence gets its own pads when a space closes its block."""
    lengths = [0, 3, 16, 21]
    n = 60
    raws = [text_like(n, seed=11 + i) for i in range(len(lengths))]
    layout = mode_model.cfg.layout
    arranged = [layout.arrange(r, close_end=False) for r in raws]
    fulls = [full_logits(mode_model, laid) for laid, _, _ in arranged]

    gen = Generator(mode_model)
    state = gen.prefill_batch([r[:ln] for r, ln in zip(raws, lengths, strict=True)])
    assert state.memory_bytes() > 0
    done = list(lengths)
    while min(done) < n:
        active = torch.tensor([d < n for d in done])
        logits = gen.next_logits_batch(state, active)
        next_toks = torch.zeros(len(lengths), dtype=torch.long)
        for i, d in enumerate(done):
            if d < n:
                t = int(state.t[i].item())
                assert t == arranged[i][2][d], (i, d)
                assert torch.allclose(logits[i], fulls[i][t], atol=1e-4), (i, t)
                next_toks[i] = raws[i][d]
        gen.feed_batch(state, next_toks, active)
        done = [d + 1 if d < n else d for d in done]
    for i, (laid, _, _) in enumerate(arranged):
        assert state.tokens[i] == laid.tolist()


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
