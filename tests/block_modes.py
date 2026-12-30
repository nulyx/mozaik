"""Tiny models for both block modes and a cache-equivalence check, shared by the tests.

``word``: word-bounded blocks (the default, 24-position slots); ``fixed``: 16-byte blocks.
"""

from __future__ import annotations

import numpy as np
import torch

from mozaik.model import MozaikModel, get_config
from mozaik.tokenizer.constants import PAD_ID

MODES = ("word", "fixed")
FIXED = {"block_mode": "fixed", "units_per_block": 4, "max_seq_len": 256}


def tiny(mode: str = "word", **overrides):
    """The ``mozaik-tiny`` preset in ``mode``; fixed blocks keep 16 blocks of context."""
    extra = FIXED if mode == "fixed" else {}
    return get_config("mozaik-tiny", **{**extra, **overrides})


def perturbed(cfg, scale: float = 0.05, seed: int = 0) -> MozaikModel:
    """A model whose every path matters: larger random weights than the default init."""
    torch.manual_seed(seed)
    m = MozaikModel(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * scale)
    return m


def text_like(n: int, seed: int = 0, space: float = 0.2) -> list[int]:
    """Random lowercase letters with spaces, so word-bounded blocks close early."""
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n) < space, 0x20, rng.integers(97, 123, n)).tolist()


@torch.no_grad()
def full_logits(model: MozaikModel, laid: np.ndarray) -> torch.Tensor:
    """Logits of a laid-out sequence, padded to whole blocks: (T, vocab)."""
    size = model.cfg.block_size
    t = len(laid) + (-len(laid)) % size
    ids = torch.full((1, t), PAD_ID, dtype=torch.long)
    ids[0, : len(laid)] = torch.from_numpy(laid.astype(np.int64))
    return model(ids)[0]


@torch.no_grad()
def check_cached_matches_full(model: MozaikModel, raw: list[int], prefill_len: int):
    """Generate ``raw`` with the cache (the pads come from :meth:`Generator.feed`) and compare
    every position with one full forward of the laid-out sequence."""
    from mozaik.inference import Generator

    laid, _, index = model.cfg.layout.arrange(raw, close_end=False)
    full = full_logits(model, laid)
    gen = Generator(model)
    state = gen.new_state()
    gen.prefill(state, raw[:prefill_len])
    assert state.tokens == laid[: state.t].tolist()
    for i in range(prefill_len, len(raw)):
        logits = gen.next_logits(state)
        assert state.t == index[i], f"token {i} at position {state.t}, expected {index[i]}"
        assert torch.allclose(logits, full[state.t], atol=1e-4), f"mismatch at token {i}"
        gen.feed(state, raw[i])
    assert state.tokens == laid[: state.t].tolist()
    return state, laid
