"""Sampling: temperature, top-k, top-p, repetition penalty and a UTF-8 validity constraint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from mozaik.tokenizer.constants import BOS_ID, END_ID, EOS_ID, NUM_BYTES, PAD_ID, VOCAB_SIZE


@dataclass
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    repetition_penalty: float = 1.1
    repetition_window: int = 256
    utf8_constraint: bool = True


# Tokens the model may produce: bytes and the stop tokens.
_ALLOWED = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
_ALLOWED[:NUM_BYTES] = True
_ALLOWED[EOS_ID] = True
_ALLOWED[END_ID] = True


class Utf8Constraint:
    """Tracks a partial UTF-8 character and masks bytes that would make the output invalid."""

    def __init__(self) -> None:
        self.remaining = 0  # continuation bytes still expected

    def allowed(self, vocab_size: int = VOCAB_SIZE) -> Tensor:
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        if self.remaining:
            mask[0x80:0xC0] = True  # only continuation bytes
            return mask
        mask[:0x80] = True  # ASCII
        mask[0xC2:0xF5] = True  # valid lead bytes
        mask[NUM_BYTES:] = True  # special tokens are fine between characters
        return mask

    def update(self, token: int) -> None:
        if token >= NUM_BYTES:
            self.remaining = 0
        elif self.remaining:
            self.remaining -= 1
        elif 0xC2 <= token <= 0xDF:
            self.remaining = 1
        elif 0xE0 <= token <= 0xEF:
            self.remaining = 2
        elif 0xF0 <= token <= 0xF4:
            self.remaining = 3


def apply_repetition_penalty(logits: Tensor, recent: Sequence[int], penalty: float) -> Tensor:
    if penalty == 1.0 or not recent:
        return logits
    idx = torch.tensor(sorted(set(recent)), device=logits.device, dtype=torch.long)
    vals = logits[idx]
    logits = logits.clone()
    logits[idx] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def sample_token(
    logits: Tensor,
    cfg: SamplingConfig,
    recent: Sequence[int] = (),
    constraint: Utf8Constraint | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Pick the next token from ``logits`` of shape (vocab,)."""
    logits = logits.float().cpu()
    logits = apply_repetition_penalty(
        logits, list(recent)[-cfg.repetition_window :], cfg.repetition_penalty
    )
    allowed = _ALLOWED.clone()
    if constraint is not None:
        allowed &= constraint.allowed(logits.shape[0])
        if constraint.remaining:
            allowed[EOS_ID] = allowed[END_ID] = False
    for tok in (PAD_ID, BOS_ID):
        allowed[tok] = False
    logits = logits.masked_fill(~allowed, float("-inf"))

    if cfg.temperature <= 0:
        return int(logits.argmax())
    logits = logits / cfg.temperature
    if cfg.top_k > 0:
        kth = torch.topk(logits, min(cfg.top_k, int(allowed.sum()))).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if 0 < cfg.top_p < 1:
        sorted_probs, order = torch.sort(probs, descending=True)
        cumulative = sorted_probs.cumsum(0)
        drop = cumulative - sorted_probs > cfg.top_p
        sorted_probs[drop] = 0
        probs = torch.zeros_like(probs).scatter(0, order, sorted_probs)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator))
