"""Learning-rate schedules."""

from __future__ import annotations

import math


def wsd_lr(
    step: int,
    total_steps: int,
    peak: float,
    warmup: int,
    decay_fraction: float = 0.1,
    min_ratio: float = 0.0,
) -> float:
    """Warmup-Stable-Decay: linear warmup, constant plateau, linear decay at the end.

    The plateau makes it possible to extend training later and only redo the decay.
    """
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    decay_steps = max(1, int(total_steps * decay_fraction))
    decay_start = max(warmup, total_steps - decay_steps)
    if step < decay_start:
        return peak
    remaining = max(1, total_steps - decay_start)
    progress = min(1.0, (step - decay_start) / remaining)
    return peak * (min_ratio + (1.0 - min_ratio) * (1.0 - progress))


def cosine_lr(
    step: int, total_steps: int, peak: float, warmup: int, min_ratio: float = 0.1
) -> float:
    """Linear warmup followed by cosine decay to ``peak * min_ratio`` (used for SFT)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
