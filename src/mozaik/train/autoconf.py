"""Values a run config may leave as ``"auto"``: batch size and step count."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from mozaik.tokenizer.layout import DEFAULT_LAYOUT, BlockLayout

# ~16 thousand blocks per GPU and optimizer step, on T4 and L4 alike: 16 sequences of 1,024
# blocks. With fixed 16-byte blocks that is 256 KB; with word-bounded blocks (~20 text bytes in
# a 24-position slot) ~330 KB of text.
BLOCKS_PER_STEP = 16_384
# Positions per text byte of word-bounded blocks when no shard is at hand to measure it
# (repository text and simulations: ~20 bytes in a 24-position slot).
WORD_EXPANSION_ESTIMATE = 1.2


def auto_batch(
    device: str | torch.device = "auto", seq_len: int = 24_576, block_size: int = 24
) -> tuple[int, int]:
    """(micro_batch, grad_accum) that keep ~16k blocks per step: L4/A100 8 x 2, T4 4 x 4, CPU 2."""
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        micro = 8 if major >= 8 else 4
    else:
        micro = 2
    blocks = max(1, seq_len // block_size)
    micro = max(1, min(micro, BLOCKS_PER_STEP // blocks))
    return micro, max(1, BLOCKS_PER_STEP // (blocks * micro))


def expansion(data_dir: str | Path, layout: BlockLayout = DEFAULT_LAYOUT) -> float:
    """Positions per text byte under ``layout``: 1.0 for fixed blocks; measured on the training
    shards for word-bounded blocks (an estimate when there are none)."""
    if not layout.is_word:
        return 1.0
    try:
        from mozaik.data.loader import load_mixture, measure_expansion

        return measure_expansion(load_mixture(data_dir), layout)
    except (FileNotFoundError, ValueError, OSError):
        return WORD_EXPANSION_ESTIMATE


def steps_from_report(
    data_dir: str | Path,
    seq_len: int,
    micro_batch: int,
    grad_accum: int,
    world_size: int = 1,
    expansion: float = 1.0,
) -> int:
    """Optimizer steps that cover the bytes the mixture plans to show (``seen_bytes``).

    ``expansion``: positions per text byte (word-bounded blocks add pads; :func:`expansion`).
    """
    report = json.loads((Path(data_dir) / "report.json").read_text(encoding="utf-8"))
    seen = sum(s.get("seen_bytes", 0) for s in report["sources"].values())
    per_step = seq_len * micro_batch * grad_accum * world_size
    return max(1, int(seen * expansion // per_step))


def resolve_auto(
    cfg, device: torch.device, world_size: int = 1, layout: BlockLayout = DEFAULT_LAYOUT
):
    """Replace ``"auto"`` in ``micro_batch``, ``grad_accum`` and ``steps`` (in place)."""
    if cfg.micro_batch == "auto":
        cfg.micro_batch = auto_batch(device, cfg.seq_len, layout.size)[0]
    if cfg.grad_accum == "auto":
        blocks = max(1, cfg.seq_len // layout.size)
        cfg.grad_accum = max(1, BLOCKS_PER_STEP // (blocks * cfg.micro_batch))
    if cfg.steps == "auto":
        if cfg.stage == "sft":
            cfg.steps = None  # derived from epochs
        else:
            cfg.steps = steps_from_report(
                cfg.data,
                cfg.seq_len,
                cfg.micro_batch,
                cfg.grad_accum,
                world_size,
                expansion(cfg.data, layout),
            )
    return cfg
