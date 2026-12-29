"""Values a run config may leave as ``"auto"``: batch size and step count."""

from __future__ import annotations

import json
from pathlib import Path

import torch

BYTES_PER_STEP = 262_144  # ~256 KB per GPU and optimizer step, on T4 and L4 alike


def auto_batch(device: str | torch.device = "auto", seq_len: int = 16_384) -> tuple[int, int]:
    """(micro_batch, grad_accum) that keep ~256 KB per step: L4/A100 8 x 2, T4 4 x 4, CPU 2."""
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        micro = 8 if major >= 8 else 4
    else:
        micro = 2
    micro = max(1, min(micro, BYTES_PER_STEP // seq_len))
    return micro, max(1, BYTES_PER_STEP // (seq_len * micro))


def steps_from_report(
    data_dir: str | Path, seq_len: int, micro_batch: int, grad_accum: int, world_size: int = 1
) -> int:
    """Optimizer steps that cover the bytes the mixture plans to show (``seen_bytes``)."""
    report = json.loads((Path(data_dir) / "report.json").read_text(encoding="utf-8"))
    seen = sum(s.get("seen_bytes", 0) for s in report["sources"].values())
    return max(1, int(seen // (seq_len * micro_batch * grad_accum * world_size)))


def resolve_auto(cfg, device: torch.device, world_size: int = 1):
    """Replace ``"auto"`` in ``micro_batch``, ``grad_accum`` and ``steps`` (in place)."""
    if cfg.micro_batch == "auto":
        cfg.micro_batch = auto_batch(device, cfg.seq_len)[0]
    if cfg.grad_accum == "auto":
        cfg.grad_accum = max(1, BYTES_PER_STEP // (cfg.seq_len * cfg.micro_batch))
    if cfg.steps == "auto":
        if cfg.stage == "sft":
            cfg.steps = None  # derived from epochs
        else:
            cfg.steps = steps_from_report(
                cfg.data, cfg.seq_len, cfg.micro_batch, cfg.grad_accum, world_size
            )
    return cfg
