"""Helpers for the Mozaik-20M pilot runs (docs/egitim/pilot.md)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

BYTES_PER_STEP = 262_144  # ~256 KB per optimizer step, on T4 and L4 alike


def auto_batch(device: str | torch.device = "auto", seq_len: int = 16_384) -> tuple[int, int]:
    """(micro_batch, grad_accum) that keep ~256 KB per step: L4/A100 8 x 2, T4 4 x 4, CPU 2."""
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device)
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


def read_log(out_dir: str | Path) -> tuple[list[dict], list[dict]]:
    """Training rows and validation rows from ``log.jsonl``."""
    path = Path(out_dir) / "log.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if "loss" in r], [r for r in rows if "validation" in r]


def plot_curves(out_dir: str | Path, path: str | Path | None = None) -> Path | None:
    """Loss and validation BPB curves as a PNG. Returns None if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    train_rows, val_rows = read_log(out_dir)
    path = Path(path or Path(out_dir) / "curves.png")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot([r["step"] for r in train_rows], [r["loss"] for r in train_rows])
    axes[0].set_title("Eğitim kaybı")
    axes[0].set_xlabel("adım")
    if val_rows:
        for name in val_rows[-1]["validation"]:
            pts = [
                (r["step"], r["validation"][name]["bpb"])
                for r in val_rows
                if name in r["validation"]
            ]
            axes[1].plot(*zip(*pts, strict=True), label=name)
        axes[1].legend(fontsize=7, ncol=2)
    axes[1].set_title("Doğrulama BPB")
    axes[1].set_xlabel("adım")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def mean_bpb(validation: dict) -> float:
    """Average BPB over validation sources (0.0 if there are none)."""
    vals = [v["bpb"] for v in validation.values()]
    return sum(vals) / len(vals) if vals else 0.0
