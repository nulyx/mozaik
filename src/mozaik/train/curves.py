"""Training curves from ``log.jsonl``: reading, plotting, summarizing."""

from __future__ import annotations

import json
import math
from pathlib import Path

LN2 = math.log(2)


def read_log(out_dir: str | Path) -> tuple[list[dict], list[dict]]:
    """Training rows and validation rows from ``log.jsonl``."""
    path = Path(out_dir) / "log.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return [r for r in rows if "loss" in r], [r for r in rows if "validation" in r]


def plot_curves(out_dir: str | Path, path: str | Path | None = None) -> Path | None:
    """Training BPB and validation BPB (per language and total) as a PNG.

    Returns None if matplotlib is missing or nothing was logged yet.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if not (Path(out_dir) / "log.jsonl").exists():
        return None
    train_rows, val_rows = read_log(out_dir)
    if not train_rows and not val_rows:
        return None
    path = Path(path or Path(out_dir) / "curves.png")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    steps = [r["step"] for r in train_rows]
    axes[0].plot(steps, [r.get("bpb", r["loss"] / LN2) for r in train_rows], linewidth=0.8)
    axes[0].set_title("Eğitim BPB")
    if val_rows:
        # Rows can differ (e.g. a run continued in a folder of an earlier run with other
        # languages), so every series takes the rows that have it.
        if any("summary" in r for r in val_rows):
            rows = [r for r in val_rows if "summary" in r]
            keys = list(dict.fromkeys(k for r in rows for k in r["summary"]))
            series = {
                k: [(r["step"], r["summary"][k]) for r in rows if k in r["summary"]] for k in keys
            }
        else:
            keys = list(dict.fromkeys(k for r in val_rows for k in r["validation"]))
            series = {
                k: [
                    (r["step"], r["validation"][k]["bpb"]) for r in val_rows if k in r["validation"]
                ]
                for k in keys
            }
        for name, pts in series.items():
            label = "toplam" if name == "total" else name.upper() if len(name) == 2 else name
            axes[1].plot(*zip(*pts, strict=True), marker="o", label=label)
        axes[1].legend(fontsize=8)
    axes[1].set_title("Doğrulama BPB")
    for ax in axes:
        ax.set_xlabel("adım")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def mean_bpb(validation: dict) -> float:
    """Average BPB over validation sources (0.0 if there are none)."""
    vals = [v["bpb"] for v in validation.values()]
    return sum(vals) / len(vals) if vals else 0.0
