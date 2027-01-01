"""Training curves from ``log.jsonl``: reading, plotting, summarizing."""

from __future__ import annotations

import json
import math
from pathlib import Path

LN2 = math.log(2)
SMA_FRACTION = 0.01  # moving average window: 1 % of the steps in the log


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


def sma_window(last_step: int, fraction: float = SMA_FRACTION) -> int:
    """Moving average window in steps: ``fraction`` of the run, at least one step."""
    return max(1, round(last_step * fraction))


def sma(values: list[float], window: int) -> list[float]:
    """Trailing simple moving average; the first ``window - 1`` points average what there is."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def step_losses(train_rows: list[dict]) -> tuple[list[int], list[float], list[bool]]:
    """(steps, loss of every step, whether it was logged as such) from the training rows.

    Rows with ``losses`` (v0.8.36+) give every step of their window. An older row only has one
    value; it stands for each step since the previous row, so a moving average over the result
    weighs every row by the steps it covers.
    """
    steps: list[int] = []
    values: list[float] = []
    raw: list[bool] = []
    previous = 0
    for r in train_rows:
        step = int(r["step"])
        losses = r.get("losses")
        if losses:
            first = step - len(losses) + 1
            values += [float(v) for v in losses]
            raw += [True] * len(losses)
        else:
            first = min(previous + 1, step)
            values += [float(r["loss"])] * (step - first + 1)
            raw += [False] * (step - first + 1)
        steps += list(range(first, step + 1))
        previous = step
    return steps, values, raw


def _window_label(train_rows: list[dict]) -> str:
    sizes = [len(r["losses"]) for r in train_rows if r.get("losses")]
    if not sizes:
        return "kayıttaki değer"
    return f"{max(set(sizes), key=sizes.count)} adımlık ortalama"


def plot_curves(out_dir: str | Path, path: str | Path | None = None) -> Path | None:
    """Training BPB and validation BPB (per language and total) as a PNG.

    Training BPB, back to front: every step (light grey), its moving average over 1 % of the
    steps (orange) and the logged window means (blue: the value of the progress bar).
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
    if train_rows:
        steps, values, raw = step_losses(
            [{**r, "losses": r["text_losses"]} if "text_losses" in r else r for r in train_rows]
        )
        bpb = [v / LN2 for v in values]
        if any(raw):  # a gap (nan) where older rows logged no single steps
            raw_bpb = [b if is_raw else math.nan for b, is_raw in zip(bpb, raw, strict=True)]
            axes[0].plot(steps, raw_bpb, color="0.8", linewidth=0.5, label="her adım", zorder=1)
        window = sma_window(steps[-1])
        axes[0].plot(
            steps,
            sma(bpb, window),
            color="tab:orange",
            linewidth=2.0,
            label=f"SMA (%1, {window} adım)",
            zorder=2,
        )
        axes[0].plot(
            [r["step"] for r in train_rows],
            [r.get("text_bpb", r.get("bpb", r["loss"] / LN2)) for r in train_rows],
            color="tab:blue",
            linewidth=0.9,
            alpha=0.75,  # lets the moving average below show through
            label=_window_label(train_rows),
            zorder=3,
        )
        axes[0].legend(fontsize=8)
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
