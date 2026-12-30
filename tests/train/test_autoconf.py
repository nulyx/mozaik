import json

import pytest

from mozaik.train.autoconf import (
    WORD_EXPANSION_ESTIMATE,
    auto_batch,
    expansion,
    steps_from_report,
)
from mozaik.train.curves import mean_bpb, plot_curves, read_log


def test_auto_batch_cpu_keeps_blocks_per_step():
    micro, accum = auto_batch("cpu", 24_576)  # word-bounded blocks: 1,024 blocks of 24
    assert (micro, accum) == (2, 8)
    micro, accum = auto_batch("cpu", 16_384, block_size=16)  # fixed 16-byte blocks: 256 KB
    assert (micro, accum) == (2, 8) and micro * accum * 16_384 == 262_144
    micro, accum = auto_batch("cpu", 192)
    assert micro == 2 and micro * accum * 192 // 24 == 16_384


def test_auto_batch_auto_does_not_crash(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    micro, accum = auto_batch("auto", 24_576)
    assert micro == 2 and micro * accum == 16


def test_steps_from_report(tmp_path):
    (tmp_path / "report.json").write_text(
        json.dumps({"sources": {"a": {"seen_bytes": 1_000_000}, "b": {"seen_bytes": 48_576}}})
    )
    assert steps_from_report(tmp_path, 1024, 4, 4) == 64
    assert steps_from_report(tmp_path, 1024, 4, 4, world_size=2) == 32
    # Word-bounded blocks: the pads make every text byte take ~1.2 positions.
    assert steps_from_report(tmp_path, 1024, 4, 4, expansion=1.2) == 76


def test_expansion_measures_word_blocks(tmp_path):
    from mozaik.data.shards import ShardWriter
    from mozaik.tokenizer import BlockLayout

    assert expansion(tmp_path, BlockLayout("fixed", 16)) == 1.0
    assert expansion(tmp_path) == WORD_EXPANSION_ESTIMATE  # no shards to measure
    with ShardWriter(tmp_path / "a") as w:
        w.write_text(
            "Kelime sınırlı bloklar boşluklarda kapanır ve yuvanın kalanı dolgu olur. " * 40
        )
    assert 1.05 < expansion(tmp_path) < 1.5


def test_log_helpers(tmp_path):
    rows = [
        {"step": 1, "loss": 3.0},
        {"step": 2, "loss": 2.5},
        {"step": 2, "validation": {"tr": {"bpb": 2.0}, "en": {"bpb": 3.0}}},
    ]
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    train_rows, val_rows = read_log(tmp_path)
    assert len(train_rows) == 2 and len(val_rows) == 1
    assert mean_bpb(val_rows[0]["validation"]) == 2.5
    assert mean_bpb({}) == 0.0
    path = plot_curves(tmp_path)
    assert path is None or path.exists()


def test_plot_curves_with_rows_from_two_runs(tmp_path):
    """A Turkish-only run followed by a TR+EN run in the same folder (first Colab pilot)."""
    rows = [
        {"step": 1, "loss": 3.0},
        {"step": 1000, "validation": {"a": {"bpb": 2.0}}, "summary": {"tr": 2.0, "total": 2.0}},
        {
            "step": 3000,
            "validation": {"a": {"bpb": 2.6}, "b": {"bpb": 2.4}},
            "summary": {"tr": 2.6, "en": 2.4, "total": 2.5},
        },
        {"step": 4000, "validation": {"b": {"bpb": 2.3}}},
    ]
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    path = plot_curves(tmp_path)
    assert path is None or path.exists()


def test_read_log_and_plot_curves_handle_empty_and_corrupt_lines(tmp_path):
    (tmp_path / "log.jsonl").write_text("", encoding="utf-8")
    assert plot_curves(tmp_path) is None
    (tmp_path / "log.jsonl").write_text('{"step": 1, "loss": 2.0}\n{broken\n', encoding="utf-8")
    train_rows, val_rows = read_log(tmp_path)
    assert len(train_rows) == 1 and val_rows == []


def test_sma_window_is_one_percent_of_the_steps():
    from mozaik.train.curves import sma_window

    assert sma_window(6_200) == 62  # word-block pilot
    assert sma_window(7_800) == 78  # fixed-block pilot
    assert sma_window(21_700) == 217  # 300M pretraining
    assert sma_window(50) == 1 and sma_window(1) == 1  # never below one step


def test_sma_averages_the_steps_it_has_before_the_window_fills():
    from mozaik.train.curves import sma

    assert sma([1.0, 2.0, 3.0, 4.0, 5.0], 3) == pytest.approx([1.0, 1.5, 2.0, 3.0, 4.0])
    assert sma([1.0, 2.0], 10) == pytest.approx([1.0, 1.5])  # shorter than the window
    assert sma([4.0, 6.0], 1) == [4.0, 6.0]


def test_step_losses_reads_new_and_old_rows():
    from mozaik.train.curves import sma, step_losses

    new = [
        {"step": 10, "loss": 2.5, "losses": [3.0, 2.0] * 5},
        {"step": 13, "loss": 1.0, "losses": [1.0, 1.0, 1.0]},  # short row of a checkpoint
    ]
    steps, values, raw = step_losses(new)
    assert steps == list(range(1, 14)) and len(values) == 13 and all(raw)
    old = [{"step": 10, "loss": 2.0}, {"step": 20, "loss": 1.0}, {"step": 25, "loss": 0.5}]
    steps, values, raw = step_losses(old)
    assert steps == list(range(1, 26)) and not any(raw)
    assert values == [2.0] * 10 + [1.0] * 10 + [0.5] * 5  # each row weighs its steps
    # A moving average over the 10-step means equals the one over every step.
    assert sma(values, 10)[19] == pytest.approx(1.0)


def _plotted_lines(tmp_path, rows):
    """Write ``rows`` to log.jsonl, plot and return (label, points) of the training panel."""
    plt = pytest.importorskip("matplotlib.pyplot")
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    captured = []
    real_savefig = plt.Figure.savefig

    def savefig(fig, *args, **kwargs):
        lines = sorted(fig.axes[0].get_lines(), key=lambda line: line.get_zorder())
        captured.extend((line.get_label(), len(line.get_xdata())) for line in lines)
        return real_savefig(fig, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(plt.Figure, "savefig", savefig)
        assert plot_curves(tmp_path).exists()
    return captured


def test_plot_curves_draws_every_step_the_sma_and_the_means(tmp_path):
    rows, step = [], 0
    for i in range(30):
        losses = [3.0 - 0.05 * i + 0.1 * (k % 3) for k in range(10)]
        step += 10
        rows.append({"step": step, "loss": sum(losses) / 10, "losses": losses})
    rows.append({"step": 300, "validation": {"a": {"bpb": 2.0}}, "summary": {"total": 2.0}})
    # Back to front: every step, the moving average over 1 % of the steps, the window means.
    assert _plotted_lines(tmp_path, rows) == [
        ("her adım", 300),
        ("SMA (%1, 3 adım)", 300),
        ("10 adımlık ortalama", 30),
    ]


def test_plot_curves_draws_old_logs_without_single_steps(tmp_path):
    rows = [{"step": s, "loss": 3.0 - s / 100} for s in range(10, 210, 10)]
    assert _plotted_lines(tmp_path, rows) == [("SMA (%1, 2 adım)", 200), ("kayıttaki değer", 20)]
