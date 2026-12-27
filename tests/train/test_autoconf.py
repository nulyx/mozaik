import json

from mozaik.train.autoconf import auto_batch, steps_from_report
from mozaik.train.curves import mean_bpb, plot_curves, read_log


def test_auto_batch_cpu_keeps_bytes_per_step():
    micro, accum = auto_batch("cpu", 16_384)
    assert micro * accum * 16_384 == 262_144
    micro, accum = auto_batch("cpu", 128)
    assert micro == 2 and micro * accum * 128 == 262_144


def test_steps_from_report(tmp_path):
    (tmp_path / "report.json").write_text(
        json.dumps({"sources": {"a": {"seen_bytes": 1_000_000}, "b": {"seen_bytes": 48_576}}})
    )
    assert steps_from_report(tmp_path, 1024, 4, 4) == 64
    assert steps_from_report(tmp_path, 1024, 4, 4, world_size=2) == 32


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
