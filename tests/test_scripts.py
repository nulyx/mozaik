"""End-to-end smoke test: run every script on a toy corpus with the tiny config (CPU)."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from mozaik.data.sft import write_jsonl
from mozaik.data.shards import ShardWriter

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "configs" / "tiny.toml"
WORDS = ["bugün", "hava", "çok", "güzel", "the", "weather", "is", "nice", "kitap", "okuyorum"]


def run(*args, stdin=None):
    cmd = [sys.executable, str(ROOT / "scripts" / args[0]), *args[1:]]
    proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    rng = random.Random(0)
    data = root / "data"
    for name in ("tr_src", "en_src"):
        for sub, n in ((data, 100), (data / "validation", 5)):
            with ShardWriter(sub / name) as w:
                for _ in range(n):
                    w.write_text(" ".join(rng.choice(WORDS) for _ in range(30)))
    report = {
        "sources": {
            "tr_src": {"lang": "tr", "seen_bytes": 8192},
            "en_src": {"lang": "en", "seen_bytes": 8192},
        }
    }
    (data / "report.json").write_text(json.dumps(report))
    conv = [{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba!"}]
    write_jsonl(root / "sft" / "train.jsonl", [{"messages": conv}] * 16)
    write_jsonl(root / "sft" / "validation.jsonl", [{"messages": conv}] * 2)
    (root / "tiny-sft.toml").write_text(
        f'extends = "{TINY.as_posix()}"\n\n[train]\nstage = "sft"\nseq_len = 512\nsteps = "auto"\n'
        "epochs = 1\nsample_every = 0\neval_every = 4\n"
    )
    return root


def test_end_to_end(workdir):
    data, base_out = str(workdir / "data"), workdir / "base"
    # steps = "auto" from report.json: 16,384 bytes / (128 x 2 x 1) = 64 steps
    out = run(
        "train/train.py",
        "--config",
        str(TINY),
        "--data",
        data,
        "--out",
        str(base_out),
        "--quiet",
        "--steps",
        "12",
        "--sample-every",
        "6",
        "--eval-every",
        "6",
    )
    assert "mozaik-tiny · base" in out
    base = base_out / "mozaik-tiny-base.pt"
    assert base.exists()

    out = run(
        "inference/generate.py",
        "--checkpoint",
        str(base),
        "--prompt",
        "Bugün",
        "--max-bytes",
        "20",
        "--device",
        "cpu",
    )
    assert out.startswith("Bugün")

    run(
        "eval/evaluate.py",
        "bpb",
        "--checkpoint",
        str(base),
        "--data",
        data,
        "--seq-len",
        "128",
        "--out",
        str(workdir / "eval"),
        "--device",
        "cpu",
        "--quiet",
    )
    bpb = json.loads((workdir / "eval" / "bpb_mozaik-tiny-base.json").read_text())["bpb"]
    assert set(bpb["languages"]) == {"tr", "en"}

    run(
        "train/train.py",
        "--config",
        str(workdir / "tiny-sft.toml"),
        "--data",
        str(workdir / "sft"),
        "--out",
        str(workdir / "sft_ckpt"),
        "--init",
        str(base),
        "--quiet",
        "--no-plot",
    )
    chat_model = workdir / "sft_ckpt" / "mozaik-tiny-chat.pt"
    assert chat_model.exists()

    out = run(
        "inference/chat.py",
        "--checkpoint",
        str(chat_model),
        "--max-bytes",
        "8",
        "--device",
        "cpu",
        stdin="Selam\n/clear\n/quit\n",
    )
    assert "Mozaik:" in out and "sıfırlandı" in out

    run(
        "eval/evaluate.py",
        "speed",
        "--checkpoint",
        str(chat_model),
        "--out",
        str(workdir / "eval"),
        "--device",
        "cpu",
        "--report",
        str(workdir / "rapor.md"),
    )
    assert "Hız ve bellek" in (workdir / "rapor.md").read_text(encoding="utf-8")


def test_auto_steps_from_report(workdir):
    out = run(
        "train/train.py",
        "--config",
        str(TINY),
        "--data",
        str(workdir / "data"),
        "--out",
        str(workdir / "auto"),
        "--quiet",
        "--no-plot",
        "--sample-every",
        "0",
        "--eval-every",
        "0",
    )
    assert "· 64 adım ·" in out


def test_pilot_and_benchmark(workdir):
    data = str(workdir / "data")
    run(
        "pilot/lr_sweep.py",
        "--config",
        str(TINY),
        "--data",
        data,
        "--out",
        str(workdir / "sweep"),
        "--lrs",
        "1e-3,3e-3",
        "--steps",
        "4",
        "--warmup",
        "1",
        "--device",
        "cpu",
        "--quiet",
    )
    assert "En iyi" in (workdir / "sweep" / "lr_sweep.md").read_text(encoding="utf-8")
    ckpt = workdir / "sweep" / "lr_0.003" / "mozaik-tiny-base.pt"
    assert ckpt.exists()

    report = workdir / "pilot_report.md"
    run(
        "pilot/evaluate_pilot.py",
        "--checkpoint",
        str(ckpt),
        "--data",
        data,
        "--tasks",
        "",
        "--seq-len",
        "128",
        "--report",
        str(report),
        "--device",
        "cpu",
        "--quiet",
    )
    assert "Örnek metinler" in report.read_text(encoding="utf-8")
    assert report.with_suffix(".json").exists()

    out = run(
        "inference/benchmark.py",
        "--checkpoint",
        str(ckpt),
        "--precisions",
        "fp32,int8",
        "--prompt-bytes",
        "32",
        "--new-bytes",
        "16",
        "--device",
        "cpu",
    )
    assert "CPU float32" in out and "CPU int8" in out
