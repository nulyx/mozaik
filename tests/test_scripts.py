"""End-to-end smoke test: run every script on a toy corpus with the tiny model (CPU)."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from mozaik.data.sft import write_jsonl
from mozaik.data.shards import ShardWriter

ROOT = Path(__file__).resolve().parents[1]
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
    (data / "report.json").write_text(
        json.dumps(
            {
                "sources": {
                    "tr_src": {"lang": "tr", "seen_bytes": 1},
                    "en_src": {"lang": "en", "seen_bytes": 1},
                }
            }
        )
    )
    conv = [{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba!"}]
    write_jsonl(root / "sft" / "train.jsonl", [{"messages": conv}] * 16)
    write_jsonl(root / "sft" / "validation.jsonl", [{"messages": conv}] * 2)
    return root


def test_end_to_end(workdir):
    common = [
        "--model",
        "mozaik-tiny",
        "--device",
        "cpu",
        "--quiet",
        "--micro-batch",
        "2",
        "--grad-accum",
        "1",
    ]
    run(
        "train/train.py",
        "--stage",
        "base",
        "--data",
        str(workdir / "data"),
        "--out",
        str(workdir / "base"),
        "--steps",
        "12",
        "--seq-len",
        "128",
        "--sample-every",
        "6",
        "--eval-every",
        "6",
        "--lr",
        "3e-3",
        "--warmup",
        "2",
        *common,
    )
    base = workdir / "base" / "mozaik-tiny-base.pt"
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
        str(workdir / "data"),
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
        "--stage",
        "sft",
        "--data",
        str(workdir / "sft"),
        "--out",
        str(workdir / "sft_ckpt"),
        "--init",
        str(base),
        "--epochs",
        "1",
        "--seq-len",
        "512",
        "--sample-every",
        "0",
        "--eval-every",
        "4",
        *common,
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


def test_pilot_and_benchmark(workdir):
    data = str(workdir / "data")
    out = workdir / "pilot"
    common = ["--model", "mozaik-tiny", "--seq-len", "128", "--device", "cpu", "--quiet"]
    run(
        "pilot/lr_sweep.py",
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
        *common,
    )
    assert "En iyi" in (workdir / "sweep" / "lr_sweep.md").read_text(encoding="utf-8")

    run(
        "pilot/train_pilot.py",
        "--data",
        data,
        "--out",
        str(out),
        "--steps",
        "6",
        "--sample-every",
        "3",
        "--eval-every",
        "3",
        *common,
    )
    ckpt = out / "mozaik-tiny-base.pt"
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
    text = report.read_text(encoding="utf-8")
    assert "Örnek metinler" in text and report.with_suffix(".json").exists()

    out_text = run(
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
    assert "CPU float32" in out_text and "CPU int8" in out_text
