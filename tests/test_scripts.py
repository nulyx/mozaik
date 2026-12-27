"""End-to-end smoke tests: every script in scripts/ on a toy corpus with the tiny config (CPU)."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from mozaik.data.sft import write_jsonl
from mozaik.data.shards import ShardWriter

ROOT = Path(__file__).resolve().parents[1]
TINY = str(ROOT / "configs" / "tiny.toml")
WORDS = ["bugün", "hava", "çok", "güzel", "the", "weather", "is", "nice", "kitap", "okuyorum"]


def run(*args, stdin=None):
    cmd = [sys.executable, str(ROOT / "scripts" / args[0]), *args[1:]]
    proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


@pytest.fixture(scope="module")
def work(tmp_path_factory):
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
        f'extends = "{Path(TINY).as_posix()}"\n\n[train]\nstage = "sft"\nseq_len = 512\nsteps = "auto"\n'
        "epochs = 1\nsample_every = 0\neval_every = 4\n"
    )
    return root


def test_pilot_scripts(work):
    data, ckpt = str(work / "data"), work / "drive" / "pilot"
    out = run(
        "pilot/train.py",
        "--config",
        TINY,
        "--data-dir",
        data,
        "--checkpoint-dir",
        str(ckpt),
        "--steps",
        "12",
        "--sample-every",
        "6",
        "--eval-every",
        "6",
        "--quiet",
    )
    assert "mozaik-tiny · base · 12 adım" in out and f"checkpoint'ler: {ckpt}" in out
    assert "doğrulama BPB (toplam)" in out
    assert (ckpt / "mozaik-tiny-base.pt").exists() and (ckpt / "last.pt").exists()

    rows = [json.loads(line) for line in (ckpt / "log.jsonl").read_text().splitlines()]
    assert any("bpb" in r for r in rows)
    summary = [r["summary"] for r in rows if "summary" in r]
    assert summary and set(summary[-1]) == {"tr", "en", "total"}

    out = run(
        "pilot/generate.py",
        "--config",
        TINY,
        "--checkpoint-dir",
        str(ckpt),
        "--prompt",
        "Bugün",
        "--max-bytes",
        "20",
        "--device",
        "cpu",
    )
    assert out.startswith("Bugün")
    out = run(
        "pilot/generate.py",
        "--config",
        TINY,
        "--checkpoint-dir",
        str(ckpt),
        "--max-bytes",
        "10",
        "--device",
        "cpu",
        stdin="Bugün hava\n\n",
    )
    assert "İstem:" in out and "Bugün hava" in out

    report = work / "reports" / "pilot.md"
    run(
        "pilot/evaluate.py",
        "--config",
        TINY,
        "--checkpoint-dir",
        str(ckpt),
        "--data-dir",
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
    assert (
        "Bayt başına bit" in text
        and "**TR**" in text
        and "Örnek metinler" in text
        and "Hız ve bellek" in text
    )
    assert report.with_suffix(".json").exists()


def test_pilot_lr_sweep(work):
    ckpt = work / "sweep"
    out = run(
        "pilot/train.py",
        "--config",
        TINY,
        "--data-dir",
        str(work / "data"),
        "--checkpoint-dir",
        str(ckpt),
        "--lr-sweep",
        "1e-3,3e-3",
        "--sweep-steps",
        "4",
        "--quiet",
    )
    assert "En iyi" in out
    assert (ckpt / "lr_sweep" / "lr_sweep.md").exists()
    assert (ckpt / "lr_sweep" / "lr_0.003" / "mozaik-tiny-base.pt").exists()


def test_base_then_sft_scripts(work):
    data, base_dir, sft_dir = str(work / "data"), work / "base", work / "sft_ckpt"
    out = run(
        "base/train.py",
        "--config",
        TINY,
        "--data-dir",
        data,
        "--checkpoint-dir",
        str(base_dir),
        "--quiet",
        "--no-plot",
        "--sample-every",
        "0",
        "--eval-every",
        "0",
    )
    assert "· 64 adım ·" in out  # steps = "auto": 16,384 bytes / (128 x 2 x 1)
    base = base_dir / "mozaik-tiny-base.pt"
    out = run(
        "base/generate.py",
        "--config",
        TINY,
        "--checkpoint",
        str(base),
        "--prompt",
        "The",
        "--max-bytes",
        "8",
        "--device",
        "cpu",
    )
    assert out.startswith("The")
    run(
        "base/evaluate.py",
        "--config",
        TINY,
        "--checkpoint",
        str(base),
        "--data-dir",
        data,
        "--tasks",
        "",
        "--seq-len",
        "128",
        "--report",
        str(work / "reports" / "base.md"),
        "--device",
        "cpu",
        "--quiet",
    )

    # SFT refuses a base config and a missing base model
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/sft/train.py"), "--config", TINY],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "sft" in proc.stderr

    sft_cfg = str(work / "tiny-sft.toml")
    run(
        "sft/train.py",
        "--config",
        sft_cfg,
        "--data-dir",
        str(work / "sft"),
        "--checkpoint-dir",
        str(sft_dir),
        "--base",
        str(base),
        "--quiet",
        "--no-plot",
    )
    assert (sft_dir / "mozaik-tiny-chat.pt").exists()

    out = run(
        "sft/chat.py",
        "--config",
        sft_cfg,
        "--checkpoint-dir",
        str(sft_dir),
        "--max-bytes",
        "8",
        "--device",
        "cpu",
        stdin="Selam\n/clear\n/quit\n",
    )
    assert "Mozaik:" in out and "sıfırlandı" in out

    report = work / "reports" / "sft.md"
    run(
        "sft/evaluate.py",
        "--config",
        sft_cfg,
        "--checkpoint-dir",
        str(sft_dir),
        "--data-dir",
        str(work / "sft"),
        "--tasks",
        "",
        "--skip-chat",
        "--seq-len",
        "512",
        "--report",
        str(report),
        "--device",
        "cpu",
        "--quiet",
    )
    text = report.read_text(encoding="utf-8")
    assert "| sft |" in text and "Hız ve bellek" in text


def test_data_script_help_names_the_output_dir():
    out = run("data/prepare_data.py", "--help")
    assert "--data-dir" in out and "Google Drive" in out
