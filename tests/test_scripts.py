"""End-to-end smoke tests: every script in scripts/ on a toy corpus with the tiny config (CPU)."""

import json
import os
import random
import shutil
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
        f'extends = "{Path(TINY).as_posix()}"\n\n[train]\nstage = "sft"\nseq_len = 768\nsteps = "auto"\n'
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
    assert any(mark in out for mark in ("(sınır)", "(eos)", "(end)"))  # why generation stopped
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

    # A stopped (or still running) training has no final model yet: last.pt is used instead.
    partial = work / "partial"
    partial.mkdir()
    shutil.copy(ckpt / "last.pt", partial / "last.pt")
    out = run(
        "pilot/generate.py",
        "--config",
        TINY,
        "--checkpoint-dir",
        str(partial),
        "--prompt",
        "Bu",
        "--max-bytes",
        "5",
        "--device",
        "cpu",
    )
    assert "son checkpoint'i kullanılıyor" in out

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
        "192",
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


def test_base_training_on_two_processes(work):
    """torchrun with 2 CPU processes (gloo): gradients weighted by targets across ranks."""
    ckpt = work / "ddp_ckpt"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(ROOT / "scripts" / "base" / "train.py"),
        *("--config", TINY, "--data-dir", str(work / "data"), "--checkpoint-dir", str(ckpt)),
        *("--steps", "4", "--grad-accum", "2", "--sample-every", "0", "--eval-every", "0"),
        "--quiet",
        "--no-plot",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    proc = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600, env=env
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (ckpt / "mozaik-tiny-base.pt").exists()
    rows = [json.loads(line) for line in (ckpt / "log.jsonl").read_text().splitlines()]
    last = [r for r in rows if "loss" in r][-1]
    assert last["step"] == 4 and 0 < last["loss"] < 10 and last["grad_norm"] > 0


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
    # steps = "auto": 16,384 bytes x the measured positions per byte / (192 x 2 x 1)
    from mozaik.train.autoconf import expansion, steps_from_report

    steps = steps_from_report(data, 192, 2, 1, expansion=expansion(data))
    assert 50 < steps < 80 and f"· {steps} adım ·" in out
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
        "192",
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
        stdin="/set temp=0.5\n/set temperature=abc\n/set temperature=1e-2\n/set max_bytes=8\nSelam\n/clear\n/quit\n",
    )
    assert "geçersiz ayar" in out and "temperature = 0.01" in out and "max_bytes = 8" in out
    assert "Mozaik:" in out and "sıfırlandı" in out
    assert any(mark in out for mark in ("(end)", "(eos)", "(sınır)"))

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
        "768",
        "--report",
        str(report),
        "--device",
        "cpu",
        "--quiet",
    )
    text = report.read_text(encoding="utf-8")
    assert "| sft |" in text and "Hız ve bellek" in text


def test_data_scripts_are_separate_steps():
    assert "--raw-dir" in run("data/download.py", "--help")
    out = run("data/process.py", "--help")
    assert "--raw-dir" in out and "--data-dir" in out and "Google Drive" in out


def test_process_script_reads_raw_files(tmp_path):
    from mozaik.data.raw import download_pretraining, download_sft

    def texts(source):
        rng = random.Random(source.name)
        for i in range(30):
            yield f"{source.name} {i} " + " ".join(
                f"kelime{rng.randrange(5000)}" for _ in range(80)
            )

    raw, out = tmp_path / "raw", tmp_path / "drive" / "data"
    download_pretraining(
        raw, "pilot", ["havadis", "wiki_en"], texts, validation_bytes=2000, quiet=True
    )
    # Only 2 of 20 sources downloaded: processing everything must refuse instead of
    # silently changing the mixture (the first Colab pilot trained on 4 Turkish sources).
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/data/process.py"),
            "--target",
            "pilot",
            "--raw-dir",
            str(raw),
            "--data-dir",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "fineweb2_hq_tr" in proc.stderr and "download.py" in proc.stderr
    assert not (out / "report.json").exists()

    result = run(
        "data/process.py",
        "--target",
        "pilot",
        "--raw-dir",
        str(raw),
        "--data-dir",
        str(out),
        "--sources",
        "havadis,wiki_en",
        "--validation-bytes",
        "2000",
        "--quiet",
    )
    assert "veri hazır" in result and "TR" in result and "EN" in result
    report = json.loads((out / "report.json").read_text())
    assert set(report["sources"]) == {"havadis", "wiki_en"}
    assert (out / "validation" / "havadis.idx").exists()

    def convs(source):
        for i in range(20):
            yield [
                {"role": "user", "content": f"soru {i}"},
                {"role": "assistant", "content": "cevap"},
            ]

    download_sft(tmp_path / "raw_sft", ["aya_tr"], convs, quiet=True)
    result = run(
        "data/process.py",
        "--target",
        "sft",
        "--raw-dir",
        str(tmp_path / "raw_sft"),
        "--data-dir",
        str(tmp_path / "sft"),
        "--allow-missing",
        "--identity-count",
        "5",
        "--quiet",
    )
    assert "eğitim" in result and (tmp_path / "sft" / "train.jsonl").exists()

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/data/process.py"),
            "--target",
            "full",
            "--raw-dir",
            str(tmp_path / "empty"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "download.py" in proc.stderr
    # "full" is the old name of the base data: accepted with a warning.
    assert "--target full artık --target base" in proc.stderr
    assert "--target base" in proc.stderr


def test_process_script_skips_raw_files_the_base_target_does_not_use(tmp_path):
    from mozaik.data.raw import download_pretraining

    def texts(source):
        for i in range(20):
            yield f"{source.name} {i} " + " ".join(f"kelime{i * 100 + j}" for j in range(80))

    raw, out = tmp_path / "raw", tmp_path / "data"
    # Raw files of an older, larger base mixture: havadis is no longer part of the base run.
    download_pretraining(raw, "pilot", ["havadis", "wiki_en"], texts, 2000, quiet=True)
    result = run(
        "data/process.py",
        "--target",
        "base",
        "--raw-dir",
        str(raw),
        "--data-dir",
        str(out),
        "--validation-bytes",
        "2000",
        "--allow-missing",
        "--quiet",
    )
    assert "havadis" in result
    report = json.loads((out / "report.json").read_text())
    assert set(report["sources"]) == {"wiki_en"}
