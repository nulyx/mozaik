"""scripts/bash/*.sh: syntax, and one full run of each with the tiny config (data already prepared)."""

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
BASH = ROOT / "scripts" / "bash"
TINY = ROOT / "configs" / "tiny.toml"
WORDS = ["bugün", "hava", "çok", "güzel", "the", "weather", "is", "nice"]

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not available")


def run(script, env, *args):
    full = {
        **os.environ,
        "PYTHON": sys.executable,
        "SKIP_DATA": "1",
        "NPROC": "1",
        "EVAL_ARGS": "--tasks= --quiet",
        **env,
    }
    proc = subprocess.run(
        ["bash", str(BASH / script), *args], env=full, capture_output=True, text=True, timeout=600
    )
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
    return proc.stdout


@pytest.mark.parametrize("script", ["common.sh", "pilot.sh", "base.sh", "sft.sh"])
def test_syntax(script):
    assert subprocess.run(["bash", "-n", str(BASH / script)]).returncode == 0


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("bash")
    rng = random.Random(0)
    for target in ("pilot", "base"):
        data = root / "data" / target
        for name in ("tr_src", "en_src"):
            for sub, n in ((data, 60), (data / "validation", 4)):
                with ShardWriter(sub / name) as w:
                    for _ in range(n):
                        w.write_text(" ".join(rng.choice(WORDS) for _ in range(30)))
        report = {
            "sources": {
                "tr_src": {"lang": "tr", "seen_bytes": 4096},
                "en_src": {"lang": "en", "seen_bytes": 4096},
            }
        }
        (data / "report.json").write_text(json.dumps(report))
    conv = [{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba!"}]
    write_jsonl(root / "data" / "sft" / "train.jsonl", [{"messages": conv}] * 8)
    write_jsonl(root / "data" / "sft" / "validation.jsonl", [{"messages": conv}] * 2)
    (root / "tiny-sft.toml").write_text(
        f'extends = "{TINY.as_posix()}"\n\n[train]\nstage = "sft"\nseq_len = 768\nsteps = "auto"\n'
        "epochs = 1\nsample_every = 0\neval_every = 0\n"
    )
    return root


def test_pilot_base_sft_in_one_go(root):
    env = {"ROOT": str(root), "CONFIG": str(TINY)}
    out = run(
        "pilot.sh", env, "--steps", "6", "--sample-every", "0", "--eval-every", "0", "--quiet"
    )
    assert "[1/4] Veri indirme: atlandı" in out and "[3/4] Eğitim" in out and "Pilot tamam" in out
    assert (root / "checkpoints" / "pilot" / "mozaik-tiny-base.pt").exists()
    assert (root / "reports" / "pilot.md").exists()

    out = run("base.sh", env, "--steps", "6", "--sample-every", "0", "--eval-every", "0", "--quiet")
    assert "Base model tamam" in out and (root / "reports" / "base.md").exists()
    base = root / "checkpoints" / "base" / "mozaik-tiny-base.pt"
    assert base.exists()

    env_sft = {"ROOT": str(root), "CONFIG": str(root / "tiny-sft.toml"), "BASE_MODEL": str(base)}
    out = run("sft.sh", env_sft, "--quiet")
    assert (
        "Sohbet modeli tamam" in out
        and (root / "checkpoints" / "sft" / "mozaik-tiny-chat.pt").exists()
    )
    assert (root / "reports" / "sft.md").exists()


def test_sft_needs_a_base_model(tmp_path):
    proc = subprocess.run(
        ["bash", str(BASH / "sft.sh")],
        env={**os.environ, "ROOT": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1 and "Base model bulunamadı" in proc.stderr


def test_launcher_respects_cuda_visible_devices():
    def call(extra_env):
        env = {k: v for k, v in os.environ.items() if k not in ("NPROC", "TORCHRUN_ARGS")}
        env.update({"PYTHON": "mypython", **extra_env})
        proc = subprocess.run(
            ["bash", "-c", f'source "{BASH / "common.sh"}" && launcher'],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    assert call({"CUDA_VISIBLE_DEVICES": "0"}) == "mypython"
    assert call({"CUDA_VISIBLE_DEVICES": ""}) == "mypython"
    assert call({"CUDA_VISIBLE_DEVICES": "0,2"}) == "torchrun --standalone --nproc_per_node=2"
