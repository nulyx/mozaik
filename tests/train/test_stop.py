import os
import time

import pytest

from mozaik.train import trainer as trainer_mod
from mozaik.train.checkpoint import latest_checkpoint
from mozaik.train.stop import KeyStop

from .test_trainer import _toy_corpus


def test_keystop_reads_q_from_a_pipe():
    r, w = os.pipe()
    stop = KeyStop(fd=r)
    assert stop.listening and not stop.requested
    os.write(w, b"xy")
    time.sleep(0.3)
    assert not stop.requested
    os.write(w, b"q")
    for _ in range(50):
        if stop.requested:
            break
        time.sleep(0.05)
    assert stop.requested
    stop.close()
    os.close(w)
    os.close(r)


def test_keystop_without_terminal_does_not_listen():
    stop = KeyStop()  # pytest's stdin is not a terminal
    assert not stop.listening and not stop.requested
    stop.close()
    assert not KeyStop(enabled=False).listening


class _StopAfter:
    """Pretends q is pressed after ``n`` checks."""

    def __init__(self, n):
        self.n = n
        self.listening = True
        self.mode = "key"

    def __call__(self, enabled=True, fd=None):
        return self

    @property
    def requested(self):
        self.n -= 1
        return self.n < 0

    def close(self):
        pass


def _cfg(tmp_path, data, steps=20):
    return trainer_mod.default_config(
        "base",
        "mozaik-tiny",
        data=str(data),
        out=str(tmp_path / "ckpt"),
        steps=steps,
        seq_len=128,
        micro_batch=2,
        grad_accum=1,
        lr=3e-3,
        warmup=2,
        device="cpu",
        sample_every=0,
        eval_every=0,
        quiet=True,
        resume="auto",
    )


@pytest.fixture
def data(tmp_path):
    (tmp_path / "data").mkdir()
    _toy_corpus(tmp_path / "data")
    return tmp_path / "data"


def test_q_saves_checkpoint_and_resume_continues(tmp_path, data, monkeypatch):
    monkeypatch.setattr(trainer_mod, "KeyStop", _StopAfter(5))
    result = trainer_mod.Trainer(_cfg(tmp_path, data)).train()
    assert result["stopped"] == "q" and result["step"] == 6
    out = tmp_path / "ckpt"
    assert (out / "last.pt").exists() and (out / "step_000006.pt").exists()
    assert not (out / "mozaik-tiny-base.pt").exists()  # not exported: training is not finished

    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    result = trainer_mod.Trainer(_cfg(tmp_path, data)).train()
    assert result["stopped"] is None and result["step"] == 20
    assert (out / "mozaik-tiny-base.pt").exists()


def test_keyboard_interrupt_saves_last_finished_step(tmp_path, data, monkeypatch):
    t = trainer_mod.Trainer(_cfg(tmp_path, data))
    real = t.lr_at

    def lr_at(step):
        if step == 7:
            raise KeyboardInterrupt
        return real(step)

    monkeypatch.setattr(t, "lr_at", lr_at)
    result = t.train()
    assert result["stopped"] == "interrupt" and result["step"] == 7
    assert latest_checkpoint(tmp_path / "ckpt").name == "last.pt"
    import torch

    assert torch.load(tmp_path / "ckpt" / "last.pt", weights_only=False)["step"] == 7


def test_q_on_the_last_step_finishes_normally(tmp_path, data, monkeypatch):
    monkeypatch.setattr(trainer_mod, "KeyStop", _StopAfter(0))
    result = trainer_mod.Trainer(_cfg(tmp_path, data, steps=1)).train()
    assert result["stopped"] is None and (tmp_path / "ckpt" / "mozaik-tiny-base.pt").exists()


def test_keystop_listens_to_a_piped_stdin(tmp_path):
    """Colab shows an input box under `!python ...`; what is typed there arrives on a pipe."""
    import subprocess
    import sys

    code = (
        "import time\n"
        "from mozaik.train.stop import KeyStop\n"
        "s = KeyStop()\n"
        "print(s.mode, flush=True)\n"
        "for _ in range(100):\n"
        "    if s.requested: break\n"
        "    time.sleep(0.05)\n"
        "print('stopped' if s.requested else 'running', flush=True)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert proc.stdout.readline().strip() == "line"
    proc.stdin.write("q\n")
    proc.stdin.flush()
    assert proc.stdout.readline().strip() == "stopped"
    proc.stdin.close()
    proc.wait(timeout=10)
