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


def test_keystop_handles_terminal_fd_zero(monkeypatch):
    """Real terminals have stdin fd == 0, which is falsy in Python."""
    import select
    import termios

    r, w = os.pipe()
    restored = []
    pipe_called = []

    def fake_terminal_stdin(self):
        self._saved_mode = ["saved"]
        self.mode = "key"
        return 0

    def fake_pipe_stdin(self):
        pipe_called.append(True)
        return None

    real_select, real_read = select.select, os.read
    monkeypatch.setattr(KeyStop, "_terminal_stdin", fake_terminal_stdin)
    monkeypatch.setattr(KeyStop, "_pipe_stdin", fake_pipe_stdin)
    monkeypatch.setattr(
        select,
        "select",
        lambda fds, *a: ([0], [], []) if real_select([r], [], [], 0.05)[0] else ([], [], []),
    )
    monkeypatch.setattr(os, "read", lambda fd, n: real_read(r, n) if fd == 0 else b"")
    monkeypatch.setattr(termios, "tcsetattr", lambda fd, when, mode: restored.append((fd, mode)))

    stop = KeyStop()
    try:
        assert not pipe_called
        assert stop.listening and stop.mode == "key"
        os.write(w, b"q")
        for _ in range(50):
            if stop.requested:
                break
            time.sleep(0.02)
        assert stop.requested
    finally:
        stop.close()
        os.close(w)
        os.close(r)
    assert restored == [(0, ["saved"])]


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
        seq_len=192,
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


def _report(data, extra_bytes=0):
    import json as _json

    report = {
        "sources": {
            "tr_kaynak": {"lang": "tr", "bytes": 1000 + extra_bytes, "seen_bytes": 8192},
            "en_kaynak": {"lang": "en", "bytes": 1000, "seen_bytes": 8192},
        }
    }
    (data / "report.json").write_text(_json.dumps(report))


def test_resume_refuses_a_checkpoint_trained_on_other_data(tmp_path, data, monkeypatch):
    """The second Colab pilot silently continued the Turkish-only model on the new mixture."""
    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    _report(data)
    trainer_mod.Trainer(_cfg(tmp_path, data, steps=6)).train()

    _report(data, extra_bytes=500)  # the data changed
    with pytest.raises(trainer_mod.ResumeError, match="başka bir veriyle"):
        trainer_mod.Trainer(_cfg(tmp_path, data, steps=12))

    # Same data: resuming is fine.
    _report(data)
    result = trainer_mod.Trainer(_cfg(tmp_path, data, steps=12)).train()
    assert result["step"] == 12


def test_fresh_start_archives_the_previous_run(tmp_path, data, monkeypatch):
    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    out = tmp_path / "ckpt"
    trainer_mod.Trainer(_cfg(tmp_path, data, steps=6)).train()
    assert (out / "mozaik-tiny-base.pt").exists() and (out / "log.jsonl").exists()

    cfg = _cfg(tmp_path, data, steps=4)
    cfg.resume = None  # --no-resume
    t = trainer_mod.Trainer(cfg)
    assert t.step == 0
    previous = list(out.glob("previous-*"))
    assert len(previous) == 1
    assert (previous[0] / "last.pt").exists() and (previous[0] / "mozaik-tiny-base.pt").exists()
    assert not (out / "log.jsonl").exists() and not (out / "last.pt").exists()
    t.train()
    import json as _json

    steps = [_json.loads(line)["step"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert max(steps) == 4  # only the new run


def test_resume_trims_log_rows_after_the_checkpoint(tmp_path, data, monkeypatch):
    import json as _json

    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    out = tmp_path / "ckpt"
    cfg = _cfg(tmp_path, data, steps=10)
    cfg.ckpt_every_steps = 5
    cfg.log_every = 1
    t = trainer_mod.Trainer(cfg)
    real = t.lr_at

    def lr_at(step):  # crash in step 8 (no checkpoint after step 5)
        if step == 7:
            raise RuntimeError("runtime died")
        return real(step)

    monkeypatch.setattr(t, "lr_at", lr_at)
    with pytest.raises(RuntimeError):
        t.train()
    (out / "last.pt").unlink()
    (out / "step_000007.pt").unlink(missing_ok=True)
    rows = [_json.loads(line)["step"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert max(rows) == 7

    t2 = trainer_mod.Trainer(_cfg(tmp_path, data, steps=10))  # resumes from step_000005.pt
    assert t2.step == 5
    rows = [_json.loads(line)["step"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert max(rows) == 5


def test_resume_continues_the_data_instead_of_repeating_it(tmp_path, data, monkeypatch):
    """After resuming, the next batch is the one an uninterrupted run would have seen."""
    import numpy as np

    from mozaik.data.loader import PretrainStream, load_mixture

    monkeypatch.setattr(trainer_mod, "KeyStop", _StopAfter(5))
    first = trainer_mod.Trainer(_cfg(tmp_path, data, steps=20))
    assert first.train()["step"] == 6  # stopped after 6 steps: 6 x 1 x 2 sequences seen

    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    resumed = trainer_mod.Trainer(_cfg(tmp_path, data, steps=20))
    assert resumed.step == 6 and resumed.data_position == 12
    batch, _ = next(resumed.batches)

    stream = PretrainStream(load_mixture(data), 192, seed=42)
    it = iter(stream)
    expected = [next(it) for _ in range(14)][12:]
    assert np.array_equal(batch, np.stack(expected))


def test_interrupt_inside_a_step_saves_position_of_finished_steps(tmp_path, data, monkeypatch):
    import torch

    cfg = _cfg(tmp_path, data, steps=20)
    cfg.grad_accum = 2
    t = trainer_mod.Trainer(cfg)
    real = t._to_tensors
    calls = {"n": 0}

    def to_tensors(ids, mask):  # interrupt in the 2nd micro-batch of step 4
        calls["n"] += 1
        if calls["n"] == 8:
            raise KeyboardInterrupt
        return real(ids, mask)

    monkeypatch.setattr(t, "_to_tensors", to_tensors)
    assert t.train()["step"] == 3
    state = torch.load(tmp_path / "ckpt" / "last.pt", weights_only=False)
    assert state["extra"]["data_position"] == 3 * 2 * 2  # not the half step that was thrown away


def test_sft_batches_skip_matches_iterating():
    import numpy as np

    from mozaik.data.sft import SftDataset

    convs = [
        [
            {"role": "user", "content": f"soru {i}"},
            {"role": "assistant", "content": "cevap " * (i % 5 + 1)},
        ]
        for i in range(23)
    ]
    dataset = SftDataset(convs, 768)
    cfg = trainer_mod.default_config("sft", "mozaik-tiny", micro_batch=4, seed=7)
    d = trainer_mod.Dist()
    for n in (0, 3, 6, 9, 14):  # 6 batches per epoch: crosses epoch boundaries
        full = trainer_mod._sft_batches(cfg, d, dataset)
        expected = [next(full) for _ in range(n + 4)][n:]
        it = trainer_mod._sft_batches(cfg, d, dataset, n)
        got = [next(it) for _ in range(4)]
        for (a_ids, a_mask), (b_ids, b_mask) in zip(expected, got, strict=True):
            assert np.array_equal(a_ids, b_ids) and np.array_equal(a_mask, b_mask)


def test_checkpoint_without_data_record_needs_trust(tmp_path, data, monkeypatch):
    import torch

    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    _report(data)
    trainer_mod.Trainer(_cfg(tmp_path, data, steps=4)).train()
    last = tmp_path / "ckpt" / "last.pt"
    state = torch.load(last, weights_only=False)
    state["extra"].pop("data_fingerprint")  # as saved before v0.8.8
    torch.save(state, last)

    with pytest.raises(trainer_mod.ResumeError, match="--trust-checkpoint"):
        trainer_mod.Trainer(_cfg(tmp_path, data, steps=8))
    cfg = _cfg(tmp_path, data, steps=8)
    cfg.trust_checkpoint = True
    assert trainer_mod.Trainer(cfg).step == 4


def test_resume_refuses_architecture_mismatch(tmp_path, data, monkeypatch):
    import torch

    from mozaik.model.config import get_config

    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    old_cfg = _cfg(tmp_path, data, steps=4)
    old_cfg.model_overrides = get_config("mozaik-tiny", global_layers=2).to_dict()
    trainer_mod.Trainer(old_cfg).train()

    new_cfg = _cfg(tmp_path, data, steps=8)
    new_cfg.model_overrides = get_config("mozaik-tiny", global_layers=3).to_dict()
    with pytest.raises(trainer_mod.ResumeError, match="global_layers: 2 → 3"):
        trainer_mod.Trainer(new_cfg)

    # Also refuse legacy state_dict keys even when config hyperparameters match.
    last = tmp_path / "ckpt" / "last.pt"
    state = torch.load(last, weights_only=False)
    state["model"] = {k.replace("wqkv.weight", "wq.weight"): v for k, v in state["model"].items()}
    torch.save(state, last)
    same_cfg = _cfg(tmp_path, data, steps=8)
    same_cfg.model_overrides = get_config("mozaik-tiny", global_layers=2).to_dict()
    with pytest.raises(trainer_mod.ResumeError, match="eski/uyumsuz bir model mimarisiyle"):
        trainer_mod.Trainer(same_cfg)


def _train_rows(out):
    import json as _json

    rows = [_json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    return [r for r in rows if "loss" in r]


def _covered_steps(rows):
    return [s for r in rows for s in range(r["step"] - len(r["losses"]) + 1, r["step"] + 1)]


def test_stop_and_resume_log_every_step_exactly_once(tmp_path, data, monkeypatch):
    """q in step 13 (not a multiple of log_every): steps 11-13 still reach log.jsonl."""
    out = tmp_path / "ckpt"
    monkeypatch.setattr(trainer_mod, "KeyStop", _StopAfter(12))
    cfg = _cfg(tmp_path, data, steps=30)
    cfg.log_every = 10
    assert trainer_mod.Trainer(cfg).train()["step"] == 13
    assert [r["step"] for r in _train_rows(out)] == [10, 13]

    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    cfg = _cfg(tmp_path, data, steps=30)
    cfg.log_every = 10
    t = trainer_mod.Trainer(cfg)
    assert t.step == 13
    t.train()
    rows = _train_rows(out)
    assert [r["step"] for r in rows] == [10, 13, 20, 30]
    assert _covered_steps(rows) == list(range(1, 31))


def test_crash_after_a_checkpoint_keeps_the_steps_it_saved(tmp_path, data, monkeypatch):
    """A checkpoint in the middle of a log window writes the window so far: after a crash and
    resume, the steps of the checkpoint are logged once and the lost steps again."""
    out = tmp_path / "ckpt"
    monkeypatch.setattr(
        trainer_mod, "KeyStop", lambda enabled=True, fd=None: KeyStop(enabled=False)
    )
    cfg = _cfg(tmp_path, data, steps=30)
    cfg.log_every = 10
    cfg.ckpt_every_steps = 15
    t = trainer_mod.Trainer(cfg)
    real = t.lr_at

    def lr_at(step):  # the runtime dies in step 23
        if step == 22:
            raise RuntimeError("runtime died")
        return real(step)

    monkeypatch.setattr(t, "lr_at", lr_at)
    with pytest.raises(RuntimeError):
        t.train()
    assert [r["step"] for r in _train_rows(out)] == [10, 15, 20]

    cfg = _cfg(tmp_path, data, steps=30)
    cfg.log_every = 10
    cfg.ckpt_every_steps = 15
    resumed = trainer_mod.Trainer(cfg)  # from step_000015.pt; the row of step 20 is dropped
    assert resumed.step == 15
    resumed.train()
    rows = _train_rows(out)
    assert [r["step"] for r in rows] == [10, 15, 20, 30]
    assert _covered_steps(rows) == list(range(1, 31))
