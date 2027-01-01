"""Stopping a script (Ctrl+C, Colab's ■) must not leave its memory in the notebook kernel."""

import weakref

import pytest

import mozaik.cli as cli
from mozaik.cli import INTERRUPTED, RESUME_NOTE, stop_cleanly


class _Big:
    """Stands for what a script holds: the model, deduplication keys, buffers."""


def test_interrupt_exits_130_and_frees_what_the_script_held(capsys):
    refs = []

    @stop_cleanly(RESUME_NOTE)
    def main():
        big = _Big()
        refs.append(weakref.ref(big))
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as info:
        main()
    held = info.value  # IPython keeps the last exception like this
    assert held.code == INTERRUPTED == 130  # non-zero: `set -e` shell scripts stop too
    assert held.__context__ is None  # the interrupt and its frames are not carried along
    assert refs[0]() is None  # freed although the exception is still referenced
    assert f"durduruldu: {RESUME_NOTE}" in capsys.readouterr().err


def test_an_unhandled_interrupt_would_keep_the_memory():
    """Why: the traceback of an uncaught interrupt keeps the interrupted frames alive."""
    refs = []

    def main():
        big = _Big()
        refs.append(weakref.ref(big))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt) as info:
        main()
    held = info.value
    assert refs[0]() is not None
    del held, info


def test_normal_end_and_errors_release_memory_and_pass_through(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "release_memory", lambda: calls.append(1))

    @stop_cleanly()
    def ok(x):
        return x * 2

    @stop_cleanly()
    def fails():
        raise ValueError("bozuk")

    assert ok(21) == 42
    with pytest.raises(ValueError, match="bozuk"):
        fails()
    assert calls == [1, 1]


def test_scripts_run_from_notebooks_stop_cleanly(monkeypatch, tmp_path):
    from mozaik.cli import chat, data, evaluate, generate, train

    for main in (
        data.download_main,
        data.process_main,
        train.main,
        evaluate.main,
        generate.main,
        chat.main,
    ):
        assert hasattr(main, "__wrapped__"), main.__name__

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("mozaik.data.raw.download_pretraining", interrupted)
    with pytest.raises(SystemExit) as info:
        data.download_main(["--target", "pilot", "--raw-dir", str(tmp_path), "--quiet"])
    assert info.value.code == INTERRUPTED
