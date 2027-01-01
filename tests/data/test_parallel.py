import _thread
import sys
import threading
import time
import types

import pytest

from mozaik.data.parallel import make_executor, process_context
from mozaik.data.raw import _in_own_process


def _main_after_second_run():
    """``__main__`` as IPython leaves it when ``%run`` runs a script again: no ``__spec__``."""
    main = types.ModuleType("__main__")
    main.__dict__.clear()
    main.__name__ = "__main__"
    assert not hasattr(main, "__spec__")
    return main


def test_processes_start_after_a_second_ipython_run(monkeypatch, tmp_path):
    """Colab: running the data cell again raised ``AttributeError: ... '__spec__'``."""
    main = _main_after_second_run()
    monkeypatch.setitem(sys.modules, "__main__", main)
    assert _in_own_process(abs, (-3,), "x", "tr", 0, tmp_path / "x", quiet=True) == 3
    with make_executor(2) as pool:
        assert list(pool.map(abs, [-1, -2])) == [1, 2]
    assert main.__spec__ is None


def test_process_context_keeps_an_existing_spec(monkeypatch):
    main = types.ModuleType("__main__")
    spec = object()
    main.__spec__ = spec
    monkeypatch.setitem(sys.modules, "__main__", main)
    assert process_context().get_start_method() in ("forkserver", "spawn")
    assert main.__spec__ is spec


def test_stopping_ends_the_download_process_at_once(tmp_path):
    """A notebook may interrupt its kernel only: the child must not be waited for."""
    part = tmp_path / "x.gz.part"
    part.write_text("half a source")
    threading.Timer(1.0, _thread.interrupt_main).start()  # like Ctrl+C reaching this process only
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        _in_own_process(time.sleep, (60,), "x", "tr", 0, tmp_path / "x.gz", quiet=True)
    assert time.monotonic() - start < 15  # not the 60 s the child would still take
    assert not part.exists()
