import sys
import types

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
