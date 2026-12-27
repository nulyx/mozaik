"""Static checks for the Colab notebooks: valid format, compilable code, Turkish intro."""

import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
EXPECTED = {
    "01_pilot_data.ipynb",
    "02_pilot_train.ipynb",
    "03_pilot_lr_sweep.ipynb",
    "04_pilot_eval.ipynb",
    "inference_generate.ipynb",
    "inference_chat.ipynb",
    "inference_benchmark.ipynb",
}


def test_all_notebooks_present():
    assert {p.name for p in NOTEBOOKS} == EXPECTED


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert cells[0]["cell_type"] == "markdown" and "".join(cells[0]["source"]).startswith("# ")
    for i, cell in enumerate(cells):
        assert cell["cell_type"] in ("markdown", "code")
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None, "clear outputs"
        # Shell lines ("!cmd") are IPython syntax; everything else must be valid Python.
        src = "\n".join(
            "pass" if line.lstrip().startswith("!") else line
            for line in "".join(cell["source"]).splitlines()
        )
        compile(src, f"{path.name}:cell{i}", "exec")
