"""Static checks for the Colab notebooks: valid format, cleared outputs, compilable code."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def test_pilot_notebook_exists():
    assert (ROOT / "notebooks" / "pilot_train.ipynb") in NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert cells[0]["cell_type"] == "markdown" and "".join(cells[0]["source"]).startswith("# ")
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None, "clear outputs"
        # IPython lines ("!cmd", "%magic") are not Python; everything else must compile.
        src = "\n".join(
            line[: len(line) - len(line.lstrip())] + "pass"
            if line.lstrip().startswith(("!", "%"))
            else line
            for line in "".join(cell["source"]).splitlines()
        )
        compile(src, f"{path.name}:cell{i}", "exec")


def test_notebook_uses_the_shared_training_script():
    text = (ROOT / "notebooks" / "pilot_train.ipynb").read_text(encoding="utf-8")
    assert "%run scripts/pilot/train.py --data-dir" in text and "--checkpoint-dir" in text
    assert "!python scripts/" not in text  # plain-stream output breaks progress bars in Colab
    assert "scripts/data/download.py --target pilot --raw-dir" in text
    assert "scripts/data/process.py --target pilot --raw-dir" in text
    assert "git -C" in text and "pull" in text
