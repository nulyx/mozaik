"""Static checks for the Colab notebooks: valid format, cleared outputs, compilable code."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


TRAIN = {
    "pilot_train.ipynb": ("pilot", "scripts/pilot/train.py"),
    "base_train.ipynb": ("base", "scripts/base/train.py"),
    "sft_train.ipynb": ("sft", "scripts/sft/train.py"),
}


def test_one_notebook_per_model():
    assert {p.name for p in NOTEBOOKS} == set(TRAIN)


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


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_markdown_tildes_are_escaped(path):
    """Colab's markdown strikes text between two ``~`` through ("~2 GB ... (~4 GB)"): write ``\\~``."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "markdown":
            continue
        for line in "".join(cell["source"]).splitlines():
            plain = re.sub(r"`[^`]*`", "", line)  # inline code shows ~ as it is
            assert not re.search(r"(?<!\\)~", plain), f"{path.name}:cell{i}: {line.strip()}"


@pytest.mark.parametrize(("name", "target", "script"), [(k, *v) for k, v in TRAIN.items()])
def test_notebook_pulls_prepares_and_trains(name, target, script):
    text = (ROOT / "notebooks" / name).read_text(encoding="utf-8")
    assert "git -C" in text and "pull" in text and "GITHUB_TOKEN" not in text
    assert f"%run scripts/data/download.py --target {target} --raw-dir" in text
    assert f"%run scripts/data/process.py --target {target} --raw-dir" in text
    assert f"%run {script} --data-dir" in text and "--checkpoint-dir" in text
    assert "!python scripts/" not in text  # plain-stream output breaks progress bars in Colab
    assert "Stop" in text  # how to stop and keep a checkpoint
    # the kernel starts before `pip install -e`: the setup cell must put src/ on sys.path itself
    code = "".join(
        "".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "code"
    )
    setup = code.index("pip install")
    assert code.index('sys.path.insert(0, f"{REPO}/src")') > setup
    assert code.index('sys.path.insert(0, f"{REPO}/src")') < code.index(
        "from mozaik.data.raw import"
    )
