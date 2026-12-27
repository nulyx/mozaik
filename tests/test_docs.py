"""Every relative link in the Markdown files must point to an existing file."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^)\s]+)\)")
MD_FILES = sorted(
    p for p in ROOT.rglob("*.md") if not {".git", ".venv", ".pytest_cache"} & set(p.parts)
)


@pytest.mark.parametrize("path", MD_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_exist(path):
    broken = []
    for target in LINK.findall(path.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        file_part = target.split("#", 1)[0]
        if file_part and not (path.parent / file_part).exists():
            broken.append(target)
    assert not broken, f"broken links: {broken}"


SCRIPT = re.compile(r"scripts/[a-z_]+/[a-z_]+\.py")
CONFIG = re.compile(r"configs/[a-z0-9_.-]+\.toml")
TEXT_FILES = [*MD_FILES, *sorted((ROOT / "notebooks").glob("*.ipynb"))]


@pytest.mark.parametrize("path", TEXT_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_mentioned_scripts_and_configs_exist(path):
    if path.name == "DEVLOG.md":  # the log keeps the history of removed files
        return
    text = path.read_text(encoding="utf-8")
    missing = sorted(
        {m for m in SCRIPT.findall(text) + CONFIG.findall(text) if not (ROOT / m).exists()}
    )
    assert not missing, f"missing files: {missing}"
