import importlib
import tomllib
from pathlib import Path

import mozaik

ROOT = Path(__file__).resolve().parents[1]
SUBPACKAGES = ["tokenizer", "data", "model", "train", "eval", "inference", "demo"]


def test_version_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert mozaik.__version__ == pyproject["project"]["version"]


def test_subpackages_import():
    for name in SUBPACKAGES:
        module = importlib.import_module(f"mozaik.{name}")
        assert module.__doc__, f"mozaik.{name} must have a docstring"


def test_readme_version_badges_match():
    version = mozaik.__version__
    for name, label in [("README.md", "sürüm"), ("README.en.md", "version")]:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert f"badge/{label}-{version}-" in text, f"{name} version badge is not {version}"
