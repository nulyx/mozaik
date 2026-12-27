import importlib
import tomllib
from pathlib import Path

import mozaik

ROOT = Path(__file__).resolve().parents[1]
SUBPACKAGES = ["tokenizer", "data", "model", "train", "eval", "inference"]


def test_version_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert mozaik.__version__ == pyproject["project"]["version"]


def test_subpackages_import():
    for name in SUBPACKAGES:
        module = importlib.import_module(f"mozaik.{name}")
        assert module.__doc__, f"mozaik.{name} must have a docstring"
