import importlib
import tomllib
from pathlib import Path

import mozaik

KOK = Path(__file__).resolve().parents[1]
ALT_PAKETLER = ["tokenizer", "data", "model", "train", "eval", "inference"]


def test_surum_pyproject_ile_ayni():
    pyproject = tomllib.loads((KOK / "pyproject.toml").read_text(encoding="utf-8"))
    assert mozaik.__version__ == pyproject["project"]["version"]


def test_alt_paketler_yuklenir():
    for ad in ALT_PAKETLER:
        modul = importlib.import_module(f"mozaik.{ad}")
        assert modul.__doc__, f"mozaik.{ad} bir açıklama içermeli"
