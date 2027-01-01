"""Atomic metadata, content verification and storage budgets."""

import hashlib
import json
import os
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def check_space(path: Path, size: int):
    free = shutil.disk_usage(path).free
    if free < size:
        raise OSError(f"Insufficient disk space in {path}: {free} bytes free, need {size}")


def verify(directory: Path, hashes: dict):
    for name, expected in hashes.items():
        path = directory / name
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def manifest(directory: Path):
    path = directory / "report.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    sources = report.get("sources", {})
    if report.get("target") in ("base", "pilot", "full"):
        from mozaik.data.sources import get_sources

        valid = {s.name for s in get_sources(target=report["target"])}
        sources = {k: v for k, v in sources.items() if k in valid}
    return sources
