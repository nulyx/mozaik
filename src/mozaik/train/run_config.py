"""Run configs: one TOML file per model and training run (``configs/*.toml``).

A file has a top-level ``name`` (used for exported checkpoints), a ``[model]`` table with
:class:`~mozaik.model.config.MozaikConfig` fields and a ``[train]`` table with
:class:`~mozaik.train.trainer.TrainConfig` fields. ``extends = "other.toml"`` (relative to the
file) starts from another config; tables are merged key by key. ``"auto"`` is allowed for
``steps``, ``micro_batch`` and ``grad_accum``.
"""

from __future__ import annotations

import tomllib
from dataclasses import fields
from pathlib import Path

from mozaik.model.config import MozaikConfig
from mozaik.train.trainer import TrainConfig, build_model_config

TOP_LEVEL = {"name", "description", "extends", "model", "train"}


def _read(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular 'extends' in {path}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    unknown = set(data) - TOP_LEVEL
    if unknown:
        raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    merged = _read(path.parent / parent, (*seen, path))
    for key, value in data.items():
        if isinstance(value, dict):
            merged[key] = {**merged.get(key, {}), **value}
        else:
            merged[key] = value
    return merged


def _check(table: dict, cls: type, where: str) -> None:
    known = {f.name for f in fields(cls)}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"[{where}]: unknown keys {sorted(unknown)}")


def load_run_config(path: str | Path, **overrides) -> TrainConfig:
    """Read a run config; keyword ``overrides`` (``None`` ignored) replace ``[train]`` values."""
    path = Path(path)
    data = _read(path)
    model = dict(data.get("model", {}))
    train = dict(data.get("train", {}))
    _check(model, MozaikConfig, "model")
    _check(train, TrainConfig, "train")
    for key in ("model", "model_overrides"):
        if key in train:
            raise ValueError(
                f"[train]: '{key}' is set by the top-level 'name' and the [model] table"
            )
    cfg = TrainConfig(**train, model=data.get("name", path.stem), model_overrides=model)
    for key, value in overrides.items():
        if value is None:
            continue
        if not hasattr(cfg, key):
            raise ValueError(f"unknown override {key!r}")
        setattr(cfg, key, value)
    return cfg


model_config = build_model_config
