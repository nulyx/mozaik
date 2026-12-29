"""Saving and loading checkpoints and exported models."""

from __future__ import annotations

import os
import re
from pathlib import Path

import torch
from torch import nn

from mozaik.model.config import MozaikConfig
from mozaik.model.model import MozaikModel

_STEP = re.compile(r"step_(\d+)\.pt$")


def unwrap(model: nn.Module) -> nn.Module:
    """Strip DDP and ``torch.compile`` wrappers."""
    while True:
        if hasattr(model, "module"):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            return model


def _atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer=None,
    scaler=None,
    step: int = 0,
    train_config: dict | None = None,
    extra: dict | None = None,
) -> Path:
    """Full training state: weights, optimizer, scaler, step, configs and RNG states."""
    path = Path(path)
    core = unwrap(model)
    state = {
        "model": core.state_dict(),
        "model_config": core.cfg.to_dict(),
        "step": step,
        "train_config": train_config or {},
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "extra": extra or {},
    }
    _atomic_save(state, path)
    return path


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer=None,
    scaler=None,
    map_location="cpu",
    restore_rng: bool = True,
) -> dict:
    """Load a checkpoint into the given objects and return the raw state."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None:
        unwrap(model).load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer"):
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    if restore_rng and isinstance(state.get("rng"), dict):
        rng = state["rng"]
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu().to(torch.uint8))
        cuda_states = rng.get("cuda")
        if (
            cuda_states
            and torch.cuda.is_available()
            and len(cuda_states) == torch.cuda.device_count()
        ):
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in cuda_states])
    return state


def export_model(path: str | Path, model: nn.Module, meta: dict | None = None) -> Path:
    """Weights and config only (for inference and sharing)."""
    core = unwrap(model)
    path = Path(path)
    _atomic_save(
        {"model": core.state_dict(), "model_config": core.cfg.to_dict(), "meta": meta or {}}, path
    )
    return path


def load_model(
    path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype | None = None
) -> MozaikModel:
    """Build a :class:`MozaikModel` from a checkpoint or exported file."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = MozaikConfig.from_dict(state["model_config"])
    model = MozaikModel(cfg)
    model.load_state_dict(state["model"])
    model.to(device=device, dtype=dtype) if dtype is not None else model.to(device)
    return model.eval()


def step_checkpoints(directory: str | Path) -> list[Path]:
    """``step_*.pt`` files sorted by step."""
    files = [p for p in Path(directory).glob("step_*.pt") if _STEP.search(p.name)]
    return sorted(files, key=lambda p: int(_STEP.search(p.name).group(1)))


def prune_checkpoints(directory: str | Path, keep: int) -> None:
    for old in step_checkpoints(directory)[:-keep] if keep > 0 else []:
        old.unlink(missing_ok=True)


def latest_checkpoint(directory: str | Path) -> Path | None:
    directory = Path(directory)
    last = directory / "last.pt"
    if last.exists():
        return last
    steps = step_checkpoints(directory)
    return steps[-1] if steps else None
