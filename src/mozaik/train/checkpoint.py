"""Saving and loading checkpoints and exported models (``.pt`` and ``.safetensors``)."""

from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

import torch
from torch import Tensor, nn

from mozaik.model.config import MozaikConfig
from mozaik.model.model import MozaikModel

_STEP = re.compile(r"step_(\d+)\.pt$")

_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
_ST_TO_TORCH_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _TORCH_TO_ST_DTYPE.items()}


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


def _save_safetensors(
    tensors: dict[str, Tensor], path: Path, metadata: dict[str, str] | None = None
) -> None:
    """Write a Hugging Face spec-compliant ``.safetensors`` file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    try:
        from safetensors.torch import save_file

        save_file(clean, str(tmp), metadata=metadata or None)
        os.replace(tmp, path)
        return
    except ImportError:
        pass
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(clean):
        t = clean[name]
        dtype_name = _TORCH_TO_ST_DTYPE.get(t.dtype)
        if dtype_name is None:
            raise TypeError(f"unsupported safetensors dtype: {t.dtype}")
        raw = t.view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": dtype_name,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    os.replace(tmp, path)


def _load_safetensors(path: Path) -> tuple[dict[str, Tensor], dict[str, str]]:
    """Read tensors and ``__metadata__`` from a ``.safetensors`` file."""
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
            return tensors, meta
    except ImportError:
        pass
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        meta = {str(k): str(v) for k, v in (header.pop("__metadata__", None) or {}).items()}
        tensors: dict[str, Tensor] = {}
        for name, info in header.items():
            dt = _ST_TO_TORCH_DTYPE[info["dtype"]]
            start, end = info["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            if raw:
                t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dt)
            else:
                t = torch.empty(0, dtype=dt)
            tensors[name] = t.reshape(info["shape"]).clone()
        return tensors, meta


def _safe_torch_load(path: str | Path, map_location="cpu") -> dict:
    """Map tensor storage lazily when supported and always restrict loading to weights."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True, mmap=True)
    except (RuntimeError, OSError) as exc:
        if "mmap" not in str(exc).lower() and not isinstance(exc, OSError):
            raise
        return torch.load(path, map_location=map_location, weights_only=True)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer=None,
    scaler=None,
    step: int = 0,
    train_config: dict | None = None,
    extra: dict | None = None,
    *,
    writer=None,
    keep=3,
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
    if writer is None:
        _atomic_save(state, path)
    else:
        writer.write(state, path, keep)
    return path


def apply_checkpoint(
    state: dict,
    model: nn.Module | None = None,
    optimizer=None,
    scaler=None,
    restore_rng: bool = True,
) -> dict:
    """Apply an already-loaded checkpoint ``state`` dict to the given objects."""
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


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer=None,
    scaler=None,
    map_location="cpu",
    restore_rng: bool = True,
) -> dict:
    """Load a checkpoint into the given objects and return the raw state."""
    path = Path(path)
    if path.suffix == ".safetensors":
        tensors, meta = _load_safetensors(path)
        cfg_data = json.loads(meta["model_config"]) if "model_config" in meta else {}
        state = {"model": tensors, "model_config": cfg_data, "step": 0}
    else:
        state = _safe_torch_load(path, map_location=map_location)
    return apply_checkpoint(state, model, optimizer, scaler, restore_rng=restore_rng)


def export_model(
    path: str | Path,
    model: nn.Module,
    meta: dict | None = None,
    dtype: torch.dtype | None = None,
) -> Path:
    """Weights and config only (for inference and sharing).

    Supports both ``.pt`` and ``.safetensors`` (with optional ``dtype``, e.g. ``torch.bfloat16``).
    """
    core = unwrap(model)
    path = Path(path)
    weights = core.state_dict()
    if dtype is not None:
        weights = {k: v.to(dtype) if v.is_floating_point() else v for k, v in weights.items()}
    if path.suffix == ".safetensors":
        header_meta = {
            "model_config": json.dumps(core.cfg.to_dict(), separators=(",", ":")),
            "meta": json.dumps(meta or {}, ensure_ascii=False, separators=(",", ":")),
        }
        _save_safetensors(weights, path, metadata=header_meta)
        return path
    _atomic_save({"model": weights, "model_config": core.cfg.to_dict(), "meta": meta or {}}, path)
    return path


def load_model(
    path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype | None = None
) -> MozaikModel:
    """Build a :class:`MozaikModel` from a ``.pt`` checkpoint/export or ``.safetensors`` file."""
    path = Path(path)
    dev = torch.device(device)
    if path.suffix == ".safetensors":
        weights, meta = _load_safetensors(path)
        if "model_config" in meta:
            cfg_dict = json.loads(meta["model_config"])
        elif (path.parent / "config.json").exists():
            cfg_dict = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        else:
            raise ValueError(
                f"{path}: model_config metadata or sibling config.json is required for safetensors"
            )
    else:
        state = _safe_torch_load(path, map_location="cpu")
        weights = state["model"]
        cfg_dict = state["model_config"]
    cfg = MozaikConfig.from_dict(cfg_dict)
    model = MozaikModel(cfg)
    try:
        model.load_state_dict(weights)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{path} dosyasındaki ağırlıklar güncel Mozaik mimarisiyle uyumlu değil "
            "(v0.8.29 ve öncesi eski pilot checkpoint'leri v0.8.30+ kodla yüklenemez)."
        ) from exc
    # Per PLAN.md: bf16/fp16 exported weights run as fp32 on CPU when no dtype is forced.
    target_dtype = dtype
    if target_dtype is None and dev.type == "cpu":
        sample_tensor = next((t for t in weights.values() if t.is_floating_point()), None)
        if sample_tensor is not None and sample_tensor.dtype in (torch.bfloat16, torch.float16):
            target_dtype = torch.float32
    model.to(device=dev, dtype=target_dtype) if target_dtype is not None else model.to(dev)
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
    pointer = directory / "latest.json"
    if pointer.exists():
        path = directory / json.loads(pointer.read_text())["file"]
        if path.exists():
            return path
    last = directory / "last.pt"
    if last.exists():
        return last
    steps = step_checkpoints(directory)
    return steps[-1] if steps else None


def _cpu_copy(obj):
    if isinstance(obj, Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_copy(v) for v in obj)
    return obj


def _publish(state, path, keep):
    from mozaik.data.integrity import atomic_json, check_space

    def size(obj):
        if isinstance(obj, Tensor):
            return obj.numel() * obj.element_size()
        if isinstance(obj, dict):
            return sum(map(size, obj.values()))
        return 0

    check_space(path.parent, size(state))
    _atomic_save(state, path)
    last = path.parent / "last.pt"
    tmp = last.with_suffix(".link")
    tmp.unlink(missing_ok=True)
    try:
        os.link(path, tmp)
        os.replace(tmp, last)
        (path.parent / "latest.json").unlink(missing_ok=True)
    except OSError:
        atomic_json(path.parent / "latest.json", {"file": path.name})
    prune_checkpoints(path.parent, keep)


class CheckpointWriter:
    """One atomic writer with at most one immutable CPU snapshot in flight."""

    def __init__(self, asynchronous):
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(1) if asynchronous else None
        self.job = None

    def wait(self):
        if self.job:
            self.job.result()
            self.job = None

    def write(self, state, path, keep):
        self.wait()
        if self.pool:
            self.job = self.pool.submit(_publish, _cpu_copy(state), path, keep)
        else:
            _publish(state, path, keep)

    def close(self):
        if self.pool:
            self.pool.shutdown()
        self.wait()
