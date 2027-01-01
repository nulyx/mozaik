"""Command-line entry points behind ``scripts/`` (data, pilot, base, sft).

Every script is a thin wrapper that calls one ``main`` here with its profile, so the pilot,
the base model and the chat model share one implementation.
"""

from __future__ import annotations

import argparse
import functools
import gc
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Profile:
    """Which config a group of scripts uses and where its report goes."""

    name: str
    title: str
    config: str
    stage: str  # "base" or "sft"
    report: str
    task_limit: int | None  # items per benchmark (None: all)


PROFILES: dict[str, Profile] = {
    "pilot": Profile(
        "pilot", "Pilot (Mozaik-20M)", "configs/pilot.toml", "base", "reports/pilot.md", 200
    ),
    "base": Profile(
        "base",
        "Base (Mozaik-150M)",
        "configs/mozaik-150m-base.toml",
        "base",
        "reports/base.md",
        None,
    ),
    "sft": Profile(
        "sft", "Sohbet (Mozaik-150M)", "configs/mozaik-150m-sft.toml", "sft", "reports/sft.md", None
    ),
}

TASKS = "arc_tr,hellaswag_tr,piqa_tr,belebele_tr,belebele_en"


def resolve_config(path: str | Path) -> Path:
    """A config path relative to the working directory, else to the repository root."""
    path = Path(path)
    if path.exists() or path.is_absolute():
        return path
    candidate = REPO_ROOT / path
    return candidate if candidate.exists() else path


def model_file(cfg) -> Path:
    """The exported model of a run: ``<out>/<name>-base.pt`` or ``<out>/<name>-chat.pt``."""
    return Path(cfg.out) / f"{cfg.model}-{'chat' if cfg.stage == 'sft' else 'base'}.pt"


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto (default)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--quiet", action="store_true", help="no progress bars")


def add_model_args(parser: argparse.ArgumentParser, profile: Profile) -> None:
    """--config, --checkpoint and --checkpoint-dir for scripts that load a trained model."""
    parser.add_argument(
        "--config", default=profile.config, help=f"run config (default: {profile.config})"
    )
    parser.add_argument(
        "--checkpoint", help="model file (default: <checkpoint-dir>/<name>-base|chat.pt)"
    )
    parser.add_argument(
        "--checkpoint-dir",
        help="where training saved the model, e.g. a mounted Google Drive folder",
    )


def resolve_checkpoint(args: argparse.Namespace) -> tuple[object, Path]:
    """(run config, model file) from --config, --checkpoint-dir and --checkpoint."""
    from mozaik.train.run_config import load_run_config

    cfg = load_run_config(resolve_config(args.config), out=args.checkpoint_dir)
    path = Path(args.checkpoint) if args.checkpoint else model_file(cfg)
    if not path.exists() and not args.checkpoint:
        for candidate in (
            path.with_suffix(".safetensors"),
            Path(cfg.out) / "model.safetensors",
        ):
            if candidate.exists():
                path = candidate
                break
    if not path.exists() and not args.checkpoint:
        from mozaik.train.checkpoint import latest_checkpoint

        last = latest_checkpoint(cfg.out)
        if last is not None:
            print(f"final model yok, eğitimin son checkpoint'i kullanılıyor: {last}")
            path = last
    if not path.exists():
        raise SystemExit(f"model bulunamadı: {path} (--checkpoint ya da --checkpoint-dir verin)")
    return cfg, path


def add_sampling_args(parser: argparse.ArgumentParser, max_bytes: int = 512) -> None:
    parser.add_argument(
        "--max-bytes", type=int, default=max_bytes, help="maximum bytes to generate"
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16", "int8", "int4"],
        help="int8 is CPU only; int4 packs 2 weights per byte (CPU or GPU)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile incremental decode steps (CUDA graphs on GPU)",
    )


def sampling_kwargs(args: argparse.Namespace) -> dict:
    return {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
    }


INTERRUPTED = 130  # exit status of a program stopped with Ctrl+C (128 + SIGINT)
RESUME_NOTE = "aynı komutla kaldığı yerden devam eder"


def release_memory() -> None:
    """Free unreachable objects and give PyTorch's cached GPU memory back to the driver."""
    gc.collect()
    if "torch" in sys.modules:
        sys.modules["torch"].cuda.empty_cache()


def stop_cleanly(note: str | None = None):
    """Decorate a script ``main``: on Ctrl+C (Colab: ■) exit with status 130 and free memory.

    Notebooks run scripts with ``%run`` inside the kernel. IPython keeps an uncaught exception with
    its traceback, and the traceback keeps every variable of the interrupted functions (the model,
    deduplication keys, buffers) in memory until the kernel restarts. The interrupt is handled
    here, so those frames go away; ``SystemExit`` is raised after the handler, so it does not carry
    the interrupt as its context. The non-zero status still stops shell scripts (``set -e``).
    Memory is released after a normal end too (PyTorch keeps freed GPU memory cached otherwise).
    """

    def decorate(main):
        @functools.wraps(main)
        def wrapper(*args, **kwargs):
            try:
                return main(*args, **kwargs)
            except KeyboardInterrupt:
                pass  # handled: the interrupted frames are freed when this block ends
            finally:
                release_memory()
            # Reached only after an interrupt.
            print(f"\ndurduruldu{': ' + note if note else ''}", file=sys.stderr)
            raise SystemExit(INTERRUPTED)

        return wrapper

    return decorate


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)


def load_generator(
    checkpoint: str | Path,
    device: str = "auto",
    precision: str = "auto",
    compile: bool = False,
):
    """Load a :class:`~mozaik.inference.Generator`, optionally quantized (int8/int4) or compiled."""
    import torch

    from mozaik.inference import Generator, resolve_precision
    from mozaik.inference.quantization import dynamic_int8, quantize_int4
    from mozaik.train.checkpoint import load_model

    if precision == "int8":
        gen = Generator(dynamic_int8(load_model(checkpoint)))
    elif precision == "int4":
        dev = torch.device(
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else ("cpu" if device == "auto" else device)
        )
        gen = Generator(
            quantize_int4(load_model(checkpoint, device=dev, dtype=resolve_precision("auto", dev)))
        )
    else:
        gen = Generator.load(checkpoint, device=device, precision=precision)
    if compile:
        gen.compile()
    return gen
