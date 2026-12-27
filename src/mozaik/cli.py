"""Shared helpers for the command-line scripts in ``scripts/``."""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto (default)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--quiet", action="store_true", help="no progress bars")


def add_sampling_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-bytes", type=int, default=512, help="maximum bytes to generate")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16", "int8"],
        help="int8 is CPU only",
    )


def sampling_kwargs(args: argparse.Namespace) -> dict:
    return {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_generator(checkpoint: str, device: str = "auto", precision: str = "auto"):
    """Load a :class:`~mozaik.inference.Generator`, optionally as a CPU int8 model."""
    from mozaik.inference import Generator
    from mozaik.inference.quantization import dynamic_int8
    from mozaik.train.checkpoint import load_model

    if precision == "int8":
        return Generator(dynamic_int8(load_model(checkpoint)))
    return Generator.load(checkpoint, device=device, precision=precision)
