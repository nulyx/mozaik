"""Mozaik-20M pilot pretraining with automatic batch size and step count (docs/egitim/pilot.md)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mozaik.cli import add_common_args  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Mozaik-20M pilot eğitimi (T4 / L4 / CPU).")
    parser.add_argument("--data", default="data/pilot", help="pilot data directory")
    parser.add_argument("--out", default="checkpoints/pilot", help="checkpoint directory")
    parser.add_argument("--model", default="mozaik-20m")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--steps", type=int, help="default: computed from data/report.json")
    parser.add_argument("--seq-len", type=int, default=16_384)
    parser.add_argument("--micro-batch", type=int, help="default: L4 8, T4 4, CPU 2")
    parser.add_argument("--grad-accum", type=int, help="default: ~256 KB per step")
    parser.add_argument("--sample-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--ckpt-minutes", type=float, default=15.0)
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--no-resume", action="store_true", help="start from scratch")
    add_common_args(parser)
    args = parser.parse_args()

    from mozaik.train.pilot import auto_batch, plot_curves, steps_from_report
    from mozaik.train.trainer import default_config, train

    micro, accum = auto_batch(args.device, args.seq_len)
    micro, accum = args.micro_batch or micro, args.grad_accum or accum
    steps = args.steps or steps_from_report(args.data, args.seq_len, micro, accum)
    print(f"pilot: {args.model}, {steps} adım, mikro batch {micro} × {accum}")
    cfg = default_config(
        "base",
        args.model,
        data=args.data,
        out=args.out,
        steps=steps,
        lr=args.lr,
        seq_len=args.seq_len,
        micro_batch=micro,
        grad_accum=accum,
        sample_every=args.sample_every,
        eval_every=args.eval_every,
        ckpt_every_minutes=args.ckpt_minutes,
        precision=args.precision,
        resume=None if args.no_resume else "auto",
        seed=args.seed,
        device=args.device,
        quiet=args.quiet,
    )
    result = train(cfg)
    print(f"bitti: adım {result['step']}, son kayıp {result['loss']:.4f}")
    curves = plot_curves(args.out)
    if curves:
        print(f"grafikler: {curves}")


if __name__ == "__main__":
    main()
