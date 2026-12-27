"""Pretraining (base) and chat fine-tuning (sft). Use torchrun for multiple GPUs (docs/betikler.md)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mozaik.cli import add_common_args  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mozaik ön eğitimi (base) ve sohbet eğitimi (sft)."
    )
    parser.add_argument("--stage", required=True, choices=["base", "sft"])
    parser.add_argument(
        "--model", default="mozaik-20m", choices=["mozaik-20m", "mozaik-300m", "mozaik-tiny"]
    )
    parser.add_argument(
        "--data", required=True, help="shard directory (base) or SFT directory with train.jsonl"
    )
    parser.add_argument("--out", required=True, help="checkpoint directory")
    parser.add_argument("--init", help="weights to start from (sft: the base model)")
    parser.add_argument(
        "--resume", help="checkpoint to resume from, or 'auto' for the latest in --out"
    )
    parser.add_argument("--steps", type=int, help="optimizer steps (required for base)")
    parser.add_argument("--epochs", type=int, help="sft epochs (default 3)")
    parser.add_argument("--lr", type=float, help="peak learning rate")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--seq-len", type=int, help="sequence length in bytes (default 16384)")
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--sample-every", type=int, help="steps between sample outputs")
    parser.add_argument("--eval-every", type=int, help="steps between validation BPB")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument(
        "--compile", action="store_true", default=None, help="torch.compile the model"
    )
    parser.add_argument("--gradient-checkpointing", action="store_true", default=None)
    add_common_args(parser)
    args = parser.parse_args()

    from mozaik.train.trainer import default_config, train

    cfg = default_config(
        args.stage,
        args.model,
        data=args.data,
        out=args.out,
        init=args.init,
        resume=args.resume,
        steps=args.steps,
        epochs=args.epochs,
        lr=args.lr,
        warmup=args.warmup,
        seq_len=args.seq_len,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        sample_every=args.sample_every,
        eval_every=args.eval_every,
        precision=args.precision,
        compile=args.compile,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed,
        device=args.device,
        quiet=args.quiet,
    )
    result = train(cfg)
    print(f"bitti: adım {result['step']}, son kayıp {result['loss']:.4f}")


if __name__ == "__main__":
    main()
