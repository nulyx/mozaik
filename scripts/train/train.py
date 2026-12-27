"""Train any model from a run config (configs/*.toml): pilot, base and SFT alike.

Use torchrun for multiple GPUs (docs/kullanim/betikler.md, docs/egitim/yapilandirma.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Yapılandırma dosyasıyla eğitim (pilot, base, SFT). Seçenekler dosyadaki değerleri ezer."
    )
    parser.add_argument("--config", required=True, help="run config, e.g. configs/pilot.toml")
    parser.add_argument("--data", help="data directory")
    parser.add_argument("--out", help="checkpoint directory")
    parser.add_argument("--init", help="weights to start from (sft: the base model)")
    parser.add_argument("--resume", help="checkpoint to resume from, or 'auto'")
    parser.add_argument("--no-resume", action="store_true", help="start from scratch")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--sample-every", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--compile", action="store_true", default=None)
    parser.add_argument("--device", help="cuda, cpu or auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quiet", action="store_true", default=None, help="no progress bars")
    parser.add_argument("--no-plot", action="store_true", help="do not draw curves.png at the end")
    args = parser.parse_args()

    from mozaik.train.curves import plot_curves
    from mozaik.train.run_config import load_run_config
    from mozaik.train.trainer import Trainer

    cfg = load_run_config(
        args.config,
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
        device=args.device,
        seed=args.seed,
        quiet=args.quiet,
    )
    if args.no_resume:
        cfg.resume = None
    trainer = Trainer(cfg)
    if trainer.d.main:
        print(
            f"{cfg.model} · {cfg.stage} · {trainer.total_steps} adım · mikro batch {cfg.micro_batch} × "
            f"{cfg.grad_accum} × {trainer.d.world} GPU · {trainer.device} {trainer.dtype}"
        )
    result = trainer.train()
    if trainer.d.main:
        print(f"bitti: adım {result['step']}, son kayıp {result['loss']:.4f}")
        curves = None if args.no_plot else plot_curves(cfg.out)
        if curves:
            print(f"grafikler: {curves}")


if __name__ == "__main__":
    main()
