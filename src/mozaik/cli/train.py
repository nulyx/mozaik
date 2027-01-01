"""``scripts/{pilot,base,sft}/train.py``: one training implementation for every model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mozaik.cli import PROFILES, RESUME_NOTE, Profile, resolve_config, stop_cleanly


def _parser(profile: Profile) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"{profile.title} eğitimi. Ayarlar {profile.config} dosyasından gelir; "
        "seçenekler dosyadaki değerleri ezer."
    )
    parser.add_argument(
        "--config", default=profile.config, help=f"run config (default: {profile.config})"
    )
    parser.add_argument("--data-dir", "--data", dest="data", help="training data directory")
    parser.add_argument(
        "--checkpoint-dir",
        "--out",
        dest="out",
        help="where to save checkpoints, logs and the model, e.g. a mounted Google Drive folder",
    )
    if profile.stage == "sft":
        parser.add_argument("--base", "--init", dest="init", help="base model to start from")
        parser.add_argument("--epochs", type=int)
    else:
        parser.add_argument("--init", help="weights to start from (optional)")
    parser.add_argument(
        "--resume", help="checkpoint to resume from, or 'auto' (latest in checkpoint dir)"
    )
    parser.add_argument("--no-resume", action="store_true", help="start from scratch")
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        default=None,
        help="resume from a checkpoint that does not record its data (saved before v0.8.8)",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--micro-batch", type=lambda x: x if x in ("benchmark", "auto") else int(x))
    parser.add_argument("--lr-candidates", type=float, nargs="+")
    for name in (
        "prefetch-batches",
        "target-global-sequences",
        "target-assistant-bytes",
        "lr-trial-steps",
        "checkpoint-global-every",
        "warmup-bytes",
        "max-consecutive-skips",
        "muon-batch",
    ):
        parser.add_argument("--" + name, type=int)
    for name in ("ema-decay", "target-vram-usage", "spike-factor"):
        parser.add_argument("--" + name, type=float)
    for name in (
        "profile",
        "async-checkpoint",
        "checkpoint-unit",
        "variable-attention",
        "progressive-context",
        "schedule-by-bytes",
    ):
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--sample-every", type=int, help="steps between sample outputs")
    parser.add_argument("--eval-every", type=int, help="steps between validation BPB")
    parser.add_argument("--eval-bytes", type=int)
    parser.add_argument(
        "--ckpt-minutes", type=float, dest="ckpt_every_minutes", help="minutes between checkpoints"
    )
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--optimizer", choices=["muon", "adamw"])
    parser.add_argument(
        "--compile", action="store_true", default=None, help="torch.compile the model"
    )
    parser.add_argument("--device", help="cuda, cpu or auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quiet", action="store_true", default=None, help="no progress bars")
    parser.add_argument("--no-plot", action="store_true", help="do not draw curves.png at the end")
    return parser


OVERRIDES = (
    "data",
    "out",
    "init",
    "resume",
    "steps",
    "lr",
    "warmup",
    "seq_len",
    "micro_batch",
    "lr_candidates",
    "eval_bytes",
    "prefetch_batches",
    "target_global_sequences",
    "target_assistant_bytes",
    "lr_trial_steps",
    "checkpoint_global_every",
    "warmup_bytes",
    "max_consecutive_skips",
    "muon_batch",
    "ema_decay",
    "target_vram_usage",
    "spike_factor",
    "profile",
    "async_checkpoint",
    "checkpoint_unit",
    "variable_attention",
    "progressive_context",
    "schedule_by_bytes",
    "grad_accum",
    "sample_every",
    "eval_every",
    "ckpt_every_minutes",
    "precision",
    "optimizer",
    "compile",
    "device",
    "seed",
    "quiet",
    "trust_checkpoint",
)


def _load(args: argparse.Namespace, profile: Profile, **extra):
    from mozaik.train.run_config import load_run_config

    values = {k: getattr(args, k, None) for k in (*OVERRIDES, "epochs")}
    values.update(extra)
    cfg = load_run_config(resolve_config(args.config), **values)
    if args.grad_accum is not None and args.target_assistant_bytes is None:
        cfg.target_assistant_bytes = 0
    if args.no_resume:
        cfg.resume = None
    if cfg.stage != profile.stage:
        raise SystemExit(
            f"{args.config} bir '{cfg.stage}' yapılandırması; bu betik '{profile.stage}' bekliyor"
        )
    return cfg


def _run(cfg, plot: bool) -> dict:
    import torch.distributed as dist

    from mozaik.train.checkpoint import latest_checkpoint
    from mozaik.train.curves import plot_curves
    from mozaik.train.trainer import ResumeError, Trainer

    resume = latest_checkpoint(cfg.out) if cfg.resume == "auto" else cfg.resume
    if cfg.stage == "sft" and cfg.init and not Path(cfg.init).exists() and not resume:
        raise SystemExit(f"base model bulunamadı: {cfg.init} (--base ile verin)")

    try:
        from mozaik.train.search import select_lr

        select_lr(cfg)
        trainer = Trainer(cfg)
        cfg = trainer.cfg
    except ResumeError as exc:
        raise SystemExit(f"HATA: {exc}") from None
    try:
        if trainer.d.main:
            print(
                f"{cfg.model} · {cfg.stage} · {trainer.total_steps} adım · mikro batch {cfg.micro_batch} × "
                f"{cfg.grad_accum} × {trainer.d.world} GPU · {trainer.device} "
                f"{str(trainer.dtype).removeprefix('torch.')} · checkpoint'ler: {cfg.out}"
            )
        result = trainer.train()
        if trainer.d.main:
            val = result.get("validation") or {}
            if result.get("stopped"):
                print(
                    f"durduruldu: adım {result['step']}/{trainer.total_steps} · devam etmek için aynı komut"
                )
            else:
                print(f"bitti: adım {result['step']}, son kayıp {result['loss']:.4f}")
            if val and not result.get("stopped"):
                from mozaik.train.trainer import summarize_validation

                total = summarize_validation(val, trainer.val_langs)["total"]
                print(f"doğrulama BPB (toplam): {total:.3f}")
            try:
                curves = plot_curves(cfg.out) if plot else None
            except Exception as exc:  # a plotting problem must never fail a finished training
                curves = None
                print(f"uyarı: grafik çizilemedi ({type(exc).__name__}: {exc})", file=sys.stderr)
            if curves:
                print(f"grafikler: {curves}")
        return result
    finally:
        if trainer.d.world > 1 and dist.is_initialized():
            dist.destroy_process_group()


@stop_cleanly(RESUME_NOTE)
def main(profile_name: str, argv: list[str] | None = None) -> None:
    profile = PROFILES[profile_name]
    args = _parser(profile).parse_args(argv)
    _run(_load(args, profile), plot=not args.no_plot)
