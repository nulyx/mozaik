"""``scripts/{pilot,base,sft}/train.py``: one training implementation for every model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mozaik.cli import PROFILES, Profile, resolve_config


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
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--sample-every", type=int, help="steps between sample outputs")
    parser.add_argument("--eval-every", type=int, help="steps between validation BPB")
    parser.add_argument(
        "--ckpt-minutes", type=float, dest="ckpt_every_minutes", help="minutes between checkpoints"
    )
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument(
        "--compile", action="store_true", default=None, help="torch.compile the model"
    )
    parser.add_argument("--device", help="cuda, cpu or auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quiet", action="store_true", default=None, help="no progress bars")
    parser.add_argument("--no-plot", action="store_true", help="do not draw curves.png at the end")
    if profile.name == "pilot":
        parser.add_argument(
            "--lr-sweep",
            metavar="LRS",
            help="instead of training: short runs with these learning rates, e.g. 7.5e-4,1.5e-3,3e-3",
        )
        parser.add_argument("--sweep-steps", type=int, default=2000, help="steps per learning rate")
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
    "grad_accum",
    "sample_every",
    "eval_every",
    "ckpt_every_minutes",
    "precision",
    "compile",
    "device",
    "seed",
    "quiet",
)


def _load(args: argparse.Namespace, profile: Profile, **extra):
    from mozaik.train.run_config import load_run_config

    values = {k: getattr(args, k, None) for k in (*OVERRIDES, "epochs")}
    values.update(extra)
    cfg = load_run_config(resolve_config(args.config), **values)
    if args.no_resume:
        cfg.resume = None
    if cfg.stage != profile.stage:
        raise SystemExit(
            f"{args.config} bir '{cfg.stage}' yapılandırması; bu betik '{profile.stage}' bekliyor"
        )
    return cfg


def _run(cfg, plot: bool) -> dict:
    from mozaik.train.curves import plot_curves
    from mozaik.train.trainer import Trainer

    if cfg.stage == "sft" and cfg.init and not Path(cfg.init).exists() and cfg.resume is None:
        raise SystemExit(f"base model bulunamadı: {cfg.init} (--base ile verin)")
    from mozaik.train.trainer import ResumeError

    try:
        trainer = Trainer(cfg)
    except ResumeError as exc:
        raise SystemExit(f"HATA: {exc}") from None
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


def _sweep(args: argparse.Namespace, profile: Profile) -> None:
    from mozaik.train.trainer import summarize_validation

    base = _load(args, profile)
    root = Path(base.out) / "lr_sweep"
    results = {}
    for lr in [float(x) for x in args.lr_sweep.split(",") if x]:
        print(f"==== öğrenme oranı {lr:g} ====")
        cfg = _load(
            args,
            profile,
            lr=lr,
            out=str(root / f"lr_{lr:g}"),
            steps=args.sweep_steps,
            warmup=args.warmup or max(args.sweep_steps // 10, 1),
            sample_every=max(args.sweep_steps // 2, 1),
            eval_every=args.sweep_steps,
            resume="auto",
        )
        r = _run(cfg, plot=False)
        if r.get("stopped"):
            print("öğrenme oranı denemesi durduruldu; aynı komutla kaldığı yerden devam eder")
            return
        langs = _langs(cfg)
        bpb = summarize_validation(r["validation"], langs)["total"] if r["validation"] else None
        results[f"{lr:g}"] = {"final_loss": r["loss"], "val_bpb": bpb}

    ranked = sorted(results.items(), key=lambda kv: kv[1]["val_bpb"] or kv[1]["final_loss"])
    lines = [
        "# Öğrenme oranı denemesi",
        "",
        f"{base.model}, {args.sweep_steps} adım ({args.config})",
        "",
        "| Öğrenme oranı | Son kayıp | Doğrulama BPB |",
        "|---|---:|---:|",
    ]
    for lr, v in ranked:
        bpb = f"{v['val_bpb']:.4f}" if v["val_bpb"] is not None else "—"
        lines.append(f"| {lr} | {v['final_loss']:.4f} | {bpb} |")
    lines += ["", f"**En iyi:** {ranked[0][0]} → eğitimde `--lr {ranked[0][0]}`"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "lr_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "lr_sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n".join(lines))


def _langs(cfg) -> dict[str, str]:
    from mozaik.train.trainer import validation_languages

    return validation_languages(cfg)


def main(profile_name: str, argv: list[str] | None = None) -> None:
    profile = PROFILES[profile_name]
    args = _parser(profile).parse_args(argv)
    if getattr(args, "lr_sweep", None):
        _sweep(args, profile)
        return
    _run(_load(args, profile), plot=not args.no_plot)
