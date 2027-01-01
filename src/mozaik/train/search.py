"""Sequential learning rate trials from identical seeds and datasets."""

import gc
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from mozaik.data.integrity import atomic_json
from mozaik.train.checkpoint import latest_checkpoint
from mozaik.train.trainer import Trainer, summarize_validation


def select_lr(cfg):
    if not cfg.lr_candidates or (
        latest_checkpoint(cfg.out) if cfg.resume == "auto" else cfg.resume
    ):
        return
    if cfg.lr_trial_steps <= 0 or any(lr <= 0 or not math.isfinite(lr) for lr in cfg.lr_candidates):
        raise ValueError("Use positive learning rates and trial length")
    results = []
    for lr in cfg.lr_candidates:
        with TemporaryDirectory() as scratch:
            trial = replace(
                cfg,
                lr=lr,
                steps=cfg.lr_trial_steps,
                lr_candidates=[],
                out=scratch,
                resume=None,
                warmup=min(cfg.warmup, cfg.lr_trial_steps // 5),
                eval_every=0,
                sample_every=0,
                ckpt_every_steps=0,
                ckpt_every_minutes=0,
                export_safetensors=False,
                async_checkpoint=False,
                log_every=cfg.lr_trial_steps,
            )
            trainer = Trainer(trial)
            trainer.trial = True
            if not trainer.validation:
                raise ValueError("LR selection requires a non-empty validation set")
            try:
                result = trainer.train()
            except FloatingPointError:
                results.append(dict(lr=lr, bpb=None, skipped=trainer.skipped))
            else:
                if result["stopped"]:
                    raise KeyboardInterrupt
                stats = trainer.last_training_row
                score = summarize_validation(result["validation"], trainer.val_langs)["total"]
                results.append(
                    dict(
                        lr=lr,
                        bpb=score if math.isfinite(score) else None,
                        skipped=trainer.skipped,
                        grad_max=stats["grad_norm_max"],
                        text_bytes_per_s=stats["text_bytes_per_s"],
                        clip_ratio=stats["clip_ratio"],
                        grad_norm_ema=trainer.norm_ema,
                    )
                )
            main = trainer.d.main
            del trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    valid = [r for r in results if r["bpb"] is not None]
    if not valid:
        raise FloatingPointError("No finite learning rate trial")
    cfg.lr = min(valid, key=lambda row: row["bpb"])["lr"]
    if main:
        atomic_json(Path(cfg.out) / "lr_trials.json", dict(selected=cfg.lr, trials=results))
