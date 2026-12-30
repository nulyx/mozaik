"""Training loop for pretraining (base) and chat fine-tuning (sft).

Works on CPU, a single GPU and with ``torchrun`` (DDP). See docs/egitim.md.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from mozaik.model.config import PRESETS, MozaikConfig
from mozaik.model.model import MozaikModel, training_loss
from mozaik.progress import tqdm
from mozaik.train.autoconf import resolve_auto
from mozaik.train.checkpoint import (
    apply_checkpoint,
    export_model,
    latest_checkpoint,
    load_checkpoint,
    prune_checkpoints,
    save_checkpoint,
)
from mozaik.train.optim import build_muon_adamw
from mozaik.train.samples import format_samples, generate_samples
from mozaik.train.schedule import cosine_lr, wsd_lr
from mozaik.train.stop import KeyStop


@dataclass
class TrainConfig:
    """One training run. Usually read from ``configs/*.toml`` (see run_config.py)."""

    stage: str = "base"  # "base" or "sft"
    model: str = "mozaik-20m"  # run name; also a preset name when model_overrides is empty
    model_overrides: dict = field(default_factory=dict)  # MozaikConfig fields ([model] table)
    data: str = "data/pilot"
    out: str = "checkpoints/pilot"
    init: str | None = None  # weights to start from (SFT starts from the base model)
    resume: str | None = None  # checkpoint path, or "auto" for the latest one in ``out``
    trust_checkpoint: bool = False  # resume from a checkpoint without data fingerprint

    seq_len: int = 24_576  # positions: 1,024 word-bounded blocks of 24
    micro_batch: int | str = 4  # or "auto": by GPU type (autoconf.py)
    grad_accum: int | str = 4  # or "auto": ~16k blocks per GPU and step
    steps: int | str | None = None  # base: required or "auto" (from report.json); sft: from epochs
    epochs: int = 3  # sft only
    lr: float = 1.5e-3
    warmup: int = 300
    decay_fraction: float = 0.2
    min_lr_ratio: float = 0.0
    cooldown_boost: float = 1.0  # >1: boost high-quality sources during WSD decay
    pack_sft: bool = False  # pack short SFT conversations up to seq_len
    export_safetensors: bool = False  # also export bf16 .safetensors at the end of training
    optimizer: str = "muon"  # "muon" (hybrid Muon + AdamW) or "adamw"
    z_loss_weight: float = 1e-4  # auxiliary logit regularization (0 disables)
    mtp_weight: float = 0.1  # auxiliary multi-byte prediction loss weight (0 disables)
    weight_decay: float = 0.1
    beta2: float = 0.95
    grad_clip: float = 1.0

    precision: str = "auto"  # auto, fp32, fp16, bf16
    compile: bool = False
    gradient_checkpointing: bool = False
    seed: int = 42
    device: str = "auto"

    log_every: int = 10
    sample_every: int = 250
    sample_bytes: int = 256
    eval_every: int = 1000
    eval_bytes: int = 1_000_000  # validation bytes per source
    ckpt_every_steps: int = 1000
    ckpt_every_minutes: float = 15.0
    keep_checkpoints: int = 3
    quiet: bool = False


def default_config(stage: str, model: str, **overrides) -> TrainConfig:
    """A TrainConfig without a config file (tests, quick experiments). ``None`` values are ignored."""
    cfg = TrainConfig(stage=stage, model=model)
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg


def build_model_config(cfg: TrainConfig, **extra) -> MozaikConfig:
    """Model hyperparameters of a run: the ``[model]`` table, or the preset named like the run."""
    if cfg.model_overrides:
        return MozaikConfig(**{**cfg.model_overrides, **extra})
    if cfg.model in PRESETS:
        return MozaikConfig(**{**PRESETS[cfg.model].to_dict(), **extra})
    raise KeyError(f"run {cfg.model!r} has no [model] table and no preset of that name")


# ---- distributed helpers -------------------------------------------------------------------


@dataclass
class Dist:
    rank: int = 0
    world: int = 1
    local_rank: int = 0

    @property
    def main(self) -> bool:
        return self.rank == 0


def setup_distributed() -> Dist:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return Dist()
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend, timeout=timedelta(minutes=60))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    return Dist(dist.get_rank(), world, local)


def resolve_device(name: str, d: Dist) -> torch.device:
    if name == "auto":
        return (
            torch.device(f"cuda:{d.local_rank}")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
    return torch.device(name)


def resolve_dtype(precision: str, device: torch.device) -> torch.dtype:
    if precision == "auto":
        if device.type != "cuda":
            return torch.float32
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]


def build_optimizer(
    model: torch.nn.Module, cfg: TrainConfig, device: torch.device
) -> torch.optim.Optimizer:
    """Build hybrid Muon+AdamW (default) or pure AdamW."""
    opt_name = cfg.optimizer.lower()
    if opt_name == "muon":
        return build_muon_adamw(
            model,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            beta1=0.9,
            beta2=cfg.beta2,
        )
    if opt_name != "adamw":
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}; expected 'muon' or 'adamw'")
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or "embed" in name or "lm_head" in name or name.endswith("_pos.weight"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kwargs = {"lr": cfg.lr, "betas": (0.9, cfg.beta2), "eps": 1e-8}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


# ---- data ----------------------------------------------------------------------------------


def _make_pretrain_stream(cfg: TrainConfig, d: Dist, skip_sequences: int = 0):
    from mozaik.data.loader import PretrainStream, load_mixture

    layout = build_model_config(cfg).layout
    stream = PretrainStream(
        load_mixture(cfg.data), cfg.seq_len, seed=cfg.seed, rank=d.rank, layout=layout
    )
    stream.skip(skip_sequences)  # resume: continue the data where the checkpoint left it
    return stream


def _pretrain_batches(
    cfg: TrainConfig, d: Dist, skip_sequences: int = 0, stream=None
) -> Iterator[tuple[np.ndarray, None]]:
    stream = stream or _make_pretrain_stream(cfg, d, skip_sequences)
    for batch in stream.batches(cfg.micro_batch):
        yield batch, None


def _sft_batches(
    cfg: TrainConfig, d: Dist, dataset, skip_batches: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if len(dataset) == 0:
        raise ValueError("SFT dataset is empty (no conversations fit in seq_len)")
    epoch = 0
    while True:
        yielded = False
        for batch in dataset.batches(
            cfg.micro_batch, seed=cfg.seed + epoch, rank=d.rank, world_size=d.world
        ):
            yielded = True
            if skip_batches > 0:  # resume: skip what the checkpoint has already seen
                skip_batches -= 1
                continue
            yield batch
        if not yielded:
            raise ValueError("SFT dataset has no batches for this rank")
        epoch += 1


LN2 = math.log(2)


def summarize_validation(results: dict, langs: dict[str, str]) -> dict[str, float]:
    """Byte-weighted BPB per language (``langs``: source -> language) and in total."""
    groups: dict[str, list[float]] = {}
    for name, r in results.items():
        for key in (langs.get(name), "total"):
            if key:
                g = groups.setdefault(key, [0.0, 0.0])
                g[0] += r["loss"] * r["bytes"]
                g[1] += r["bytes"]
    out = {k: (v[0] / v[1] if v[1] else 0.0) / LN2 for k, v in groups.items() if k != "total"}
    total = groups.get("total", [0.0, 0.0])
    out["total"] = (total[0] / total[1] if total[1] else 0.0) / LN2
    return out


class ResumeError(RuntimeError):
    """The checkpoint to resume from does not belong to this run."""


_ARCH_FIELDS = (
    "vocab_size",
    "unit_size",
    "units_per_block",
    "block_mode",
    "word_min_fill",
    "d_byte",
    "d_unit",
    "d_global",
    "enc_byte_layers",
    "enc_unit_layers",
    "dec_unit_layers",
    "dec_byte_layers",
    "byte_mlp",
    "unit_mlp",
    "global_mlp",
    "global_layers",
    "global_heads",
    "global_kv_heads",
    "byte_kernel",
    "unit_kernel",
    "rope_theta",
    "rope_scale",
    "rope_orig_max_blocks",
    "mtp_depth",
    "norm_eps",
)


def _architecture_diff(saved: MozaikConfig, current: MozaikConfig) -> list[str]:
    """List architectural fields where ``saved`` and ``current`` disagree."""
    diffs = []
    for name in _ARCH_FIELDS:
        a, b = getattr(saved, name), getattr(current, name)
        if a != b:
            diffs.append(f"{name}: {a} → {b}")
    return diffs


def data_fingerprint(cfg: TrainConfig) -> str | None:
    """A short hash of ``<data>/report.json`` (sources and sizes), or None without a report."""
    import hashlib

    report = Path(cfg.data) / "report.json"
    if not report.exists():
        return None
    data = json.loads(report.read_text(encoding="utf-8"))
    sources = {
        name: {k: v.get(k) for k in ("bytes", "conversations", "lang") if k in v}
        for name, v in sorted(data.get("sources", {}).items())
        if isinstance(v, dict)
    }
    key = {"sources": sources, "train": data.get("train"), "target": data.get("target")}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def trim_log(path: Path, step: int) -> None:
    """Drop rows written after ``step`` (they are trained again after resuming)."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line).get("step", 0) <= step:
                keep.append(line)
        except json.JSONDecodeError:
            continue
    path.write_text("".join(f"{line}\n" for line in keep), encoding="utf-8")


def window_stats(losses: list[float], grad_norms: list[float]) -> dict:
    """Summary of one log window: mean loss and BPB over its steps, every step's loss, and the
    mean and largest finite gradient norm (fp16 steps with overflowing gradients, which the
    GradScaler skips, have an infinite norm and are left out; ``None`` if every step overflowed).
    """
    loss = sum(losses) / len(losses)
    finite = [g for g in grad_norms if math.isfinite(g)]
    return {
        "loss": loss,
        "bpb": loss / LN2,
        "losses": [round(v, 6) for v in losses],
        "grad_norm": sum(finite) / len(finite) if finite else None,
        "grad_norm_max": max(finite) if finite else None,
    }


RUN_FILES = ("last.pt", "log.jsonl", "samples.jsonl", "curves.png")


def archive_previous_run(out: Path) -> Path | None:
    """Move the files of an earlier run in ``out`` to ``out/previous-<time>/`` (nothing is deleted)."""
    files = [out / n for n in RUN_FILES if (out / n).exists()]
    files += (
        sorted(out.glob("step_*.pt"))
        + sorted(out.glob("*-base.pt"))
        + sorted(out.glob("*-chat.pt"))
    )
    if not files:
        return None
    target = out / time.strftime("previous-%Y%m%d-%H%M%S")
    target.mkdir(parents=True, exist_ok=True)
    for f in files:
        f.rename(target / f.name)
    return target


def validation_languages(cfg: TrainConfig) -> dict[str, str]:
    """Source -> language from ``<data>/report.json`` (empty for SFT or without a report)."""
    report = Path(cfg.data) / "report.json"
    if cfg.stage == "sft" or not report.exists():
        return {}
    sources = json.loads(report.read_text(encoding="utf-8")).get("sources", {})
    return {k: v["lang"] for k, v in sources.items() if isinstance(v, dict) and "lang" in v}


def _validation_sets(cfg: TrainConfig):
    """Per-source validation sequences (base) or the SFT validation set."""
    data = Path(cfg.data)
    layout = build_model_config(cfg).layout
    if cfg.stage == "sft":
        from mozaik.data.sft import SftDataset

        path = data / "validation.jsonl"
        if not path.exists():
            return {}
        return {"sft": SftDataset.from_jsonl(path, cfg.seq_len, layout=layout)}
    from mozaik.data.loader import validation_sequences
    from mozaik.data.shards import ShardReader, list_shards

    sets = {}
    for name, prefix in list_shards(data / "validation").items():
        reader = ShardReader(prefix)
        if len(reader):
            seq_list = list(validation_sequences(reader, cfg.seq_len, cfg.eval_bytes, layout))
            if seq_list:
                sets[name] = np.stack(seq_list)
    return sets


# ---- trainer -------------------------------------------------------------------------------


class Trainer:
    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.d = setup_distributed()
        self.device = resolve_device(cfg.device, self.d)
        self.dtype = resolve_dtype(cfg.precision, self.device)
        self.out = Path(cfg.out)
        if self.d.main:
            self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed + self.d.rank)

        base_model_cfg = build_model_config(cfg)
        resolve_auto(cfg, self.device, self.d.world, base_model_cfg.layout)
        model_cfg = build_model_config(
            cfg,
            max_seq_len=max(base_model_cfg.max_seq_len, cfg.seq_len, base_model_cfg.block_size),
            gradient_checkpointing=cfg.gradient_checkpointing,
        )
        self.model = MozaikModel(model_cfg).to(self.device)
        resume = latest_checkpoint(self.out) if cfg.resume == "auto" else cfg.resume
        if cfg.init and not resume:
            load_checkpoint(cfg.init, self.model, map_location=self.device, restore_rng=False)
        if self.model.cfg.mtp_depth > 0 and cfg.mtp_weight <= 0.0:
            for p in self.model.mtp.parameters():
                p.requires_grad_(False)
        self.optimizer = build_optimizer(self.model, cfg, self.device)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.dtype == torch.float16)
        self.step = 0

        self.data_fingerprint = data_fingerprint(cfg)
        self.data_position = 0  # training micro-batch rows (pretraining) / micro-batches (sft) seen
        self._committed_position = 0  # data_position after the last finished optimizer step
        self._resumed = bool(resume)
        if resume:
            state = load_checkpoint(resume, map_location=self.device, restore_rng=False)
            if isinstance(state.get("model_config"), dict):
                saved_cfg = MozaikConfig.from_dict(state["model_config"])
                diffs = _architecture_diff(saved_cfg, self.model.cfg)
                if diffs:
                    detail = ", ".join(diffs)
                    raise ResumeError(
                        f"{resume} farklı bir model mimarisiyle eğitilmiş ({detail}); bu "
                        "yapılandırmayla devam edilemez. Sıfırdan başlamak için yeni bir "
                        "--checkpoint-dir verin ya da --no-resume kullanın (eski eğitim "
                        "previous-… klasörüne taşınır)."
                    )
            saved_weights = state.get("model") or {}
            expected_weights = self.model.state_dict()
            if set(saved_weights) != set(expected_weights) or any(
                saved_weights[k].shape != expected_weights[k].shape for k in expected_weights
            ):
                raise ResumeError(
                    f"{resume} eski/uyumsuz bir model mimarisiyle kaydedilmiş; güncel kodla "
                    "devam edilemez. Sıfırdan başlamak için yeni bir --checkpoint-dir verin ya da "
                    "--no-resume kullanın (eski eğitim previous-… klasörüne taşınır)."
                )
            previous = (state.get("extra") or {}).get("data_fingerprint")
            if previous and self.data_fingerprint and previous != self.data_fingerprint:
                raise ResumeError(
                    f"{resume} başka bir veriyle eğitilmiş bir modele ait; bu veriyle devam "
                    "edilemez. Sıfırdan başlamak için yeni bir checkpoint klasörü verin "
                    "(--checkpoint-dir) ya da --no-resume kullanın (eski eğitim previous-… "
                    "klasörüne taşınır)."
                )
            if previous is None and self.data_fingerprint and not cfg.trust_checkpoint:
                raise ResumeError(
                    f"{resume}: bu checkpoint'in hangi veriyle eğitildiği bilinmiyor (v0.8.8 öncesi). "
                    "Yeni bir --checkpoint-dir verin, --no-resume kullanın ya da bilerek devam etmek "
                    "için --trust-checkpoint ekleyin."
                )
            apply_checkpoint(state, self.model, self.optimizer, self.scaler)
            self.step = int(state["step"])
            self._log(f"devam: {resume} (adım {self.step})")
            position = (state.get("extra") or {}).get("data_position")
            if position is None:  # checkpoints before v0.8.10: assume settings did not change
                rows = cfg.micro_batch if cfg.stage != "sft" else 1
                position = self.step * cfg.grad_accum * rows
            self.data_position = self._committed_position = int(position)
            if previous is None and self.data_fingerprint:
                self._log(
                    "uyarı: --trust-checkpoint ile veri bilgisi olmayan checkpoint'ten devam ediliyor"
                )

        self.train_model = self.model
        if cfg.compile:
            self.train_model = torch.compile(self.train_model)
        if self.d.world > 1:
            from torch.nn.parallel import DistributedDataParallel

            ids = [self.d.local_rank] if self.device.type == "cuda" else None
            self.train_model = DistributedDataParallel(self.train_model, device_ids=ids)

        self.pretrain_stream = None
        self._cooldown_active = False
        if cfg.stage == "sft":
            from mozaik.data.sft import SftDataset

            self.sft = SftDataset.from_jsonl(
                Path(cfg.data) / "train.jsonl",
                cfg.seq_len,
                pack=cfg.pack_sft,
                layout=self.model.cfg.layout,
            )
            per_step = cfg.micro_batch * cfg.grad_accum * self.d.world
            self.total_steps = cfg.steps or max(1, math.ceil(len(self.sft) * cfg.epochs / per_step))
            self.batches = _sft_batches(cfg, self.d, self.sft, self.data_position)
        else:
            if cfg.steps is None:
                raise ValueError("base training needs --steps")
            self.total_steps = cfg.steps
            self.pretrain_stream = _make_pretrain_stream(cfg, self.d, self.data_position)
            self.batches = _pretrain_batches(cfg, self.d, stream=self.pretrain_stream)
            if self.data_position:
                self._log(f"veri akışı kaldığı yerden: ilk {self.data_position} dizi atlanıyor")
        self.validation = _validation_sets(cfg) if self.d.main else {}
        self.val_langs = validation_languages(cfg)
        self._maybe_enable_cooldown()
        self._log_file = self.out / "log.jsonl"
        self._samples_file = self.out / "samples.jsonl"
        if self.d.main:
            if self._resumed:
                for path in (self._log_file, self._samples_file):
                    trim_log(path, self.step)
            else:
                archived = archive_previous_run(self.out)
                if archived:
                    self._log(f"önceki eğitim taşındı: {archived}")

    # ---- utilities ----

    def _log(self, msg: str) -> None:
        if self.d.main and not self.cfg.quiet:
            tqdm.write(msg)

    def _report_validation(self, results: dict) -> float:
        """Log validation BPB per language and in total; returns the total."""
        summary = summarize_validation(results, self.val_langs)
        self._write_jsonl(
            self._log_file, {"step": self.step, "validation": results, "summary": summary}
        )
        order = {"tr": 0, "en": 1}
        langs = sorted((k for k in summary if k != "total"), key=lambda k: (order.get(k, 2), k))
        parts = [f"{k.upper()} {summary[k]:.3f}" for k in langs]
        parts.append(f"toplam {summary['total']:.3f}")
        self._log(f"doğrulama BPB (adım {self.step}): " + " · ".join(parts))
        return summary["total"]

    def _write_jsonl(self, path: Path, row: dict) -> None:
        if self.d.main:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _autocast(self):
        if self.dtype == torch.float32:
            return nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    def _cooldown_start(self) -> int:
        decay_steps = max(1, int(self.total_steps * self.cfg.decay_fraction))
        return max(self.cfg.warmup, self.total_steps - decay_steps)

    def _maybe_enable_cooldown(self) -> None:
        """Boost high-quality sources once WSD enters its decay phase (preserving 50/50 TR/EN)."""
        if (
            self._cooldown_active
            or self.pretrain_stream is None
            or self.cfg.cooldown_boost <= 1.0
            or self.step < self._cooldown_start()
        ):
            return
        from mozaik.data.sources import cooldown_weights

        base_w = {e.name: e.weight for e in self.pretrain_stream.entries}
        boosted = cooldown_weights(base_w, self.val_langs, boost=self.cfg.cooldown_boost)
        self.pretrain_stream.set_weights(boosted)
        self._cooldown_active = True
        self._log(
            f"soğuma karışımı etkin (adım {self.step}): kaliteli kaynaklar ×{self.cfg.cooldown_boost:g}"
        )

    def lr_at(self, step: int) -> float:
        c = self.cfg
        if c.stage == "sft":
            return cosine_lr(step, self.total_steps, c.lr, c.warmup)
        return wsd_lr(step, self.total_steps, c.lr, c.warmup, c.decay_fraction, c.min_lr_ratio)

    def _to_tensors(self, ids: np.ndarray, mask: np.ndarray | None):
        ids_t = torch.from_numpy(ids.astype(np.int64)).to(self.device, non_blocking=True)
        mask_t = None if mask is None else torch.from_numpy(mask).to(self.device, non_blocking=True)
        return ids_t, mask_t

    # ---- evaluation and samples ----

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Validation loss and bits per byte (BPB) per source."""
        from mozaik.eval.bpb import bpb_from_sequences, bpb_from_sft

        model = self.model
        model.eval()
        results = {}
        for name, data in self.validation.items():
            with self._autocast():
                if self.cfg.stage == "sft":
                    results[name] = bpb_from_sft(model, data, self.cfg.micro_batch, self.device)
                else:
                    results[name] = bpb_from_sequences(
                        model, data, self.cfg.micro_batch, self.device
                    )
        model.train()
        return results

    def samples(self) -> None:
        if not self.d.main:
            return
        self.model.eval()
        with self._autocast():
            outs = generate_samples(self.model, self.cfg.stage, self.cfg.sample_bytes)
        self.model.train()
        self._log(format_samples(outs, f"adım {self.step}"))
        for s in outs:
            self._write_jsonl(self._samples_file, {"step": self.step, **s})

    def save(self, final: bool = False) -> None:
        if not self.d.main:
            return
        cfg_dict = asdict(self.cfg)
        extra = {
            "data_fingerprint": self.data_fingerprint,
            "total_steps": self.total_steps,
            "data_position": self._committed_position,
        }
        path = save_checkpoint(
            self.out / f"step_{self.step:06d}.pt",
            self.model,
            self.optimizer,
            self.scaler,
            self.step,
            cfg_dict,
            extra,
        )
        save_checkpoint(
            self.out / "last.pt",
            self.model,
            self.optimizer,
            self.scaler,
            self.step,
            cfg_dict,
            extra,
        )
        prune_checkpoints(self.out, self.cfg.keep_checkpoints)
        if final:
            stem = f"{self.cfg.model}-{'chat' if self.cfg.stage == 'sft' else 'base'}"
            meta = {"step": self.step, "stage": self.cfg.stage}
            export_model(self.out / f"{stem}.pt", self.model, meta)
            self._log(f"model kaydedildi: {self.out / f'{stem}.pt'}")
            if self.cfg.export_safetensors:
                st_path = self.out / f"{stem}.safetensors"
                export_model(st_path, self.model, meta, dtype=torch.bfloat16)
                self._log(f"safetensors (bf16) kaydedildi: {st_path}")
        else:
            self._log(f"checkpoint: {path.name}")

    def _stop_requested(self, stop: KeyStop) -> bool:
        """True once ``q`` was pressed on the main process (shared with every rank)."""
        flag = stop.requested
        if self.d.world > 1:
            t = torch.tensor([1.0 if flag else 0.0], device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            flag = bool(t.item() > 0)
        return flag

    def _stop(self, reason: str, loss_value: float, history: list, results: dict) -> dict:
        """Save a checkpoint of the last finished step and return without the final export."""
        self._log(
            f"durduruluyor ({'q' if reason == 'q' else 'kesme'}), adım {self.step}: checkpoint kaydediliyor…"
        )
        if self.step > 0:
            self.save()
        self._log(f"durduruldu: {self.out / 'last.pt'} · aynı komutla kaldığı yerden devam eder")
        return {
            "step": self.step,
            "loss": loss_value,
            "history": history,
            "validation": results,
            "stopped": reason,
        }

    def _last_logged_loss(self) -> float:
        """Last training loss written to ``log.jsonl``, or ``0.0`` if none."""
        if not self._log_file.exists():
            return 0.0
        last = 0.0
        for line in self._log_file.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "loss" in row:
                last = float(row["loss"])
        return last

    # ---- main loop ----

    def train(self) -> dict:
        cfg = self.cfg
        if self.step >= self.total_steps:
            final_name = f"{cfg.model}-{'chat' if cfg.stage == 'sft' else 'base'}.pt"
            if not (self.out / final_name).exists():
                self.save(final=True)
            if self.d.world > 1:
                dist.barrier()
            return {
                "step": self.step,
                "loss": self._last_logged_loss(),
                "history": [],
                "validation": {},
                "stopped": None,
            }
        model = self.train_model
        model.train()
        bar = tqdm(
            total=self.total_steps,
            initial=self.step,
            desc="eğitim",
            unit="adım",
            disable=not self.d.main or cfg.quiet,
            dynamic_ncols=True,
        )
        last_ckpt = time.time()
        tokens_since = 0
        t0 = time.time()
        history: list[float] = []
        # Per-step losses and gradient norms of the current log window, still on the device.
        pending: list[torch.Tensor] = []
        pending_norms: list[torch.Tensor] = []
        lr = self.lr_at(self.step)
        loss_value = float("nan")
        postfix: dict[str, str] = {}
        val_bpb = None
        last_eval = -1
        results: dict = {}
        stop = KeyStop(enabled=self.d.main and self.d.local_rank == 0)
        stopped = None
        if stop.mode == "key":
            self._log("durdurmak için q: checkpoint kaydedilip çıkılır")
        elif stop.mode == "line":
            self._log("durdurmak için q yazıp Enter: checkpoint kaydedilip çıkılır")
        else:
            self._log("durdurmak için Ctrl+C (Colab'da ■): checkpoint kaydedilip çıkılır")
        ref_scale = float(max(cfg.seq_len * cfg.micro_batch * cfg.grad_accum, 1))
        weighted = cfg.grad_accum > 1 or self.d.world > 1
        use_mtp = self.model.cfg.mtp_depth > 0 and cfg.mtp_weight > 0.0

        def write_row() -> None:
            """Write the steps since the last row to ``log.jsonl`` and the progress bar.

            Called every ``log_every`` steps, at the last step and before every checkpoint (so
            a resumed run logs every step exactly once). One host synchronization per row.
            """
            nonlocal loss_value, postfix, tokens_since, t0
            if not pending:
                return
            losses, norms = torch.stack(
                [torch.stack(pending), torch.stack(pending_norms).double()]
            ).tolist()
            pending.clear()
            pending_norms.clear()
            history.extend(losses)
            stats = window_stats(losses, norms)
            loss_value = stats["loss"]
            postfix = {"kayıp": f"{loss_value:.3f}", "bpb": f"{stats['bpb']:.3f}"}
            if val_bpb is not None:
                postfix["val_bpb"] = f"{val_bpb:.3f}"
            postfix["lr"] = f"{lr:.1e}"
            bar.set_postfix(postfix, refresh=False)
            elapsed = max(time.time() - t0, 1e-9)
            row = {
                "step": self.step,
                "loss": stats["loss"],
                "bpb": stats["bpb"],
                "losses": stats["losses"],
                "lr": lr,
                "grad_norm": stats["grad_norm"],
                "grad_norm_max": stats["grad_norm_max"],
                "bytes_per_s": tokens_since * self.d.world / elapsed,
                "scale": self.scaler.get_scale() if self.scaler.is_enabled() else None,
            }
            self._write_jsonl(self._log_file, row)
            tokens_since, t0 = 0, time.time()

        try:
            while self.step < self.total_steps:
                self._maybe_enable_cooldown()
                lr = self.lr_at(self.step)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                # Sums stay on the device: no host synchronization inside the step.
                step_nll = torch.zeros((), device=self.device, dtype=torch.float64)
                step_targets = torch.zeros((), device=self.device, dtype=torch.float64)
                for micro in range(cfg.grad_accum):
                    ids, mask = next(self.batches)
                    self.data_position += ids.shape[0] if cfg.stage != "sft" else 1
                    ids_t, mask_t = self._to_tensors(ids, mask)
                    sync = micro == cfg.grad_accum - 1
                    ctx = model.no_sync() if self.d.world > 1 and not sync else nullcontext()
                    with ctx:
                        with self._autocast():
                            if use_mtp:
                                logits, mtp_logits = model(ids_t, return_mtp=True)
                            else:
                                logits, mtp_logits = model(ids_t), None
                        loss, ce_loss, n = training_loss(
                            logits,
                            ids_t,
                            mask_t,
                            z_loss_weight=cfg.z_loss_weight,
                            mtp_logits=mtp_logits,
                            mtp_weight=cfg.mtp_weight if use_mtp else 0.0,
                        )
                        if not weighted:
                            self.scaler.scale(loss).backward()
                        else:
                            self.scaler.scale(loss * (n / ref_scale)).backward()
                    step_nll += ce_loss.detach().double() * n.double()
                    step_targets += n.double()
                    tokens_since += ids.size
                self.scaler.unscale_(self.optimizer)
                if weighted:
                    # Rescale so the step's gradient is the mean over all its targets.
                    targets = step_targets
                    if self.d.world > 1:
                        targets = step_targets.clone()
                        dist.all_reduce(targets)  # SUM works on every backend (AVG: NCCL only)
                        targets = targets / self.d.world
                    corr = (ref_scale / targets.clamp(min=1.0)).float()
                    for p in self.model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(corr)
                grad_norm_t = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.step += 1
                self._committed_position = self.data_position  # data of finished steps only
                pending.append(step_nll / step_targets.clamp(min=1.0))
                pending_norms.append(grad_norm_t.detach())
                bar.update(1)

                minutes = (time.time() - last_ckpt) / 60
                save_due = bool(cfg.ckpt_every_steps and self.step % cfg.ckpt_every_steps == 0) or (
                    minutes >= cfg.ckpt_every_minutes
                )
                if self.step % cfg.log_every == 0 or self.step == self.total_steps or save_due:
                    write_row()
                pause_start = time.time()
                did_pause = False
                if cfg.sample_every and self.step % cfg.sample_every == 0:
                    self.samples()
                    did_pause = True
                if cfg.eval_every and self.step % cfg.eval_every == 0 and self.validation:
                    results = self.evaluate()
                    val_bpb = self._report_validation(results)
                    last_eval = self.step
                    bar.set_postfix({**postfix, "val_bpb": f"{val_bpb:.3f}"}, refresh=False)
                    did_pause = True
                if save_due:
                    self.save()
                    last_ckpt = time.time()
                    did_pause = True
                if did_pause:
                    t0 += time.time() - pause_start
                if self.step < self.total_steps and self._stop_requested(stop):
                    stopped = "q"
                    break
        except KeyboardInterrupt:
            stopped = "interrupt"
        finally:
            stop.close()
            bar.close()
        write_row()  # steps since the last row, before the stop checkpoint
        if stopped:
            return self._stop(stopped, loss_value, history, results)
        if cfg.sample_every and self.step % cfg.sample_every:
            self.samples()
        if self.validation and last_eval != self.step:
            results = self.evaluate()
            self._report_validation(results)
        self.save(final=True)
        if self.d.world > 1:
            dist.barrier()
        return {
            "step": self.step,
            "loss": loss_value,
            "history": history,
            "validation": results,
            "stopped": None,
        }


def train(cfg: TrainConfig) -> dict:
    trainer = Trainer(cfg)
    try:
        return trainer.train()
    finally:
        if trainer.d.world > 1 and dist.is_initialized():
            dist.destroy_process_group()
