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

from mozaik.data.integrity import digest, manifest, verify
from mozaik.model.config import PRESETS, MozaikConfig
from mozaik.model.model import MozaikModel, training_loss
from mozaik.progress import tqdm
from mozaik.train.autoconf import resolve_auto
from mozaik.train.checkpoint import (
    CheckpointWriter,
    apply_checkpoint,
    export_model,
    latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from mozaik.train.optim import build_muon_adamw
from mozaik.train.runtime import Profile, batches_for_step, ema_weights, start_inputs, update_ema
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
    target_global_sequences: int = 0
    target_assistant_bytes: int = 0
    schedule_by_bytes: bool = False
    warmup_bytes: int = 0
    target_vram_usage: float = 0.85
    prefetch_batches: int = 0
    async_checkpoint: bool = False
    checkpoint_unit: bool = False
    checkpoint_global_every: int = 0
    variable_attention: bool = False
    progressive_context: bool = False
    profile: bool = False
    ema_decay: float = 0.0
    spike_factor: float = 0.0
    max_consecutive_skips: int = 3
    muon_batch: int = 4
    lr_candidates: list[float] = field(default_factory=list)
    lr_trial_steps: int = 100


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
    if not dist.is_initialized():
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
        opt = build_muon_adamw(
            model,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            beta1=0.9,
            beta2=cfg.beta2,
        )
        opt.batch_matrices = cfg.muon_batch
        return opt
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
        load_mixture(cfg.data),
        cfg.seq_len,
        seed=cfg.seed,
        rank=d.rank,
        layout=layout,
        world_size=d.world,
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
    local = len(range(d.rank, len(dataset), d.world))
    epoch, skip_batches = divmod(skip_batches, max(1, math.ceil(local / cfg.micro_batch)))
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
    """Bind resume to the active data, packing, layout and sampling policy."""
    import hashlib

    root = Path(cfg.data)
    report = root / "report.json"
    data = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
    sources = manifest(root) or {}
    hashes = {}
    if cfg.stage == "sft":
        hashes.update(data.get("hashes", {}))
        files = (
            root / f"{split}.{ext}"
            for split in ("train", "validation")
            for ext in ("jsonl", "ids", "mask", "offsets")
        )
    else:
        for source in sources.values():
            hashes.update(source.get("hashes", {}))
        files = (
            index.with_suffix(suffix)
            for folder in (root, root / "validation")
            for index in folder.glob("*.idx")
            if not report.exists() or index.stem in sources
            for suffix in (".idx", ".bin", ".blocks", ".bidx")
        )
    verify(root, hashes)
    # Hash unlisted files once, including caches and validation shards from older datasets.
    for file in files:
        name = str(file.relative_to(root))
        if name not in hashes and file.is_file():
            hashes[name] = digest(file)
    key = dict(
        data=data,
        hashes=hashes,
        seed=cfg.seed,
        packing=cfg.pack_sft,
        stage=cfg.stage,
        length=cfg.seq_len,
        progressive=cfg.progressive_context,
        sft_batch=cfg.micro_batch if cfg.stage == "sft" else None,
    )
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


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


RUN_FILES = ("last.pt", "latest.json", "log.jsonl", "samples.jsonl", "curves.png")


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


def _validation_sets(cfg: TrainConfig, d):
    """Per-source validation sequences (base) or the SFT validation set."""
    data = Path(cfg.data)
    layout = build_model_config(cfg).layout
    if cfg.stage == "sft":
        from mozaik.data.sft import SftDataset

        path = data / "validation.jsonl"
        if not path.exists():
            return {}
        val = SftDataset.from_jsonl(path, cfg.seq_len, layout=layout)
        if not len(val):
            return {}
        if d.world > 1:
            val.items = [val.items[i] for i in range(d.rank, len(val), d.world)]
        return {"sft": val}
    from mozaik.data.loader import validation_sequences
    from mozaik.data.shards import ShardReader, list_shards

    sets = {}
    active = manifest(data)
    for name, prefix in list_shards(data / "validation").items():
        if active is not None and name not in active:
            continue
        reader = ShardReader(prefix)
        if len(reader):
            seq_list = list(validation_sequences(reader, cfg.seq_len, cfg.eval_bytes, layout))
            if seq_list:
                sets[name] = np.stack(seq_list)[d.rank :: d.world].copy()
    return sets


# ---- trainer -------------------------------------------------------------------------------


class Trainer:
    def __init__(self, cfg: TrainConfig) -> None:
        from dataclasses import replace

        cfg = self.cfg = replace(cfg)
        self.d = setup_distributed()
        self.device = resolve_device(cfg.device, self.d)
        self.dtype = resolve_dtype(cfg.precision, self.device)
        self.out = Path(cfg.out)
        if self.d.main:
            self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed + self.d.rank)

        base_model_cfg = build_model_config(cfg)
        if (
            not 0 <= cfg.ema_decay < 1
            or min(cfg.prefetch_batches, cfg.checkpoint_global_every, cfg.spike_factor) < 0
            or min(cfg.muon_batch, cfg.max_consecutive_skips, cfg.seq_len, cfg.log_every) <= 0
        ):
            raise ValueError("Invalid training limits")
        if (
            min(cfg.target_global_sequences, cfg.target_assistant_bytes, cfg.warmup_bytes) < 0
            or cfg.lr <= 0
            or cfg.grad_clip <= 0
        ):
            raise ValueError("Invalid training budget")
        if cfg.variable_attention and cfg.compile:
            raise ValueError("Variable document segments require eager execution")
        auto_steps = cfg.steps == "auto"
        model_cfg = build_model_config(
            cfg,
            max_seq_len=max(base_model_cfg.max_seq_len, cfg.seq_len, base_model_cfg.block_size),
            gradient_checkpointing=cfg.gradient_checkpointing,
        )
        self.model = MozaikModel(model_cfg).to(self.device)
        self.model.encoder.unit_stack.gradient_checkpointing = cfg.checkpoint_unit
        self.model.decoder.unit_stack.gradient_checkpointing = cfg.checkpoint_unit
        self.model.global_model.checkpoint_every = cfg.checkpoint_global_every
        if cfg.micro_batch == "benchmark":
            from mozaik.train.autoconf import calibrate

            batch = torch.tensor(
                calibrate(cfg, self.model, self.device, self.dtype), device=self.device
            )
            if self.d.world > 1:
                dist.all_reduce(batch, op=dist.ReduceOp.MIN)
            cfg.micro_batch = int(batch)
        resolve_auto(cfg, self.device, self.d.world, model_cfg.layout)
        if min(cfg.micro_batch, cfg.grad_accum) <= 0:
            raise ValueError("Invalid batch size")
        resume = latest_checkpoint(self.out) if cfg.resume == "auto" else cfg.resume
        if cfg.init and not resume:
            load_checkpoint(cfg.init, self.model, map_location="cpu", restore_rng=False)
        if self.model.cfg.mtp_depth > 0 and cfg.mtp_weight <= 0.0:
            for p in self.model.mtp.parameters():
                p.requires_grad_(False)
        if self.d.main:
            from mozaik.data.integrity import check_space

            # Reserve room for a full training snapshot and final exports.
            parameter_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
            check_space(
                self.out,
                int(parameter_bytes * (4 + bool(cfg.ema_decay) + 0.5 * cfg.export_safetensors)),
            )
        self.optimizer = build_optimizer(self.model, cfg, self.device)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.dtype == torch.float16)
        self.step = 0

        self.profile = Profile(self.device, cfg.profile)
        self.writer = CheckpointWriter(cfg.async_checkpoint and self.d.main)
        self.ema = {}
        self.seen_bytes = self.attempts = self.skipped = 0
        self.norm_ema = None
        self._sampler = None
        self.byte_budget = 0
        self.data_fingerprint = data_fingerprint(cfg) if self.d.main else None
        if self.d.world > 1:
            shared = [self.data_fingerprint]
            dist.broadcast_object_list(shared, src=0)
            self.data_fingerprint = shared[0]
        self.data_position = 0  # training micro-batch rows (pretraining) / micro-batches (sft) seen
        self._committed_position = 0  # data_position after the last finished optimizer step
        self._resumed = bool(resume)
        self._cooldown_active = False
        if resume:
            state = load_checkpoint(resume, map_location="cpu", restore_rng=False)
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
            extra = state.get("extra") or {}
            if cfg.lr_candidates:
                cfg.lr = state.get("train_config", {}).get("lr", cfg.lr)
            if extra.get("world", self.d.world) != self.d.world:
                raise ResumeError("GPU count changed; start a new run with --init")
            if extra.get("samplers"):
                self._sampler = extra["samplers"][self.d.rank]
            self.ema = (
                {k: v.to(self.device) for k, v in extra.get("ema", {}).items()}
                if cfg.ema_decay
                else {}
            )
            self.seen_bytes = extra.get("seen_bytes", 0)
            self.attempts = extra.get("attempts", state["step"])
            self.skipped = extra.get("skipped", 0)
            self._cooldown_active = extra.get("cooldown_active", False)
            self.norm_ema = extra.get("norm_ema")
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
            self.train_model = torch.compile(
                self.train_model, dynamic=cfg.stage == "sft" or cfg.progressive_context
            )
        if self.d.world > 1:
            from torch.nn.parallel import DistributedDataParallel

            ids = [self.d.local_rank] if self.device.type == "cuda" else None
            self.train_model = DistributedDataParallel(self.train_model, device_ids=ids)

        if cfg.ema_decay and not self.ema:
            self.ema = {k: v.detach().clone() for k, v in self.model.named_parameters()}
        self.pretrain_stream = None
        if cfg.stage == "sft":
            from mozaik.data.sft import SftDataset

            self.sft = SftDataset.from_jsonl(
                Path(cfg.data) / "train.jsonl",
                cfg.seq_len,
                pack=cfg.pack_sft,
                layout=self.model.cfg.layout,
            )
            if len(self.sft) < self.d.world:
                raise ValueError("SFT dataset needs one packed item per rank")
            if cfg.target_assistant_bytes:
                from mozaik.tokenizer.constants import NUM_BYTES

                total = sum(int(((ids < NUM_BYTES) & mask).sum()) for ids, mask in self.sft.items)
                avg = total / max(1, len(self.sft))
                cfg.grad_accum = max(
                    1,
                    round(
                        cfg.target_assistant_bytes / max(1, avg * cfg.micro_batch * self.d.world)
                    ),
                )
                self.byte_budget = total * cfg.epochs if cfg.steps is None else 0
            per_step = cfg.micro_batch * cfg.grad_accum * self.d.world
            self.total_steps = cfg.steps or max(1, math.ceil(len(self.sft) * cfg.epochs / per_step))
            self.batches = _sft_batches(cfg, self.d, self.sft, self.data_position)
        else:
            if cfg.steps is None:
                raise ValueError("base training needs --steps")
            self.total_steps = cfg.steps
            self.pretrain_stream = _make_pretrain_stream(
                cfg, self.d, 0 if self._sampler else self.data_position
            )
            if self._sampler:
                self.pretrain_stream.load_state_dict(self._sampler)
            self._sampler = self.pretrain_stream.state_dict()
            if auto_steps and cfg.schedule_by_bytes:
                self.byte_budget = sum(
                    e.get("seen_bytes", 0) for e in (manifest(Path(cfg.data)) or {}).values()
                )
            self.batches = _pretrain_batches(cfg, self.d, stream=self.pretrain_stream)

        self.validation = _validation_sets(cfg, self.d)
        self.byte_warmup = cfg.warmup_bytes or int(
            self.byte_budget * min(0.2, cfg.warmup / max(1, self.total_steps))
        )
        self.trial = False
        self.last_training_row = {}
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
        averages = {}
        if self.pretrain_stream:
            weighted = [
                (e.weight, results[e.name]["bpb"])
                for e in self.pretrain_stream.entries
                if e.name in results
            ]
            if weighted:
                averages["mixture"] = sum(w * b for w, b in weighted) / sum(w for w, b in weighted)
                averages["balanced"] = sum(b for _, b in weighted) / len(weighted)
        self._write_jsonl(
            self._log_file,
            {
                "step": self.step,
                "validation": results,
                "summary": summary,
                "validation_bpb": averages,
            },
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
            or (
                self.seen_bytes < self.byte_budget * (1 - self.cfg.decay_fraction)
                if self.byte_budget
                else self.step < self._cooldown_start()
            )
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
        if self.byte_budget:
            pos = (
                self.seen_bytes + max(1, self.byte_budget // max(1, self.total_steps)) - 1
                if not self.seen_bytes
                else self.seen_bytes
            )
            if c.stage == "sft":
                return cosine_lr(pos, self.byte_budget, c.lr, self.byte_warmup)
            return wsd_lr(
                pos, self.byte_budget, c.lr, self.byte_warmup, c.decay_fraction, c.min_lr_ratio
            )
        if c.stage == "sft":
            return cosine_lr(step, self.total_steps, c.lr, c.warmup)
        return wsd_lr(step, self.total_steps, c.lr, c.warmup, c.decay_fraction, c.min_lr_ratio)

    def _to_tensors(self, ids: np.ndarray, mask: np.ndarray | None):
        def send(array):
            tensor = torch.from_numpy(array)
            if self.device.type == "cuda" and self.cfg.prefetch_batches:
                tensor = tensor.pin_memory()
            return tensor.to(self.device, non_blocking=True)

        ids_t = send(ids.astype(np.int64))
        mask_t = None if mask is None else send(mask)
        return ids_t, mask_t

    # ---- evaluation and samples ----

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Validation loss and bits per byte (BPB) per source."""
        from mozaik.eval.bpb import bpb_from_sequences, bpb_from_sft

        with ema_weights(self.ema, self.model):
            return self._evaluate(bpb_from_sequences, bpb_from_sft)

    def _evaluate(self, bpb_from_sequences, bpb_from_sft):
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
        if self.d.world > 1 and results:
            totals = torch.tensor(
                [[r["loss"] * r["bytes"], r["bytes"]] for r in results.values()],
                device=self.device,
                dtype=torch.float64,
            )
            dist.all_reduce(totals)
            for r, (s, n) in zip(results.values(), totals.tolist(), strict=True):
                loss = s / max(1, n)
                r.update(loss=loss, bpb=loss / LN2, bytes=int(n))
        model.train()
        return results

    def samples(self) -> None:
        if not self.d.main:
            return
        self.model.eval()
        with ema_weights(self.ema, self.model), self._autocast():
            outs = generate_samples(self.model, self.cfg.stage, self.cfg.sample_bytes)
        self.model.train()
        self._log(format_samples(outs, f"adım {self.step}"))
        for s in outs:
            self._write_jsonl(self._samples_file, {"step": self.step, **s})

    def save(self, final: bool = False) -> None:
        samplers = [self._sampler]
        if self.pretrain_stream and self.d.world > 1:
            samplers = [None] * self.d.world
            dist.all_gather_object(samplers, self._sampler)
        if not self.d.main:
            return
        extra = dict(
            data_fingerprint=self.data_fingerprint,
            total_steps=self.total_steps,
            data_position=self._committed_position,
            world=self.d.world,
            samplers=samplers if self.pretrain_stream else None,
            cooldown_active=self._cooldown_active,
            attempts=self.attempts,
            skipped=self.skipped,
            seen_bytes=self.seen_bytes,
            ema=self.ema,
            norm_ema=self.norm_ema,
        )
        path = save_checkpoint(
            self.out / f"step_{self.step:06d}.pt",
            self.model,
            self.optimizer,
            self.scaler,
            self.step,
            asdict(self.cfg),
            extra,
            writer=self.writer,
            keep=self.cfg.keep_checkpoints,
        )
        if final:
            self.writer.wait()
            with ema_weights(self.ema, self.model):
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
        if self.step > 0 and not self.trial:
            self.save()
        self._log(f"durduruldu: {self.out} · aynı komutla kaldığı yerden devam eder")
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

    def _finished(self):
        return (
            self.seen_bytes >= self.byte_budget
            if self.byte_budget
            else self.step >= self.total_steps
        )

    def _update(self, model, lr):
        """One attempt. Only finite, globally accepted gradients may mutate parameters."""
        cfg = self.cfg
        self.attempts += 1
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        stream = self.pretrain_stream
        accum = cfg.grad_accum
        length = cfg.seq_len
        if stream and cfg.progressive_context:
            fraction = (
                self.seen_bytes / self.byte_budget
                if self.byte_budget
                else self.step / self.total_steps
            )
            factor = 4 if fraction < 0.3 else 2 if fraction < 0.6 else 1
            length = (
                max(1, length // self.model.cfg.block_size // factor) * self.model.cfg.block_size
            )
            stream.seq_len = length
            accum = max(1, round(accum * cfg.seq_len / length))
        ref = length * cfg.micro_batch * accum
        totals = torch.zeros(5, device=self.device, dtype=torch.float64)
        counts = np.zeros(7, dtype=np.int64)
        before = stream.bytes_per_source.copy() if stream else []
        use_mtp = self.model.cfg.mtp_depth > 0 and cfg.mtp_weight > 0
        for i, (ids, mask, packed, segments, counters) in enumerate(batches_for_step(self, accum)):
            self.data_position += 1 if cfg.stage == "sft" else ids.shape[0]
            counts[:5] += counters
            ctx = model.no_sync() if self.d.world > 1 and i + 1 < accum else nullcontext()
            with ctx:
                with self.profile.phase("forward"):
                    with self._autocast():
                        out = model(ids, return_mtp=use_mtp, packed=packed, segments=segments)
                        logits, mtp = out if use_mtp else (out, None)
                    loss, ce, n, byte_nll, real = training_loss(
                        logits,
                        ids,
                        mask,
                        z_loss_weight=cfg.z_loss_weight,
                        mtp_logits=mtp,
                        mtp_weight=cfg.mtp_weight,
                        return_byte_stats=True,
                    )
                with self.profile.phase("backward"):
                    self.scaler.scale(loss * (n / ref)).backward()
                totals += torch.stack((ce.detach() * n, n, byte_nll, real, loss.detach())).double()
                del loss, ce, logits, out, mtp
        if stream:
            for e, old, new in zip(stream.entries, before, stream.bytes_per_source, strict=True):
                if e.lang in ("tr", "en"):
                    counts[5 if e.lang == "tr" else 6] += new - old
        metrics = torch.cat(
            (totals, torch.as_tensor(counts, device=self.device, dtype=torch.float64))
        )
        if self.d.world > 1:
            dist.all_reduce(metrics)
        self.scaler.unscale_(self.optimizer)
        correction = (ref * self.d.world / metrics[1].clamp(min=1)).float()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        torch._foreach_mul_(grads, correction)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        # DDP has already averaged gradients. Synchronize the decision even on asymmetric faults.
        failed = (
            ~torch.isfinite(metrics).all()
            | ~torch.isfinite(norm)
            | (metrics[1] <= 0)
            | (metrics[3] <= 0)
        )
        if cfg.spike_factor and self.norm_ema and self.step >= 10:
            failed |= norm > cfg.spike_factor * self.norm_ema
        if self.d.world > 1:
            flag = failed.int()
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            failed = flag.bool()
        values = torch.cat([metrics, norm.reshape(1), failed.reshape(1)]).tolist()
        if values[-1]:
            self.skipped += 1
            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler.is_enabled():
                self.scaler.update(new_scale=self.scaler.get_scale() * 0.5)
            self._write_jsonl(
                self._log_file,
                dict(
                    step=self.step,
                    skipped_attempt=self.attempts,
                    reason="nonfinite, empty targets or gradient spike",
                ),
            )
            return None
        with self.profile.phase("optimizer"):
            self.scaler.step(self.optimizer)
            self.scaler.update()
            update_ema(self.ema, self.model, cfg.ema_decay)
        self.gradient_bytes = sum(g.numel() * g.element_size() for g in grads)
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        self._committed_position = self.data_position
        if stream:
            self._sampler = stream.state_dict()
        self.seen_bytes += int(values[3])
        self.norm_ema = (
            values[-2] if self.norm_ema is None else 0.95 * self.norm_ema + 0.05 * values[-2]
        )
        return values

    def train(self) -> dict:
        try:
            return self._run()
        finally:
            self.writer.close()

    def _run(self):
        cfg = self.cfg
        if self._finished():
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
            total=self.byte_budget or self.total_steps,
            initial=self.seen_bytes if self.byte_budget else self.step,
            desc="eğitim",
            unit="B" if self.byte_budget else "adım",
            unit_scale=bool(self.byte_budget),
            disable=not self.d.main or cfg.quiet,
            dynamic_ncols=True,
        )
        last_ckpt = t0 = time.monotonic()
        history = []
        window = []
        loss_value = float("nan")
        lr = 0.0
        results = {}
        last_eval = -1
        val_bpb = None
        stop = KeyStop(enabled=self.d.main)
        stopped = None
        consecutive = 0
        self._log("durdurmak için q veya Ctrl+C: checkpoint kaydedilip çıkılır")
        start_inputs(self)

        def write_row():
            nonlocal t0, loss_value
            if not window:
                return
            elapsed = max(1e-9, time.monotonic() - t0)
            values = np.asarray(window)
            window.clear()
            losses = (values[:, 0] / values[:, 1]).tolist()
            history.extend(losses)
            stats = window_stats(losses, values[:, -2].tolist())
            loss_value = stats["loss"]
            sums = values.sum(axis=0)
            _, targets, nll, n, _, positions, text, pads, conversations, _, tr, en = sums[:12]
            # Keep the original training objective separate from byte-only validation.
            row = dict(
                **stats,
                step=self.step,
                lr=lr,
                bytes_per_s=text / elapsed,
                positions_per_s=positions / elapsed,
                targets_per_s=targets / elapsed,
                text_bytes_per_s=text / elapsed,
                padding_ratio=pads / positions,
                text_bpb=nll / n / LN2,
                text_losses=(values[:, 2] / values[:, 3]).tolist(),
                seen_bytes=self.seen_bytes,
                assistant_bytes=int(n) if cfg.stage == "sft" else 0,
                conversations=int(conversations),
                tr_bytes=int(tr),
                en_bytes=int(en),
                tr_share=tr / (tr + en) if tr + en else None,
                clip_ratio=float((values[:, -2] > cfg.grad_clip).mean()),
                norm_ema=self.norm_ema,
                skipped_updates=self.skipped,
                attempts=self.attempts,
                scale=self.scaler.get_scale() if self.scaler.is_enabled() else None,
            )
            self.last_training_row = row
            row["profile"] = self.profile.report(self.model, self.optimizer)
            row["profile"]["gradient_bytes"] = self.gradient_bytes
            self._write_jsonl(self._log_file, row)
            postfix = {
                "kayıp": f"{loss_value:.3f}",
                "bpb": f"{row['text_bpb']:.3f}",
                "lr": f"{lr:.1e}",
            }
            if val_bpb is not None:
                postfix["val_bpb"] = f"{val_bpb:.3f}"
            if tr + en:
                postfix["TR"] = f"{row['tr_share']:.1%}"
            bar.set_postfix(postfix, refresh=False)
            t0 = time.monotonic()

        try:
            while not self._finished():
                self._maybe_enable_cooldown()
                lr = self.lr_at(self.step)
                values = self._update(model, lr)
                if values is None:
                    consecutive += 1
                    if consecutive >= cfg.max_consecutive_skips:
                        write_row()
                        if self.step and not self.trial:
                            self.save()
                        raise FloatingPointError("Too many rejected updates; training stopped")
                    continue
                consecutive = 0
                window.append(values)
                bar.update(int(values[3]) if self.byte_budget else 1)
                minutes = (time.monotonic() - last_ckpt) / 60
                save_due = bool(cfg.ckpt_every_steps and self.step % cfg.ckpt_every_steps == 0) or (
                    cfg.ckpt_every_minutes > 0 and minutes >= cfg.ckpt_every_minutes
                )
                if self.d.world > 1:
                    flag = torch.tensor(int(save_due), device=self.device)
                    dist.broadcast(flag, 0)
                    save_due = bool(flag)
                if self.step % cfg.log_every == 0 or self._finished() or save_due:
                    write_row()
                pause = time.monotonic()
                if cfg.sample_every and self.step % cfg.sample_every == 0:
                    self.samples()
                if cfg.eval_every and self.step % cfg.eval_every == 0 and self.validation:
                    results = self.evaluate()
                    val_bpb = self._report_validation(results)
                    last_eval = self.step
                if save_due and not self._finished():
                    with self.profile.phase("checkpoint"):
                        self.save()
                    last_ckpt = time.monotonic()
                t0 += time.monotonic() - pause
                if not self._finished() and self._stop_requested(stop):
                    stopped = "q"
                    break
        except KeyboardInterrupt:
            stopped = "interrupt"
        finally:
            if self.worker:
                self.worker.shutdown(wait=True, cancel_futures=True)
            stop.close()
            bar.close()
        write_row()
        if stopped:
            return self._stop(stopped, loss_value, history, results)
        if cfg.sample_every and self.step % cfg.sample_every:
            self.samples()
        if self.validation and last_eval != self.step:
            results = self.evaluate()
            self._report_validation(results)
        if not self.trial:
            self.save(final=True)
        if self.d.world > 1:
            dist.barrier()
        return dict(
            step=self.step, loss=loss_value, history=history, validation=results, stopped=None
        )


def train(cfg: TrainConfig) -> dict:
    from mozaik.train.search import select_lr

    select_lr(cfg)
    trainer = Trainer(cfg)
    try:
        return trainer.train()
    finally:
        if trainer.d.world > 1 and dist.is_initialized():
            dist.destroy_process_group()
