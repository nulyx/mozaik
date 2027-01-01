"""Values a run config may leave as ``"auto"``: batch size and step count."""

from __future__ import annotations

from pathlib import Path

import torch

from mozaik.tokenizer.layout import DEFAULT_LAYOUT, BlockLayout

# ~16 thousand blocks per GPU and optimizer step, on T4 and L4 alike: 16 sequences of 1,024
# blocks. With fixed 16-byte blocks that is 256 KB; with word-bounded blocks (~20 text bytes in
# a 24-position slot) ~330 KB of text.
BLOCKS_PER_STEP = 16_384
# Positions per text byte of word-bounded blocks when no shard is at hand to measure it
# (repository text and simulations: ~20 bytes in a 24-position slot).
WORD_EXPANSION_ESTIMATE = 1.2


def auto_batch(
    device: str | torch.device = "auto", seq_len: int = 24_576, block_size: int = 24
) -> tuple[int, int]:
    """(micro_batch, grad_accum) that keep ~16k blocks per step: L4/A100 8 x 2, T4 4 x 4, CPU 2."""
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        micro = 8 if major >= 8 else 4
    else:
        micro = 2
    blocks = max(1, seq_len // block_size)
    micro = max(1, min(micro, BLOCKS_PER_STEP // blocks))
    return micro, max(1, BLOCKS_PER_STEP // (blocks * micro))


def expansion(data_dir: str | Path, layout: BlockLayout = DEFAULT_LAYOUT) -> float:
    """Positions per text byte under ``layout``: 1.0 for fixed blocks; measured on the training
    shards for word-bounded blocks (an estimate when there are none)."""
    if not layout.is_word:
        return 1.0
    try:
        from mozaik.data.loader import load_mixture, measure_expansion

        return measure_expansion(load_mixture(data_dir), layout)
    except (FileNotFoundError, ValueError, OSError):
        return WORD_EXPANSION_ESTIMATE


def steps_from_report(
    data_dir: str | Path,
    seq_len: int,
    micro_batch: int,
    grad_accum: int,
    world_size: int = 1,
    expansion: float = 1.0,
) -> int:
    """Optimizer steps that cover the bytes the mixture plans to show (``seen_bytes``).

    ``expansion``: positions per text byte (word-bounded blocks add pads; :func:`expansion`).
    """
    from mozaik.data.integrity import manifest

    sources = manifest(Path(data_dir))
    if sources is None:
        raise FileNotFoundError(Path(data_dir) / "report.json")
    seen = sum(s.get("seen_bytes", 0) for s in sources.values())
    per_step = seq_len * micro_batch * grad_accum * world_size
    return max(1, int(seen * expansion // per_step))


def resolve_auto(
    cfg, device: torch.device, world_size: int = 1, layout: BlockLayout = DEFAULT_LAYOUT
):
    """Replace ``"auto"`` in ``micro_batch``, ``grad_accum`` and ``steps`` (in place)."""
    if cfg.micro_batch == "auto":
        cfg.micro_batch = auto_batch(device, cfg.seq_len, layout.size)[0]
    if cfg.grad_accum == "auto":
        blocks = max(1, cfg.seq_len // layout.size)
        cfg.grad_accum = max(1, BLOCKS_PER_STEP // (blocks * cfg.micro_batch))
        if cfg.target_global_sequences:
            cfg.grad_accum = max(
                1, round(cfg.target_global_sequences / (cfg.micro_batch * world_size))
            )
    if cfg.steps == "auto":
        if cfg.stage == "sft":
            cfg.steps = None  # derived from epochs
        else:
            cfg.steps = steps_from_report(
                cfg.data,
                cfg.seq_len,
                cfg.micro_batch,
                cfg.grad_accum,
                world_size,
                expansion(cfg.data, layout),
            )
    return cfg


def calibrate(cfg, model, device, dtype):
    """Probe full forward, backward and optimizer with zero LR and isolated state."""
    from mozaik.model.model import training_loss
    from mozaik.tokenizer.constants import BOS_ID
    from mozaik.train.trainer import build_optimizer

    if device.type != "cuda":
        return 1
    if not 0 < cfg.target_vram_usage < 1:
        raise ValueError("target_vram_usage must be in (0, 1)")
    limit = torch.cuda.get_device_properties(device).total_memory * cfg.target_vram_usage
    best = 0

    def probe(n):
        opt = build_optimizer(model, cfg, device)
        for group in opt.param_groups:
            group["lr"] = 0.0
        ids = torch.randint(0, 256, (n, cfg.seq_len), device=device)
        ids[:, :: model.cfg.block_size * 4] = BOS_ID
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            logits, mtp = model(ids, return_mtp=True)
        loss, _, _ = training_loss(
            logits, ids, z_loss_weight=cfg.z_loss_weight, mtp_logits=mtp, mtp_weight=cfg.mtp_weight
        )
        loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)):
            raise FloatingPointError("Non-finite calibration gradients")
        opt.step()
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_allocated(device)

    with torch.random.fork_rng(
        devices=[device.index if device.index is not None else torch.cuda.current_device()]
    ):
        for n in (1, 2, 4, 8, 16, 32):
            torch.cuda.reset_peak_memory_stats(device)
            try:
                if probe(n) > limit:
                    break
                best = n
            except torch.cuda.OutOfMemoryError:
                break
            finally:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
    if not best:
        raise RuntimeError("No micro batch fits the VRAM target")
    return best
