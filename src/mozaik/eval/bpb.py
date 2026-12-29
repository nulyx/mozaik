"""Bits per byte (BPB) on held-out text.

BPB = total cross-entropy (nats) over text bytes / (ln 2 x number of text bytes). Only
real bytes (ids < 256) are counted, so special tokens and padding do not change the
number and models with different tokenizers stay comparable.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mozaik.progress import tqdm
from mozaik.tokenizer.constants import NUM_BYTES


def _result(nats: float, n: int) -> dict:
    loss = nats / max(n, 1)
    return {"loss": loss, "bpb": loss / math.log(2), "bytes": int(n)}


@torch.no_grad()
def _accumulate(model, ids: np.ndarray, mask: np.ndarray, device) -> tuple[float, int]:
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)
    mask_t = torch.from_numpy(mask).to(device) & (ids_t < NUM_BYTES)
    logits = model(ids_t).float()
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids_t.reshape(-1), reduction="none")
    m = mask_t.reshape(-1)
    return float(nll[m].sum()), int(m.sum())


def bpb_from_sequences(model, sequences: np.ndarray, batch_size: int, device) -> dict:
    """``sequences``: (N, L) packed validation sequences."""
    nats, n = 0.0, 0
    for i in range(0, len(sequences), batch_size):
        chunk = sequences[i : i + batch_size]
        a, b = _accumulate(model, chunk, np.ones_like(chunk, dtype=bool), device)
        nats, n = nats + a, n + b
    return _result(nats, n)


def bpb_from_sft(model, dataset, batch_size: int, device, quiet: bool = True) -> dict:
    """BPB over assistant bytes of an :class:`~mozaik.data.sft.SftDataset`."""
    nats, n = 0.0, 0
    batches = dataset.batches(batch_size, shuffle=False)
    total = -(-len(dataset) // batch_size) if hasattr(dataset, "__len__") else None
    for ids, mask in tqdm(
        batches, total=total, desc="BPB", unit="batch", disable=quiet, leave=False
    ):
        a, b = _accumulate(model, ids, mask, device)
        nats, n = nats + a, n + b
    return _result(nats, n)


def evaluate_bpb(
    model,
    data_dir: str | Path,
    seq_len: int,
    max_bytes: int | None = 1_000_000,
    batch_size: int = 4,
    device="cpu",
    quiet: bool = False,
) -> dict:
    """BPB per validation source and per language.

    Reads ``<data_dir>/validation/*.idx``; languages come from ``<data_dir>/report.json``.
    """
    from mozaik.data.loader import validation_sequences
    from mozaik.data.shards import ShardReader, list_shards

    data_dir = Path(data_dir)
    langs = {}
    report = data_dir / "report.json"
    if report.exists():
        langs = {
            k: v.get("lang")
            for k, v in json.loads(report.read_text(encoding="utf-8")).get("sources", {}).items()
        }
    model.eval()
    per_source, per_lang = {}, {}
    shards = list_shards(data_dir / "validation")
    bar = tqdm(total=len(shards), desc="BPB", unit="kaynak", disable=quiet)
    for name, prefix in shards.items():
        bar.set_postfix_str(name)
        reader = ShardReader(prefix)
        if not len(reader):
            bar.update(1)
            continue
        seq_list = list(validation_sequences(reader, seq_len, max_bytes))
        if not seq_list:
            bar.update(1)
            continue
        seqs = np.stack(seq_list)
        nats, n = 0.0, 0
        steps = range(0, len(seqs), batch_size)
        for i in tqdm(steps, desc=name, unit="batch", leave=False, disable=quiet):
            chunk = seqs[i : i + batch_size]
            a, b = _accumulate(model, chunk, np.ones_like(chunk, dtype=bool), device)
            nats, n = nats + a, n + b
        per_source[name] = _result(nats, n)
        lang = langs.get(name, "?")
        agg = per_lang.setdefault(lang, [0.0, 0])
        agg[0] += nats
        agg[1] += n
        bar.update(1)
    bar.close()
    total_nats = sum(v[0] for v in per_lang.values())
    total_n = sum(v[1] for v in per_lang.values())
    return {
        "sources": per_source,
        "languages": {k: _result(*v) for k, v in per_lang.items()},
        "total": _result(total_nats, total_n),
    }
