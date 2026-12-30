"""Pretraining data loader: weighted source mixture, block-aligned packing.

Each document becomes ``<bos> bytes <eos>`` cut into blocks by the model's
:class:`~mozaik.tokenizer.layout.BlockLayout` (word-bounded blocks by default: a block closes
at the first whitespace once it holds 16 tokens, the rest of its 24-position slot is
``<pad>``; fixed 16-byte blocks as an option). Documents are concatenated into fixed-length
sequences; because documents and sequences are whole blocks, every cut falls on a block
boundary. The loader is numpy-only; the trainer converts batches to tensors.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mozaik.data.shards import ShardReader, list_shards
from mozaik.tokenizer.constants import PAD_ID
from mozaik.tokenizer.layout import DEFAULT_LAYOUT, BlockLayout


def document_ids(data: np.ndarray, layout: BlockLayout = DEFAULT_LAYOUT) -> np.ndarray:
    """``<bos> bytes <eos>`` cut into blocks, as ``uint16``."""
    return layout.document(data)


@dataclass
class MixtureEntry:
    name: str
    reader: ShardReader
    weight: float


def load_mixture(
    directory: str | Path, weights: dict[str, float] | None = None
) -> list[MixtureEntry]:
    """Open every shard in ``directory``.

    Weights come from ``weights`` if given, otherwise from ``report.json`` (``seen_bytes``)
    written by the data preparation step, otherwise from shard sizes.
    """
    directory = Path(directory)
    shards = list_shards(directory)
    if not shards:
        raise FileNotFoundError(f"no shards (*.idx) in {directory}")
    if weights is None:
        report = directory / "report.json"
        if report.exists():
            info = json.loads(report.read_text(encoding="utf-8")).get("sources", {})
            weights = {k: float(v.get("seen_bytes", v.get("bytes", 0))) for k, v in info.items()}
    entries = []
    for name, prefix in shards.items():
        reader = ShardReader(prefix)
        if len(reader) == 0:
            continue
        w = (weights or {}).get(name, float(reader.num_bytes))
        if w > 0:
            entries.append(MixtureEntry(name, reader, w))
    return entries


def measure_expansion(
    entries: list[MixtureEntry], layout: BlockLayout, max_bytes: int = 4_000_000
) -> float:
    """Positions per text byte under ``layout``, from the first documents of every source.

    1.0 plus document-end padding for fixed blocks; ~1.2 for word-bounded blocks (the pads at
    the end of each slot).
    """
    total_w = sum(e.weight for e in entries) or 1.0
    positions = text = 0.0
    for e in entries:
        used, pos = 0, 0
        for i in range(len(e.reader)):
            doc = e.reader[i]
            pos += layout.document_length(doc, len(doc))
            used += len(doc)
            if used >= max_bytes:
                break
        if used:
            share = e.weight / total_w
            positions += share * pos / used
            text += share
    return positions / text if text else 1.0


class PretrainStream:
    """Infinite stream of packed ``uint16`` sequences of length ``seq_len``.

    Args:
        entries: Sources with sampling weights.
        seq_len: Sequence length in positions (a multiple of the block size).
        seed: Base seed; combined with ``rank`` so every process sees different data.
        rank: Process rank for data parallel training.
        layout: Block layout of the model.
    """

    def __init__(
        self,
        entries: list[MixtureEntry],
        seq_len: int,
        seed: int = 0,
        rank: int = 0,
        layout: BlockLayout = DEFAULT_LAYOUT,
    ):
        if seq_len % layout.size:
            raise ValueError("seq_len must be a multiple of the block size")
        self.layout = layout
        self.entries = entries
        self.seq_len = seq_len
        self.rng = np.random.default_rng([seed, rank])
        w = np.asarray([e.weight for e in entries], dtype=np.float64)
        self.probs = w / w.sum()
        self._orders = [self.rng.permutation(len(e.reader)) for e in entries]
        self._positions = [0] * len(entries)
        self._buffer = np.zeros(0, dtype=np.uint16)
        self.docs_per_source = [0] * len(entries)

    def set_weights(self, weights: dict[str, float]) -> None:
        """Update source sampling probabilities in place (e.g. for WSD cooldown)."""
        w = np.asarray(
            [max(float(weights.get(e.name, e.weight)), 0.0) for e in self.entries], dtype=np.float64
        )
        if w.sum() <= 0:
            raise ValueError("cooldown weights must have a positive sum")
        self.probs = w / w.sum()

    def _next_index(self) -> tuple[int, int]:
        k = int(self.rng.choice(len(self.entries), p=self.probs))
        if self._positions[k] >= len(self._orders[k]):
            self._orders[k] = self.rng.permutation(len(self.entries[k].reader))
            self._positions[k] = 0
        i = int(self._orders[k][self._positions[k]])
        self._positions[k] += 1
        self.docs_per_source[k] += 1
        return k, i

    def _next_doc(self) -> np.ndarray:
        k, i = self._next_index()
        return self.entries[k].reader[i]

    def skip(self, n: int) -> None:
        """Advance by ``n`` sequences without building them (to resume training).

        Fixed blocks need only document lengths from the index; word-bounded blocks read each
        document to find its block ends (~40 MB/s). Afterwards the stream yields exactly what
        it would have yielded after ``n`` sequences.
        """
        remaining = n * self.seq_len
        while remaining > 0:
            if len(self._buffer):
                take = min(len(self._buffer), remaining)
                self._buffer = self._buffer[take:]
                remaining -= take
                continue
            k, i = self._next_index()
            reader = self.entries[k].reader
            num_bytes = int(reader.offsets[i + 1] - reader.offsets[i])
            data = reader[i] if self.layout.is_word else None
            length = self.layout.document_length(data, num_bytes)
            if length <= remaining:
                remaining -= length
            else:
                doc = data if data is not None else reader[i]
                self._buffer = document_ids(doc, self.layout)[remaining:]
                remaining = 0

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            while len(self._buffer) < self.seq_len:
                doc = document_ids(self._next_doc(), self.layout)
                self._buffer = np.concatenate([self._buffer, doc])
            out = self._buffer[: self.seq_len]
            self._buffer = self._buffer[self.seq_len :]
            yield out

    def batches(self, batch_size: int) -> Iterator[np.ndarray]:
        """Yield ``(batch_size, seq_len)`` arrays."""
        it = iter(self)
        while True:
            yield np.stack([next(it) for _ in range(batch_size)])


def validation_sequences(
    reader: ShardReader,
    seq_len: int,
    max_bytes: int | None = None,
    layout: BlockLayout = DEFAULT_LAYOUT,
) -> Iterator[np.ndarray]:
    """Deterministic packed sequences from one validation shard (last one is padded)."""
    buffer = np.zeros(0, dtype=np.uint16)
    used = 0
    for i in range(len(reader)):
        doc = reader[i]
        if max_bytes is not None and used >= max_bytes:
            break
        used += len(doc)
        buffer = np.concatenate([buffer, document_ids(doc, layout)])
        while len(buffer) >= seq_len:
            yield buffer[:seq_len]
            buffer = buffer[seq_len:]
    if len(buffer):
        out = np.full(seq_len, PAD_ID, dtype=np.uint16)
        out[: len(buffer)] = buffer
        yield out
