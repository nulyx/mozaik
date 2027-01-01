"""Pretraining data loader: weighted source mixture, block-aligned packing.

Each document becomes ``<bos> bytes <eos>`` cut into blocks by the model's
:class:`~mozaik.tokenizer.layout.BlockLayout` (word-bounded blocks by default: a block closes
at the first whitespace once it holds 16 tokens, the rest of its 24-position slot is
``<pad>``; fixed 16-byte blocks as an option). Documents are concatenated into fixed-length
sequences; because documents and sequences are whole blocks, every cut falls on a block
boundary. The loader is numpy-only; the trainer converts batches to tensors.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mozaik.data.integrity import manifest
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
    lang: str = "?"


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
    info = manifest(directory)
    if info is not None:
        missing = set(info) - set(shards)
        if missing:
            raise FileNotFoundError(f"Missing shards: {sorted(missing)}")
        shards = {k: v for k, v in shards.items() if k in info}
        if weights is None:
            weights = {
                k: float(v.get("weight", v.get("seen_bytes", v.get("bytes", 0))))
                for k, v in info.items()
            }
    entries = []
    for name, prefix in shards.items():
        reader = ShardReader(prefix)
        if len(reader) == 0:
            continue
        w = (weights or {}).get(name, float(reader.num_bytes))
        if w > 0:
            entries.append(
                MixtureEntry(name, reader, w, (info or {}).get(name, {}).get("lang", "?"))
            )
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
            lengths = e.reader.lengths(i, layout)
            pos += (
                len(lengths) * layout.size
                if lengths is not None
                else layout.document_length(doc, len(doc))
            )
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
        world_size: int = 1,
    ):
        if seq_len <= 0 or seq_len % layout.size:
            raise ValueError("seq_len must be a positive multiple of the block size")
        if not entries or any(len(e.reader) < world_size for e in entries):
            raise ValueError("Need at least one document per rank in each active source")
        self.layout, self.entries, self.seq_len = layout, entries, seq_len
        self.seed, self.rank, self.world = seed, rank, world_size
        self.docs_per_source = [0] * len(entries)
        self.bytes_per_source = [0] * len(entries)
        self._orders = {}
        self._doc = None
        self._buffer = np.empty(0, np.uint16)
        self.set_weights({})

    def set_weights(self, weights):
        w = np.array([max(0.0, weights.get(e.name, e.weight)) for e in self.entries])
        if not w.sum():
            raise ValueError("weights must have a positive sum")
        self.probs = w / w.sum()
        self._cost = np.divide(1.0, self.probs, out=np.full(len(w), np.inf), where=self.probs > 0)
        self._clock = np.where(w > 0, 0.0, np.inf)

    def _next_index(self):
        # Weighted fair queuing in raw bytes. Each source has a reproducible epoch permutation.
        k = int(self._clock.argmin())
        n = len(self.entries[k].reader)
        epoch, pos = divmod(
            self.docs_per_source[k], len(range(self.rank % self.world, n, self.world))
        )
        if k not in self._orders or self._orders[k][0] != epoch:
            rng = np.random.default_rng([self.seed, k, epoch, self.rank if self.world == 1 else 0])
            order = np.arange(n, dtype=np.int32 if n < 2**31 else np.int64)
            rng.shuffle(order)
            self._orders[k] = (
                epoch,
                order[self.rank :: self.world].copy() if self.world > 1 else order,
            )
        i = int(self._orders[k][1][pos])
        self.docs_per_source[k] += 1
        offsets = self.entries[k].reader.offsets
        self._clock[k] += int(offsets[i + 1] - offsets[i]) * self._cost[k]
        return k, i

    def _open(self, k, i, offset=0):
        reader = self.entries[k].reader
        self._doc = (k, i, offset)
        self._buffer = self.layout.document(reader[i], reader.lengths(i, self.layout))[offset:]

    def state_dict(self):
        return dict(
            docs=self.docs_per_source.copy(),
            counts=self.bytes_per_source.copy(),
            clock=self._clock.tolist(),
            weights=self.probs.tolist(),
            doc=self._doc,
            rank=self.rank,
            world=self.world,
            seed=self.seed,
        )

    def load_state_dict(self, state):
        if (state["seed"], state["rank"], state["world"]) != (self.seed, self.rank, self.world):
            raise ValueError("Sampler seed or distributed topology changed")
        self._orders.clear()
        self.set_weights(dict(zip((e.name for e in self.entries), state["weights"], strict=True)))
        self.probs = np.array(state["weights"])
        self._cost = np.divide(
            1.0, self.probs, out=np.full(len(self.entries), np.inf), where=self.probs > 0
        )
        self._clock = np.array(state["clock"])
        self.docs_per_source = state["docs"].copy()
        self.bytes_per_source = state["counts"].copy()
        self._doc = None
        self._buffer = np.empty(0, np.uint16)
        if state["doc"] is not None:
            self._open(*state["doc"])

    def _fill(self, out):
        pos = 0
        while pos < len(out):
            if not len(self._buffer):
                self._open(*self._next_index())
            n = min(len(out) - pos, len(self._buffer))
            k, i, start = self._doc
            out[pos : pos + n] = self._buffer[:n]
            self.bytes_per_source[k] += int(np.count_nonzero(self._buffer[:n] < 256))
            self._buffer = self._buffer[n:]
            self._doc = (k, i, start + n) if len(self._buffer) else None
            pos += n

    def skip(self, n):
        row = np.empty(self.seq_len, np.uint16)
        for _ in range(n):
            self._fill(row)

    def __iter__(self):
        for batch in self.batches(1):
            yield batch[0]

    def batches(self, batch_size):
        while True:
            batch = np.empty((batch_size, self.seq_len), np.uint16)
            self._fill(batch.ravel())
            yield batch


def validation_sequences(
    reader: ShardReader,
    seq_len: int,
    max_bytes: int | None = None,
    layout: BlockLayout = DEFAULT_LAYOUT,
) -> Iterator[np.ndarray]:
    """Stream validation rows with only the last row padded."""
    out = np.empty(seq_len, np.uint16)
    used = pos = 0
    for i in range(len(reader)):
        if max_bytes is not None and used >= max_bytes:
            break
        data = reader[i]
        used += len(data)
        doc = layout.document(data, reader.lengths(i, layout))
        while len(doc):
            n = min(seq_len - pos, len(doc))
            out[pos : pos + n] = doc[:n]
            pos += n
            doc = doc[n:]
            if pos == seq_len:
                yield out
                out = np.empty(seq_len, np.uint16)
                pos = 0
    if pos:
        out[pos:] = PAD_ID
        yield out
