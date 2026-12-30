"""Bits per byte by position inside the block: a diagnostic for fixed 16-byte blocks.

The global transformer runs once per block. Byte ``p`` of a block gets the global summary of
everything before the block; the ``p`` bytes since then reach it only through the small local
decoder. Where a word starts inside a fixed block is effectively random, so word-start bytes at
different positions form a natural experiment: their BPB difference is what the fixed block
boundaries cost, and it bounds what word-aligned blocks could win on those bytes
(docs/kullanim/degerlendirme.md).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from mozaik.model.model import document_starts
from mozaik.tokenizer.constants import BLOCK_SIZE, NUM_BYTES, PAD_ID, UNIT_SIZE

WHITESPACE = (0x20, 0x09, 0x0A, 0x0D)  # space, tab, \n, \r


def _is_space(ids: Tensor) -> Tensor:
    out = torch.zeros_like(ids, dtype=torch.bool)
    for b in WHITESPACE:
        out |= ids == b
    return out


def word_starts(ids: Tensor) -> Tensor:
    """(B, T) bool: text bytes that follow whitespace and are not whitespace themselves.

    A UTF-8 letter such as ``ş`` counts once, on its lead byte.
    """
    prev = F.pad(ids[:, :-1], (1, 0), value=PAD_ID)
    return _is_space(prev) & ~_is_space(ids) & (ids < NUM_BYTES)


class BlockPositionStats:
    """Cross-entropy per position inside the block, for all text bytes and for word starts.

    Each document's first block is left out: it starts with ``<bos>``, so its first word always
    sits at position 1 and has almost no context.
    """

    def __init__(self, block_size: int = BLOCK_SIZE, unit_size: int = UNIT_SIZE):
        self.block_size = block_size
        self.unit_size = unit_size
        self.nats = np.zeros((2, block_size))  # row 0: all text bytes, row 1: word starts
        self.count = np.zeros((2, block_size), dtype=np.int64)

    def add(self, ids: Tensor, nll: Tensor, mask: Tensor) -> None:
        """``ids``, ``nll`` (nats per position) and ``mask`` (bytes to count): (B, T) each."""
        b, t = ids.shape
        bs = self.block_size
        first_block = document_starts(ids, bs).repeat_interleave(bs, dim=1)[:, :t]
        keep = mask & ~first_block
        pos = (torch.arange(t, device=ids.device) % bs).expand(b, t)
        for row, sel in enumerate((keep, keep & word_starts(ids))):
            p = pos[sel]
            weights = nll[sel].double()
            self.nats[row] += torch.bincount(p, weights=weights, minlength=bs).cpu().numpy()
            self.count[row] += torch.bincount(p, minlength=bs).cpu().numpy()

    def merge(self, other: BlockPositionStats) -> None:
        self.nats += other.nats
        self.count += other.count

    def _gain(self, ref: slice) -> float | None:
        """Share of all bits saved if every word start cost as much as at the ``ref`` positions."""
        total_bits = self.nats[0].sum() / math.log(2)
        ws_nats, ws_n = self.nats[1], self.count[1]
        if total_bits <= 0 or ws_n[ref].sum() == 0:
            return None
        ref_nats = ws_nats[ref].sum() / ws_n[ref].sum()
        saved = (ws_nats.sum() - ws_n.sum() * ref_nats) / math.log(2)
        return float(saved / total_bits)

    def result(self) -> dict:
        def row(i: int) -> dict:
            bpb = [
                float(n / (c * math.log(2))) if c else None
                for n, c in zip(self.nats[i], self.count[i], strict=True)
            ]
            return {"bpb": bpb, "bytes": [int(c) for c in self.count[i]]}

        n_all = int(self.count[0].sum())
        return {
            "block_size": self.block_size,
            "all": row(0),
            "word_start": row(1),
            "word_start_share": float(self.count[1].sum() / n_all) if n_all else 0.0,
            "gain_at_block_start": self._gain(slice(0, 1)),
            "gain_in_first_unit": self._gain(slice(0, self.unit_size)),
        }
