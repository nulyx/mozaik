"""Bits per byte by position inside the block: a diagnostic for fixed 16-byte blocks.

The global transformer runs once per block. Byte ``p`` of a block gets the global summary of
everything before the block; the ``p`` bytes since then reach it only through the small local
decoder. Where a word starts inside a fixed block is effectively random, so word-start bytes at
different positions form a natural experiment: their BPB difference is what the fixed block
boundaries cost.

The diagnostic also estimates what word-bounded blocks (PLAN.md) would win. It replays their
rule on the evaluated text: a block is a ``WORD_SLOT``-byte slot that closes at the first
whitespace once it holds ``WORD_MIN_FILL`` bytes. Every word start moves to its position under
that rule and is costed with the measured word-start BPB of that position
(docs/kullanim/degerlendirme.md).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from mozaik.model.model import document_starts
from mozaik.tokenizer.constants import BLOCK_SIZE, NUM_BYTES, PAD_ID

WHITESPACE = (0x20, 0x09, 0x0A, 0x0D)  # space, tab, \n, \r
WORD_MIN_FILL = 16  # word-bounded blocks: close at the first whitespace after this many bytes
WORD_SLOT = 24  # ... or when the slot is full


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


def word_block_positions(
    ids: np.ndarray,
    doc_starts: np.ndarray,
    min_fill: int = WORD_MIN_FILL,
    slot: int = WORD_SLOT,
) -> np.ndarray:
    """Position of every byte of one sequence inside its block under the word-boundary rule.

    A block closes after the first whitespace byte that brings it to ``min_fill`` bytes, or
    when it holds ``slot`` bytes. Documents (``doc_starts``: sorted byte positions) always
    start a new block. Only bytes already seen decide a boundary, so the rule is causal.
    """
    t = len(ids)
    spaces = np.flatnonzero(np.isin(ids, WHITESPACE))
    out = np.empty(t, dtype=np.int64)
    s = 0
    while s < t:
        nxt = np.searchsorted(doc_starts, s, side="right")
        limit = min(s + slot, int(doc_starts[nxt]) if nxt < len(doc_starts) else t)
        k = np.searchsorted(spaces, s + min_fill - 1)
        end = int(spaces[k]) + 1 if k < len(spaces) and spaces[k] < limit else limit
        out[s:end] = np.arange(end - s)
        s = end
    return out


class BlockPositionStats:
    """Cross-entropy per position inside the block, for all text bytes and for word starts.

    Each document's first block is left out: it starts with ``<bos>``, so its first word always
    sits at position 1 and has almost no context.
    """

    def __init__(
        self, block_size: int = BLOCK_SIZE, min_fill: int = WORD_MIN_FILL, slot: int = WORD_SLOT
    ):
        self.block_size = block_size
        self.min_fill = min_fill
        self.slot = slot
        self.nats = np.zeros((2, block_size))  # row 0: all text bytes, row 1: word starts
        self.count = np.zeros((2, block_size), dtype=np.int64)
        self.word_pos = np.zeros(slot, dtype=np.int64)  # word starts by position, word rule

    def add(self, ids: Tensor, nll: Tensor, mask: Tensor) -> None:
        """``ids``, ``nll`` (nats per position) and ``mask`` (bytes to count): (B, T) each."""
        b, t = ids.shape
        bs = self.block_size
        starts = document_starts(ids, bs)
        first_block = starts.repeat_interleave(bs, dim=1)[:, :t]
        keep = mask & ~first_block
        words = keep & word_starts(ids)
        pos = (torch.arange(t, device=ids.device) % bs).expand(b, t)
        for row, sel in enumerate((keep, words)):
            p = pos[sel]
            weights = nll[sel].double()
            self.nats[row] += torch.bincount(p, weights=weights, minlength=bs).cpu().numpy()
            self.count[row] += torch.bincount(p, minlength=bs).cpu().numpy()
        ids_np, words_np, starts_np = ids.cpu().numpy(), words.cpu().numpy(), starts.cpu().numpy()
        for i in range(b):
            new_pos = word_block_positions(
                ids_np[i], np.flatnonzero(starts_np[i]) * bs, self.min_fill, self.slot
            )
            self.word_pos += np.bincount(new_pos[words_np[i]], minlength=self.slot)

    def merge(self, other: BlockPositionStats) -> None:
        self.nats += other.nats
        self.count += other.count
        self.word_pos += other.word_pos

    def _word_costs(self) -> np.ndarray:
        """Measured word-start nats per position; positions past the block reuse the last one
        (they do not exist in fixed blocks, so this keeps the estimate on the optimistic side)."""
        ws_nats, ws_n = self.nats[1], self.count[1]
        mean = ws_nats.sum() / max(ws_n.sum(), 1)
        cost = np.where(ws_n > 0, ws_nats / np.maximum(ws_n, 1), mean)
        return cost[np.minimum(np.arange(self.slot), self.block_size - 1)]

    def result(self) -> dict:
        def row(i: int) -> dict:
            bpb = [
                float(n / (c * math.log(2))) if c else None
                for n, c in zip(self.nats[i], self.count[i], strict=True)
            ]
            return {"bpb": bpb, "bytes": [int(c) for c in self.count[i]]}

        n_all, n_ws = int(self.count[0].sum()), int(self.count[1].sum())
        total, ws_total = self.nats[0].sum(), self.nats[1].sum()
        upper = word = None
        if total > 0 and n_ws and self.count[1, 0]:
            # Every word start as cheap as at the block start: an upper bound.
            upper = float((ws_total - n_ws * self.nats[1, 0] / self.count[1, 0]) / total)
            # Word starts moved where the word-boundary rule puts them.
            word = float((ws_total - (self.word_pos * self._word_costs()).sum()) / total)
        return {
            "block_size": self.block_size,
            "all": row(0),
            "word_start": row(1),
            "word_start_share": n_ws / n_all if n_all else 0.0,
            "word_blocks": {
                "min_fill": self.min_fill,
                "slot": self.slot,
                "aligned_fixed": float(self.count[1, 0] / n_ws) if n_ws else 0.0,
                "aligned_word": float(self.word_pos[0] / n_ws) if n_ws else 0.0,
                "gain": word,
                "gain_upper_bound": upper,
            },
        }
