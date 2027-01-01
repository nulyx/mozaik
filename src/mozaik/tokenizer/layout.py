"""Block layout: where every token sits inside its block, and the pretraining document layout.

Two block modes (docs/tasarim/tokenizer.md):

- ``"word"`` (default): word-bounded blocks. A block is a slot of ``size`` positions (24). It
  closes after the first whitespace byte that brings it to ``min_fill`` tokens (16), or when the
  slot is full; the rest of the slot is ``<pad>``. Most blocks therefore start at a word start.
- ``"fixed"``: blocks of ``size`` bytes (16) that are always full.

In both modes ``<eos>`` and ``<|end|>`` close their block, so every document and every chat
message starts a new block. Only tokens already placed decide where a block ends, so the rule is
causal: in generation the pads are inserted automatically, never predicted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mozaik.tokenizer.byte_codec import encode
from mozaik.tokenizer.constants import (
    BLOCK_CLOSERS,
    BLOCK_MODE,
    BLOCK_MODES,
    BLOCK_SIZE,
    BOS_ID,
    EOS_ID,
    IGNORED_TARGETS,
    PAD_ID,
    WHITESPACE,
    WORD_MIN_FILL,
)

_CLOSERS = frozenset(BLOCK_CLOSERS)
_SPACES = frozenset(WHITESPACE)
_SPACE_LUT = np.zeros(1 << 16, dtype=bool)
_SPACE_LUT[list(WHITESPACE)] = True
_CLOSER_LUT = np.zeros(1 << 16, dtype=bool)
_CLOSER_LUT[list(BLOCK_CLOSERS)] = True


def _next_true(flags: np.ndarray) -> np.ndarray:
    """Index of the next True at or after every position (``len(flags)`` if there is none)."""
    n = len(flags)
    idx = np.where(flags, np.arange(n), n)
    return np.minimum.accumulate(idx[::-1])[::-1]


@dataclass(frozen=True)
class BlockLayout:
    """How a token stream is cut into blocks (see the module docstring)."""

    mode: str = BLOCK_MODE
    size: int = BLOCK_SIZE
    min_fill: int = WORD_MIN_FILL

    def __post_init__(self) -> None:
        if self.mode not in BLOCK_MODES:
            raise ValueError(f"block mode must be one of {BLOCK_MODES}, not {self.mode!r}")
        if self.size < 1:
            raise ValueError("block size must be >= 1")
        if self.mode == "word" and not 1 <= self.min_fill <= self.size:
            raise ValueError("word_min_fill must be between 1 and the block size")

    @property
    def is_word(self) -> bool:
        return self.mode == "word"

    def closes(self, token: int, pos: int) -> bool:
        """Whether ``token`` placed at position ``pos`` inside its block closes the block early.

        A full block (``pos == size - 1``) ends anyway; this is about the pads that follow.
        """
        token = int(token)
        if token in _CLOSERS:
            return True
        return self.is_word and token in _SPACES and pos + 1 >= self.min_fill

    def pads_after(self, token: int, t: int) -> int:
        """Pads that follow ``token`` placed at absolute position ``t``."""
        pos = t % self.size
        if pos + 1 < self.size and self.closes(token, pos):
            return self.size - pos - 1
        return 0

    def block_starts(self, tokens: np.ndarray) -> np.ndarray:
        """Start index (into ``tokens``, which hold no ``<pad>``) of every block."""
        n = len(tokens)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        tokens = np.asarray(tokens).astype(np.uint16, copy=False)
        pos = np.arange(n, dtype=np.int64)
        ends = np.minimum(pos + self.size, n)
        closer = _CLOSER_LUT[tokens]
        if closer.any():
            ends = np.minimum(ends, _next_true(closer) + 1)
        if self.is_word:
            nws = np.append(_next_true(_SPACE_LUT[tokens]), n)
            probe = np.minimum(pos + self.min_fill - 1, n)
            ends = np.minimum(ends, nws[probe] + 1)
        starts = []
        end_of = ends.item
        s = 0
        while s < n:  # each block's end depends on where it started: a short sequential walk
            starts.append(s)
            s = end_of(s)
        return np.asarray(starts, dtype=np.int64)

    def arrange(
        self,
        tokens: Sequence[int] | np.ndarray,
        mask: Sequence[bool] | np.ndarray | None = None,
        close_end: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Place ``tokens`` into blocks.

        ``<pad>`` in the input is dropped first, so arranging is idempotent. Returns
        ``(ids, mask, index)``: ``ids`` (uint16) with pads, ``mask`` spread the same way (False
        on pads; ``None`` if no mask was given) and ``index[i]``, the position of input token
        ``i`` (after dropping pads). With ``close_end=False`` the last block stays open, as in
        a generation prompt, unless its last token closed it.
        """
        toks = np.asarray(tokens, dtype=np.int64)
        keep = toks != PAD_ID
        toks = toks[keep]
        m = None if mask is None else np.asarray(mask, dtype=bool)[keep]
        n = len(toks)
        if n == 0:
            empty = np.zeros(0, dtype=np.uint16)
            return empty, (None if m is None else np.zeros(0, dtype=bool)), np.zeros(0, np.int64)
        starts = self.block_starts(toks)
        lengths = np.diff(np.append(starts, n))
        block_of = np.repeat(np.arange(len(starts)), lengths)
        index = block_of * self.size + (np.arange(n) - starts[block_of])
        last = int(index[-1])
        total = len(starts) * self.size
        if not close_end and not self.closes(int(toks[-1]), last % self.size):
            total = last + 1
        ids = np.full(total, PAD_ID, dtype=np.uint16)
        ids[index] = toks
        out_mask = None
        if m is not None:
            out_mask = np.zeros(total, dtype=bool)
            out_mask[index] = m
        return ids, out_mask, index

    def block_lengths(self, data: np.ndarray):
        """Yield bounded chunks of block lengths including BOS/EOS, with no internal cuts."""
        carry = np.array([BOS_ID], dtype=np.uint16)
        for i in range(0, len(data), 65536):
            chunk = np.concatenate((carry, data[i : i + 65536]))
            starts = self.block_starts(chunk)
            if len(starts) > 1:
                yield np.diff(starts).astype(np.uint8)
            carry = chunk[starts[-1] :].copy()
        last = np.concatenate((carry, np.array([EOS_ID], dtype=np.uint16)))
        yield np.diff(np.append(self.block_starts(last), len(last))).astype(np.uint8)

    def document(self, data: np.ndarray | Sequence[int], lengths=None) -> np.ndarray:
        """Place one document, limiting temporary index arrays to 64K input bytes."""
        data = np.asarray(data, dtype=np.uint8)
        if not self.is_word:
            n = len(data) + 2
            out = np.full(n + padding_needed(n, self.size), PAD_ID, np.uint16)
            out[0], out[1 : n - 1], out[n - 1] = BOS_ID, data, EOS_ID
            return out
        if self.size > 255:
            return self.arrange(np.concatenate(([BOS_ID], data, [EOS_ID])))[0]
        if lengths is None:
            lengths = np.concatenate(list(self.block_lengths(data)))
        out = np.full((len(lengths), self.size), PAD_ID, np.uint16)
        offset = 0
        columns = np.arange(self.size)
        for i in range(0, len(lengths), 4096):
            part = lengths[i : i + 4096]
            end = offset + int(part.sum())
            chunk = data[max(0, offset - 1) : end - 1]
            if offset == 0:
                chunk = np.concatenate(([BOS_ID], chunk))
            if end == len(data) + 2:
                chunk = np.concatenate((chunk, [EOS_ID]))
            out[i : i + len(part)][columns < part[:, None]] = chunk
            offset = end
        if offset != len(data) + 2:
            raise ValueError("Invalid block index")
        return out.ravel()

    def document_length(self, data: np.ndarray | None, num_bytes: int) -> int:
        """Positions :meth:`document` takes for a document of ``num_bytes`` bytes.

        Fixed blocks need only the length; word-bounded blocks need the bytes (``data``).
        """
        if not self.is_word:
            n = num_bytes + 2
            return n + padding_needed(n, self.size)
        if self.size <= 255:
            return sum(map(len, self.block_lengths(data))) * self.size
        tokens = np.empty(num_bytes + 2, dtype=np.uint16)
        tokens[0], tokens[-1] = BOS_ID, EOS_ID
        tokens[1:-1] = data
        return len(self.block_starts(tokens)) * self.size


DEFAULT_LAYOUT = BlockLayout()


def padding_needed(length: int, block_size: int = BLOCK_SIZE) -> int:
    """Number of pad tokens needed to reach the next multiple of ``block_size``."""
    return (-length) % block_size


def pad_to_block(ids: list[int], block_size: int = BLOCK_SIZE) -> list[int]:
    """Pad ``ids`` in place with ``PAD_ID`` to a multiple of ``block_size`` and return it."""
    ids.extend([PAD_ID] * padding_needed(len(ids), block_size))
    return ids


def encode_document(text: str, layout: BlockLayout = DEFAULT_LAYOUT) -> list[int]:
    """Pretraining layout: ``<bos> bytes <eos>`` cut into blocks, ending on a block boundary."""
    return layout.document(np.asarray(encode(text), dtype=np.uint8)).tolist()


def document_from_bytes(data: Sequence[int], layout: BlockLayout = DEFAULT_LAYOUT) -> list[int]:
    """Same as :func:`encode_document` for already-encoded bytes."""
    return layout.document(np.asarray(data, dtype=np.uint8)).tolist()


def target_mask(ids: Sequence[int]) -> list[bool]:
    """Pretraining loss mask: learn every target except padding and document starts."""
    return [int(i) not in IGNORED_TARGETS for i in ids]
