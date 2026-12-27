"""Block alignment and pretraining document layout."""

from __future__ import annotations

from collections.abc import Sequence

from mozaik.tokenizer.byte_codec import encode
from mozaik.tokenizer.constants import BLOCK_SIZE, BOS_ID, EOS_ID, IGNORED_TARGETS, PAD_ID


def padding_needed(length: int, block_size: int = BLOCK_SIZE) -> int:
    """Number of pad tokens needed to reach the next multiple of ``block_size``."""
    return (-length) % block_size


def pad_to_block(ids: list[int], block_size: int = BLOCK_SIZE) -> list[int]:
    """Pad ``ids`` in place with ``PAD_ID`` to a multiple of ``block_size`` and return it."""
    ids.extend([PAD_ID] * padding_needed(len(ids), block_size))
    return ids


def encode_document(text: str, block_size: int = BLOCK_SIZE) -> list[int]:
    """Pretraining layout: ``<bos> bytes <eos> <pad>...`` aligned to a block boundary."""
    return pad_to_block([BOS_ID, *encode(text), EOS_ID], block_size)


def document_from_bytes(data: Sequence[int], block_size: int = BLOCK_SIZE) -> list[int]:
    """Same as :func:`encode_document` for already-encoded bytes."""
    return pad_to_block([BOS_ID, *[int(b) for b in data], EOS_ID], block_size)


def target_mask(ids: Sequence[int]) -> list[bool]:
    """Pretraining loss mask: learn every target except padding and document starts."""
    return [int(i) not in IGNORED_TARGETS for i in ids]
