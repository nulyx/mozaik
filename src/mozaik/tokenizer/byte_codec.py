"""Lossless UTF-8 byte encoding and decoding."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from mozaik.tokenizer.constants import NUM_BYTES, SPECIAL_TOKENS


def encode(text: str) -> list[int]:
    """Encode text as a list of UTF-8 byte ids (0-255)."""
    return list(text.encode("utf-8"))


def encode_array(text: str) -> np.ndarray:
    """Encode text as a ``uint8`` array (used when writing data shards)."""
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8)


def decode(ids: Iterable[int], errors: str = "replace") -> str:
    """Decode ids back to text. Special tokens are dropped."""
    return bytes(int(i) for i in ids if 0 <= int(i) < NUM_BYTES).decode("utf-8", errors=errors)


def render(ids: Iterable[int]) -> str:
    """Decode ids while showing special tokens by name (for debugging and logs)."""
    out: list[str] = []
    buffer = bytearray()
    for i in ids:
        i = int(i)
        if 0 <= i < NUM_BYTES:
            buffer.append(i)
            continue
        if buffer:
            out.append(buffer.decode("utf-8", errors="replace"))
            buffer.clear()
        out.append(SPECIAL_TOKENS.get(i, f"<{i}>"))
    if buffer:
        out.append(buffer.decode("utf-8", errors="replace"))
    return "".join(out)
