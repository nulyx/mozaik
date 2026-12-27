"""Exact and near-duplicate (MinHash LSH) detection across all sources."""

from __future__ import annotations

import hashlib
import re

import numpy as np

_WORD = re.compile(r"\w+", re.UNICODE)
_MERSENNE = np.uint64((1 << 61) - 1)
_MAX_HASH = np.uint64((1 << 32) - 1)


def _fingerprint(text: str) -> bytes:
    return hashlib.blake2b(" ".join(_WORD.findall(text.lower())).encode(), digest_size=16).digest()


class ExactDedup:
    """Drops documents whose normalized word sequence was seen before."""

    def __init__(self) -> None:
        self._seen: set[bytes] = set()

    def is_duplicate(self, text: str) -> bool:
        key = _fingerprint(text)
        if key in self._seen:
            return True
        self._seen.add(key)
        return False

    def __len__(self) -> int:
        return len(self._seen)


class MinHashDedup:
    """Near-duplicate detection with MinHash and banded LSH.

    Two documents with Jaccard similarity (over word n-grams) above roughly
    ``(1 / bands) ** (1 / rows)`` are likely to share a bucket and be flagged.
    With 16 bands of 8 rows that threshold is ~0.7.
    """

    def __init__(self, num_perm: int = 128, bands: int = 16, ngram: int = 5, seed: int = 1):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.ngram = ngram
        rng = np.random.default_rng(seed)
        self._a = rng.integers(1, int(_MERSENNE), size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, int(_MERSENNE), size=num_perm, dtype=np.uint64)
        self._buckets: list[set[bytes]] = [set() for _ in range(bands)]

    def _shingle_hashes(self, text: str) -> np.ndarray:
        words = _WORD.findall(text.lower())
        if len(words) < self.ngram:
            grams = [" ".join(words)] if words else [""]
        else:
            grams = [
                " ".join(words[i : i + self.ngram]) for i in range(len(words) - self.ngram + 1)
            ]
        hashes = {
            int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "little")
            for g in grams
        }
        return np.fromiter(hashes, dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        h = self._shingle_hashes(text)[:, None]
        with np.errstate(over="ignore"):
            perm = (h * self._a[None, :] + self._b[None, :]) % _MERSENNE
        return (perm & _MAX_HASH).min(axis=0)

    def _band_keys(self, sig: np.ndarray) -> list[bytes]:
        return [sig[i * self.rows : (i + 1) * self.rows].tobytes() for i in range(self.bands)]

    def is_duplicate(self, text: str) -> bool:
        """Return True if a similar document was seen; otherwise remember this one."""
        keys = self._band_keys(self.signature(text))
        if any(k in bucket for k, bucket in zip(keys, self._buckets, strict=True)):
            return True
        for k, bucket in zip(keys, self._buckets, strict=True):
            bucket.add(k)
        return False


class Deduplicator:
    """Exact check first (cheap), then MinHash."""

    def __init__(self, near: bool = True) -> None:
        self.exact = ExactDedup()
        self.near = MinHashDedup() if near else None

    def is_duplicate(self, text: str) -> bool:
        if self.exact.is_duplicate(text):
            return True
        return bool(self.near and self.near.is_duplicate(text))
