"""Exact and near-duplicate (MinHash LSH) detection across all sources."""

from __future__ import annotations

import hashlib
import re

import numpy as np

_WORD = re.compile(r"\w+", re.UNICODE)
_MERSENNE = np.uint64((1 << 61) - 1)
_MAX_HASH = np.uint64((1 << 32) - 1)


def fingerprint(text: str) -> bytes:
    """Key of the exact check: hash of the lowercased word sequence."""
    return hashlib.blake2b(" ".join(_WORD.findall(text.lower())).encode(), digest_size=16).digest()


class ExactDedup:
    """Drops documents whose normalized word sequence was seen before."""

    def __init__(self) -> None:
        self._seen: set[bytes] = set()

    def is_duplicate(self, text: str) -> bool:
        return self.is_duplicate_key(fingerprint(text))

    def is_duplicate_key(self, key: bytes) -> bool:
        """Same as :meth:`is_duplicate` for a precomputed :func:`fingerprint`."""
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

    def band_keys(self, text: str) -> list[bytes]:
        """LSH bucket keys of ``text``: one per band of its signature."""
        sig = self.signature(text)
        return [sig[i * self.rows : (i + 1) * self.rows].tobytes() for i in range(self.bands)]

    def is_duplicate(self, text: str) -> bool:
        """Return True if a similar document was seen; otherwise remember this one."""
        return self.is_duplicate_keys(self.band_keys(text))

    def is_duplicate_keys(self, keys: list[bytes]) -> bool:
        """Same as :meth:`is_duplicate` for precomputed :meth:`band_keys`."""
        if any(k in bucket for k, bucket in zip(keys, self._buckets, strict=True)):
            return True
        for k, bucket in zip(keys, self._buckets, strict=True):
            bucket.add(k)
        return False


class Deduplicator:
    """Exact check first (cheap), then MinHash.

    :meth:`keys` is the expensive part and keeps no state, so worker processes can compute it;
    :meth:`is_duplicate_keys` makes the decision in order (data/parallel.py).
    """

    def __init__(self, near: bool = True) -> None:
        self.exact = ExactDedup()
        self.near = MinHashDedup() if near else None

    def keys(self, text: str) -> tuple[bytes, list[bytes] | None]:
        return fingerprint(text), (self.near.band_keys(text) if self.near else None)

    def is_duplicate(self, text: str) -> bool:
        return self.is_duplicate_keys(*self.keys(text))

    def is_duplicate_keys(self, exact: bytes, near: list[bytes] | None) -> bool:
        if self.exact.is_duplicate_key(exact):
            return True
        return bool(self.near and near is not None and self.near.is_duplicate_keys(near))
