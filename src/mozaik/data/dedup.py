"""Exact duplicate detection across all sources.

Near-duplicate detection (MinHash) was removed: most sources are already deduplicated by their
publishers and on the pilot data it dropped ~0.5 % of the documents while taking most of the
processing time and memory (docs/tasarim/veri.md).
"""

from __future__ import annotations

import hashlib
import re

_WORD = re.compile(r"\w+", re.UNICODE)


def fingerprint(text: str) -> bytes:
    """Key of the exact check: hash of the lowercased word sequence.

    Documents that differ only in case, punctuation or whitespace get the same key.
    """
    # Turkish dotted 'İ' lowercases to 'i\u0307' in Python; strip the combining dot so '\w+'
    # keeps the word intact instead of splitting 'İstanbul' into ['i', 'stanbul'].
    lowered = text.replace("\u0130", "i").replace("\u0307", "").lower()
    return hashlib.blake2b(" ".join(_WORD.findall(lowered)).encode(), digest_size=16).digest()


class Deduplicator:
    """Drops documents whose normalized word sequence was seen before.

    :func:`fingerprint` is the expensive part and keeps no state, so worker processes compute
    it; :meth:`is_duplicate_key` makes the decision in order (data/parallel.py).
    """

    def __init__(self) -> None:
        self._seen: set[bytes] = set()

    def is_duplicate(self, text: str) -> bool:
        return self.is_duplicate_key(fingerprint(text))

    def is_duplicate_key(self, key: bytes) -> bool:
        if key in self._seen:
            return True
        self._seen.add(key)
        return False

    def __len__(self) -> int:
        return len(self._seen)


class DiskDeduplicator:
    """Temporary exact index with a bounded page cache and no per-key Python objects."""

    def __init__(self):
        import sqlite3

        self.loaded = set()
        self.db = sqlite3.connect("")
        self.db.execute("pragma cache_size=-16384")
        self.db.execute("pragma journal_mode=off")
        self.db.execute("create table seen (key blob primary key) without rowid")

    def is_duplicate_key(self, key):
        return self.db.execute("insert or ignore into seen values (?)", (key,)).rowcount == 0

    def close(self):
        self.db.close()
