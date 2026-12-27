"""Incremental UTF-8 decoding: never print half a character."""

from __future__ import annotations

import codecs

from mozaik.tokenizer.constants import NUM_BYTES


class StreamDecoder:
    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, token: int) -> str:
        """Return the text completed by ``token`` (possibly empty). Special tokens yield ``""``."""
        if token >= NUM_BYTES:
            return ""
        return self._decoder.decode(bytes([token]))

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)
