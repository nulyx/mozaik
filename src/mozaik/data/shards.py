"""On-disk format: raw UTF-8 bytes (``.bin``, uint8) plus document offsets (``.idx``, uint64)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _shard_path(prefix: Path, ext: str) -> Path:
    """Append ``ext`` (``.bin`` or ``.idx``) without losing dots in the shard name."""
    return prefix.with_name(prefix.name + ext)


class ShardWriter:
    """Appends documents to ``<prefix>.bin`` and writes ``<prefix>.idx`` on close.

    The index holds ``n + 1`` offsets; document ``i`` is ``bin[idx[i]:idx[i + 1]]``.
    """

    def __init__(self, prefix: str | Path) -> None:
        self.prefix = Path(prefix)
        self.prefix.parent.mkdir(parents=True, exist_ok=True)
        self._bin = open(_shard_path(self.prefix, ".bin"), "wb")  # noqa: SIM115
        self._index = _shard_path(self.prefix, ".idx").open("wb")
        self._index.write(bytes(8))
        self._size = self._count = 0

    @property
    def num_bytes(self) -> int:
        return self._size

    @property
    def num_docs(self) -> int:
        return self._count

    def write(self, data: bytes | np.ndarray) -> None:
        if isinstance(data, np.ndarray):
            data = data.astype(np.uint8, copy=False).tobytes()
        self._bin.write(data)
        self._size += len(data)
        self._count += 1
        self._index.write(struct.pack("=Q", self._size))

    def write_text(self, text: str) -> None:
        self.write(text.encode("utf-8"))

    def close(self) -> None:
        if self._bin.closed:
            return
        try:
            self._bin.close()
        finally:
            self._index.close()

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ShardReader:
    """Memory-mapped random access to the documents of one shard."""

    def __init__(self, prefix: str | Path) -> None:
        self.prefix = Path(prefix)
        self.offsets = np.memmap(_shard_path(self.prefix, ".idx"), mode="r", dtype=np.uint64)
        if not len(self.offsets) or self.offsets[0] != 0:
            raise ValueError("Invalid shard index")
        self.blocks = None
        bp = _shard_path(self.prefix, ".blocks")
        if bp.exists() and bp.stat().st_size:
            self.blocks = np.memmap(bp, mode="r", dtype=np.uint8)
            self.block_offsets = np.memmap(
                _shard_path(self.prefix, ".bidx"), mode="r", dtype=np.uint64
            )
            if len(self.block_offsets) != len(self.offsets) or self.block_offsets[-1] != len(
                self.blocks
            ):
                raise ValueError("Invalid block offsets")
        bin_path = _shard_path(self.prefix, ".bin")
        if int(self.offsets[-1]) != bin_path.stat().st_size:
            raise ValueError(f"Invalid shard size: {bin_path}")
        if self.offsets[-1] == 0:
            self.data = np.zeros(0, dtype=np.uint8)
        else:
            self.data = np.memmap(bin_path, dtype=np.uint8, mode="r")

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def num_bytes(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, i: int) -> np.ndarray:
        return np.asarray(self.data[int(self.offsets[i]) : int(self.offsets[i + 1])])

    def lengths(self, i, layout):
        from mozaik.tokenizer.layout import DEFAULT_LAYOUT

        if self.blocks is not None and layout == DEFAULT_LAYOUT:
            return self.blocks[int(self.block_offsets[i]) : int(self.block_offsets[i + 1])]
        return None

    def text(self, i: int) -> str:
        return self[i].tobytes().decode("utf-8", errors="replace")


def list_shards(directory: str | Path) -> dict[str, Path]:
    """Map shard name -> prefix for every ``*.idx`` file in ``directory``."""
    directory = Path(directory)
    return {p.stem: p.with_name(p.stem) for p in sorted(directory.glob("*.idx"))}
