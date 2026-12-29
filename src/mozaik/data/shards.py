"""On-disk format: raw UTF-8 bytes (``.bin``, uint8) plus document offsets (``.idx``, uint64)."""

from __future__ import annotations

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
        self._offsets = [0]

    @property
    def num_bytes(self) -> int:
        return self._offsets[-1]

    @property
    def num_docs(self) -> int:
        return len(self._offsets) - 1

    def write(self, data: bytes | np.ndarray) -> None:
        if isinstance(data, np.ndarray):
            data = data.astype(np.uint8, copy=False).tobytes()
        self._bin.write(data)
        self._offsets.append(self._offsets[-1] + len(data))

    def write_text(self, text: str) -> None:
        self.write(text.encode("utf-8"))

    def close(self) -> None:
        if self._bin.closed:
            return
        self._bin.close()
        np.asarray(self._offsets, dtype=np.uint64).tofile(_shard_path(self.prefix, ".idx"))

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ShardReader:
    """Memory-mapped random access to the documents of one shard."""

    def __init__(self, prefix: str | Path) -> None:
        self.prefix = Path(prefix)
        self.offsets = np.fromfile(_shard_path(self.prefix, ".idx"), dtype=np.uint64)
        bin_path = _shard_path(self.prefix, ".bin")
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

    def text(self, i: int) -> str:
        return self[i].tobytes().decode("utf-8", errors="replace")


def list_shards(directory: str | Path) -> dict[str, Path]:
    """Map shard name -> prefix for every ``*.idx`` file in ``directory``."""
    directory = Path(directory)
    return {p.stem: p.with_name(p.stem) for p in sorted(directory.glob("*.idx"))}
