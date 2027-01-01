"""Worker processes for the processing step (``scripts/data/process.py --workers``).

The expensive, stateless part of processing a document runs in worker processes: cleaning,
UTF-8 encoding and the exact deduplication key. The main process takes the results in input
order, makes every duplicate decision and writes the shards, so the output is the same for any
number of workers.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import sys
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Executor, ProcessPoolExecutor

from mozaik.data.cleaning import clean_document
from mozaik.data.dedup import fingerprint

BATCH_DOCS = 256  # a task holds at most this many documents …
BATCH_BYTES = 8 * 2**20  # … or this much text (books and PDFs are long)
IN_FLIGHT_BYTES = 256 * 2**20  # text queued for the workers at a time (bounds memory)

# (encoded clean text or b"" if dropped, exact deduplication key)
Prepared = tuple[bytes, bytes]


def available_cores() -> int:
    """CPU cores this process may run on (respects container and affinity limits)."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:  # not on Linux
        return os.cpu_count() or 1


def available_memory():
    from pathlib import Path

    try:
        mem = next(
            line
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        free = int(mem.split()[1]) * 1024
        root = Path("/sys/fs/cgroup")
        if (root / "memory.max").is_file() and (root / "memory.max").read_text().strip() != "max":
            free = min(
                free,
                int((root / "memory.max").read_text()) - int((root / "memory.current").read_text()),
            )
        return max(0, free)
    except (OSError, ValueError, StopIteration):
        return 1024**3


def resolve_workers(requested: int | None, ram_bytes=None) -> int:
    """``None``: every available core. More than available: warn and use every core."""
    cores = available_cores()
    if ram_bytes is not None:
        cores = min(cores, max(1, ram_bytes // (1024 * 2**20)))
    if requested is None:
        return cores
    if requested < 1:
        raise ValueError("--workers must be at least 1")
    if requested > cores:
        print(
            f"uyarı: --workers {requested} ama yalnızca {cores} çekirdek var; "
            f"{cores} işçi kullanılıyor",
            file=sys.stderr,
        )
        return cores
    return requested


def process_context():
    """Multiprocessing context for new processes: forkserver where it exists, else spawn.

    Forking a process that already runs threads (tqdm, torch) can deadlock, so processes are not
    forked. IPython's ``%run`` clears the ``__main__`` module when it runs a script a second time
    in the same kernel (Colab: running a cell again), which removes ``__spec__``; starting a
    process then fails with ``AttributeError: module '__main__' has no attribute '__spec__'``.
    A missing ``__spec__`` is put back as ``None``, the value it has on the first ``%run``.
    """
    main = sys.modules.get("__main__")
    if main is not None and not hasattr(main, "__spec__"):
        main.__spec__ = None
    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    return mp.get_context(method)


def _init_worker() -> None:
    with contextlib.suppress(OSError):
        os.nice(10)  # leave the machine responsive (SSH, other jobs)


def prepare_batch(texts: list[str], gutenberg: bool, synthetic: bool) -> list[Prepared]:
    """Clean and key a batch of raw documents (runs in a worker, or inline for one worker)."""
    out: list[Prepared] = []
    for raw in texts:
        text = clean_document(raw, gutenberg=gutenberg, synthetic=synthetic)
        out.append((text.encode("utf-8"), fingerprint(text)) if text else (b"", b""))
    return out


def make_executor(workers: int) -> Executor | None:
    """A process pool for ``workers`` > 1; ``None`` means process inline."""
    if workers <= 1:
        return None
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=process_context(), initializer=_init_worker
    )


def _batches(texts: Iterable[str]) -> Iterator[tuple[list[str], int]]:
    """Batches of documents with their text length, cut by count or by size."""
    batch: list[str] = []
    size = 0
    for t in texts:
        batch.append(t)
        size += max(sys.getsizeof(t), len(t.encode("utf-8")))
        if len(batch) >= BATCH_DOCS or size >= BATCH_BYTES:
            yield batch, size
            batch, size = [], 0
    if batch:
        yield batch, size


def prepared_stream(
    texts: Iterable[str],
    executor: Executor | None,
    workers: int,
    *,
    gutenberg: bool = False,
    synthetic: bool = False,
) -> Iterator[Prepared]:
    """Results of :func:`prepare_batch` for every document of ``texts``, in input order.

    At most ``IN_FLIGHT_BYTES`` of text wait for the workers at a time (beyond one task per
    worker), so a source is never read into memory as a whole. Stopping early (e.g. a source
    reached its size) cancels the queued tasks.
    """
    if executor is None:
        for batch, _ in _batches(texts):
            yield from prepare_batch(batch, gutenberg, synthetic)
        return
    pending: deque = deque()
    queued = 0
    limit = min(IN_FLIGHT_BYTES, max(8 * 2**20, available_memory() // 32))
    try:
        for batch, size in _batches(texts):
            pending.append((executor.submit(prepare_batch, batch, gutenberg, synthetic), size))
            queued += size
            while pending and (len(pending) >= 2 * workers or queued >= limit):
                future, done = pending.popleft()
                queued -= done
                yield from future.result()
        while pending:
            future, _ = pending.popleft()
            yield from future.result()
    finally:
        for future, _ in pending:
            future.cancel()
