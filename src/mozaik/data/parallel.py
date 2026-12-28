"""Worker processes for the processing step (``scripts/data/process.py --workers``).

The expensive, stateless part of processing a document runs in worker processes: cleaning,
UTF-8 encoding and the deduplication keys (exact fingerprint, MinHash band keys). The main
process takes the results in input order, makes every duplicate decision and writes the shards,
so the output is the same for any number of workers.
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
from mozaik.data.dedup import MinHashDedup, fingerprint

BATCH = 256  # documents per task
IN_FLIGHT = 4  # tasks per worker queued ahead (bounds memory)

# (encoded clean text or b"" if dropped, exact key, MinHash band keys or None)
Prepared = tuple[bytes, bytes, list[bytes] | None]


def available_cores() -> int:
    """CPU cores this process may run on (respects container and affinity limits)."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:  # not on Linux
        return os.cpu_count() or 1


def resolve_workers(requested: int | None) -> int:
    """``None``: every available core. More than available: warn and use every core."""
    cores = available_cores()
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


def _init_worker() -> None:
    with contextlib.suppress(OSError):
        os.nice(10)  # leave the machine responsive (SSH, other jobs)


_MINHASH: MinHashDedup | None = None


def prepare_batch(texts: list[str], gutenberg: bool, synthetic: bool, near: bool) -> list[Prepared]:
    """Clean and key a batch of raw documents (runs in a worker, or inline for one worker)."""
    global _MINHASH
    if near and _MINHASH is None:
        _MINHASH = MinHashDedup()  # same seed everywhere: same keys in every process
    out: list[Prepared] = []
    for raw in texts:
        text = clean_document(raw, gutenberg=gutenberg, synthetic=synthetic)
        if not text:
            out.append((b"", b"", None))
            continue
        keys = _MINHASH.band_keys(text) if near else None
        out.append((text.encode("utf-8"), fingerprint(text), keys))
    return out


def make_executor(workers: int) -> Executor | None:
    """A process pool for ``workers`` > 1; ``None`` means process inline."""
    if workers <= 1:
        return None
    # forkserver: forking a process that already runs threads (tqdm, torch) can deadlock.
    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context(method), initializer=_init_worker
    )


def _batches(texts: Iterable[str]) -> Iterator[list[str]]:
    batch: list[str] = []
    for t in texts:
        batch.append(t)
        if len(batch) == BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def prepared_stream(
    texts: Iterable[str],
    executor: Executor | None,
    workers: int,
    *,
    gutenberg: bool = False,
    synthetic: bool = False,
    near: bool = True,
) -> Iterator[Prepared]:
    """Results of :func:`prepare_batch` for every document of ``texts``, in input order.

    At most ``IN_FLIGHT`` tasks per worker wait at a time, so a source is never read into memory
    as a whole. Stopping early (e.g. a source reached its size) cancels the queued tasks.
    """
    if executor is None:
        for batch in _batches(texts):
            yield from prepare_batch(batch, gutenberg, synthetic, near)
        return
    pending: deque = deque()
    batches = _batches(texts)
    try:
        for batch in batches:
            pending.append(executor.submit(prepare_batch, batch, gutenberg, synthetic, near))
            if len(pending) >= workers * IN_FLIGHT:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()
