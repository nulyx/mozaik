"""Download step: stream sources from the Hugging Face Hub into compressed JSONL parts.

Downloading and processing are separate steps (``scripts/data/download.py`` and
``scripts/data/process.py``). The raw files keep the text as it came from the source
(after picking the text fields), so processing can be repeated with other cleaning or
deduplication settings without downloading again.

Layout of a raw directory::

    <raw_dir>/<source>/*.jsonl.*    one {"text": ...} (or {"messages": [...]}) per line
    <raw_dir>/download.json        per source: documents, bytes, goal, exhausted
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from mozaik.data.integrity import atomic_json
from mozaik.data.parts import DownloadOptions, download_parts, metadata, read_parts
from mozaik.data.sft import SFT_SOURCES, Conversation, SftSource, stream_conversations
from mozaik.data.sources import MB, Source, get_sources, stream_texts
from mozaik.progress import tqdm

TextStreams = Callable[[Source], Iterable[str]]
ConversationStreams = Callable[[SftSource], Iterable[Conversation]]

DEFAULT_OVERFETCH = 1.4  # cleaning and deduplication drop part of the raw text


def raw_path(raw_dir: str | Path, name: str) -> Path:
    return Path(raw_dir) / f"{name}.jsonl.gz"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"sources": {}}


def download_pretraining(
    raw_dir,
    target="pilot",
    source_names=None,
    text_streams=None,
    validation_bytes=MB,
    overfetch=DEFAULT_OVERFETCH,
    force=False,
    quiet=False,
    isolate=None,
    options=None,
    on_ready=None,
):
    opts = options or DownloadOptions(retries=0 if text_streams else 3)
    return _download(
        raw_dir,
        target,
        get_sources(source_names, target),
        text_streams or stream_texts,
        overfetch,
        force,
        quiet,
        text_streams is None if isolate is None else isolate,
        opts,
        validation_bytes,
        on_ready,
    )


def download_sft(
    raw_dir,
    source_names=None,
    conversation_streams=None,
    overfetch=1.2,
    force=False,
    quiet=False,
    options=None,
):
    sources = [s for s in SFT_SOURCES if not source_names or s.name in source_names]
    return _download(
        raw_dir,
        "sft",
        sources,
        conversation_streams or stream_conversations,
        overfetch,
        force,
        quiet,
        False,
        options or DownloadOptions(),
        0,
        None,
    )


def _download(
    raw_dir,
    target,
    sources,
    streams,
    overfetch,
    force,
    quiet,
    isolate,
    opts,
    validation_bytes,
    on_ready,
):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from threading import Event

    from mozaik.data.parallel import available_memory

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "download.json"
    report = _load(path)
    if len({s.name for s in sources}) != len(sources) or not sources or overfetch <= 0:
        raise ValueError("Expected distinct sources and positive overfetch")
    stop = Event()
    report.update(target=target, overfetch=overfetch)
    chat = target == "sft"
    budget = min(
        available_memory(), int(opts.ram_gb * 2**30) if opts.ram_gb else available_memory()
    )
    workers = max(1, min(opts.workers, budget // (1024**3)))

    def download(source):
        if stop.is_set():
            return None
        name = source.name
        root = raw_dir / name
        if not force and not (root / "progress.json").exists():
            cached = report["sources"].get(name)
            if (root / "manifest.json").exists():
                # The parent may have stopped after the child published its manifest.
                state = metadata(root / "manifest.json")
                if state.get("complete"):
                    if (
                        cached
                        and "error" not in cached
                        and cached.get("generation") == state["generation"]
                    ):
                        return cached
                    return _completed_stats(source, state, chat)
            elif raw_path(raw_dir, name).exists():
                return cached
        goal = (
            int(source.take * overfetch)
            if chat
            else int(
                (source.target_bytes(target) + validation_bytes)
                * (1 if opts.adaptive else overfetch)
            )
        )
        args = (root, name, goal, streams, quiet, opts, force, chat)
        if isolate:
            return _in_own_process(
                _download_source,
                args,
                name,
                source.lang,
                goal,
                raw_path(raw_dir, name),
                quiet,
                stop,
            )
        return _download_source(*args)

    # Consume in registry order even if later sources finish first.
    with ThreadPoolExecutor(workers) if workers > 1 or on_ready else nullcontext() as pool:
        jobs = [pool.submit(download, s) for s in sources] if pool else []
        try:
            outer = tqdm(sources, desc="indirme", unit="kaynak", disable=quiet)
            for i, source in enumerate(outer):
                name = source.name
                outer.set_postfix_str(name)
                stats = jobs[i].result() if jobs else download(source)
                if stats:
                    report["sources"][name] = stats
                    if "error" in stats:
                        tqdm.write(f"HATA {name}: {stats['error']}")
                atomic_json(path, report)
                if on_ready and (not stats or "error" not in stats):
                    on_ready(name)
        finally:
            stop.set()
            for job in jobs:
                job.cancel()
    return report


def _completed_stats(source, state, chat):
    stats = dict(
        lang=source.lang,
        bytes=state["size"],
        exhausted=state["exhausted"],
        revision=state["revision"],
        generation=state["generation"],
    )
    stats["conversations" if chat else "docs"] = state["count"]
    stats["goal" if chat else "goal_bytes"] = state["limit"]
    return stats


def _download_source(root, name, goal, streams, quiet, opts, force, chat):
    import time

    source = next(s for s in SFT_SOURCES if s.name == name) if chat else get_sources([name])[0]
    stats = dict(lang=source.lang, exhausted=True, bytes=0)
    if chat:
        stats.update(conversations=0, goal=goal)
    else:
        stats.update(docs=0, goal_bytes=goal)
    bar = (
        _CountingBar(_shared_progress)
        if _shared_progress is not None
        else tqdm(
            total=goal,
            desc=name,
            unit="konuşma" if chat else "B",
            unit_scale=True,
            leave=False,
            disable=quiet,
        )
    )
    try:
        start = time.monotonic()
        state = download_parts(root, source, goal, streams, bar, opts, force, chat)
        stats = _completed_stats(source, state, chat)
        if state["revision"]:
            stats["bytes_per_s"] = state["size"] / max(0.001, time.monotonic() - start)
    except Exception as exc:
        stats["error"] = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        bar.close()
    return stats


# In a download process of its own: the byte counter its parent draws the progress bar from.
_shared_progress = None


def _report_progress_to(counter) -> None:
    """Initializer of a download process: count downloaded bytes in ``counter``."""
    global _shared_progress
    _shared_progress = counter


class _CountingBar:
    @property
    def n(self):
        return self.counter.value

    """Stands in for a progress bar in a child process: it only counts, the parent draws."""

    def __init__(self, counter) -> None:
        self.counter = counter

    def update(self, n: int) -> None:
        self.counter.value += n  # one writer (this process); the parent only reads

    def close(self) -> None:
        pass


PROGRESS_POLL = 0.5  # seconds between progress bar updates from a download process


def _in_own_process(
    fn, args: tuple, name: str, lang: str, goal: int, path: Path, quiet: bool = False, stop=None
) -> dict:
    """Run ``fn(*args)`` in a new process, which gives all its memory back when it ends.

    The child only counts the bytes it downloads in shared memory; this process draws the bar
    from that count. A bar drawn in the child could not redraw itself in a notebook (its output
    is a plain stream there, refreshed every 30 seconds, if the notebook shows it at all).

    Stopping (Ctrl+C, a notebook's stop button) ends the child at once. It may not get the
    interrupt itself (a notebook can signal its kernel only); waiting for it would mean waiting
    until the whole source is downloaded.
    """
    from concurrent.futures import ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool

    from mozaik.data.parallel import process_context

    ctx = process_context()
    counter = ctx.RawValue("q", 0)  # bytes downloaded so far, written by the child
    bar = tqdm(total=goal, desc=name, unit="B", unit_scale=True, leave=False, disable=quiet)
    pool = ProcessPoolExecutor(
        max_workers=1, mp_context=ctx, initializer=_report_progress_to, initargs=(counter,)
    )
    try:
        future = pool.submit(fn, *args)
        while not future.done():
            if stop is not None and stop.is_set():
                raise KeyboardInterrupt
            wait([future], timeout=PROGRESS_POLL)
            bar.update(counter.value - bar.n)
        return future.result()
    except BrokenProcessPool:  # killed, e.g. by the out-of-memory killer
        path.with_name(path.name + ".part").unlink(missing_ok=True)
        return {
            "lang": lang,
            "docs": 0,
            "bytes": 0,
            "goal_bytes": goal,
            "exhausted": True,
            "error": "alt süreç beklenmedik biçimde kapandı (büyük ihtimalle bellek yetmedi)",
        }
    except BaseException:  # stopped: do not wait for the child to finish its source
        _end_workers(pool)
        path.with_name(path.name + ".part").unlink(missing_ok=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        bar.close()


def _end_workers(pool) -> None:
    """Terminate the worker processes of ``pool`` and wait until they are gone."""
    processes = list((getattr(pool, "_processes", None) or {}).values())
    for process in processes:
        process.terminate()
    for process in processes:
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()


def read_raw(raw_dir: str | Path, name: str) -> Iterator[dict]:
    if (Path(raw_dir) / name / "manifest.json").exists():
        yield from read_parts(Path(raw_dir) / name)
        return
    path = raw_path(raw_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"{path} yok: önce scripts/data/download.py çalıştırın")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def raw_texts(raw_dir: str | Path) -> TextStreams:
    """A ``text_streams`` callable for :func:`~mozaik.data.prepare.prepare_pretraining`."""

    def stream(source):
        return (row["text"] for row in read_raw(raw_dir, source.name))

    stream.raw_dir = Path(raw_dir)
    return stream


def raw_conversations(raw_dir: str | Path) -> ConversationStreams:
    """A ``conversation_streams`` callable for :func:`~mozaik.data.prepare.prepare_sft`."""

    def stream(source):
        return (row["messages"] for row in read_raw(raw_dir, source.name))

    stream.raw_dir = Path(raw_dir)
    return stream


def available_sources(raw_dir: str | Path) -> list[str]:
    """Names of sources with a complete raw file."""
    return sorted(
        {p.name.removesuffix(".jsonl.gz") for p in Path(raw_dir).glob("*.jsonl.gz")}
        | {p.parent.name for p in Path(raw_dir).glob("*/manifest.json")}
    )


def expected_sources(target: str) -> list[str]:
    """Every source a target needs: its pretraining sources, or the SFT sources."""
    if target == "sft":
        return [s.name for s in SFT_SOURCES]
    return [s.name for s in get_sources(target=target)]


def missing_sources(raw_dir: str | Path, target: str) -> list[str]:
    """Sources of ``target`` without a complete raw file (not downloaded, or failed)."""
    done = set(available_sources(raw_dir)) if Path(raw_dir).exists() else set()
    return [n for n in expected_sources(target) if n not in done]


def missing_processed(data_dir: str | Path, target: str) -> list[str]:
    """Sources of ``target`` that are not in ``<data_dir>/report.json`` yet."""
    report = Path(data_dir) / "report.json"
    done = (
        set(json.loads(report.read_text(encoding="utf-8")).get("sources", {}))
        if report.exists()
        else set()
    )
    return [n for n in expected_sources(target) if n not in done]
