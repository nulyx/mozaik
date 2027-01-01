"""Download step: stream sources from the Hugging Face Hub into raw, gzipped JSONL files.

Downloading and processing are separate steps (``scripts/data/download.py`` and
``scripts/data/process.py``). The raw files keep the text as it came from the source
(after picking the text fields), so processing can be repeated with other cleaning or
deduplication settings without downloading again.

Layout of a raw directory::

    <raw_dir>/<source>.jsonl.gz    one {"text": ...} (or {"messages": [...]}) per line
    <raw_dir>/download.json        per source: documents, bytes, goal, exhausted
"""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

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


def _save(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_rows(path: Path, rows: Iterator[dict]) -> None:
    """Write to ``<path>.part`` and rename at the end, so a file is either complete or absent."""
    part = path.with_name(path.name + ".part")
    with gzip.open(part, "wt", encoding="utf-8", compresslevel=5) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(part, path)


def download_pretraining(
    raw_dir: str | Path,
    target: str = "pilot",
    source_names: list[str] | None = None,
    text_streams: TextStreams | None = None,
    validation_bytes: int = 1 * MB,
    overfetch: float = DEFAULT_OVERFETCH,
    force: bool = False,
    quiet: bool = False,
    isolate: bool | None = None,
) -> dict:
    """Stream ``(target bytes + validation bytes) x overfetch`` of raw text per source.

    Sources whose raw file already exists are skipped (unless ``force``), so an
    interrupted download can be restarted. With ``isolate`` (the default for the real
    Hugging Face streams) every source is downloaded in a process of its own: the memory the
    streaming libraries keep is given back when the source ends, instead of piling up.
    ``text_streams`` must then be picklable (a module-level function).
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    report_path = raw_dir / "download.json"
    report = _load(report_path)
    report.update(target=target, overfetch=overfetch)
    streams = text_streams or stream_texts
    if isolate is None:
        isolate = text_streams is None

    outer = tqdm(get_sources(source_names, target), desc="indirme", unit="kaynak", disable=quiet)
    for source in outer:
        outer.set_postfix_str(source.name)
        path = raw_path(raw_dir, source.name)
        if path.exists() and not force:
            continue
        goal = int((source.target_bytes(target) + validation_bytes) * overfetch)
        args = (path, source.name, goal, streams, quiet)
        if isolate:
            stats = _in_own_process(
                _download_text_source, args, source.name, source.lang, goal, path, quiet
            )
            if "error" in stats:  # the child does not print: a notebook may not show its output
                tqdm.write(f"HATA {source.name}: {stats['error']}")
        else:
            stats = _download_text_source(*args)
        report["sources"][source.name] = stats
        _save(report_path, report)
    _save(report_path, report)
    return report


# In a download process of its own: the byte counter its parent draws the progress bar from.
_shared_progress = None


def _report_progress_to(counter) -> None:
    """Initializer of a download process: count downloaded bytes in ``counter``."""
    global _shared_progress
    _shared_progress = counter


class _CountingBar:
    """Stands in for a progress bar in a child process: it only counts, the parent draws."""

    def __init__(self, counter) -> None:
        self.counter = counter

    def update(self, n: int) -> None:
        self.counter.value += n  # one writer (this process); the parent only reads

    def close(self) -> None:
        pass


def _download_text_source(
    path: Path, name: str, goal: int, streams: TextStreams, quiet: bool
) -> dict:
    """Download one source into ``path``; returns its stats (runs in a child process too)."""
    source = get_sources([name])[0]
    stats = {"lang": source.lang, "docs": 0, "bytes": 0, "goal_bytes": goal, "exhausted": True}
    if _shared_progress is not None:
        bar = _CountingBar(_shared_progress)
    else:
        bar = tqdm(total=goal, desc=name, unit="B", unit_scale=True, leave=False, disable=quiet)

    def rows() -> Iterator[dict]:
        for text in streams(source):
            n = len(text.encode("utf-8"))
            stats["docs"] += 1
            stats["bytes"] += n
            bar.update(n)
            yield {"text": text}
            if stats["bytes"] >= goal:
                stats["exhausted"] = False
                return

    _download_one(path, rows, stats, bar, name)
    return stats


PROGRESS_POLL = 0.5  # seconds between progress bar updates from a download process


def _in_own_process(
    fn, args: tuple, name: str, lang: str, goal: int, path: Path, quiet: bool = False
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


def _download_one(path: Path, rows, stats: dict, bar, name: str) -> None:
    """Write one source; on any error keep going with the next source and record why."""
    try:
        _write_rows(path, rows())
    except Exception as exc:  # network, missing config, bad file: one source must not stop the rest
        path.with_name(path.name + ".part").unlink(missing_ok=True)
        stats["error"] = f"{type(exc).__name__}: {exc}"[:500]
        if _shared_progress is None:  # in a download process of its own the parent reports it
            tqdm.write(f"HATA {name}: {stats['error']}")
    finally:
        bar.close()


def download_sft(
    raw_dir: str | Path,
    source_names: list[str] | None = None,
    conversation_streams: ConversationStreams | None = None,
    overfetch: float = 1.2,
    force: bool = False,
    quiet: bool = False,
) -> dict:
    """Stream ``take x overfetch`` conversations per SFT source into raw files."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    report_path = raw_dir / "download.json"
    report = _load(report_path)
    report.update(target="sft", overfetch=overfetch)
    streams = conversation_streams or stream_conversations
    sources = [s for s in SFT_SOURCES if not source_names or s.name in source_names]

    outer = tqdm(sources, desc="indirme", unit="kaynak", disable=quiet)
    for source in outer:
        outer.set_postfix_str(source.name)
        path = raw_path(raw_dir, source.name)
        if path.exists() and not force:
            continue
        goal = int(source.take * overfetch)
        stats = {"lang": source.lang, "conversations": 0, "goal": goal, "exhausted": True}
        bar = tqdm(total=goal, desc=source.name, unit="konuşma", leave=False, disable=quiet)

        def rows(source=source, stats=stats, bar=bar, goal=goal) -> Iterator[dict]:
            for conv in streams(source):
                stats["conversations"] += 1
                bar.update(1)
                yield {"messages": conv}
                if stats["conversations"] >= goal:
                    stats["exhausted"] = False
                    return

        _download_one(path, rows, stats, bar, source.name)
        report["sources"][source.name] = stats
        _save(report_path, report)
    _save(report_path, report)
    return report


def read_raw(raw_dir: str | Path, name: str) -> Iterator[dict]:
    path = raw_path(raw_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"{path} yok: önce scripts/data/download.py çalıştırın")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def raw_texts(raw_dir: str | Path) -> TextStreams:
    """A ``text_streams`` callable for :func:`~mozaik.data.prepare.prepare_pretraining`."""
    return lambda source: (row["text"] for row in read_raw(raw_dir, source.name))


def raw_conversations(raw_dir: str | Path) -> ConversationStreams:
    """A ``conversation_streams`` callable for :func:`~mozaik.data.prepare.prepare_sft`."""
    return lambda source: (row["messages"] for row in read_raw(raw_dir, source.name))


def available_sources(raw_dir: str | Path) -> list[str]:
    """Names of sources with a complete raw file."""
    return sorted(p.name.removesuffix(".jsonl.gz") for p in Path(raw_dir).glob("*.jsonl.gz"))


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
