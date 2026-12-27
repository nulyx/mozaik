"""Data preparation: stream sources, clean, deduplicate and write byte shards."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from tqdm.auto import tqdm

from mozaik.data.cleaning import clean_document
from mozaik.data.dedup import Deduplicator
from mozaik.data.identity import identity_conversations
from mozaik.data.sft import SFT_SOURCES, Conversation, SftSource, stream_conversations, write_jsonl
from mozaik.data.shards import ShardWriter
from mozaik.data.sources import MB, Source, get_sources, stream_texts

TextStreams = Callable[[Source], Iterable[str]]
ConversationStreams = Callable[[SftSource], Iterable[Conversation]]


def _load_report(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"target": None, "sources": {}}


def _save_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_pretraining(
    out_dir: str | Path,
    target: str = "pilot",
    source_names: list[str] | None = None,
    text_streams: TextStreams | None = None,
    validation_bytes: int = 1 * MB,
    near_dedup: bool = True,
    quiet: bool = False,
) -> dict:
    """Write ``<name>.bin/.idx`` per source and ``validation/<name>.bin/.idx``.

    Finished sources get a ``<name>.done`` marker and are skipped on the next run, so an
    interrupted run can simply be restarted. ``report.json`` records sizes and the
    sampling weight (``seen_bytes``) of every source.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    report = _load_report(report_path)
    report["target"] = target
    streams = text_streams or stream_texts
    dedup = Deduplicator(near=near_dedup)
    sources = get_sources(source_names)

    outer = tqdm(sources, desc="kaynaklar", unit="kaynak", disable=quiet)
    for source in outer:
        outer.set_postfix_str(source.name)
        done = out_dir / f"{source.name}.done"
        if done.exists():
            continue
        goal = source.target_bytes(target)
        stats = {
            "lang": source.lang,
            "docs": 0,
            "bytes": 0,
            "val_docs": 0,
            "val_bytes": 0,
            "dropped_clean": 0,
            "dropped_dup": 0,
        }
        bar = tqdm(
            total=goal + validation_bytes,
            desc=source.name,
            unit="B",
            unit_scale=True,
            leave=False,
            disable=quiet,
        )
        with (
            ShardWriter(out_dir / source.name) as train,
            ShardWriter(out_dir / "validation" / source.name) as val,
        ):
            for raw in streams(source):
                text = clean_document(
                    raw, gutenberg=source.strip_gutenberg, synthetic=source.synthetic
                )
                if not text:
                    stats["dropped_clean"] += 1
                    continue
                if dedup.is_duplicate(text):
                    stats["dropped_dup"] += 1
                    continue
                data = text.encode("utf-8")
                if val.num_bytes < validation_bytes:
                    val.write(data)
                    stats["val_docs"] += 1
                    stats["val_bytes"] += len(data)
                else:
                    train.write(data)
                    stats["docs"] += 1
                    stats["bytes"] += len(data)
                bar.update(len(data))
                if train.num_bytes >= goal:
                    break
        bar.close()
        stats["target_bytes"] = goal
        stats["short"] = stats["bytes"] < goal
        stats["seen_bytes"] = stats["bytes"] * source.epochs_for(target)
        report["sources"][source.name] = stats
        _save_report(report_path, report)
        done.touch()
    _save_report(report_path, report)
    return report


def prepare_sft(
    out_dir: str | Path,
    source_names: list[str] | None = None,
    conversation_streams: ConversationStreams | None = None,
    identity_count: int = 1500,
    validation_fraction: float = 0.02,
    seed: int = 42,
    quiet: bool = False,
) -> dict:
    """Write ``train.jsonl`` and ``validation.jsonl`` with ``{"source", "lang", "messages"}`` rows."""
    import random

    out_dir = Path(out_dir)
    streams = conversation_streams or stream_conversations
    sources = [s for s in SFT_SOURCES if not source_names or s.name in source_names]
    rows: list[dict] = []
    report: dict = {"sources": {}}
    for source in tqdm(sources, desc="sft kaynakları", disable=quiet):
        taken = 0
        for conv in _take(streams(source), source.take):
            rows.append({"source": source.name, "lang": source.lang, "messages": conv})
            taken += 1
        report["sources"][source.name] = {
            "lang": source.lang,
            "conversations": taken,
            "target": source.take,
        }
    identity = identity_conversations(identity_count, seed=seed)
    rows += [{"source": "identity", "lang": "mixed", "messages": c} for c in identity]
    report["sources"]["identity"] = {"lang": "mixed", "conversations": len(identity)}

    random.Random(seed).shuffle(rows)
    n_val = max(1, int(len(rows) * validation_fraction)) if rows else 0
    report["validation"] = write_jsonl(out_dir / "validation.jsonl", rows[:n_val])
    report["train"] = write_jsonl(out_dir / "train.jsonl", rows[n_val:])
    _save_report(out_dir / "report.json", report)
    return report


def _take(it: Iterable[Conversation], n: int) -> Iterator[Conversation]:
    for i, x in enumerate(it):
        if i >= n:
            return
        yield x
