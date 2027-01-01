"""Processing step: clean, deduplicate and write byte shards (pretraining) or JSONL (SFT).

The input is a text or conversation stream per source; ``scripts/data/process.py`` reads it
from the raw files written by the download step (:mod:`mozaik.data.raw`).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from contextlib import closing, nullcontext
from pathlib import Path

from mozaik.data.dedup import Deduplicator
from mozaik.data.identity import identity_conversations
from mozaik.data.parallel import make_executor, prepared_stream
from mozaik.data.sft import SFT_SOURCES, Conversation, SftSource, stream_conversations, write_jsonl
from mozaik.data.shards import ShardReader, ShardWriter
from mozaik.data.sources import MB, Source, get_sources, stream_texts
from mozaik.progress import tqdm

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
    quiet: bool = False,
    workers: int = 1,
) -> dict:
    """Write ``<name>.bin/.idx`` per source and ``validation/<name>.bin/.idx``.

    Finished sources get a ``<name>.done`` marker and are skipped on the next run, so an
    interrupted run can simply be restarted. ``report.json`` records sizes and the
    sampling weight (``seen_bytes``) of every source. With ``workers`` > 1 cleaning and
    deduplication keys are computed in worker processes; the output does not change.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    report = _load_report(report_path)
    report["target"] = target
    streams = text_streams or stream_texts
    dedup = Deduplicator()
    sources = get_sources(source_names, target)

    executor = make_executor(workers)
    with executor or nullcontext():
        _prepare_sources(
            sources,
            out_dir,
            report,
            report_path,
            target,
            streams,
            dedup,
            validation_bytes,
            quiet,
            executor,
            workers,
        )
    _save_report(report_path, report)
    return report


def _seed_dedup(dedup: Deduplicator, out_dir: Path, name: str) -> None:
    """Reload fingerprints of an already finished source so cross-source dedup survives resume."""
    for prefix in (out_dir / name, out_dir / "validation" / name):
        if prefix.with_name(prefix.name + ".idx").exists():
            reader = ShardReader(prefix)
            for i in range(len(reader)):
                dedup.is_duplicate(reader.text(i))


def _prepare_sources(
    sources,
    out_dir,
    report,
    report_path,
    target,
    streams,
    dedup,
    validation_bytes,
    quiet,
    executor,
    workers,
) -> None:
    if all((out_dir / f"{source.name}.done").exists() for source in sources):
        return
    outer = tqdm(sources, desc="kaynaklar", unit="kaynak", disable=quiet)
    for source in outer:
        outer.set_postfix_str(source.name)
        done = out_dir / f"{source.name}.done"
        if done.exists():
            _seed_dedup(dedup, out_dir, source.name)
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
            closing(
                prepared_stream(
                    streams(source),
                    executor,
                    workers,
                    gutenberg=source.strip_gutenberg,
                    synthetic=source.synthetic,
                )
            ) as docs,
        ):
            for data, key in docs:
                if not data:
                    stats["dropped_clean"] += 1
                    continue
                if dedup.is_duplicate_key(key):
                    stats["dropped_dup"] += 1
                    continue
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


def prepare_sft(
    out_dir: str | Path,
    source_names: list[str] | None = None,
    conversation_streams: ConversationStreams | None = None,
    identity_count: int = 1500,
    validation_fraction: float = 0.02,
    max_bytes: int = 24_576,
    seed: int = 42,
    quiet: bool = False,
) -> dict:
    """Write ``train.jsonl`` and ``validation.jsonl`` with ``{"source", "lang", "messages"}`` rows.

    Per source: normalize, drop exact duplicates and conversations longer than ``max_bytes``
    positions (with the chat template and the default word-bounded blocks; the SFT context is
    24,576 positions), keep at most ``source.take``.
    """
    import hashlib
    import random

    from mozaik.data.sft import normalize_conversation
    from mozaik.tokenizer.chat_template import encode_chat, with_system_prompt

    out_dir = Path(out_dir)
    streams = conversation_streams or stream_conversations
    sources = [s for s in SFT_SOURCES if not source_names or s.name in source_names]
    rows: list[dict] = []
    report: dict = {"sources": {}}
    seen: set[bytes] = set()
    for source in tqdm(sources, desc="sft kaynakları", unit="kaynak", disable=quiet):
        stats = {"lang": source.lang, "conversations": 0, "target": source.take}
        stats.update(dropped_invalid=0, dropped_dup=0, dropped_long=0)
        bar = tqdm(total=source.take, desc=source.name, unit="konuşma", leave=False, disable=quiet)
        for raw in streams(source):
            conv = normalize_conversation(raw)
            if conv is None:
                stats["dropped_invalid"] += 1
                continue
            key = hashlib.blake2b(
                json.dumps(conv, ensure_ascii=False).encode("utf-8"), digest_size=16
            ).digest()
            if key in seen:
                stats["dropped_dup"] += 1
                continue
            seen.add(key)
            if len(encode_chat(with_system_prompt(conv))) > max_bytes:
                stats["dropped_long"] += 1
                continue
            rows.append({"source": source.name, "lang": source.lang, "messages": conv})
            stats["conversations"] += 1
            bar.update(1)
            if stats["conversations"] >= source.take:
                break
        bar.close()
        stats["short"] = stats["conversations"] < source.take
        report["sources"][source.name] = stats
    identity = identity_conversations(identity_count, seed=seed)
    rows += [{"source": "identity", "lang": "mixed", "messages": c} for c in identity]
    report["sources"]["identity"] = {"lang": "mixed", "conversations": len(identity)}

    random.Random(seed).shuffle(rows)
    n_val = max(1, int(len(rows) * validation_fraction)) if rows else 0
    report["validation"] = write_jsonl(out_dir / "validation.jsonl", rows[:n_val])
    report["train"] = write_jsonl(out_dir / "train.jsonl", rows[n_val:])
    _save_report(out_dir / "report.json", report)
    return report
