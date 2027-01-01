"""Processing step: clean, deduplicate and write byte shards (pretraining) or JSONL (SFT).

The input is a text or conversation stream per source; ``scripts/data/process.py`` reads it
from the raw files written by the download step (:mod:`mozaik.data.raw`).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mozaik.data.dedup import DiskDeduplicator
from mozaik.data.identity import identity_conversations
from mozaik.data.integrity import atomic_json, digest, verify
from mozaik.data.parallel import make_executor, prepared_stream
from mozaik.data.sft import SFT_SOURCES, Conversation, SftSource, stream_conversations
from mozaik.data.shards import ShardReader, ShardWriter
from mozaik.data.sources import MB, Source, get_sources, stream_texts
from mozaik.progress import tqdm
from mozaik.tokenizer.layout import DEFAULT_LAYOUT

TextStreams = Callable[[Source], Iterable[str]]
ConversationStreams = Callable[[SftSource], Iterable[Conversation]]


def _load_report(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"target": None, "sources": {}}


def _save_report(path: Path, report: dict) -> None:
    atomic_json(path, report)


def prepare_pretraining(
    out_dir: str | Path,
    target: str = "pilot",
    source_names: list[str] | None = None,
    text_streams: TextStreams | None = None,
    validation_bytes: int = 1 * MB,
    quiet: bool = False,
    workers: int = 1,
    session: DiskDeduplicator | None = None,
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
    if report.get("target") not in (None, target):
        raise ValueError("Use a separate output directory for each target")
    report["target"] = target
    streams = text_streams or stream_texts
    valid = {s.name for s in get_sources(target=target)}
    report["sources"] = {n: v for n, v in report["sources"].items() if n in valid}
    report["schema"] = 2
    dedup = session if session is not None else DiskDeduplicator()
    sources = get_sources(source_names, target)

    executor = make_executor(workers)
    with nullcontext() if session is not None else closing(dedup), executor or nullcontext():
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
    _rebalance(report)
    _save_report(report_path, report)
    return report


def _seed_dedup(dedup, out_dir, name):
    from mozaik.data.dedup import fingerprint

    path = out_dir / f"{name}.hash"
    if path.exists():
        with path.open("rb") as f:
            while key := f.read(16):
                if len(key) != 16:
                    raise ValueError(f"Truncated key in {path}")
                dedup.is_duplicate_key(key)
    else:
        for prefix in (out_dir / name, out_dir / "validation" / name):
            reader = ShardReader(prefix)
            for i in range(len(reader)):
                dedup.is_duplicate_key(fingerprint(reader.text(i)))


def _rebalance(report):
    """Allocate missing source budget within a language, then restore equal shares."""
    sources = report["sources"]
    for entry in sources.values():
        entry["weight"] = entry["seen_bytes"]
    groups = {lang: [s for s in sources.values() if s["lang"] == lang] for lang in ("tr", "en")}
    if all(sum(s["seen_bytes"] for s in group) > 0 for group in groups.values()):
        for group in groups.values():
            total = sum(s["seen_bytes"] for s in group)
            for s in group:
                s["weight"] = s["seen_bytes"] / total / 2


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
    pending = {
        source.name
        for source in sources
        if not (out_dir / f"{source.name}.done").exists() or source.name not in report["sources"]
    }
    for name, meta in report["sources"].items():
        if name not in pending and name not in dedup.loaded:
            verify(out_dir, meta.get("hashes", {}))
            if pending:
                _seed_dedup(dedup, out_dir, name)
                dedup.loaded.add(name)
    if not pending:
        return
    outer = tqdm(sources, desc="kaynaklar", unit="kaynak", disable=quiet)
    for source in outer:
        outer.set_postfix_str(source.name)
        done = out_dir / f"{source.name}.done"
        if source.name not in pending:
            continue
        import time

        start = time.monotonic()
        goal = source.target_bytes(target)
        stats = {
            "lang": source.lang,
            "cleaning_version": 1,
            "validation_goal": validation_bytes,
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
        with TemporaryDirectory(dir=out_dir) as tmp:
            stage = Path(tmp)
            with (
                (stage / f"{source.name}.hash").open("wb") as hashes,
                ShardWriter(stage / source.name) as train,
                ShardWriter(stage / "validation" / source.name) as val,
                ShardWriter(stage / (source.name + ".lengths")) as lengths,
                ShardWriter(stage / "validation" / (source.name + ".lengths")) as val_lengths,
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
                    hashes.write(key)
                    block_sizes = np.concatenate(
                        list(DEFAULT_LAYOUT.block_lengths(np.frombuffer(data, np.uint8)))
                    )
                    (val_lengths if val.num_bytes < validation_bytes else lengths).write(
                        block_sizes
                    )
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
            stats["hashes"] = {}
            for file in sorted(stage.rglob("*.*")):
                rel = (
                    str(file.relative_to(stage))
                    .replace(".lengths.bin", ".blocks")
                    .replace(".lengths.idx", ".bidx")
                )
                stats["hashes"][rel] = digest(file)
                (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                file.replace(out_dir / rel)
        bar.close()
        if hasattr(streams, "raw_dir"):
            from mozaik.data.parts import metadata

            meta = metadata(streams.raw_dir / source.name / "manifest.json")
            stats.update(revision=meta.get("revision"), seed=meta.get("seed"))
            atomic_json(
                out_dir / f"{source.name}.speed.json",
                dict(accepted_bytes_per_s=train.num_bytes / max(0.001, time.monotonic() - start)),
            )
        stats["target_bytes"] = goal
        stats["short"] = stats["bytes"] < goal
        stats["seen_bytes"] = stats["bytes"] * source.epochs_for(target)
        report["sources"][source.name] = stats
        _rebalance(report)
        _save_report(report_path, report)
        done.touch()
        dedup.loaded.add(source.name)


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
    from tempfile import TemporaryDirectory

    from mozaik.data.sft import EncodedWriter, normalize_conversation
    from mozaik.tokenizer.chat_template import encode_chat, with_system_prompt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    streams = conversation_streams or stream_conversations
    sources = [s for s in SFT_SOURCES if not source_names or s.name in source_names]
    selected = {s.name for s in sources}
    if not selected:
        raise ValueError("No matching SFT sources")
    report = {"sources": {}, "seed": seed, "max_bytes": max_bytes, "target": "sft", "schema": 2}
    seen = set()
    rows = []
    with TemporaryDirectory(dir=out_dir) as tmp:
        stage = Path(tmp)
        with (stage / "spool").open("w+b") as spool:

            def add(name, lang, conv, identity=False):
                key = hashlib.blake2b(
                    json.dumps(conv, sort_keys=True, ensure_ascii=False).encode(), digest_size=16
                ).digest()
                if key in seen:
                    return "dropped_dup"
                enc = encode_chat(with_system_prompt(conv))
                if len(enc) > max_bytes:
                    return "dropped_long"
                if not identity:
                    seen.add(key)
                row = {"source": name, "lang": lang, "messages": conv}
                raw = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                rows.append((spool.tell(), len(raw), len(enc), identity))
                spool.write(raw)
                spool.write(np.asarray(enc.ids, dtype=np.uint16).tobytes())
                spool.write(bytes(enc.mask))
                return None

            if source_names and (out_dir / "report.json").exists():
                old = _load_report(out_dir / "report.json")
                for split in ("train", "validation"):
                    with (out_dir / f"{split}.jsonl").open(encoding="utf-8") as f:
                        for line in f:
                            row = json.loads(line)
                            name = row["source"]
                            if name not in selected and name != "identity":
                                stats = report["sources"].setdefault(
                                    name, {**old["sources"][name], "conversations": 0}
                                )
                                if not add(name, row["lang"], row["messages"]):
                                    stats["conversations"] += 1
            for source in tqdm(sources, desc="sft kaynakları", unit="kaynak", disable=quiet):
                stats = dict(
                    lang=source.lang,
                    conversations=0,
                    target=source.take,
                    dropped_invalid=0,
                    dropped_dup=0,
                    dropped_long=0,
                )
                if hasattr(streams, "raw_dir"):
                    from mozaik.data.parts import metadata

                    meta = metadata(streams.raw_dir / source.name / "manifest.json")
                    stats.update(revision=meta.get("revision"), source_seed=meta.get("seed"))
                for raw in streams(source):
                    conv = normalize_conversation(raw)
                    reason = add(source.name, source.lang, conv) if conv else "dropped_invalid"
                    if reason:
                        stats[reason] += 1
                        continue
                    stats["conversations"] += 1
                    if stats["conversations"] >= source.take:
                        break
                stats["short"] = stats["conversations"] < source.take
                report["sources"][source.name] = stats
            rng = random.Random(seed)
            rng.shuffle(rows)
            n_val = (
                min(max(0, len(rows) - 1), max(1, int(len(rows) * validation_fraction)))
                if validation_fraction
                else 0
            )
            val, rows = rows[:n_val], rows[n_val:]
            before = len(rows)
            for conv in identity_conversations(identity_count, seed=seed):
                add("identity", "mixed", conv, True)
            report["sources"]["identity"] = dict(lang="mixed", conversations=len(rows) - before)
            rng.shuffle(rows)
            for split, items in (("train", rows), ("validation", val)):
                with (
                    (stage / f"{split}.jsonl").open("wb") as f,
                    EncodedWriter(stage / split) as cache,
                ):
                    for offset, size, n, _ in items:
                        spool.seek(offset)
                        f.write(spool.read(size))
                        cache.append(spool.read(n * 2), spool.read(n))
                report[split] = len(items)
        report["hashes"] = {}
        for path in stage.glob("*.*"):
            report["hashes"][path.name] = digest(path)
            path.replace(out_dir / path.name)
        _save_report(out_dir / "report.json", report)
    return report
