"""Restartable compressed raw records with revision and cursor tracking."""

import gzip
import hashlib
import io
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from mozaik.data.integrity import atomic_json, check_space, digest


@dataclass(frozen=True)
class DownloadOptions:
    part_bytes: int = 64 << 20
    compression: str = "gzip"
    level: int = 1
    retries: int = 3
    seed: int = 42
    timeout: int = 60
    adaptive: bool = False
    workers: int = 1
    ram_gb: float | None = None

    def __post_init__(self):
        if self.ram_gb is not None and self.ram_gb <= 0:
            raise ValueError("Expected positive RAM budget")
        if self.part_bytes < 1 or self.workers < 1 or self.timeout <= 0 or self.retries < 0:
            raise ValueError("Invalid download limits")
        if self.compression not in ("gzip", "zstd") or not 0 <= self.level <= 9:
            raise ValueError("Expected gzip or zstd and a level from 0 to 9")


def _open(path, mode, codec, level=1):
    if codec == "gzip":
        return gzip.open(path, mode, compresslevel=level)
    try:
        from compression import zstd

        return zstd.open(path, mode, **({"level": level} if "w" in mode else {}))
    except ImportError:
        import zstandard

        stream = zstandard.open(
            path, mode, **({"cctx": zstandard.ZstdCompressor(level=level)} if "w" in mode else {})
        )
        # python-zstandard returns a raw ZstdDecompressionReader in binary read mode, which lacks
        # readline()/line iteration; wrap it so binary line reads work on Python <3.14.
        return io.BufferedReader(stream) if "r" in mode and "b" in mode else stream


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_parts(root: Path):
    manifest = metadata(root / "manifest.json")
    if not manifest.get("complete"):
        raise ValueError(f"Incomplete source {root}")
    for part in manifest["parts"]:
        file = root / part["file"]
        if digest(file) != part["sha256"]:
            raise ValueError(f"Checksum mismatch: {file}")
        with _open(file, "rb", manifest["compression"]) as f:
            for i, line in enumerate(f):
                try:
                    yield json.loads(line)
                except (ValueError, UnicodeError):
                    with (root / "rejected.jsonl").open("a", encoding="utf-8") as bad:
                        bad.write(
                            json.dumps(
                                dict(file=file.name, line=i + 1, raw=line.decode(errors="replace"))
                            )
                            + "\n"
                        )


def retry(fn, retries):
    for i in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            if i == retries or not (
                status in (408, 429, 500, 502, 503, 504)
                or isinstance(exc, (ConnectionError, TimeoutError))
                or type(exc).__name__
                in (
                    "ConnectError",
                    "ReadTimeout",
                    "ConnectTimeout",
                    "ReadError",
                    "RemoteProtocolError",
                )
            ):
                raise
            wait = getattr(response, "headers", {}).get("Retry-After", "")
            time.sleep(int(wait) if str(wait).isdigit() else min(30, 2**i))


def download_parts(root, source, goal, streams, bar, opts, force=False, chat=False):
    from mozaik.data.cleaning import clean_document
    from mozaik.data.sft import stream_conversations
    from mozaik.data.sources import stream_texts

    root.mkdir(parents=True, exist_ok=True)
    work = root / "progress.json"
    final = root / "manifest.json"
    saved = {} if force else metadata(work)
    real = streams is stream_texts or streams is stream_conversations
    revision = saved.get("revision")
    if real:
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = str(opts.timeout)
    if real and not revision:
        from huggingface_hub import HfApi

        revision = retry(
            lambda: HfApi().dataset_info(source.hf_id, timeout=opts.timeout).sha, opts.retries
        )
    config = dict(
        seed=opts.seed,
        revision=revision,
        compression=opts.compression,
        goal=goal,
        dataset=source.hf_id,
        adaptive=opts.adaptive,
        chat=chat,
    )
    if saved and any(saved.get(k) != v for k, v in config.items()):
        raise ValueError("Partial download settings changed, use --force")
    state = saved or dict(
        **config,
        parts=[],
        generation=metadata(final).get("generation", 0) + 1,
        count=0,
        size=0,
        accepted=0,
        limit=goal,
    )
    atomic_json(work, state)
    for part in state["parts"]:
        if digest(root / part["file"]) != part["sha256"]:
            raise ValueError(f"Corrupt raw part {part['file']}")

    def run():
        # For streaming adapters without random access, replay only to the committed cursor.
        rows = iter(streams(source, seed=opts.seed, revision=revision) if real else streams(source))

        def encode(row):
            return (
                json.dumps({"messages" if chat else "text": row}, ensure_ascii=False) + "\n"
            ).encode()

        for part in state["parts"]:
            checksum = hashlib.sha256()
            for _ in range(part["rows"]):
                checksum.update(encode(next(rows)))
            if checksum.hexdigest() != part["raw"]:
                raise ValueError("Source order changed during resume")
        done = False
        while not done and (state["count"] if chat else state["size"]) < state["limit"]:
            check_space(root, opts.part_bytes)
            suffix = "gz" if opts.compression == "gzip" else "zst"
            file = root / f"{state['generation']}-{len(state['parts']):06d}.jsonl.{suffix}"
            tmp = file.with_suffix(".part")
            size = count = written = accepted = 0
            checksum = hashlib.sha256()
            with _open(tmp, "wb", opts.compression, opts.level) as f:
                while written < opts.part_bytes:
                    try:
                        row = next(rows)
                    except StopIteration:
                        done = True
                        break
                    raw = encode(row)
                    n = len(raw) if chat else len(row.encode())
                    size += n
                    count += 1
                    checksum.update(raw)
                    f.write(raw)
                    written += len(raw)
                    if opts.adaptive and not chat and state["size"] < 4 << 20:
                        accepted += len(
                            clean_document(
                                row, gutenberg=source.strip_gutenberg, synthetic=source.synthetic
                            ).encode()
                        )
                    value = state["count"] + count if chat else state["size"] + size
                    if value > bar.n:
                        bar.update(value - bar.n)
                    if value >= state["limit"] or (
                        opts.adaptive and not chat and state["size"] < 4 << 20 <= value
                    ):
                        break
            if not count:
                tmp.unlink()
                break
            tmp.replace(file)
            state["parts"].append(
                dict(file=file.name, rows=count, sha256=digest(file), raw=checksum.hexdigest())
            )
            state["count"] += count
            state["size"] += size
            state["accepted"] += accepted
            if opts.adaptive and not chat and len(state["parts"]) == 1:
                ratio = state["accepted"] / max(1, state["size"])
                state["limit"] = int(goal * min(3.0, 1.05 / max(0.01, ratio)))
            atomic_json(work, state)
        return done

    exhausted = retry(run, opts.retries)
    state.update(complete=True, exhausted=exhausted)
    previous = metadata(final)
    atomic_json(final, state)
    for part in previous.get("parts", []):
        old = root / part["file"]
        if (
            old.parent == root
            and old.name.startswith(str(previous["generation"]) + "-")
            and previous["generation"] != state["generation"]
        ):
            old.unlink(missing_ok=True)
    work.unlink(missing_ok=True)
    return state
