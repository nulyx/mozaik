"""Byte fairness, bounded encoding, source integrity and resumable ingestion."""

import json
import sys

import numpy as np
import pytest

from mozaik.data.loader import PretrainStream, load_mixture
from mozaik.data.parts import DownloadOptions
from mozaik.data.prepare import prepare_pretraining, prepare_sft
from mozaik.data.raw import download_pretraining, read_raw
from mozaik.data.sft import MappedItems, SftDataset, read_jsonl
from mozaik.data.shards import ShardReader, ShardWriter
from mozaik.data.sources import _row_bytes
from mozaik.tokenizer import BOS_ID, DEFAULT_LAYOUT, EOS_ID


def test_byte_fairness_and_rank_coverage(tmp_path):
    for name, size in (("a", 50), ("b", 500)):
        with ShardWriter(tmp_path / name) as w:
            for i in range(120):
                w.write(bytes([i]) * size)
    entries = load_mixture(tmp_path, dict(a=1, b=1))
    stream = PretrainStream(entries, 240)
    next(stream.batches(100))
    a, b = stream.bytes_per_source
    assert abs(a - b) <= 500
    assert _row_bytes({"text": "ş" * 8}) == 16
    seen = set()
    for rank in range(4):
        stream = PretrainStream(entries[:1], 240, rank=rank, world_size=4)
        docs = {stream._next_index()[1] for _ in range(30)}
        assert not docs & seen
        seen.update(docs)
    assert len(seen) == 120


def test_indexed_layout_matches_reference():
    rng = np.random.default_rng(11)
    for n in (0, 1, 22, 23, 65534, 65535, 65536, 65537, 150000):
        data = rng.choice(np.array([32, 10, 9, 31, 0, 255, 128], np.uint8), n)
        lengths = np.concatenate(list(DEFAULT_LAYOUT.block_lengths(data)))
        expected = DEFAULT_LAYOUT.arrange(np.concatenate(([BOS_ID], data, [EOS_ID])))[0]
        assert np.array_equal(DEFAULT_LAYOUT.document(data, lengths), expected)
        assert np.array_equal(DEFAULT_LAYOUT.document(data), expected)


def test_preserve_other_source_validation_on_partial_rebuild(tmp_path):
    common = " ".join(f"word{i}" for i in range(70))

    def texts(s):
        return (
            [common, "tr " + common]
            if s.name == "wiki_tr"
            else ["val " + common, common, "en " + common]
        )

    for names in [["wiki_tr", "wiki_en"], ["wiki_en"]]:
        if len(names) == 1:
            (tmp_path / "wiki_en.done").unlink()
        report = prepare_pretraining(tmp_path, "base", names, texts, 1, quiet=True)
        assert report["sources"]["wiki_en"]["dropped_dup"] == 1
        assert ShardReader(tmp_path / "wiki_en").text(0) == "en " + common
        assert (tmp_path / "wiki_en.hash").stat().st_size == 32
        assert report["sources"]["wiki_tr"]["weight"] == 0.5
    with ShardWriter(tmp_path / "obsolete") as w:
        w.write(b"test")
    assert len(load_mixture(tmp_path)) == 2
    (tmp_path / "wiki_en.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="Checksum"):
        prepare_pretraining(tmp_path, "base", names, texts, 1, quiet=True)


def test_cached_sft_no_leaks_or_lost_sources(tmp_path):
    def convs(s):
        for i in range(15):
            yield [
                {"role": "user", "content": s.name + str(i)},
                {"role": "assistant", "content": "answer"},
            ]

    for names in [["aya_tr", "dolly_en"], ["aya_tr"]]:
        prepare_sft(tmp_path, names, convs, identity_count=100, validation_fraction=0.3, quiet=True)
        train = read_jsonl(tmp_path / "train.jsonl")
        val = read_jsonl(tmp_path / "validation.jsonl")
        assert len(val) == 9 and len(train) == 121
        assert {r["source"] for r in train + val} == {"aya_tr", "dolly_en", "identity"}
        assert not any(r["source"] == "identity" or r in train for r in val)
        ds = SftDataset.from_jsonl(tmp_path / "train.jsonl", 1024)
        assert isinstance(ds.items, MappedItems)
        expected = SftDataset([r["messages"] for r in train], 1024)
        assert all(
            np.array_equal(a, b) for a, b in zip(ds.items[0], expected.items[0], strict=True)
        )
        packed = SftDataset.from_jsonl(tmp_path / "train.jsonl", 1024, pack=True)
        assert len(packed) < len(ds)


@pytest.mark.parametrize("codec", ["gzip", "zstd"])
def test_resume_parts_and_checksum(tmp_path, codec):
    if codec == "zstd" and sys.version_info < (3, 14):
        pytest.importorskip("zstandard")
    docs = ["ş" * 100 + str(i) for i in range(9)]

    def interrupted(source):
        yield from docs[:4]
        raise ConnectionError("offline")

    def run(stream):
        return download_pretraining(
            tmp_path,
            "base",
            ["wiki_en"],
            stream,
            quiet=True,
            options=DownloadOptions(part_bytes=100, compression=codec, retries=0),
        )

    assert "error" in run(interrupted)["sources"]["wiki_en"]
    root = tmp_path / "wiki_en"
    partial = json.loads((root / "progress.json").read_text())
    assert partial["count"] == 4
    path = root / partial["parts"][0]["file"]
    timestamp = path.stat().st_mtime_ns
    run(lambda _: docs)
    assert timestamp == path.stat().st_mtime_ns
    assert [r["text"] for r in read_raw(tmp_path, "wiki_en")] == docs
    path.write_bytes(b"oops")
    with pytest.raises(ValueError, match="Checksum"):
        list(read_raw(tmp_path, "wiki_en"))


def test_retry_and_pipeline_order(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.parts.time.sleep", lambda _: None)
    monkeypatch.setattr("mozaik.data.parallel.available_memory", lambda: 4 << 30)
    called = []
    ready = []

    def texts(s):
        called.append(s.name)
        if s.name == "wiki_tr" and called.count(s.name) == 1:
            raise TimeoutError
        yield s.name

    download_pretraining(
        tmp_path,
        "base",
        ["wiki_tr", "wiki_en"],
        texts,
        quiet=True,
        options=DownloadOptions(workers=2, adaptive=True),
        on_ready=ready.append,
    )
    assert ready == ["wiki_tr", "wiki_en"] and called.count("wiki_tr") == 2


def test_shared_preparation_session(tmp_path):
    from contextlib import closing

    from mozaik.data.dedup import DiskDeduplicator

    common = " ".join(f"common{i}" for i in range(100))
    with closing(DiskDeduplicator()) as session:
        for name in ["wiki_tr", "wiki_en"]:
            report = prepare_pretraining(
                tmp_path,
                "base",
                [name],
                lambda s: [common, s.name + " " + common],
                0,
                quiet=True,
                session=session,
            )
    assert report["sources"]["wiki_en"]["dropped_dup"] == 1


def test_resume_replacement_with_previous_manifest(tmp_path):
    def run(stream, force=False):
        return download_pretraining(
            tmp_path,
            "base",
            ["wiki_en"],
            stream,
            quiet=True,
            force=force,
            options=DownloadOptions(part_bytes=1, retries=0),
        )["sources"]["wiki_en"]

    def interrupted(source):
        yield "updated"
        raise TimeoutError

    run(lambda _: ["old"])
    assert "error" in run(interrupted, force=True)
    assert [row["text"] for row in read_raw(tmp_path, "wiki_en")] == ["old"]
    stats = run(lambda _: ["updated", "more"])
    assert stats["docs"] == 2 and stats["generation"] == 2
    assert [row["text"] for row in read_raw(tmp_path, "wiki_en")] == ["updated", "more"]
    (tmp_path / "download.json").unlink()
    assert run(lambda _: pytest.fail("no network needed")) == stats


def test_zstandard_fallback_wraps_raw_reader_for_line_iteration(tmp_path, monkeypatch):
    import builtins
    import io
    import types
    from pathlib import Path

    from mozaik.data.parts import _open

    path = tmp_path / "sample.zst"
    path.write_bytes(b'{"text": "a"}\n{"text": "b"}\n')

    class RawOnlyReader(io.RawIOBase):
        def __init__(self, data: bytes):
            self._buf = io.BytesIO(data)

        def readable(self):
            return True

        def readinto(self, b):
            return self._buf.readinto(b)

        def readline(self, size=-1):
            raise io.UnsupportedOperation("readline")

    fake_zstd = types.SimpleNamespace(
        open=lambda p, mode="rb", **kw: RawOnlyReader(Path(p).read_bytes()),
        ZstdCompressor=lambda level=1: level,
    )
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "compression":
            raise ImportError("no stdlib compression")
        if name == "zstandard":
            return fake_zstd
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with _open(path, "rb", "zstd") as f:
        assert list(f) == [b'{"text": "a"}\n', b'{"text": "b"}\n']
