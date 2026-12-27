import json
import random

from mozaik.data.prepare import prepare_pretraining, prepare_sft
from mozaik.data.raw import (
    available_sources,
    download_pretraining,
    download_sft,
    raw_conversations,
    raw_path,
    raw_texts,
    read_raw,
)
from mozaik.data.shards import ShardReader


def _texts(source):
    for i in range(10_000):
        rng = random.Random(f"{source.name}-{i}")
        words = " ".join(f"kelime{rng.randrange(5000)}" for _ in range(80))
        yield f"{source.name} belgesi {i}: {words}"


def test_download_then_process(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 400_000)
    raw = tmp_path / "raw"
    report = download_pretraining(
        raw,
        "pilot",
        ["havadis", "wiki_en"],
        _texts,
        validation_bytes=5_000,
        overfetch=1.5,
        quiet=True,
    )
    stats = report["sources"]["havadis"]
    assert stats["bytes"] >= stats["goal_bytes"] and not stats["exhausted"]
    assert available_sources(raw) == ["havadis", "wiki_en"]
    assert json.loads((raw / "download.json").read_text())["target"] == "pilot"
    first = next(read_raw(raw, "havadis"))["text"]
    assert first.startswith("havadis belgesi 0")

    # Processing reads only the raw files; the network is never touched.
    out = tmp_path / "data"
    processed = prepare_pretraining(
        out, "pilot", ["havadis", "wiki_en"], raw_texts(raw), validation_bytes=5_000, quiet=True
    )
    s = processed["sources"]["havadis"]
    assert s["bytes"] >= s["target_bytes"] and not s["short"]
    assert (
        len(ShardReader(out / "havadis")) == s["docs"]
        and (out / "validation" / "havadis.idx").exists()
    )


def test_download_skips_finished_sources_and_force_redownloads(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 100_000)
    raw = tmp_path / "raw"
    calls = []

    def counting(source):
        calls.append(source.name)
        yield from _texts(source)

    download_pretraining(raw, "pilot", ["havadis"], counting, validation_bytes=0, quiet=True)
    download_pretraining(raw, "pilot", ["havadis"], counting, validation_bytes=0, quiet=True)
    assert calls == ["havadis"]
    download_pretraining(
        raw, "pilot", ["havadis"], counting, validation_bytes=0, force=True, quiet=True
    )
    assert calls == ["havadis", "havadis"]
    assert not raw_path(raw, "havadis").with_name("havadis.jsonl.gz.part").exists()


def test_exhausted_source_is_marked(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 10_000_000)
    report = download_pretraining(
        tmp_path, "pilot", ["havadis"], lambda s: iter(["kısa metin"] * 3), quiet=True
    )
    assert report["sources"]["havadis"]["exhausted"] and report["sources"]["havadis"]["docs"] == 3


def test_sft_download_then_process(tmp_path):
    def convs(source):
        for i in range(source.take * 2):
            yield [
                {"role": "user", "content": f"soru {i}"},
                {"role": "assistant", "content": "cevap"},
            ]

    raw = tmp_path / "raw"
    report = download_sft(raw, ["aya_tr"], convs, overfetch=1.2, quiet=True)
    assert report["sources"]["aya_tr"]["conversations"] == 12_000
    processed = prepare_sft(
        tmp_path / "sft", ["aya_tr"], raw_conversations(raw), identity_count=10, quiet=True
    )
    assert processed["sources"]["aya_tr"]["conversations"] == 10_000
    assert processed["train"] + processed["validation"] == 10_010
