import json

from mozaik.data.prepare import prepare_pretraining, prepare_sft
from mozaik.data.sft import read_jsonl
from mozaik.data.shards import ShardReader


def _fake_texts(source):
    for i in range(10_000):
        yield " ".join(f"{source.name}{i}w{j}" for j in range(60))


def test_prepare_pretraining(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 400_000)
    report = prepare_pretraining(
        tmp_path,
        target="pilot",
        source_names=["havadis", "wiki_en"],
        text_streams=_fake_texts,
        validation_bytes=5_000,
        quiet=True,
    )
    for name in ("havadis", "wiki_en"):
        info = report["sources"][name]
        assert info["bytes"] >= info["target_bytes"] > 0
        assert 5_000 <= info["val_bytes"] < 10_000
        assert ShardReader(tmp_path / name).num_bytes == info["bytes"]
        assert ShardReader(tmp_path / "validation" / name).num_bytes == info["val_bytes"]
        assert (tmp_path / f"{name}.done").exists()
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["target"] == "pilot"


def test_prepare_pretraining_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 200_000)
    prepare_pretraining(tmp_path, "pilot", ["havadis"], _fake_texts, 1_000, quiet=True)

    def fail(source):
        raise AssertionError("finished sources must be skipped")

    prepare_pretraining(tmp_path, "pilot", ["havadis"], fail, 1_000, quiet=True)


def test_prepare_pretraining_drops_dirty_and_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 10**9)

    def texts(source):
        good = " ".join(f"kelime{j}" for j in range(60))
        yield good
        yield good
        yield "kısa"

    report = prepare_pretraining(tmp_path, "pilot", ["havadis"], texts, 0, quiet=True)
    info = report["sources"]["havadis"]
    assert info["docs"] == 1 and info["dropped_dup"] == 1 and info["dropped_clean"] == 1
    assert info["short"] is True


def test_prepare_sft(tmp_path):
    def convs(source):
        for i in range(source.take + 10):
            q = f"{source.name} soru {i}"
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": "Cevap"}]

    report = prepare_sft(tmp_path, ["aya_tr", "dolly_en"], convs, identity_count=20, quiet=True)
    rows = read_jsonl(tmp_path / "train.jsonl") + read_jsonl(tmp_path / "validation.jsonl")
    assert report["sources"]["aya_tr"]["conversations"] == 10_000
    assert len(rows) == 10_000 + 4_000 + 20


def test_prepare_sft_drops_duplicates_long_and_invalid(tmp_path):
    ok = [{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba"}]
    long = [{"role": "user", "content": "x" * 20_000}, {"role": "assistant", "content": "y"}]
    bad = [{"role": "assistant", "content": "önce asistan"}]

    def convs(source):
        yield from (ok, ok, long, bad)

    report = prepare_sft(tmp_path, ["aya_tr"], convs, identity_count=0, quiet=True)
    stats = report["sources"]["aya_tr"]
    assert stats["conversations"] == 1 and stats["short"]
    assert (stats["dropped_dup"], stats["dropped_long"], stats["dropped_invalid"]) == (1, 1, 1)


def test_pilot_and_full_mixtures_are_half_turkish_half_english():
    from mozaik.data.sources import SOURCES

    for target in ("pilot", "full"):
        seen = {"tr": 0, "en": 0}
        for s in SOURCES:
            seen[s.lang] += s.target_bytes(target) * s.epochs_for(target)
        share = seen["tr"] / (seen["tr"] + seen["en"])
        assert 0.48 <= share <= 0.52, (target, share)
