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


def test_prepare_pretraining_keeps_cross_source_dedup_on_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 10**9)
    shared = " ".join(f"ortak{j}" for j in range(60))
    unique = " ".join(f"ozgun{j}" for j in range(60))

    prepare_pretraining(tmp_path, "pilot", ["havadis"], lambda s: iter([shared]), 0, quiet=True)
    report = prepare_pretraining(
        tmp_path, "pilot", ["havadis", "wiki_en"], lambda s: iter([shared, unique]), 0, quiet=True
    )
    info = report["sources"]["wiki_en"]
    assert info["docs"] == 1 and info["dropped_dup"] == 1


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
    long = [{"role": "user", "content": "x" * 30_000}, {"role": "assistant", "content": "y"}]
    bad = [{"role": "assistant", "content": "önce asistan"}]

    def convs(source):
        yield from (ok, ok, long, bad)

    report = prepare_sft(tmp_path, ["aya_tr"], convs, identity_count=0, quiet=True)
    stats = report["sources"]["aya_tr"]
    assert stats["conversations"] == 1 and stats["short"]
    assert (stats["dropped_dup"], stats["dropped_long"], stats["dropped_invalid"]) == (1, 1, 1)


def test_pilot_and_base_mixtures_are_half_turkish_half_english():
    from mozaik.data.sources import SOURCES

    for target in ("pilot", "base", "full"):
        seen = {"tr": 0, "en": 0}
        for s in SOURCES:
            seen[s.lang] += s.target_bytes(target) * s.epochs_for(target)
        share = seen["tr"] / (seen["tr"] + seen["en"])
        assert 0.48 <= share <= 0.52, (target, share)


def _mixed_texts(source):
    """Clean, dirty, exact and near duplicate documents in a fixed order."""
    for i in range(3_000):
        base = " ".join(f"{source.name}{i % 150}w{j}" for j in range(80))
        if i % 11 == 0:
            yield "kısa"  # dropped by cleaning
        elif i % 7 == 0:
            yield base.replace("w3 ", "değişti ", 1)  # near duplicate of an earlier one
        else:
            yield base  # exact duplicate once i >= 150


def test_workers_do_not_change_the_output(tmp_path, monkeypatch):
    names = ["havadis", "wiki_en"]
    # A small total stops every source early; a huge one reads every document.
    for total in (60_000, 10**9):
        monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", total)
        a, b = tmp_path / f"{total}-1", tmp_path / f"{total}-3"
        one = prepare_pretraining(a, "pilot", names, _mixed_texts, 3_000, quiet=True)
        many = prepare_pretraining(b, "pilot", names, _mixed_texts, 3_000, quiet=True, workers=3)
        assert one == many
        for rel in ("havadis.bin", "havadis.idx", "wiki_en.bin", "validation/wiki_en.bin"):
            assert (a / rel).read_bytes() == (b / rel).read_bytes()
    info = one["sources"]["havadis"]
    assert info["dropped_dup"] > 0 and info["dropped_clean"] > 0 and info["short"]


def test_resolve_workers(monkeypatch, capsys):
    import pytest

    from mozaik.data import parallel

    monkeypatch.setattr(parallel, "available_cores", lambda: 4)
    assert parallel.resolve_workers(None) == 4
    assert parallel.resolve_workers(2) == 2
    assert capsys.readouterr().err == ""
    assert parallel.resolve_workers(8) == 4
    assert "--workers 8 ama yalnızca 4 çekirdek var; 4 işçi kullanılıyor" in capsys.readouterr().err
    with pytest.raises(ValueError):
        parallel.resolve_workers(0)


def test_base_mixture_is_about_13_5_billion_bytes_and_drops_weaker_sources():
    from mozaik.data.sources import SOURCES, get_sources, total_seen_bytes

    assert 13.4e9 <= total_seen_bytes() <= 13.6e9
    base = {s.name for s in get_sources(target="base")}
    assert len(base) == 14 and {"forum_tr", "havadis", "bilge_stories"}.isdisjoint(base)
    assert {s.name for s in get_sources(target="pilot")} == {s.name for s in SOURCES}
    assert all(s.epochs == 1 for s in SOURCES if s.lang == "en")


def test_pilot_mixture_is_frozen():
    from mozaik.data.sources import PILOT_TOTAL_BYTES, SOURCES_BY_NAME

    # Shares of the published pilot v2 (docs/tasarim/veri.md), independent of the base mixture.
    expected = {"fineweb2_hq_tr": 351.2e6, "forum_tr": 74.7e6, "fineweb_edu_en": 485.7e6}
    for name, size in expected.items():
        got = SOURCES_BY_NAME[name].target_bytes("pilot") * 2e9 / PILOT_TOTAL_BYTES
        assert abs(got - size) < 0.1e6, name


def test_sources_outside_the_target_are_refused():
    import pytest

    from mozaik.data.raw import expected_sources
    from mozaik.data.sources import get_sources

    with pytest.raises(KeyError, match="not used by target"):
        get_sources(["forum_tr"], target="base")
    assert get_sources(["forum_tr"], target="pilot")[0].name == "forum_tr"
    assert "forum_tr" not in expected_sources("base") and "forum_tr" in expected_sources("pilot")
