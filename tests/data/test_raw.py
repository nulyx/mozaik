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


def test_a_failing_source_does_not_stop_the_download(tmp_path, monkeypatch):
    """The first Colab run stopped at ForumSohbetleri (missing config) and lost 16 sources."""
    from mozaik.data.raw import missing_processed, missing_sources

    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 200_000)

    def streams(source):
        if source.name == "forum_tr":
            raise ValueError("Config name is missing.")
        yield from _texts(source)

    names = ["havadis", "forum_tr", "wiki_en"]
    report = download_pretraining(tmp_path, "pilot", names, streams, validation_bytes=0, quiet=True)
    assert "Config name is missing" in report["sources"]["forum_tr"]["error"]
    assert available_sources(tmp_path) == ["havadis", "wiki_en"]
    assert not list(tmp_path.glob("*.part"))
    missing = missing_sources(tmp_path, "pilot")
    assert "forum_tr" in missing and "havadis" not in missing and len(missing) == 18
    assert len(missing_processed(tmp_path / "none", "pilot")) == 20

    # Running again only retries what is missing.
    report = download_pretraining(tmp_path, "pilot", names, _texts, validation_bytes=0, quiet=True)
    assert "error" not in report["sources"]["forum_tr"]
    assert available_sources(tmp_path) == ["forum_tr", "havadis", "wiki_en"]


def test_multi_config_sources_list_their_configs():
    from mozaik.data.sources import SOURCES_BY_NAME

    forum = SOURCES_BY_NAME["forum_tr"]
    assert len(forum.extra["configs"]) == 11 and "kadinlarklubu" in forum.extra["configs"]
    ozenli = [s for s in SOURCES_BY_NAME.values() if s.hf_id == "turkish-nlp-suite/OzenliDerlem"]
    assert {s.config for s in ozenli} == {
        "KulturHaritasi",
        "TeknoYazilar",
        "GeziNotlari",
        "PopulerBilim",
        "YazarinKaleminden",
        "MasalMasal",
    }
    assert all(s.data_dir is None for s in ozenli)


def _killed_texts(source):
    """Stands for a source whose download process is killed (e.g. out of memory)."""
    import os
    import signal

    if source.name == "havadis":
        os.kill(os.getpid(), signal.SIGKILL)
    yield from _texts(source)


def test_each_source_downloads_in_its_own_process(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 400_000)
    names = ["havadis", "wiki_en"]
    inline = download_pretraining(tmp_path / "a", "pilot", names, _texts, quiet=True)
    isolated = download_pretraining(
        tmp_path / "b", "pilot", names, _texts, quiet=True, isolate=True
    )
    assert inline["sources"] == isolated["sources"]
    for name in names:
        assert list(read_raw(tmp_path / "a", name)) == list(read_raw(tmp_path / "b", name))


def _slow_texts(source):
    """A source that streams slowly at first, so the parent sees the download in progress."""
    import time

    for i, text in enumerate(_texts(source)):
        if i < 30:
            time.sleep(0.05)
        yield text


class _RecordingBar:
    """Records what the download process's parent draws (mozaik.data.raw.tqdm)."""

    bars: list = []

    def __init__(self, iterable=None, total=None, desc=None, **kwargs):
        self.iterable, self.total, self.desc, self.n, self.updates = iterable, total, desc, 0, []
        _RecordingBar.bars.append(self)

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix_str(self, text):
        pass

    def update(self, n):
        self.n += n
        self.updates.append(n)

    def close(self):
        pass

    @staticmethod
    def write(text):
        pass


def test_the_parent_draws_the_download_bar_while_the_child_downloads(tmp_path, monkeypatch):
    """The child only counts bytes; the notebook process redraws the bar from that count."""
    from mozaik.data import raw as raw_mod

    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 100_000)
    monkeypatch.setattr(raw_mod, "tqdm", _RecordingBar)
    monkeypatch.setattr(raw_mod, "PROGRESS_POLL", 0.1)
    _RecordingBar.bars = []
    report = download_pretraining(
        tmp_path, "pilot", ["havadis"], _slow_texts, validation_bytes=5_000, isolate=True
    )
    (bar,) = [b for b in _RecordingBar.bars if b.desc == "havadis"]
    assert bar.total == report["sources"]["havadis"]["goal_bytes"]
    assert sum(1 for n in bar.updates if n > 0) >= 3  # moved several times during the download
    assert bar.n == report["sources"]["havadis"]["bytes"]  # and ends at what was downloaded


def _broken_texts(source):
    """A source whose download fails after a few documents."""
    yield from list(_texts(source))[:3]
    raise ConnectionError("bağlantı koptu")


def test_errors_of_a_download_process_are_printed_by_the_parent(tmp_path, monkeypatch, capfd):
    """The child's output may not reach a notebook, so the parent prints the error, once."""
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 100_000)
    report = download_pretraining(tmp_path, "pilot", ["havadis"], _broken_texts, isolate=True)
    assert "bağlantı koptu" in report["sources"]["havadis"]["error"]
    out = capfd.readouterr()
    assert (out.out + out.err).count("HATA havadis: ConnectionError: bağlantı koptu") == 1


def test_a_killed_download_process_only_loses_its_source(tmp_path, monkeypatch):
    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 400_000)
    report = download_pretraining(
        tmp_path, "pilot", ["havadis", "wiki_en"], _killed_texts, quiet=True, isolate=True
    )
    assert "bellek" in report["sources"]["havadis"]["error"]
    assert available_sources(tmp_path) == ["wiki_en"]
    assert not list(tmp_path.glob("*.part"))


def test_byte_shuffle_bounds_its_buffer():
    from mozaik.data.sources import byte_shuffle

    rows = [{"text": "x" * (1000 if i % 10 == 0 else 10), "i": i} for i in range(500)]
    out = list(byte_shuffle(iter(rows), max_bytes=2000, seed=1))
    assert sorted(r["i"] for r in out) == list(range(500))
    assert [r["i"] for r in out] != list(range(500))
    assert out == list(byte_shuffle(iter(rows), max_bytes=2000, seed=1))  # same seed, same order
    # The buffer never holds more than the limit plus one row: an early row cannot come late.
    assert max(pos - r["i"] for pos, r in enumerate(out)) < 500
    assert list(byte_shuffle(iter(rows[:3]), max_bytes=0, seed=1)) == rows[:3]  # one at a time


def test_byte_shuffle_bounds_list_valued_rows():
    """Rows like ForumSohbetleri hold text in list[str] fields and must still be bounded."""
    from mozaik.data.sources import byte_shuffle

    exhausted = False

    def stream():
        nonlocal exhausted
        for i in range(50):
            yield {"texts": ["x" * 200, "y" * 200], "i": i}
        exhausted = True

    it = byte_shuffle(stream(), max_bytes=1000, seed=0)
    next(it)
    assert not exhausted


def test_download_cli_does_not_fail_on_stale_error_of_other_source(tmp_path, monkeypatch):
    from mozaik.cli.data import download_main
    from mozaik.data import raw as raw_mod

    monkeypatch.setattr("mozaik.data.sources.PILOT_TOTAL_BYTES", 200_000)
    raw = tmp_path / "raw"
    # Simulate a previous run where another source recorded an error.
    raw.mkdir()
    (raw / "download.json").write_text(
        json.dumps({"sources": {"forum_tr": {"lang": "tr", "bytes": 0, "error": "old error"}}})
    )
    real_dl = raw_mod.download_pretraining
    monkeypatch.setattr(
        raw_mod,
        "download_pretraining",
        lambda *a, **kw: real_dl(*a, text_streams=_texts, isolate=False, **kw),
    )
    download_main(["--target", "pilot", "--raw-dir", str(raw), "--sources", "havadis", "--quiet"])
    assert available_sources(raw) == ["havadis"]


def test_jsonl_rows_read_lines_pyarrow_rejects(tmp_path):
    from mozaik.data.sources import _forum, get_sources, jsonl_rows

    long_thread = {"url": "x", "texts": [f"mesaj {i} " + "uzun " * 200 for i in range(1200)]}
    rows = [{"url": "a", "texts": ["kısa"]}, long_thread, {"url": "b", "texts": ["son"]}]
    (tmp_path / "f1.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "f2.jsonl").write_text(json.dumps({"url": "c", "texts": ["öbür"]}) + "\n\n")
    assert len(json.dumps(long_thread)) > 1 << 20  # pyarrow's JSON reader fails on this line

    out = list(jsonl_rows(lambda p: (tmp_path / p).open("rb"), ["f1.jsonl", "f2.jsonl"], seed=3))
    assert sorted(r["url"] for r in out) == ["a", "b", "c", "x"]
    assert _forum(out[[r["url"] for r in out].index("x")]).count("mesaj") == 1200
    assert get_sources(["forum_tr"])[0].extra["raw_jsonl"] is True
