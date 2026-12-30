import json

import numpy as np
import pytest

from mozaik.data.loader import (
    PretrainStream,
    document_ids,
    load_mixture,
    measure_expansion,
    validation_sequences,
)
from mozaik.data.shards import ShardReader, ShardWriter
from mozaik.tokenizer import BLOCK_SIZE, BOS_ID, DEFAULT_LAYOUT, EOS_ID, PAD_ID, BlockLayout

FIXED = BlockLayout("fixed", 16)
LAYOUTS = {"word": DEFAULT_LAYOUT, "fixed": FIXED}


def _write(path, docs):
    with ShardWriter(path) as w:
        for d in docs:
            w.write_text(d)


def test_document_ids_layout():
    ids = document_ids(np.frombuffer(b"ab", dtype=np.uint8))
    assert ids.dtype == np.uint16
    assert ids[0] == BOS_ID and ids[3] == EOS_ID
    assert len(ids) % BLOCK_SIZE == 0
    assert (ids[4:] == PAD_ID).all()


@pytest.mark.parametrize("mode", LAYOUTS)
def test_sequences_are_block_aligned(tmp_path, mode):
    layout = LAYOUTS[mode]
    _write(tmp_path / "tr", [f"belge {i} " * (i + 1) for i in range(50)])
    entries = load_mixture(tmp_path)
    stream = PretrainStream(entries, seq_len=8 * layout.size, seed=0, layout=layout)
    it = iter(stream)
    for _ in range(20):
        seq = next(it)
        assert seq.shape == (8 * layout.size,)
        bos = np.flatnonzero(seq == BOS_ID)
        assert all(b % layout.size == 0 for b in bos)


def test_mixture_weights_respected(tmp_path):
    _write(tmp_path / "a", ["a" * 20] * 100)
    _write(tmp_path / "b", ["b" * 20] * 100)
    stream = PretrainStream(load_mixture(tmp_path, {"a": 3.0, "b": 1.0}), seq_len=96, seed=1)
    it = iter(stream)
    for _ in range(500):
        next(it)
    a, b = stream.docs_per_source
    assert 2.4 < a / b < 3.8


def test_weights_from_report(tmp_path):
    _write(tmp_path / "a", ["x"] * 10)
    _write(tmp_path / "b", ["y"] * 10)
    (tmp_path / "report.json").write_text(
        json.dumps({"sources": {"a": {"seen_bytes": 1}, "b": {"seen_bytes": 0}}})
    )
    entries = load_mixture(tmp_path)
    assert [e.name for e in entries] == ["a"]


def test_ranks_get_different_data(tmp_path):
    _write(tmp_path / "a", [f"doc {i}" for i in range(100)])
    entries = load_mixture(tmp_path)
    s0 = next(iter(PretrainStream(entries, 96, seed=0, rank=0)))
    s1 = next(iter(PretrainStream(entries, 96, seed=0, rank=1)))
    assert not np.array_equal(s0, s1)


def test_seq_len_must_be_block_multiple(tmp_path):
    _write(tmp_path / "a", ["x"])
    with pytest.raises(ValueError):
        PretrainStream(load_mixture(tmp_path), seq_len=100)


@pytest.mark.parametrize("mode", LAYOUTS)
def test_validation_sequences_cover_all_docs(tmp_path, mode):
    layout = LAYOUTS[mode]
    docs = [f"doğrulama {i}" for i in range(10)]
    _write(tmp_path / "v", docs)
    seqs = list(validation_sequences(ShardReader(tmp_path / "v"), 4 * layout.size, None, layout))
    total = np.concatenate(seqs)
    assert (total == BOS_ID).sum() == len(docs)
    assert all(len(s) == 4 * layout.size for s in seqs)


@pytest.mark.parametrize("mode", LAYOUTS)
def test_skip_matches_iterating(tmp_path, mode):
    """Resuming: skip(n) then iterate == iterate n + k sequences (same seed)."""
    import random

    layout = LAYOUTS[mode]
    seq_len = 4 * layout.size
    rng = random.Random(0)
    for name in ("a", "b"):
        with ShardWriter(tmp_path / name) as w:
            for _ in range(200):
                # lengths cross sequence boundaries; spaces close word-bounded blocks early
                w.write_text(" ".join("x" * rng.randint(1, 9) for _ in range(rng.randint(1, 40))))
    for n in (0, 1, 7, 40, 123):
        full = PretrainStream(load_mixture(tmp_path), seq_len, seed=3, layout=layout)
        it = iter(full)
        expected = [next(it) for _ in range(n + 5)][n:]
        resumed = PretrainStream(load_mixture(tmp_path), seq_len, seed=3, layout=layout)
        resumed.skip(n)
        it2 = iter(resumed)
        got = [next(it2) for _ in range(5)]
        assert all(np.array_equal(a, b) for a, b in zip(expected, got, strict=True)), n


def test_cooldown_weights_boost_quality_and_preserve_language_balance(tmp_path):
    from mozaik.data.sources import cooldown_weights

    base = {"fineweb2_hq_tr": 40.0, "wiki_tr": 10.0, "fineweb_edu_en": 40.0, "wiki_en": 10.0}
    langs = {"fineweb2_hq_tr": "tr", "wiki_tr": "tr", "fineweb_edu_en": "en", "wiki_en": "en"}
    boosted = cooldown_weights(base, langs, boost=3.0)
    tr_total = boosted["fineweb2_hq_tr"] + boosted["wiki_tr"]
    en_total = boosted["fineweb_edu_en"] + boosted["wiki_en"]
    assert tr_total == pytest.approx(50.0) and en_total == pytest.approx(50.0)
    assert boosted["wiki_tr"] / boosted["fineweb2_hq_tr"] == pytest.approx(3.0 * 10.0 / 40.0)

    _write(tmp_path / "fineweb2_hq_tr", ["a" * 20] * 50)
    _write(tmp_path / "wiki_tr", ["b" * 20] * 50)
    stream = PretrainStream(load_mixture(tmp_path, {"fineweb2_hq_tr": 4.0, "wiki_tr": 1.0}), 96, 0)
    before = stream.probs.copy()
    stream.set_weights({"fineweb2_hq_tr": 1.0, "wiki_tr": 4.0})
    assert stream.probs[1] > before[1]


def test_measure_expansion(tmp_path):
    _write(tmp_path / "a", ["bir iki üç dört beş altı yedi sekiz dokuz on " * 30] * 5)
    entries = load_mixture(tmp_path)
    word = measure_expansion(entries, DEFAULT_LAYOUT)
    assert 1.1 < word < 1.6  # short words close blocks soon after 16 tokens
    assert 1.0 <= measure_expansion(entries, FIXED) < 1.01
