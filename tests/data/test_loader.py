import json

import numpy as np
import pytest

from mozaik.data.loader import PretrainStream, document_ids, load_mixture, validation_sequences
from mozaik.data.shards import ShardReader, ShardWriter
from mozaik.tokenizer import BLOCK_SIZE, BOS_ID, EOS_ID, PAD_ID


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


def test_sequences_are_block_aligned(tmp_path):
    _write(tmp_path / "tr", [f"belge {i} " * (i + 1) for i in range(50)])
    entries = load_mixture(tmp_path)
    stream = PretrainStream(entries, seq_len=128, seed=0)
    it = iter(stream)
    for _ in range(20):
        seq = next(it)
        assert seq.shape == (128,)
        bos = np.flatnonzero(seq == BOS_ID)
        assert all(b % BLOCK_SIZE == 0 for b in bos)


def test_mixture_weights_respected(tmp_path):
    _write(tmp_path / "a", ["a" * 20] * 100)
    _write(tmp_path / "b", ["b" * 20] * 100)
    stream = PretrainStream(load_mixture(tmp_path, {"a": 3.0, "b": 1.0}), seq_len=64, seed=1)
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
    s0 = next(iter(PretrainStream(entries, 64, seed=0, rank=0)))
    s1 = next(iter(PretrainStream(entries, 64, seed=0, rank=1)))
    assert not np.array_equal(s0, s1)


def test_seq_len_must_be_block_multiple(tmp_path):
    _write(tmp_path / "a", ["x"])
    with pytest.raises(ValueError):
        PretrainStream(load_mixture(tmp_path), seq_len=100)


def test_validation_sequences_cover_all_docs(tmp_path):
    docs = [f"doğrulama {i}" for i in range(10)]
    _write(tmp_path / "v", docs)
    seqs = list(validation_sequences(ShardReader(tmp_path / "v"), seq_len=64))
    total = np.concatenate(seqs)
    assert (total == BOS_ID).sum() == len(docs)
    assert all(len(s) == 64 for s in seqs)


def test_skip_matches_iterating(tmp_path):
    """Resuming: skip(n) then iterate == iterate n + k sequences (same seed)."""
    import random

    from mozaik.data.loader import PretrainStream, load_mixture
    from mozaik.data.shards import ShardWriter

    rng = random.Random(0)
    for name in ("a", "b"):
        with ShardWriter(tmp_path / name) as w:
            for _ in range(200):
                w.write_text("x" * rng.randint(1, 300))  # lengths cross sequence boundaries
    for n in (0, 1, 7, 40, 123):
        full = PretrainStream(load_mixture(tmp_path), 64, seed=3)
        it = iter(full)
        expected = [next(it) for _ in range(n + 5)][n:]
        resumed = PretrainStream(load_mixture(tmp_path), 64, seed=3)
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
    stream = PretrainStream(load_mixture(tmp_path, {"fineweb2_hq_tr": 4.0, "wiki_tr": 1.0}), 64, 0)
    before = stream.probs.copy()
    stream.set_weights({"fineweb2_hq_tr": 1.0, "wiki_tr": 4.0})
    assert stream.probs[1] > before[1]
