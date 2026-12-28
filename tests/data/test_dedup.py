from mozaik.data.dedup import Deduplicator, ExactDedup, MinHashDedup

BASE = " ".join(f"söz{i}" for i in range(200))


def test_exact_dedup_ignores_case_and_punctuation():
    d = ExactDedup()
    assert not d.is_duplicate("Merhaba, dünya!")
    assert d.is_duplicate("merhaba dünya")
    assert not d.is_duplicate("başka bir metin")


def test_minhash_detects_near_duplicates():
    d = MinHashDedup()
    assert not d.is_duplicate(BASE)
    near = BASE.replace("söz100", "değişti")
    assert d.is_duplicate(near)


def test_minhash_keeps_different_documents():
    d = MinHashDedup()
    assert not d.is_duplicate(BASE)
    other = " ".join(f"kelime{i}" for i in range(200))
    assert not d.is_duplicate(other)


def test_deduplicator():
    d = Deduplicator()
    assert not d.is_duplicate(BASE)
    assert d.is_duplicate(BASE)


def test_precomputed_keys_decide_like_the_text():
    from mozaik.data.dedup import Deduplicator

    docs = [
        " ".join(f"kelime{j}" for j in range(50)),
        " ".join(f"kelime{j}" for j in range(50)),
        " ".join(f"kelime{j}" for j in range(49)) + " farklı",
        " ".join(f"başka{j}" for j in range(50)),
    ]
    by_text, by_keys, keyer = Deduplicator(), Deduplicator(), Deduplicator()
    assert [by_text.is_duplicate(d) for d in docs] == [
        by_keys.is_duplicate_keys(*keyer.keys(d)) for d in docs
    ]
