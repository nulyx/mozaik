from mozaik.data.dedup import Deduplicator, fingerprint

BASE = " ".join(f"söz{i}" for i in range(200))


def test_exact_dedup_ignores_case_and_punctuation():
    d = Deduplicator()
    assert not d.is_duplicate("Merhaba, dünya!")
    assert d.is_duplicate("merhaba dünya")
    assert not d.is_duplicate("başka bir metin")
    assert len(d) == 2


def test_exact_dedup_handles_turkish_dotted_i():
    assert fingerprint("İstanbul çok güzel!") == fingerprint("istanbul çok güzel")


def test_near_duplicates_are_kept():
    d = Deduplicator()
    assert not d.is_duplicate(BASE)
    assert d.is_duplicate(BASE)
    assert not d.is_duplicate(BASE.replace("söz100", "değişti"))


def test_precomputed_keys_decide_like_the_text():
    docs = [BASE, BASE.upper(), BASE + " ek", " ".join(f"başka{j}" for j in range(50))]
    by_text, by_keys = Deduplicator(), Deduplicator()
    assert (
        [by_text.is_duplicate(d) for d in docs]
        == [by_keys.is_duplicate_key(fingerprint(d)) for d in docs]
        == [False, True, False, False]
    )
