from mozaik.data.cleaning import (
    clean_document,
    duplicate_line_fraction,
    is_clean,
    normalize,
    strip_gutenberg,
    strip_synthetic_preface,
)

LONG_TR = " ".join(f"kelime{i}" for i in range(80))


def test_normalize():
    assert normalize("a\r\nb  \n\n\n\nc\x00") == "a\nb\n\nc"
    # NFC: "i" + combining dot above stays a valid composed form
    assert normalize("C\u0327") == "Ç"


def test_short_documents_dropped():
    assert not is_clean("çok kısa bir metin")
    assert is_clean(LONG_TR)


def test_repetitive_documents_dropped():
    spam = "\n".join(["aynı satır tekrar tekrar burada"] * 30)
    assert duplicate_line_fraction(spam) > 0.9
    assert not is_clean(spam)
    assert not is_clean(" ".join(["evet"] * 100))


def test_strip_gutenberg():
    text = "Header\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nBody text\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nLicense"
    assert strip_gutenberg(text) == "Body text"


def test_strip_synthetic_preface():
    assert strip_synthetic_preface("Sure, here is a story:\nOnce upon a time") == "Once upon a time"
    assert strip_synthetic_preface("Bir varmış bir yokmuş") == "Bir varmış bir yokmuş"


def test_clean_document_pipeline():
    assert clean_document("kısa") == ""
    assert clean_document(LONG_TR + "  \r\n") == LONG_TR
