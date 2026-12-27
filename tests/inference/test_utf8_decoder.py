from mozaik.inference import StreamDecoder
from mozaik.tokenizer import END_ID, encode


def test_partial_characters_are_held_back():
    d = StreamDecoder()
    first, second = encode("ç")
    assert d.feed(first) == ""
    assert d.feed(second) == "ç"


def test_full_text_and_special_tokens():
    d = StreamDecoder()
    text = "Çiçek 🌸 açtı"
    out = "".join(d.feed(t) for t in [*encode(text), END_ID]) + d.flush()
    assert out == text
