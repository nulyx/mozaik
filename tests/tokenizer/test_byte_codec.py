import random

import numpy as np
import pytest

from mozaik.tokenizer import BOS_ID, EOS_ID, PAD_ID, decode, encode, encode_array, render

SAMPLES = [
    "",
    "Bugün hava çok güzel.",
    "İstanbul'da ılık bir gün; ŞĞÜÖÇI ığüşöç",
    "It is a beautiful day.",
    "Emoji 😀🎉 and math: ∑ x² ≤ ∞",
    "def f(x):\n\treturn x * 2  # code\r\n",
    "中文 日本語 한국어 العربية Ελληνικά Русский",
    "   multiple   spaces   ",
]


@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip(text):
    assert decode(encode(text)) == text


def test_random_unicode_roundtrip():
    rng = random.Random(0)
    for _ in range(200):
        chars = []
        for _ in range(rng.randint(0, 50)):
            cp = rng.randint(0, 0x10FFFF)
            if 0xD800 <= cp <= 0xDFFF:  # surrogates are not valid in UTF-8
                cp = 0x41
            chars.append(chr(cp))
        text = "".join(chars)
        assert decode(encode(text)) == text


def test_byte_counts():
    assert encode("a") == [0x61]
    assert encode("ç") == [0xC3, 0xA7]
    assert len(encode("Çiçek")) == 7
    assert len(encode("😀")) == 4


def test_encode_array_matches_list():
    text = "Merhaba dünya"
    arr = encode_array(text)
    assert arr.dtype == np.uint8
    assert arr.tolist() == encode(text)


def test_decode_skips_special_tokens():
    ids = [BOS_ID, *encode("selam"), EOS_ID, PAD_ID, PAD_ID]
    assert decode(ids) == "selam"


def test_decode_invalid_bytes_replaced():
    assert decode([0xC3]) == "\ufffd"


def test_render_shows_special_tokens():
    ids = [BOS_ID, *encode("hi"), EOS_ID]
    assert render(ids) == "<bos>hi<eos>"
    assert render([-1, *encode("ok")]) == "<-1>ok"
