import numpy as np
import pytest

from mozaik.tokenizer import (
    BLOCK_SIZE,
    BOS_ID,
    DEFAULT_LAYOUT,
    END_ID,
    EOS_ID,
    PAD_ID,
    BlockLayout,
    decode,
    encode,
    encode_document,
    pad_to_block,
    padding_needed,
    target_mask,
)

FIXED = BlockLayout("fixed", 16)
LAYOUTS = {"word": DEFAULT_LAYOUT, "fixed": FIXED}


def _blocks(ids: list[int], size: int) -> list[bytes]:
    """Every block's text, pads removed, specials as '|'."""
    out = []
    for i in range(0, len(ids), size):
        out.append(bytes(t if t < 256 else 0x7C for t in ids[i : i + size] if t != PAD_ID))
    return out


def test_padding_needed():
    assert BLOCK_SIZE == 24
    assert padding_needed(0) == 0
    assert padding_needed(1) == 23
    assert padding_needed(24) == 0
    assert padding_needed(17, 16) == 15


def test_pad_to_block():
    ids = pad_to_block([1, 2, 3])
    assert len(ids) == BLOCK_SIZE
    assert ids[3:] == [PAD_ID] * 21


def test_default_layout_is_word_bounded():
    assert (DEFAULT_LAYOUT.mode, DEFAULT_LAYOUT.size, DEFAULT_LAYOUT.min_fill) == ("word", 24, 16)
    with pytest.raises(ValueError):
        BlockLayout("syllable")
    with pytest.raises(ValueError):
        BlockLayout("word", 24, 0)


def test_word_blocks_close_at_the_first_space_after_min_fill():
    layout = BlockLayout("word", 8, 4)
    ids, _, index = layout.arrange(list(b"ab cd efgh ijklmnopqr st"))
    # "ab " has 3 tokens: too few to close; "ab cd " closes at the space (6 >= 4); a word
    # longer than the slot is cut when the slot is full.
    assert _blocks(ids.tolist(), 8) == [b"ab cd ", b"efgh ", b"ijklmnop", b"qr st"]
    assert len(ids) == 4 * 8
    assert index.tolist()[:7] == [0, 1, 2, 3, 4, 5, 8]  # "e" moves to the next block


def test_word_rule_counts_tokens_and_spaces():
    layout = BlockLayout("word", 6, 3)
    for space in b" \t\n\r":
        assert _blocks(layout.arrange([97, 97, space, 98])[0].tolist(), 6)[0] == bytes(
            [97, 97, space]
        )
    # A space at position 1 (fill 2 < 3) does not close; the next one does.
    assert _blocks(layout.arrange(list(b"a b c"))[0].tolist(), 6) == [b"a b ", b"c"]


def test_closers_end_blocks_in_both_modes():
    for layout in (BlockLayout("word", 8, 4), BlockLayout("fixed", 8)):
        ids, _, _ = layout.arrange([97, EOS_ID, BOS_ID, 98, END_ID, 99])
        assert ids.tolist()[:2] == [97, EOS_ID] and ids[8] == BOS_ID and ids[16] == 99
        assert layout.closes(EOS_ID, 0) and layout.closes(END_ID, 3)


def test_arrange_is_idempotent_and_keeps_masks():
    layout = DEFAULT_LAYOUT
    text = list("Merhaba dünya, bu kelime sınırlı blokların küçük bir denemesidir.".encode())
    mask = [i % 2 == 0 for i in range(len(text))]
    ids, m, index = layout.arrange(text, mask)
    again, m2, _ = layout.arrange(ids, m)
    assert again.tolist() == ids.tolist() and m2.tolist() == m.tolist()
    assert ids[index].tolist() == text and m[index].tolist() == mask
    assert not m[ids == PAD_ID].any()


def test_open_end_for_prompts():
    layout = BlockLayout("word", 8, 4)
    assert len(layout.arrange(list(b"abc"), close_end=False)[0]) == 3
    assert len(layout.arrange(list(b"abcd "), close_end=False)[0]) == 8  # the space closed it
    assert len(layout.arrange(list(b"ab "), close_end=False)[0]) == 3  # too short to close


def test_pads_after_matches_arrange():
    layout = DEFAULT_LAYOUT
    text = list(("bir iki üç dört beş altı yedi sekiz dokuz on " * 4).encode())
    ids, _, _ = layout.arrange(text, close_end=False)
    t = 0
    rebuilt = []
    for tok in text:
        rebuilt.append(tok)
        t += 1
        pads = layout.pads_after(tok, t - 1)
        rebuilt += [PAD_ID] * pads
        t += pads
    assert rebuilt == ids.tolist()


@pytest.mark.parametrize("mode", LAYOUTS)
def test_encode_document_layout(mode):
    layout = LAYOUTS[mode]
    ids = encode_document("merhaba", layout)
    body = encode("merhaba")
    assert ids[0] == BOS_ID
    assert ids[1 : 1 + len(body)] == body
    assert ids[1 + len(body)] == EOS_ID
    assert len(ids) % layout.size == 0
    assert all(i == PAD_ID for i in ids[2 + len(body) :])


@pytest.mark.parametrize("mode", LAYOUTS)
def test_documents_start_on_block_boundary(mode):
    layout = LAYOUTS[mode]
    stream = []
    for text in ["a", "bir iki üç " * 5, "x" * 40]:
        assert len(stream) % layout.size == 0
        stream.extend(encode_document(text, layout))
    assert decode(stream) == "a" + "bir iki üç " * 5 + "x" * 40


@pytest.mark.parametrize("mode", LAYOUTS)
def test_document_length_matches_document(mode):
    layout = LAYOUTS[mode]
    rng = np.random.default_rng(0)
    for n in (0, 5, 30, 500):
        data = np.where(rng.random(n) < 0.2, 32, rng.integers(97, 123, n)).astype(np.uint8)
        assert layout.document_length(data, n) == len(layout.document(data))


def test_word_blocks_start_most_words():
    text = "Kelime sınırlı bloklarda blokların çoğu bir kelimenin başında açılır. " * 20
    ids = encode_document(text)
    starts = [ids[i] for i in range(24, len(ids), 24)]
    letters = sum(1 for t in starts if t < 256 and chr(t).isalpha())
    assert letters / len(starts) > 0.9  # fixed 16-byte blocks: about one in six


def test_target_mask_ignores_pad_and_bos():
    ids = encode_document("ab")
    mask = target_mask(ids)
    assert mask[0] is False  # <bos>
    assert mask[1] and mask[2]  # bytes
    assert mask[3] is True  # <eos> is learned
    assert not any(mask[4:])  # padding
