from mozaik.tokenizer import (
    BLOCK_SIZE,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    encode,
    encode_document,
    pad_to_block,
    padding_needed,
    target_mask,
)


def test_padding_needed():
    assert padding_needed(0) == 0
    assert padding_needed(1) == 15
    assert padding_needed(16) == 0
    assert padding_needed(17) == 15


def test_pad_to_block():
    ids = pad_to_block([1, 2, 3])
    assert len(ids) == BLOCK_SIZE
    assert ids[3:] == [PAD_ID] * 13


def test_encode_document_layout():
    ids = encode_document("merhaba")
    body = encode("merhaba")
    assert ids[0] == BOS_ID
    assert ids[1 : 1 + len(body)] == body
    assert ids[1 + len(body)] == EOS_ID
    assert len(ids) % BLOCK_SIZE == 0
    assert all(i == PAD_ID for i in ids[2 + len(body) :])


def test_documents_start_on_block_boundary():
    stream = []
    for text in ["a", "bir iki üç", "x" * 40]:
        assert len(stream) % BLOCK_SIZE == 0
        stream.extend(encode_document(text))


def test_target_mask_ignores_pad_and_bos():
    ids = encode_document("ab")
    mask = target_mask(ids)
    assert mask[0] is False  # <bos>
    assert mask[1] and mask[2]  # bytes
    assert mask[3] is True  # <eos> is learned
    assert not any(mask[4:])  # padding
