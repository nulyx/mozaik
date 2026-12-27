import pytest

from mozaik.tokenizer import (
    ASSISTANT_ID,
    BLOCK_SIZE,
    END_ID,
    PAD_ID,
    USER_ID,
    decode,
    encode,
    encode_chat,
    with_system_prompt,
)

MESSAGES = [
    {"role": "user", "content": "Merhaba!"},
    {"role": "assistant", "content": "Merhaba, nasıl yardımcı olabilirim?"},
]


def test_messages_are_block_aligned():
    chat = encode_chat(MESSAGES)
    assert len(chat.ids) % BLOCK_SIZE == 0
    assert len(chat.ids) == len(chat.mask)
    starts = [i for i, t in enumerate(chat.ids) if t in (USER_ID, ASSISTANT_ID)]
    assert all(s % BLOCK_SIZE == 0 for s in starts)


def test_mask_only_on_assistant_content_and_end():
    chat = encode_chat(MESSAGES)
    learned = [t for t, m in zip(chat.ids, chat.mask, strict=True) if m]
    reply = encode(MESSAGES[1]["content"])
    assert learned == [*reply, END_ID]


def test_padding_is_never_learned():
    chat = encode_chat(MESSAGES)
    for t, m in zip(chat.ids, chat.mask, strict=True):
        if t == PAD_ID:
            assert not m


def test_generation_prompt():
    chat = encode_chat(MESSAGES[:1], add_generation_prompt=True)
    assert chat.ids[-1] == ASSISTANT_ID
    assert (len(chat.ids) - 1) % BLOCK_SIZE == 0


def test_content_roundtrip():
    chat = encode_chat(MESSAGES)
    assert decode(chat.ids) == "".join(m["content"] for m in MESSAGES)


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        encode_chat([{"role": "bot", "content": "x"}])


def test_with_system_prompt_replaces_existing():
    msgs = with_system_prompt([{"role": "system", "content": "eski"}, *MESSAGES], "yeni")
    assert msgs[0] == {"role": "system", "content": "yeni"}
    assert sum(m["role"] == "system" for m in msgs) == 1
