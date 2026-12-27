"""Byte input: UTF-8 encoding and decoding, special tokens, chat template."""

from mozaik.tokenizer.byte_codec import decode, encode, encode_array, render
from mozaik.tokenizer.chat_template import (
    DEFAULT_SYSTEM_PROMPT,
    EncodedChat,
    encode_chat,
    with_system_prompt,
)
from mozaik.tokenizer.constants import (
    ASSISTANT_ID,
    BLOCK_SIZE,
    BOS_ID,
    END_ID,
    EOS_ID,
    PAD_ID,
    SYSTEM_ID,
    UNIT_SIZE,
    UNITS_PER_BLOCK,
    USER_ID,
    VOCAB_SIZE,
)
from mozaik.tokenizer.layout import encode_document, pad_to_block, padding_needed, target_mask

__all__ = [
    "ASSISTANT_ID",
    "BLOCK_SIZE",
    "BOS_ID",
    "DEFAULT_SYSTEM_PROMPT",
    "END_ID",
    "EOS_ID",
    "EncodedChat",
    "PAD_ID",
    "SYSTEM_ID",
    "UNITS_PER_BLOCK",
    "UNIT_SIZE",
    "USER_ID",
    "VOCAB_SIZE",
    "decode",
    "encode",
    "encode_array",
    "encode_chat",
    "encode_document",
    "pad_to_block",
    "padding_needed",
    "render",
    "target_mask",
    "with_system_prompt",
]
