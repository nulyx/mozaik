"""Chat template with block-aligned messages and an assistant-only loss mask.

Layout of one message::

    <|role|> content bytes <|end|> <pad>...   (padded to a multiple of 16)

Every message therefore starts on a block boundary, so the assistant reply always
starts a fresh block.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from mozaik.tokenizer.byte_codec import encode
from mozaik.tokenizer.constants import ASSISTANT_ID, BLOCK_SIZE, END_ID, PAD_ID, ROLE_TO_ID
from mozaik.tokenizer.layout import padding_needed

DEFAULT_SYSTEM_PROMPT = (
    "Sen Mozaik'sin: Türkçe ve İngilizce konuşan, yardımsever bir dil modelisin. "
    "Kullanıcının yazdığı dilde, kısa ve doğru cevap verirsin; bilmediğin bir şeyi uydurmazsın."
)


@dataclass
class EncodedChat:
    """Token ids and a per-position loss mask (``mask[t]`` means "learn ids[t]")."""

    ids: list[int] = field(default_factory=list)
    mask: list[bool] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.ids)


def _check_message(message: dict) -> tuple[int, str]:
    role = message.get("role")
    if role not in ROLE_TO_ID:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(ROLE_TO_ID)}")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("message content must be a string")
    return ROLE_TO_ID[role], content


def encode_chat(
    messages: Sequence[dict],
    add_generation_prompt: bool = False,
    block_size: int = BLOCK_SIZE,
) -> EncodedChat:
    """Encode a conversation.

    Args:
        messages: ``[{"role": "user", "content": "..."}, ...]``.
        add_generation_prompt: Append ``<|assistant|>`` so the model writes the next reply.
        block_size: Alignment unit (16 bytes).
    """
    out = EncodedChat()
    for message in messages:
        role_id, content = _check_message(message)
        learn = role_id == ASSISTANT_ID
        body = encode(content)
        out.ids.append(role_id)
        out.mask.append(False)
        out.ids.extend(body)
        out.mask.extend([learn] * len(body))
        out.ids.append(END_ID)
        out.mask.append(learn)
        pad = padding_needed(len(out.ids), block_size)
        out.ids.extend([PAD_ID] * pad)
        out.mask.extend([False] * pad)
    if add_generation_prompt:
        out.ids.append(ASSISTANT_ID)
        out.mask.append(False)
    return out


def with_system_prompt(messages: Sequence[dict], system_prompt: str | None = None) -> list[dict]:
    """Return messages with a system prompt in front (replacing any existing one)."""
    rest = [m for m in messages if m.get("role") != "system"]
    return [{"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT}, *rest]
