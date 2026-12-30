"""Chat template with block-aligned messages and an assistant-only loss mask.

Layout of one message::

    <|role|> content bytes <|end|> <pad>...   (to the end of its block)

The message is cut into blocks like any text (:class:`~mozaik.tokenizer.layout.BlockLayout`:
word-bounded by default, fixed as an option) and ``<|end|>`` closes its block, so every
message, and every assistant reply, starts a fresh block.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from mozaik.tokenizer.byte_codec import encode
from mozaik.tokenizer.constants import ASSISTANT_ID, END_ID, ROLE_TO_ID
from mozaik.tokenizer.layout import DEFAULT_LAYOUT, BlockLayout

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
    layout: BlockLayout = DEFAULT_LAYOUT,
) -> EncodedChat:
    """Encode a conversation.

    Args:
        messages: ``[{"role": "user", "content": "..."}, ...]``.
        add_generation_prompt: Append ``<|assistant|>`` so the model writes the next reply; its
            block stays open.
        layout: Block layout of the model (word-bounded blocks by default).
    """
    ids: list[int] = []
    mask: list[bool] = []
    for message in messages:
        role_id, content = _check_message(message)
        learn = role_id == ASSISTANT_ID
        body = encode(content)
        ids.append(role_id)
        mask.append(False)
        ids.extend(body)
        mask.extend([learn] * len(body))
        ids.append(END_ID)
        mask.append(learn)
    if add_generation_prompt:
        ids.append(ASSISTANT_ID)
        mask.append(False)
    out_ids, out_mask, _ = layout.arrange(ids, mask, close_end=not add_generation_prompt)
    return EncodedChat(out_ids.tolist(), out_mask.tolist())


def with_system_prompt(messages: Sequence[dict], system_prompt: str | None = None) -> list[dict]:
    """Return messages with a system prompt in front (replacing any existing one)."""
    rest = [m for m in messages if m.get("role") != "system"]
    return [{"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT}, *rest]
