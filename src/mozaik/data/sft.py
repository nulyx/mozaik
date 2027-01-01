"""Supervised fine-tuning (chat) data: source adapters, filtering and batching."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mozaik.tokenizer.chat_template import encode_chat, with_system_prompt
from mozaik.tokenizer.constants import PAD_ID
from mozaik.tokenizer.layout import DEFAULT_LAYOUT, BlockLayout, padding_needed

Message = dict[str, str]
Conversation = list[Message]

_ROLE_MAP = {
    "user": "user",
    "human": "user",
    "prompter": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "system": "system",
}


def normalize_conversation(messages: Iterable[dict]) -> Conversation | None:
    """Map role names, drop system/tool turns and check user/assistant alternation.

    Returns None for conversations that are unusable (tool calls, empty turns, wrong order).
    """
    out: Conversation = []
    for m in messages:
        role = _ROLE_MAP.get(str(m.get("role") or m.get("from") or "").lower())
        content = m.get("content") if "content" in m else m.get("value")
        if role is None or m.get("tool_calls"):
            return None
        if role == "system":
            continue
        if not isinstance(content, str) or not content.strip():
            return None
        out.append({"role": role, "content": content.strip()})
    if len(out) < 2 or out[0]["role"] != "user" or out[-1]["role"] != "assistant":
        return None
    for a, b in zip(out, out[1:], strict=False):
        if a["role"] == b["role"]:
            return None
    return out


def _pair(user: str | None, assistant: str | None) -> Conversation | None:
    if not user or not assistant:
        return None
    return normalize_conversation(
        [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    )


# ---- adapters: row -> list of conversations --------------------------------------------


def adapt_messages(row: dict) -> list[Conversation]:
    if row.get("tools") or row.get("has_tools"):
        return []
    if str(row.get("task_type", "")).lower() in {"code", "tool_calling", "tool_use"}:
        return []
    msgs = row.get("messages") or row.get("conversations") or []
    conv = normalize_conversation(msgs)
    return [conv] if conv else []


def adapt_aya(lang_code: str) -> Callable[[dict], list[Conversation]]:
    def adapter(row: dict) -> list[Conversation]:
        if row.get("language_code") != lang_code:
            return []
        conv = _pair(row.get("inputs"), row.get("targets"))
        return [conv] if conv else []

    return adapter


def adapt_muri(row: dict) -> list[Conversation]:
    if row.get("language") not in ("tur", "Turkish"):
        return []
    conv = _pair(row.get("input"), row.get("output"))
    return [conv] if conv else []


def adapt_wiki_qa(row: dict) -> list[Conversation]:
    pairs = row.get("aiResponse") or []
    convs = [_pair(p.get("input"), p.get("output")) for p in pairs if isinstance(p, dict)]
    return [c for c in convs if c]


def adapt_recipe_instruction(row: dict) -> list[Conversation]:
    conv = _pair(row.get("user"), row.get("assistant"))
    return [conv] if conv else []


def adapt_qa_tr(row: dict) -> list[Conversation]:
    conv = _pair(row.get("soru"), row.get("cevap"))
    return [conv] if conv else []


def adapt_alignment(row: dict) -> list[Conversation]:
    conv = _pair(row.get("prompt"), row.get("chosen"))
    return [conv] if conv else []


def adapt_dolly(row: dict) -> list[Conversation]:
    instruction = row.get("instruction") or ""
    context = row.get("context") or ""
    user = f"{instruction}\n\n{context}" if context else instruction
    conv = _pair(user, row.get("response"))
    return [conv] if conv else []


def oasst_conversations(rows: Iterable[dict], lang: str) -> Iterator[Conversation]:
    """Rebuild conversations from OpenAssistant message trees (best-ranked path)."""
    by_id: dict[str, dict] = {}
    children: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("lang") != lang or r.get("deleted"):
            continue
        by_id[r["message_id"]] = r
        if r.get("parent_id"):
            children.setdefault(r["parent_id"], []).append(r)
    for root in (r for r in by_id.values() if not r.get("parent_id")):
        path = [root]
        node = root
        visited = {root["message_id"]}
        while children.get(node["message_id"]):
            kids = [k for k in children[node["message_id"]] if k["message_id"] not in visited]
            if not kids:
                break
            node = min(kids, key=lambda k: k.get("rank") if k.get("rank") is not None else 99)
            visited.add(node["message_id"])
            path.append(node)
        while path and _ROLE_MAP.get(str(path[-1].get("role") or "").lower()) != "assistant":
            path.pop()
        conv = normalize_conversation({"role": m["role"], "content": m["text"]} for m in path)
        if conv:
            yield conv


@dataclass(frozen=True)
class SftSource:
    name: str
    hf_id: str
    lang: str
    take: int
    adapter: Callable[[dict], list[Conversation]] | None
    config: str | None = None
    split: str = "train"


SFT_SOURCES: tuple[SftSource, ...] = (
    # Turkish (~25k)
    SftSource("aya_tr", "CohereLabs/aya_dataset", "tr", 10_000, adapt_aya("tur")),
    SftSource("oasst2_tr", "OpenAssistant/oasst2", "tr", 5_000, None),
    SftSource("everyday_tr", "SoAp9035/everyday-conversations-tur", "tr", 3_000, adapt_messages),
    SftSource(
        "customer_tr",
        "emreseyhan/Turkish-customer-service-conversations",
        "tr",
        2_695,
        adapt_messages,
    ),
    SftSource("marul_tr", "MarulAI/Marul-SFT-TR", "tr", 6_000, adapt_messages),
    SftSource("chatmax_tr", "cisimcik/turkish-chat-max-25k", "tr", 3_000, adapt_messages),
    SftSource("muri_tr", "akoksal/muri-it", "tr", 3_000, adapt_muri),
    SftSource("wikiqa_tr", "Quardo/wikipedia-turkish-qa-v2", "tr", 3_000, adapt_wiki_qa),
    SftSource(
        "recipes_tr",
        "Ethosoft/Turkish-Recipe-Corpus",
        "tr",
        2_000,
        adapt_recipe_instruction,
        config="instruction",
    ),
    SftSource(
        "genelkultur_tr", "nisancoskun/turkish_general_knowledge_qa", "tr", 1_000, adapt_qa_tr
    ),
    SftSource("alignment_tr", "ritterlich/tr-alignment-dataset", "tr", 2_000, adapt_alignment),
    # English (~25k)
    SftSource("smoltalk_en", "HuggingFaceTB/smol-smoltalk", "en", 15_000, adapt_messages),
    SftSource("dolly_en", "databricks/databricks-dolly-15k", "en", 4_000, adapt_dolly),
    SftSource("oasst2_en", "OpenAssistant/oasst2", "en", 4_000, None),
    SftSource("aya_en", "CohereLabs/aya_dataset", "en", 2_000, adapt_aya("eng")),
)


def stream_conversations(
    source: SftSource, seed: int = 42, revision=None
) -> Iterator[Conversation]:  # pragma: no cover
    """Stream conversations of an SFT source from the Hugging Face Hub."""
    from datasets import load_dataset

    if source.adapter is None:  # OpenAssistant trees need all rows of a split
        rows = load_dataset(source.hf_id, split=source.split, revision=revision)
        yield from oasst_conversations(rows, source.lang)
        return
    ds = load_dataset(
        source.hf_id, source.config, split=source.split, revision=revision, streaming=True
    )
    for row in ds.shuffle(seed=seed, buffer_size=10_000):
        yield from source.adapter(row)


# ---- dataset and batching ---------------------------------------------------------------


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


class EncodedWriter:
    """Write aligned assistant masks and IDs once during preparation."""

    def __init__(self, prefix):
        self.ids = prefix.with_suffix(".ids").open("wb")
        self.mask = prefix.with_suffix(".mask").open("wb")
        self.index = prefix.with_suffix(".offsets").open("wb")
        self.index.write(bytes(8))

    def append(self, ids, mask):
        self.ids.write(ids)
        self.mask.write(mask)
        self.index.write(self.mask.tell().to_bytes(8, "little"))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for f in (self.ids, self.mask, self.index):
            f.close()


class MappedItems:
    """Store only packing plans, materializing one packed row at a time."""

    def __init__(self, path, seq_len, pack):
        self.offsets = np.memmap(path.with_suffix(".offsets"), dtype="<u8", mode="r")
        if self.offsets[-1]:
            self.ids = np.memmap(path.with_suffix(".ids"), dtype=np.uint16, mode="r")
            self.mask = np.memmap(path.with_suffix(".mask"), dtype=bool, mode="r")
            if len(self.ids) != len(self.mask) or len(self.mask) != self.offsets[-1]:
                raise ValueError("Invalid SFT cache")
        lengths = np.diff(self.offsets)
        valid = np.flatnonzero(lengths <= seq_len)
        self.dropped = len(lengths) - len(valid)
        self.groups = []
        self.sizes = []
        if pack:
            valid = valid[np.argsort(-lengths[valid], kind="stable")]
        for i in valid:
            n = int(lengths[i])
            if not pack or not self.sizes or self.sizes[-1] + n > seq_len:
                self.groups.append([])
                self.sizes.append(0)
            self.groups[-1].append(i)
            self.sizes[-1] += n

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        spans = [slice(int(self.offsets[k]), int(self.offsets[k + 1])) for k in self.groups[i]]

        def read(arr):
            return arr[spans[0]] if len(spans) == 1 else np.concatenate([arr[s] for s in spans])

        return read(self.ids), read(self.mask)


class SftDataset:
    """Encoded conversations ready for batching.

    Each conversation gets the default system prompt and is encoded with block-aligned
    messages (``layout``: the model's block layout). Conversations longer than ``seq_len``
    positions are dropped, not truncated. With ``pack=True``, short conversations are packed
    back-to-back up to ``seq_len`` on block boundaries to minimize padding.
    """

    def __init__(
        self,
        conversations: list[Conversation],
        seq_len: int,
        system_prompt: str | None = None,
        pack: bool = False,
        layout: BlockLayout = DEFAULT_LAYOUT,
    ):
        raw_items: list[tuple[np.ndarray, np.ndarray]] = []
        self.dropped = 0
        self.layout = layout
        for conv in conversations:
            enc = encode_chat(with_system_prompt(conv, system_prompt), layout=layout)
            if len(enc) > seq_len:
                self.dropped += 1
                continue
            raw_items.append(
                (np.asarray(enc.ids, dtype=np.uint16), np.asarray(enc.mask, dtype=bool))
            )
        self.num_conversations = len(raw_items)
        self.seq_len = seq_len
        self.packed = pack
        self.items = _pack_sft_items(raw_items, seq_len) if pack else raw_items

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        seq_len: int,
        system_prompt: str | None = None,
        pack: bool = False,
        layout: BlockLayout = DEFAULT_LAYOUT,
    ) -> SftDataset:
        path = Path(path)
        if (
            layout == DEFAULT_LAYOUT
            and system_prompt is None
            and path.with_suffix(".offsets").exists()
        ):
            ds = cls([], seq_len, system_prompt, pack, layout)
            ds.items = MappedItems(path, seq_len, pack)
            ds.dropped = ds.items.dropped
            ds.num_conversations = len(ds.items.offsets) - 1 - ds.dropped
            return ds
        rows = read_jsonl(path)
        return cls([row["messages"] for row in rows], seq_len, system_prompt, pack, layout)

    def __len__(self) -> int:
        return len(self.items)

    def batches(
        self,
        batch_size: int,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        bucket: bool = True,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """One epoch of ``(ids, mask)`` batches padded to the longest item (whole blocks).

        With ``bucket=True`` and ``shuffle=True``, similar-length items are grouped inside
        shuffled megabatches to cut padding waste without changing the batch count.
        """
        order = np.arange(len(self.items))
        rng = np.random.default_rng(seed)
        if shuffle:
            order = rng.permutation(order)
        order = order[rank::world_size]
        if shuffle and bucket and len(order) > batch_size * 2:
            mega = batch_size * 16
            groups: list[np.ndarray] = []
            for start in range(0, len(order), mega):
                block = order[start : start + mega]
                block = block[
                    np.argsort(
                        [
                            self.items.sizes[i]
                            if isinstance(self.items, MappedItems)
                            else len(self.items[i][0])
                            for i in block
                        ],
                        kind="stable",
                    )
                ]
                for b_start in range(0, len(block), batch_size):
                    groups.append(block[b_start : b_start + batch_size])
            for idx in rng.permutation(len(groups)):
                yield _collate_sft([self.items[i] for i in groups[idx]], self.layout.size)
            return
        for start in range(0, len(order), batch_size):
            chunk = [self.items[i] for i in order[start : start + batch_size]]
            yield _collate_sft(chunk, self.layout.size)


def _pack_sft_items(
    items: list[tuple[np.ndarray, np.ndarray]], seq_len: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pack block-aligned conversations into sequences of length <= ``seq_len``."""
    if not items:
        return []
    # First-fit decreasing packs short and medium conversations tightly.
    bins_ids: list[list[np.ndarray]] = []
    bins_mask: list[list[np.ndarray]] = []
    bins_len: list[int] = []
    for ids, mask in sorted(items, key=lambda pair: len(pair[0]), reverse=True):
        n = len(ids)
        placed = False
        for idx, used in enumerate(bins_len):
            if used + n <= seq_len:
                bins_ids[idx].append(ids)
                bins_mask[idx].append(mask)
                bins_len[idx] = used + n
                placed = True
                break
        if not placed:
            bins_ids.append([ids])
            bins_mask.append([mask])
            bins_len.append(n)
    return [
        (np.concatenate(id_parts), np.concatenate(mask_parts))
        for id_parts, mask_parts in zip(bins_ids, bins_mask, strict=True)
    ]


def _collate_sft(
    chunk: list[tuple[np.ndarray, np.ndarray]], block_size: int
) -> tuple[np.ndarray, np.ndarray]:
    length = max(len(ids) for ids, _ in chunk)
    length += padding_needed(length, block_size)
    ids = np.full((len(chunk), length), PAD_ID, dtype=np.uint16)
    mask = np.zeros((len(chunk), length), dtype=bool)
    for row, (i, m) in enumerate(chunk):
        ids[row, : len(i)] = i
        mask[row, : len(m)] = m
    return ids, mask
