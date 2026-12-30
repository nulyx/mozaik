"""Multiple-choice benchmarks scored by length-normalized log-likelihood.

Each choice is scored as the mean log-probability of its bytes given the context
(dividing by the byte count keeps long choices from being penalized). The choice with
the highest score is the prediction.

The field names of the Turkish BILGEM sets are assumed to follow the original English
datasets (ARC, HellaSwag, PIQA); verify them on first use.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from mozaik.tokenizer.byte_codec import encode
from mozaik.tokenizer.chat_template import encode_chat, with_system_prompt
from mozaik.tokenizer.constants import BOS_ID, PAD_ID
from mozaik.tokenizer.layout import DEFAULT_LAYOUT, BlockLayout, padding_needed


@dataclass
class MCItem:
    context: str
    choices: list[str]
    label: int


# ---- adapters: dataset row -> MCItem ----------------------------------------------------


def _arc(row: dict) -> MCItem | None:
    choices = row.get("choices") or {}
    texts, labels = choices.get("text") or [], choices.get("label") or []
    if not texts or row.get("answerKey") not in labels:
        return None
    return MCItem(
        f"Soru: {row['question']}\nCevap:", [f" {t}" for t in texts], labels.index(row["answerKey"])
    )


def _hellaswag(row: dict) -> MCItem | None:
    ctx = row.get("ctx") or f"{row.get('ctx_a', '')} {row.get('ctx_b', '')}".strip()
    endings = row.get("endings") or []
    if not ctx or not endings or row.get("label") in (None, ""):
        return None
    return MCItem(ctx, [f" {e}" for e in endings], int(row["label"]))


def _piqa(row: dict) -> MCItem | None:
    if row.get("label") in (None, ""):
        return None
    return MCItem(
        f"Amaç: {row['goal']}\nÇözüm:", [f" {row['sol1']}", f" {row['sol2']}"], int(row["label"])
    )


def _belebele(question_word: str, answer_word: str) -> Callable[[dict], MCItem | None]:
    def adapter(row: dict) -> MCItem | None:
        choices = [row.get(f"mc_answer{i}") for i in range(1, 5)]
        if None in choices or not row.get("correct_answer_num"):
            return None
        context = f"{row['flores_passage']}\n{question_word}: {row['question']}\n{answer_word}:"
        return MCItem(context, [f" {c}" for c in choices], int(row["correct_answer_num"]) - 1)

    return adapter


@dataclass(frozen=True)
class Task:
    name: str
    hf_id: str
    lang: str
    adapter: Callable[[dict], MCItem | None]
    config: str | None = None
    splits: tuple[str, ...] = ("test", "validation", "train")


TASKS: dict[str, Task] = {
    "arc_tr": Task("arc_tr", "BILGEM-AI/ARC-Challenge-TR", "tr", _arc),
    "hellaswag_tr": Task(
        "hellaswag_tr",
        "BILGEM-AI/Hellaswag-TR",
        "tr",
        _hellaswag,
        splits=("validation", "test", "train"),
    ),
    "piqa_tr": Task(
        "piqa_tr", "BILGEM-AI/PIQA-TR", "tr", _piqa, splits=("validation", "test", "train")
    ),
    "belebele_tr": Task(
        "belebele_tr", "facebook/belebele", "tr", _belebele("Soru", "Cevap"), "tur_Latn"
    ),
    "belebele_en": Task(
        "belebele_en", "facebook/belebele", "en", _belebele("Question", "Answer"), "eng_Latn"
    ),
}


def load_items(task: Task, limit: int | None = None) -> list[MCItem]:  # pragma: no cover - network
    from datasets import load_dataset

    last_error = None
    for split in task.splits:
        try:
            ds = load_dataset(task.hf_id, task.config, split=split)
            break
        except Exception as e:  # noqa: BLE001 - try the next split name
            last_error = e
    else:
        raise RuntimeError(f"could not load {task.hf_id}: {last_error}")
    items = []
    for row in ds:
        item = task.adapter(row)
        if item:
            items.append(item)
        if limit and len(items) >= limit:
            break
    return items


# ---- scoring ------------------------------------------------------------------------------


def _prefix_ids(context: str, chat: bool, layout: BlockLayout = DEFAULT_LAYOUT) -> list[int]:
    if chat:
        return encode_chat(
            with_system_prompt([{"role": "user", "content": context}]),
            add_generation_prompt=True,
            layout=layout,
        ).ids
    return [BOS_ID, *encode(context)]


@torch.no_grad()
def score_choices(
    model, context: str, choices: list[str], device="cpu", chat: bool = False
) -> list[float]:
    """Mean log-probability per byte of each choice given the context.

    Context and choice are cut into the model's blocks together (with word-bounded blocks the
    choice bytes may move past pads); a row longer than the context window loses whole blocks
    from the front.
    """
    layout: BlockLayout = model.cfg.layout
    size, max_len = layout.size, model.cfg.max_seq_len
    prefix = _prefix_ids(context, chat, layout)
    rows, targets = [], []
    for c in choices:
        body = encode(c)
        laid, _, index = layout.arrange(prefix + body, close_end=False)
        drop = max(0, -(-(len(laid) - max_len) // size) * size)  # whole blocks from the front
        rows.append(laid[drop:].astype(np.int64))
        pos = index[len(index) - len(body) :] - drop
        targets.append(pos[pos >= 0])
    length = max(len(r) for r in rows)
    length += padding_needed(length, size)
    ids = np.full((len(rows), length), PAD_ID, dtype=np.int64)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = r
    ids_t = torch.from_numpy(ids).to(device)
    logp = F.log_softmax(model(ids_t).float(), dim=-1)
    scores = []
    for i, pos in enumerate(targets):
        if len(pos) == 0:
            scores.append(float("-inf"))
            continue
        positions = torch.from_numpy(pos).to(device)
        scores.append(float(logp[i, positions, ids_t[i, positions]].mean()))
    return scores


def evaluate_items(
    model,
    items: Iterable[MCItem],
    device="cpu",
    chat: bool = False,
    desc: str = "test",
    quiet: bool = True,
) -> dict:
    from mozaik.progress import tqdm

    items = list(items)
    correct = 0
    for item in tqdm(items, desc=desc, unit="soru", disable=quiet):
        scores = score_choices(model, item.context, item.choices, device, chat)
        correct += int(int(np.argmax(scores)) == item.label)
    n = len(items)
    random_level = float(np.mean([1 / len(i.choices) for i in items])) if items else 0.0
    return {"accuracy": correct / n if n else 0.0, "n": n, "random": random_level}


def evaluate_tasks(
    model,
    names: list[str],
    limit: int | None = None,
    device="cpu",
    chat: bool = False,
    quiet: bool = False,
) -> dict:
    model.eval()
    results = {}
    for name in names:
        task = TASKS[name]
        items = load_items(task, limit)
        results[name] = {
            "lang": task.lang,
            **evaluate_items(model, items, device, chat, desc=name, quiet=quiet),
        }
    return results
