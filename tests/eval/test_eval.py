import json

import numpy as np
import pytest
import torch

from mozaik.data.shards import ShardWriter
from mozaik.eval import (
    CHAT_QUESTIONS,
    TASKS,
    MCItem,
    evaluate_bpb,
    evaluate_items,
    measure_speed,
    run_chat_eval,
    score_choices,
    write_report,
)
from mozaik.eval.bpb import bpb_from_sequences
from mozaik.inference import Generator
from mozaik.model import MozaikModel, get_config
from mozaik.tokenizer import BOS_ID, PAD_ID

CFG = get_config("mozaik-tiny")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MozaikModel(CFG).eval()


def test_bpb_ignores_padding(model):
    seq = np.full((1, 96), PAD_ID, dtype=np.uint16)
    seq[0, 0] = BOS_ID
    seq[0, 1:11] = np.frombuffer(b"merhabalar", dtype=np.uint8)
    r = bpb_from_sequences(model, seq, 1, "cpu")
    assert r["bytes"] == 10
    assert 5 < r["bpb"] < 12  # near log2(272) ~ 8.1 for an untrained model


def test_evaluate_bpb_per_language(model, tmp_path):
    for name in ("a_tr", "b_en"):
        with ShardWriter(tmp_path / "validation" / name) as w:
            w.write_text("örnek metin " * 10)
    report = {"sources": {"a_tr": {"lang": "tr"}, "b_en": {"lang": "en"}}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    r = evaluate_bpb(model, tmp_path, seq_len=192, batch_size=2)
    assert set(r["sources"]) == {"a_tr", "b_en"}
    assert set(r["languages"]) == {"tr", "en"}
    assert r["total"]["bytes"] == r["sources"]["a_tr"]["bytes"] + r["sources"]["b_en"]["bytes"]

    # Empty report.json and max_bytes=0 must not crash.
    (tmp_path / "report.json").write_text("{}")
    empty = evaluate_bpb(model, tmp_path, seq_len=192, max_bytes=0, batch_size=2, quiet=True)
    assert empty["sources"] == {} and empty["total"]["bytes"] == 0


def test_score_choices_and_items(model):
    scores = score_choices(model, "Soru: 2+2?\nCevap:", [" 4", " beş", " yedi yüz"])
    assert len(scores) == 3 and all(np.isfinite(scores))
    items = [MCItem("Gök", [" mavi", " yeşil"], 0), MCItem("Kar", [" beyaz", " siyah", " mor"], 0)]
    r = evaluate_items(model, items)
    assert r["n"] == 2 and 0 <= r["accuracy"] <= 1
    assert r["random"] == pytest.approx((1 / 2 + 1 / 3) / 2)
    chat_scores = score_choices(model, "Merhaba", [" a", " b"], chat=True)
    assert len(chat_scores) == 2


def test_score_choices_handles_empty_and_overlong(model):
    scores = score_choices(model, "Soru:", ["", " cevap", "x" * (CFG.max_seq_len + 50)])
    assert scores[0] == float("-inf")
    assert np.isfinite(scores[1]) and np.isfinite(scores[2])


def test_measure_speed_clamps_prompt_to_context(model):
    gen = Generator(model)
    speed = measure_speed(gen, prompt_bytes=CFG.max_seq_len, new_bytes=8, repeats=1)
    assert speed["bytes_per_s"] > 0


def test_task_adapters():
    arc = TASKS["arc_tr"].adapter(
        {"question": "Q", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "B"}
    )
    assert arc.label == 1 and arc.choices == [" a", " b"]
    hs = TASKS["hellaswag_tr"].adapter({"ctx": "c", "endings": ["x", "y", "z", "w"], "label": "2"})
    assert hs.label == 2
    piqa = TASKS["piqa_tr"].adapter({"goal": "g", "sol1": "s1", "sol2": "s2", "label": 1})
    assert piqa.label == 1
    row = {
        "flores_passage": "p",
        "question": "q",
        "correct_answer_num": "3",
        **{f"mc_answer{i}": f"c{i}" for i in range(1, 5)},
    }
    bb = TASKS["belebele_tr"].adapter(row)
    assert bb.label == 2 and "Soru: q" in bb.context
    assert TASKS["arc_tr"].adapter({"question": "Q", "choices": {}, "answerKey": "A"}) is None


def test_chat_questions_balanced():
    langs = [q[0] for q in CHAT_QUESTIONS]
    assert langs.count("tr") == 25 and langs.count("en") == 25


def test_chat_eval_speed_and_report(tmp_path):
    torch.manual_seed(0)
    gen = Generator(MozaikModel(get_config("mozaik-tiny", max_seq_len=1536)).eval())
    rows = run_chat_eval(gen, tmp_path / "chat.jsonl", max_bytes=8, quiet=True)
    assert len(rows) == 50
    assert len((tmp_path / "chat.jsonl").read_text(encoding="utf-8").splitlines()) == 50
    speed = measure_speed(gen, prompt_bytes=32, new_bytes=16, repeats=1)
    assert speed["bytes_per_s"] > 0 and speed["cache_mb"] > 0
    bpb = {
        "sources": {"a": {"bpb": 1.5, "bytes": 10}},
        "languages": {"tr": {"bpb": 1.5, "bytes": 10}},
        "total": {"bpb": 1.5, "bytes": 10},
    }
    tasks = {"arc_tr": {"lang": "tr", "accuracy": 0.3, "random": 0.25, "n": 100}}
    path = write_report(tmp_path / "rapor.md", "mozaik-tiny", "x.pt", bpb, tasks, rows, speed)
    text = path.read_text(encoding="utf-8")
    for section in ("Bayt başına bit", "Çoktan seçmeli", "Hız ve bellek", "Sohbet örnekleri"):
        assert section in text
