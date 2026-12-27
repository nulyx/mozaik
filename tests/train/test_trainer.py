import json
import random

import pytest

from mozaik.data.sft import write_jsonl
from mozaik.data.shards import ShardWriter
from mozaik.train import TrainConfig, train

WORDS = [
    "bugün",
    "hava",
    "çok",
    "güzel",
    "ve",
    "biz",
    "parkta",
    "yürüyüş",
    "yaptık",
    "the",
    "weather",
    "is",
    "nice",
    "today",
]


def _toy_corpus(path):
    rng = random.Random(0)
    for name, n in (("tr_kaynak", 200), ("en_kaynak", 200)):
        with ShardWriter(path / name) as w:
            for _ in range(n):
                w.write_text(" ".join(rng.choice(WORDS) for _ in range(30)))
        with ShardWriter(path / "validation" / name) as w:
            for _ in range(10):
                w.write_text(" ".join(rng.choice(WORDS) for _ in range(30)))
    report = {
        "sources": {
            "tr_kaynak": {"lang": "tr", "seen_bytes": 1},
            "en_kaynak": {"lang": "en", "seen_bytes": 1},
        }
    }
    (path / "report.json").write_text(json.dumps(report))


def _cfg(tmp_path, **kw):
    base = dict(
        stage="base",
        model="mozaik-tiny",
        data=str(tmp_path / "data"),
        out=str(tmp_path / "ckpt"),
        seq_len=128,
        micro_batch=4,
        grad_accum=1,
        steps=80,
        lr=3e-3,
        warmup=5,
        decay_fraction=0.2,
        sample_every=40,
        sample_bytes=16,
        eval_every=40,
        eval_bytes=4000,
        ckpt_every_steps=40,
        log_every=10,
        quiet=True,
        device="cpu",
    )
    base.update(kw)
    return TrainConfig(**base)


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "data").mkdir()
    _toy_corpus(tmp_path / "data")
    return tmp_path


def test_base_training_learns_and_saves(corpus):
    result = train(_cfg(corpus))
    hist = result["history"]
    assert sum(hist[-10:]) / 10 < sum(hist[:5]) / 5 - 1.0, "loss should drop clearly"
    out = corpus / "ckpt"
    assert (out / "last.pt").exists()
    assert (out / "mozaik-tiny-base.pt").exists()
    samples = [
        json.loads(line)
        for line in (out / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {s["step"] for s in samples} == {40, 80}
    assert {s["lang"] for s in samples} == {"tr", "en"}
    logs = [
        json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    val = [r for r in logs if "validation" in r]
    assert (
        val
        and val[-1]["validation"]["tr_kaynak"]["bpb"]
        < val[0]["validation"]["tr_kaynak"]["bpb"] + 1e-6
    )


def test_resume_continues_step_count(corpus):
    train(_cfg(corpus, steps=40))
    result = train(_cfg(corpus, steps=60, resume="auto"))
    assert result["step"] == 60
    assert len(result["history"]) == 20


def test_sft_from_base(corpus):
    train(_cfg(corpus, steps=20, sample_every=0, eval_every=0))
    conv = [
        {"role": "user", "content": "Selam!"},
        {"role": "assistant", "content": "Merhaba, nasılsın?"},
    ]
    sft_dir = corpus / "sft"
    write_jsonl(sft_dir / "train.jsonl", [{"messages": conv}] * 32)
    write_jsonl(sft_dir / "validation.jsonl", [{"messages": conv}] * 4)
    cfg = _cfg(
        corpus,
        stage="sft",
        data=str(sft_dir),
        out=str(corpus / "sft_ckpt"),
        seq_len=512,
        init=str(corpus / "ckpt" / "mozaik-tiny-base.pt"),
        steps=None,
        epochs=3,
        micro_batch=8,
        lr=3e-3,
        warmup=2,
        sample_every=0,
        eval_every=6,
    )
    result = train(cfg)
    assert result["step"] == 12  # 32 conversations x 3 epochs / 8 per step
    assert result["history"][-1] < result["history"][0]
    assert (corpus / "sft_ckpt" / "mozaik-tiny-chat.pt").exists()
    assert "sft" in result["validation"]


def test_base_requires_steps(corpus):
    with pytest.raises(ValueError):
        train(_cfg(corpus, steps=None))


def test_summarize_validation_weights_by_bytes():
    import math

    from mozaik.train.trainer import summarize_validation

    results = {
        "a": {"loss": math.log(2) * 1.0, "bytes": 100},
        "b": {"loss": math.log(2) * 2.0, "bytes": 300},
        "c": {"loss": math.log(2) * 4.0, "bytes": 100},
    }
    out = summarize_validation(results, {"a": "tr", "b": "tr", "c": "en"})
    assert out["tr"] == pytest.approx(1.75) and out["en"] == pytest.approx(4.0)
    assert out["total"] == pytest.approx(2.2)
    assert summarize_validation({"sft": {"loss": math.log(2), "bytes": 10}}, {}) == {
        "total": pytest.approx(1.0)
    }
