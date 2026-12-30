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
        seq_len=192,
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
        seq_len=768,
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


def test_sft_resume_works_without_base_model(corpus):
    train(_cfg(corpus, steps=10, sample_every=0, eval_every=0))
    base = corpus / "ckpt" / "mozaik-tiny-base.pt"
    conv = [
        {"role": "user", "content": "Selam!"},
        {"role": "assistant", "content": "Merhaba!"},
    ]
    sft_dir = corpus / "sft"
    write_jsonl(sft_dir / "train.jsonl", [{"messages": conv}] * 16)
    cfg = _cfg(
        corpus,
        stage="sft",
        data=str(sft_dir),
        out=str(corpus / "sft_ckpt"),
        seq_len=384,
        init=str(base),
        resume="auto",
        steps=2,
        micro_batch=4,
        sample_every=0,
        eval_every=0,
    )
    train(cfg)
    base.unlink()  # resuming from last.pt must not require the original base checkpoint
    cfg.steps = 4
    result = train(cfg)
    assert result["step"] == 4


def test_trainer_preserves_model_max_seq_len(corpus):
    from mozaik.train.trainer import Trainer

    # mozaik-tiny preset has max_seq_len=384; training with seq_len=192 must keep 256.
    t = Trainer(_cfg(corpus, seq_len=192, steps=2, sample_every=0, eval_every=0))
    assert t.model.cfg.max_seq_len == 384


def test_empty_sft_dataset_raises():
    from mozaik.data.sft import SftDataset
    from mozaik.train.trainer import Dist, _sft_batches

    ds = SftDataset([], seq_len=384)
    with pytest.raises(ValueError, match="empty"):
        next(_sft_batches(TrainConfig(stage="sft"), Dist(), ds))


def test_resume_already_finished_does_not_return_nan_or_duplicate_val(corpus):
    train(_cfg(corpus, steps=10, log_every=5, sample_every=0, eval_every=10))
    out = corpus / "ckpt"
    val_before = [
        json.loads(line)
        for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
        if "validation" in line
    ]
    res = train(_cfg(corpus, steps=10, resume="auto", log_every=5, sample_every=0, eval_every=10))
    assert res["step"] == 10 and res["loss"] == res["loss"] and res["history"] == []
    val_after = [
        json.loads(line)
        for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
        if "validation" in line
    ]
    assert len(val_after) == len(val_before)


def test_grad_accum_weights_by_target_count(corpus):
    import numpy as np
    import torch

    from mozaik.train.trainer import Trainer

    # Two micro-batches with very different target counts (2 targets vs 18 targets).
    short_ids = np.full((1, 48), 256, dtype=np.uint16)
    short_ids[0, :4] = [257, 65, 66, 258]
    short_mask = np.zeros((1, 48), dtype=bool)
    short_mask[0, 1:3] = True

    long_ids = np.full((1, 48), 256, dtype=np.uint16)
    long_ids[0, :20] = [257, *range(65, 83), 258]
    long_mask = np.zeros((1, 48), dtype=bool)
    long_mask[0, 1:19] = True

    cfg1 = _cfg(
        corpus,
        out=str(corpus / "g1"),
        seq_len=48,
        micro_batch=2,
        grad_accum=1,
        steps=1,
        lr=1e-3,
        warmup=1,
        sample_every=0,
        eval_every=0,
    )
    cfg2 = _cfg(
        corpus,
        out=str(corpus / "g2"),
        seq_len=48,
        micro_batch=1,
        grad_accum=2,
        steps=1,
        lr=1e-3,
        warmup=1,
        sample_every=0,
        eval_every=0,
    )
    t1 = Trainer(cfg1)
    t2 = Trainer(cfg2)
    t2.model.load_state_dict(t1.model.state_dict())
    t1.batches = iter(
        [(np.concatenate([short_ids, long_ids]), np.concatenate([short_mask, long_mask]))]
    )
    t2.batches = iter([(short_ids, short_mask), (long_ids, long_mask)])
    r1 = t1.train()
    r2 = t2.train()
    assert r1["loss"] == pytest.approx(r2["loss"], rel=1e-5)
    for a, b in zip(t1.model.parameters(), t2.model.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_init_from_training_checkpoint_keeps_new_seed_rng(corpus):
    import torch

    from mozaik.train.trainer import Trainer

    train(_cfg(corpus, steps=4, sample_every=0, eval_every=0))
    last_pt = corpus / "ckpt" / "last.pt"
    t = Trainer(
        _cfg(
            corpus,
            out=str(corpus / "fresh"),
            init=str(last_pt),
            resume=None,
            seed=99,
            steps=1,
            sample_every=0,
            eval_every=0,
            eval_bytes=0,
        )
    )
    got = torch.rand(4)
    torch.manual_seed(99)
    # Trainer.__init__ creates MozaikModel (consuming RNG), then init loads weights without
    # restoring last.pt's RNG, so eval_bytes=0 also yields an empty validation dict cleanly.
    assert t.validation == {} and got.shape == (4,)
    state = torch.load(last_pt, weights_only=False)
    torch.set_rng_state(state["rng"]["torch"].cpu().to(torch.uint8))
    assert not torch.equal(got, torch.rand(4))


def test_trainer_cooldown_boost_safetensors_and_sft_pack(corpus):
    from mozaik.train.checkpoint import load_model
    from mozaik.train.trainer import Trainer

    # Base run with cooldown_boost + bf16 safetensors export.
    cfg = _cfg(
        corpus,
        steps=10,
        warmup=2,
        decay_fraction=0.4,
        cooldown_boost=2.0,
        export_safetensors=True,
        sample_every=0,
        eval_every=0,
    )
    t = Trainer(cfg)
    assert not t._cooldown_active
    t.train()
    assert t._cooldown_active
    st = corpus / "ckpt" / "mozaik-tiny-base.safetensors"
    assert st.exists()
    loaded = load_model(st, device="cpu")
    assert loaded.cfg.d_byte == t.model.cfg.d_byte

    # Packed SFT run reduces step count by combining short conversations.
    conv = [{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba!"}]
    sft_dir = corpus / "sft_pack"
    write_jsonl(sft_dir / "train.jsonl", [{"messages": conv}] * 16)
    sft_cfg = _cfg(
        corpus,
        stage="sft",
        data=str(sft_dir),
        out=str(corpus / "sft_pack_ckpt"),
        seq_len=1536,
        init=str(corpus / "ckpt" / "mozaik-tiny-base.pt"),
        steps=None,
        epochs=1,
        micro_batch=2,
        pack_sft=True,
        export_safetensors=True,
        sample_every=0,
        eval_every=0,
    )
    res = train(sft_cfg)
    assert res["step"] < 8
    assert (corpus / "sft_pack_ckpt" / "mozaik-tiny-chat.safetensors").exists()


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


def _log_rows(out):
    rows = [
        json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return [r for r in rows if "loss" in r]


def _covered_steps(rows):
    return [s for r in rows for s in range(r["step"] - len(r["losses"]) + 1, r["step"] + 1)]


def test_log_rows_hold_the_mean_and_every_step(corpus):
    import math

    result = train(_cfg(corpus, steps=25, sample_every=0, eval_every=0, ckpt_every_steps=0))
    rows = _log_rows(corpus / "ckpt")
    assert [r["step"] for r in rows] == [10, 20, 25]
    assert [len(r["losses"]) for r in rows] == [10, 10, 5]  # the last window is shorter
    assert _covered_steps(rows) == list(range(1, 26))
    for r in rows:
        assert r["loss"] == pytest.approx(sum(r["losses"]) / len(r["losses"]), abs=1e-5)
        assert r["bpb"] == pytest.approx(r["loss"] / math.log(2))
        assert 0 < r["grad_norm"] <= r["grad_norm_max"]
    flat = [v for r in rows for v in r["losses"]]
    assert flat == pytest.approx(result["history"], abs=1e-5)
    assert result["loss"] == pytest.approx(rows[-1]["loss"])


def test_window_stats_leave_out_overflowing_gradient_norms():
    import math

    from mozaik.train.trainer import window_stats

    stats = window_stats([2.0, 4.0], [1.0, math.inf])
    assert stats["loss"] == 3.0 and stats["bpb"] == pytest.approx(3.0 / math.log(2))
    assert stats["losses"] == [2.0, 4.0]
    assert stats["grad_norm"] == 1.0 and stats["grad_norm_max"] == 1.0
    stats = window_stats([1.0, 1.0, 1.0], [0.5, 2.0, 0.5])
    assert stats["grad_norm"] == 1.0 and stats["grad_norm_max"] == 2.0
    none = window_stats([1.0], [math.inf])  # every step of the window overflowed (fp16)
    assert none["grad_norm"] is None and none["grad_norm_max"] is None
