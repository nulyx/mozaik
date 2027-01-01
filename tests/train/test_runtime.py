"""Small CPU regressions for the optimized training path."""

import json

import numpy as np
import pytest
import torch

from mozaik.model import MozaikModel, get_config
from mozaik.tokenizer.layout import encode_document
from mozaik.train.checkpoint import latest_checkpoint
from mozaik.train.runtime import boundaries
from mozaik.train.search import select_lr
from mozaik.train.trainer import Trainer

from .test_trainer import _cfg, _toy_corpus


@pytest.fixture
def corpus(tmp_path):
    _toy_corpus(tmp_path / "data")
    return tmp_path


def config(root, **kwargs):
    return _cfg(root, **dict(dict(sample_every=0, eval_every=0, steps=4, micro_batch=1), **kwargs))


def test_nonfinite_updates_do_not_advance(corpus):
    t = Trainer(config(corpus, steps=2, precision="bf16"))

    def infinite(grad):
        if t.attempts == 1:
            return torch.full_like(grad, torch.inf)
        return grad

    t.model.embed.weight.register_hook(infinite)
    t.train()
    assert t.attempts == 3 and t.skipped == 1 and t.step == 2
    assert torch.isfinite(t.model.embed.weight).all()
    t = Trainer(config(corpus, resume="auto", max_consecutive_skips=2))
    before = t.model.embed.weight.clone()
    t.model.embed.weight.register_hook(lambda grad: torch.full_like(grad, torch.nan))
    with pytest.raises(FloatingPointError):
        t.train()
    assert t.step == 2 and torch.equal(before, t.model.embed.weight)


def test_prefetch_ema_schedule_and_profile(corpus):
    t = Trainer(
        config(
            corpus,
            grad_accum=2,
            prefetch_batches=1,
            checkpoint_unit=True,
            checkpoint_global_every=1,
            variable_attention=True,
            async_checkpoint=True,
            ema_decay=0.9,
            ckpt_every_steps=2,
            profile=True,
            progressive_context=True,
        )
    )
    t.train()
    logs = [json.loads(line) for line in (t.out / "log.jsonl").read_text().splitlines()]
    assert t.seen_bytes == sum(r["tr_bytes"] + r["en_bytes"] for r in logs if "loss" in r)
    log = logs[0]
    assert log["bytes_per_s"] < log["positions_per_s"]
    assert log["profile"]["seconds"]["optimizer"] > 0
    state = torch.load(latest_checkpoint(t.out), weights_only=True)
    assert state["extra"]["ema"] and state["extra"]["seen_bytes"] == t.seen_bytes
    assert (t.out / "last.pt").samefile(t.out / "step_000004.pt")
    assert torch.equal(
        torch.load(t.out / "mozaik-tiny-base.pt", weights_only=True)["model"]["embed.weight"],
        t.ema["embed.weight"],
    )


def test_pointer_fallback(corpus, monkeypatch):
    def unsupported(*args):
        raise OSError

    monkeypatch.setattr("mozaik.train.checkpoint.os.link", unsupported)
    t = Trainer(config(corpus))
    t.train()
    assert latest_checkpoint(t.out).name == "step_000004.pt"


def test_resume_inside_cooldown(corpus, monkeypatch):
    import mozaik.data.sources as registry

    monkeypatch.setattr(
        registry, "cooldown_weights", lambda w, langs, boost: {"tr_kaynak": 3, "en_kaynak": 1}
    )

    def cfg(**kw):
        return config(
            corpus,
            steps=9,
            warmup=1,
            cooldown_boost=2.0,
            decay_fraction=0.65,
            ckpt_every_steps=6,
            **kw,
        )

    t = Trainer(cfg())
    t.train()
    u = Trainer(cfg(resume=str(t.out / "step_000006.pt")))
    assert u._cooldown_active
    u.train()
    assert u._sampler == t._sampler
    assert torch.equal(t.model.embed.weight, u.model.embed.weight)


def test_byte_schedule_and_search(corpus):
    cfg = config(
        corpus,
        steps="auto",
        schedule_by_bytes=True,
        grad_accum="auto",
        target_global_sequences=2,
        lr_candidates=[0.001, 0.002],
        lr_trial_steps=2,
    )
    select_lr(cfg)
    assert (corpus / "ckpt" / "lr_trials.json").is_file()
    t = Trainer(cfg)
    assert t.cfg.grad_accum == 2
    t.train()
    assert t.seen_bytes >= t.byte_budget > 0


@pytest.mark.parametrize("kernel", [1, 7])
def test_variable_length_and_amp_isolation(kernel):
    torch.manual_seed(1)
    model = MozaikModel(get_config("mozaik-tiny", byte_kernel=kernel)).eval()
    tail = encode_document("second document stays the same")
    ids = torch.tensor([encode_document(c * 22) + tail for c in ("a", "b")])
    packed, sizes = boundaries(ids.numpy(), 24, True)
    with torch.no_grad():
        assert torch.allclose(model(ids), model(ids, packed=packed, segments=sizes), atol=1e-5)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(ids)
        assert np.array_equal(out[0, 24:].float().numpy(), out[1, 24:].float().numpy())


def test_sft_target_budget_and_cache(corpus):
    from mozaik.data.prepare import prepare_sft

    def examples(source):
        for i in range(10):
            yield [{"role": "user", "content": str(i)}, {"role": "assistant", "content": "ışık"}]

    data = corpus / "sft"
    prepare_sft(data, ["aya_tr"], examples, identity_count=0, quiet=True)
    t = Trainer(
        config(
            corpus,
            stage="sft",
            steps="auto",
            data=str(data),
            seq_len=768,
            epochs=1,
            target_assistant_bytes=18,
            pack_sft=True,
            prefetch_batches=1,
        )
    )
    assert t.byte_budget == 9 * len("ışık".encode())
    t.train()
    assert t.seen_bytes >= t.byte_budget
    assert t.last_training_row["conversations"] >= 9
    assert t.last_training_row["assistant_bytes"] == t.seen_bytes


@pytest.mark.parametrize("folder", ["", "validation"])
def test_same_size_change_refuses_resume(corpus, folder):
    from mozaik.train.trainer import ResumeError

    t = Trainer(config(corpus, steps=1))
    t.train()
    file = corpus / "data" / folder / "en_kaynak.bin"
    data = file.read_bytes()
    file.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ResumeError):
        Trainer(config(corpus, resume="auto"))


def test_z_loss_gradients_match_reference():
    import torch.nn.functional as F

    from mozaik.model.model import training_loss
    from mozaik.tokenizer import PAD_ID

    logits = torch.randn(1, 4, 272, requires_grad=True)
    ids = torch.tensor([[1, 2, 3, PAD_ID]])
    loss, _, _ = training_loss(logits, ids, z_loss_weight=0.01)
    x = logits[0, :3]
    expected = F.cross_entropy(x, ids[0, :3]) + 0.01 * torch.logsumexp(x, -1).square().mean()
    assert torch.allclose(loss, expected)
    assert torch.allclose(
        torch.autograd.grad(loss, logits)[0], torch.autograd.grad(expected, logits)[0], atol=1e-6
    )


def test_mmap_unavailable_keeps_tensor_only_loading(tmp_path, monkeypatch):
    from mozaik.train.checkpoint import load_checkpoint

    path = tmp_path / "model.pt"
    torch.save({"step": 2, "model": {"w": torch.ones(3)}}, path)
    reader = torch.load
    attempts = []

    def read(*args, **kwargs):
        assert kwargs["weights_only"] is True
        attempts.append(kwargs.get("mmap", False))
        if kwargs.get("mmap"):
            raise OSError("mmap unavailable")
        return reader(*args, **kwargs)

    monkeypatch.setattr(torch, "load", read)
    assert load_checkpoint(path)["step"] == 2
    assert attempts == [True, False]


def test_legacy_tensor_checkpoint_obeys_installed_torch(tmp_path):
    import pickle

    from mozaik.train.checkpoint import load_checkpoint

    path = tmp_path / "legacy.pt"
    torch.save(
        {"step": 2, "model": {"w": torch.ones(3)}}, path, _use_new_zipfile_serialization=False
    )
    # Some torch versions reject all legacy containers in weights-only mode.
    try:
        reference = torch.load(path, weights_only=True)
    except pickle.UnpicklingError:
        with pytest.raises(pickle.UnpicklingError):
            load_checkpoint(path)
    else:
        assert load_checkpoint(path)["step"] == reference["step"]
