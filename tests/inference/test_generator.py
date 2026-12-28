import pytest
import torch

from mozaik.inference import ChatSession, Generator
from mozaik.inference.quantization import dynamic_int8, fake_quantize
from mozaik.model import MozaikModel, get_config

CFG = get_config("mozaik-tiny")


@pytest.fixture(scope="module")
def gen():
    torch.manual_seed(0)
    return Generator(MozaikModel(CFG).eval())


def test_complete_is_reproducible_with_seed(gen):
    a = gen.complete("Merhaba", max_bytes=20, seed=3, temperature=1.0)
    b = gen.complete("Merhaba", max_bytes=20, seed=3, temperature=1.0)
    assert a == b
    assert len(a.encode("utf-8")) <= 20


def test_output_is_valid_utf8(gen):
    text = gen.complete("x", max_bytes=60, seed=1, temperature=1.5, top_p=1.0)
    text.encode("utf-8")  # must not raise
    assert "\ufffd" not in text


def test_generation_respects_context_window(gen):
    out = list(gen.generate_ids(list(range(200)), max_new=1000))
    assert len(out) <= CFG.max_seq_len - 200


def test_chat_session_keeps_history(gen, tmp_path):
    chat = ChatSession(gen, max_bytes=16, temperature=0.0)
    reply = "".join(chat.ask("Merhaba"))
    assert chat.history[-1] == {"role": "assistant", "content": reply}
    chat.save(tmp_path / "chat.json")
    assert (tmp_path / "chat.json").exists()


def test_chat_session_trims_history(gen):
    chat = ChatSession(gen, max_bytes=16, temperature=0.0)
    for _ in range(6):
        list(chat.ask("uzun bir mesaj " * 3))
    assert len(chat.history) < 12


def test_quantization_helpers():
    torch.manual_seed(0)
    model = MozaikModel(CFG).eval()
    ids = torch.randint(0, 256, (1, 32))
    ref = model(ids)
    q = dynamic_int8(model)
    assert torch.allclose(q(ids), ref, atol=0.1)
    fq = fake_quantize(MozaikModel(CFG).eval(), bits=8)
    assert torch.isfinite(fq(ids)).all()


@pytest.mark.parametrize(
    ("token", "reason", "mark"), [(258, "eos", "(eos)"), (262, "end", "(end)")]
)
def test_generator_records_why_it_stopped(gen, monkeypatch, token, reason, mark):
    import mozaik.inference.generator as generator_mod
    from mozaik.inference import stop_mark

    assert gen.complete("Merhaba", max_bytes=8, temperature=0.0) is not None
    assert gen.last_stop in ("limit", "eos", "end")
    calls = iter([65, 66, token])
    monkeypatch.setattr(generator_mod, "sample_token", lambda *a, **k: next(calls))
    assert gen.complete("x", max_bytes=10) == "AB"
    assert gen.last_stop == reason and stop_mark(reason) == mark
    monkeypatch.setattr(generator_mod, "sample_token", lambda *a, **k: 65)
    assert gen.complete("x", max_bytes=5) == "AAAAA"
    assert gen.last_stop == "limit" and stop_mark("limit") == "(sınır)"


def test_chat_session_reports_stop(gen, monkeypatch):
    import mozaik.inference.generator as generator_mod

    calls = iter([72, 105, 262])  # "Hi" <|end|>
    monkeypatch.setattr(generator_mod, "sample_token", lambda *a, **k: next(calls))
    chat = ChatSession(gen, max_bytes=16)
    assert "".join(chat.ask("Selam")) == "Hi" and chat.last_stop == "end"
    assert chat.history[-1]["content"] == "Hi"  # the marker is never part of the text
