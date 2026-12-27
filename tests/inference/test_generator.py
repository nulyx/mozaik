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
