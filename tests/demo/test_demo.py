import pytest
import torch

from mozaik.demo import stop_label, stream_completion
from mozaik.inference import Generator
from mozaik.model import MozaikModel, get_config


@pytest.fixture(scope="module")
def gen():
    torch.manual_seed(0)
    return Generator(MozaikModel(get_config("mozaik-tiny")).eval())


def test_stream_grows_from_the_prompt_and_matches_complete(gen):
    updates = list(stream_completion(gen, "Merhaba", max_bytes=24, seed=3))
    assert updates[0] == "Merhaba"
    assert all(b.startswith(a) for a, b in zip(updates, updates[1:], strict=False))
    expected = gen.complete(
        "Merhaba", max_bytes=24, seed=3, temperature=0.7, top_p=0.9, repetition_penalty=1.1
    )
    assert updates[-1] == "Merhaba" + expected


def test_empty_prompt_yields_nothing_to_generate(gen):
    assert list(stream_completion(gen, "   ")) == [""]


def test_build_demo_without_launching(gen):
    pytest.importorskip("gradio")
    from mozaik.demo import build_demo

    assert build_demo(gen, "Test") is not None


def test_stop_reason_is_shown(gen):
    list(stream_completion(gen, "Merhaba", max_bytes=8, seed=3))
    assert gen.last_stop in {"eos", "end", "limit"}
    assert stop_label("limit") == "Stopped: the byte limit was reached."
    assert "<eos>" in stop_label("eos")
    assert stop_label(None) == ""
