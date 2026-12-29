import pytest
import torch

from mozaik.demo import MODELS, ModelRegistry, stop_label, stream_chat, stream_completion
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


def test_stop_reason_is_shown(gen):
    list(stream_completion(gen, "Merhaba", max_bytes=8, seed=3))
    assert gen.last_stop in {"eos", "end", "limit"}
    assert stop_label("limit") == "Stopped: the byte limit was reached."
    assert "<eos>" in stop_label("eos")
    assert stop_label(None) == ""


def test_chat_uses_history_and_reports_the_stop_reason(gen):
    history = [
        {"role": "user", "content": "Selam"},
        {"role": "assistant", "content": [{"type": "text", "text": "Merhaba!"}]},
    ]
    updates = list(stream_chat(gen, "Nasılsın?", history, max_bytes=16, seed=1))
    assert all(reason is None for _, reason in updates[:-1])
    reply, reason = updates[-1]
    assert reason in {"eos", "end", "limit"}
    assert len(reply.encode("utf-8")) <= 16


def test_registry_lists_only_available_models_and_loads_once(tmp_path, gen):
    path = tmp_path / "pilot.pt"
    path.write_bytes(b"")
    loads = []

    def load(p):
        loads.append(p)
        return gen

    models = ModelRegistry(local={"pilot": path}, use_hub=False, load=load)
    assert [s.key for s in models.available(chat=False)] == ["pilot"]
    assert models.available(chat=True) == []
    assert models.get("pilot") is models.get("pilot")
    assert loads == [str(path)]
    with pytest.raises(ValueError):
        models.get("sft")


def test_registry_rejects_missing_files_and_unknown_models(tmp_path):
    with pytest.raises(SystemExit):
        ModelRegistry(local={"base": tmp_path / "missing.pt"}, use_hub=False)
    with pytest.raises(ValueError):
        ModelRegistry(local={"other": __file__}, use_hub=False)


def test_model_list_covers_pilot_base_and_sft():
    assert {k: s.chat for k, s in MODELS.items()} == {"pilot": False, "base": False, "sft": True}


def test_build_demo_with_and_without_chat_model(gen):
    pytest.importorskip("gradio")
    from mozaik.demo import build_demo

    assert build_demo(ModelRegistry(generators={"pilot": gen}, use_hub=False)) is not None
    both = ModelRegistry(generators={"base": gen, "sft": gen}, use_hub=False)
    assert build_demo(both, "Test") is not None
    # Empty registry with file picker enabled (when --checkpoint-dir is not passed) must build.
    empty = ModelRegistry(use_hub=False)
    assert build_demo(empty, "Test", allow_file_picker=True) is not None


def test_discover_checkpoints_and_dynamic_file_selection(tmp_path, gen):
    from mozaik.demo import discover_checkpoints

    (tmp_path / "pilot").mkdir()
    (tmp_path / "base").mkdir()
    pilot_pt = tmp_path / "pilot" / "mozaik-20m-base.pt"
    base_st = tmp_path / "base" / "mozaik-300m-base.safetensors"
    pilot_pt.write_bytes(b"")
    base_st.write_bytes(b"")

    found = discover_checkpoints(tmp_path)
    assert found == {"pilot": pilot_pt, "base": base_st}

    # Missing models (sft) cannot be selected or loaded.
    reg = ModelRegistry(checkpoint_dir=tmp_path, use_hub=False, load=lambda _: gen)
    assert reg.keys == ["pilot", "base"]
    assert [s.key for s in reg.available(chat=False)] == ["pilot", "base"]
    assert reg.available(chat=True) == []
    with pytest.raises(ValueError):
        reg.get("sft")

    # Selecting a file dynamically (as from the Gradio file picker) enables sft; clearing disables it.
    sft_file = tmp_path / "chat.safetensors"
    sft_file.write_bytes(b"")
    reg.set_local("sft", sft_file)
    assert [s.key for s in reg.available(chat=True)] == ["sft"]
    assert reg.get("sft") is gen
    reg.set_local("sft", None)
    assert reg.available(chat=True) == []
    with pytest.raises(ValueError):
        reg.get("sft")
