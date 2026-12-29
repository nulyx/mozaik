import torch

from mozaik.model import MozaikModel, get_config
from mozaik.train.checkpoint import (
    export_model,
    latest_checkpoint,
    load_checkpoint,
    load_model,
    prune_checkpoints,
    save_checkpoint,
    step_checkpoints,
)


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = MozaikModel(get_config("mozaik-tiny"))
    opt = torch.optim.AdamW(model.parameters())
    model(torch.randint(0, 256, (1, 32))).sum().backward()
    opt.step()
    save_checkpoint(tmp_path / "step_000010.pt", model, opt, step=10, train_config={"lr": 1})

    other = MozaikModel(get_config("mozaik-tiny"))
    opt2 = torch.optim.AdamW(other.parameters())
    state = load_checkpoint(tmp_path / "step_000010.pt", other, opt2)
    assert state["step"] == 10
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        assert torch.equal(a, b)
    assert opt2.state_dict()["state"]


def test_load_checkpoint_restores_rng_state(tmp_path):
    torch.manual_seed(123)
    model = MozaikModel(get_config("mozaik-tiny"))
    save_checkpoint(tmp_path / "rng.pt", model, step=1)
    expected = torch.rand(8)
    torch.manual_seed(999)
    load_checkpoint(tmp_path / "rng.pt", model)
    assert torch.equal(torch.rand(8), expected)


def test_export_and_load_model(tmp_path):
    model = MozaikModel(get_config("mozaik-tiny"))
    export_model(tmp_path / "m.pt", model, {"stage": "base"})
    loaded = load_model(tmp_path / "m.pt")
    ids = torch.randint(0, 256, (1, 32))
    assert torch.allclose(model.eval()(ids), loaded(ids))


def test_export_and_load_safetensors_fp32_and_bf16(tmp_path):
    import json

    torch.manual_seed(0)
    model = MozaikModel(get_config("mozaik-tiny")).eval()
    ids = torch.randint(0, 256, (1, 32))
    ref = model(ids)

    fp32_path = export_model(tmp_path / "m-fp32.safetensors", model, {"stage": "base"})
    bf16_path = export_model(
        tmp_path / "m-bf16.safetensors", model, {"stage": "base"}, dtype=torch.bfloat16
    )
    assert bf16_path.stat().st_size < fp32_path.stat().st_size * 0.6

    loaded_fp32 = load_model(fp32_path, device="cpu")
    assert torch.allclose(loaded_fp32(ids), ref)

    # Per PLAN.md: bf16 safetensors runs as fp32 on CPU when dtype is not forced.
    loaded_bf16 = load_model(bf16_path, device="cpu")
    assert loaded_bf16.embed.weight.dtype == torch.float32
    assert torch.allclose(loaded_bf16(ids), ref, atol=5e-2)

    # Sibling config.json fallback (HF repo layout without header model_config).
    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    from mozaik.train.checkpoint import _save_safetensors

    _save_safetensors(model.state_dict(), hf_dir / "model.safetensors")
    (hf_dir / "config.json").write_text(json.dumps(model.cfg.to_dict()), encoding="utf-8")
    loaded_hf = load_model(hf_dir / "model.safetensors", device="cpu")
    assert torch.allclose(loaded_hf(ids), ref)


def test_legacy_checkpoint_without_split_projections_still_loads(tmp_path):
    """Checkpoints saved before split_projections (e.g. Mozaik-20M Pilot) load with False."""
    from mozaik.inference import Generator

    legacy_cfg = get_config("mozaik-tiny", split_projections=False)
    model = MozaikModel(legacy_cfg).eval()
    cfg_dict = legacy_cfg.to_dict()
    cfg_dict.pop("split_projections")  # absent in checkpoints saved before v0.8.29
    path = tmp_path / "legacy-pilot.pt"
    torch.save({"model": model.state_dict(), "model_config": cfg_dict, "meta": {}}, path)

    loaded = load_model(path, device="cpu")
    assert loaded.cfg.split_projections is False
    ids = torch.randint(0, 256, (1, 32))
    assert torch.allclose(loaded(ids), model(ids))
    assert Generator(loaded).complete("Merhaba", max_bytes=8, seed=0) is not None


def test_prune_and_latest(tmp_path):
    model = MozaikModel(get_config("mozaik-tiny"))
    for s in (1, 2, 3, 4):
        save_checkpoint(tmp_path / f"step_{s:06d}.pt", model, step=s)
    prune_checkpoints(tmp_path, keep=2)
    assert [p.name for p in step_checkpoints(tmp_path)] == ["step_000003.pt", "step_000004.pt"]
    assert latest_checkpoint(tmp_path).name == "step_000004.pt"
    save_checkpoint(tmp_path / "last.pt", model, step=4)
    assert latest_checkpoint(tmp_path).name == "last.pt"
