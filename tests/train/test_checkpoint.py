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


def test_prune_and_latest(tmp_path):
    model = MozaikModel(get_config("mozaik-tiny"))
    for s in (1, 2, 3, 4):
        save_checkpoint(tmp_path / f"step_{s:06d}.pt", model, step=s)
    prune_checkpoints(tmp_path, keep=2)
    assert [p.name for p in step_checkpoints(tmp_path)] == ["step_000003.pt", "step_000004.pt"]
    assert latest_checkpoint(tmp_path).name == "step_000004.pt"
    save_checkpoint(tmp_path / "last.pt", model, step=4)
    assert latest_checkpoint(tmp_path).name == "last.pt"
