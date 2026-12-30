from pathlib import Path

import pytest

from mozaik.model.config import PRESETS
from mozaik.model.model import count_parameters
from mozaik.train.run_config import load_run_config, model_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.toml")), ids=lambda p: p.name)
def test_every_config_loads(path):
    cfg = load_run_config(path)
    assert cfg.stage in ("base", "sft")
    model_config(cfg)  # valid MozaikConfig


@pytest.mark.parametrize(
    ("file", "preset"),
    [
        ("pilot.toml", "mozaik-20m"),
        ("mozaik-300m-base.toml", "mozaik-300m"),
        ("tiny.toml", "mozaik-tiny"),
    ],
)
def test_configs_match_documented_models(file, preset):
    cfg = load_run_config(CONFIGS / file)
    assert cfg.model == preset
    assert model_config(cfg) == PRESETS[preset]


def test_parameter_counts():
    assert (
        abs(count_parameters(model_config(load_run_config(CONFIGS / "pilot.toml"))) / 1e6 - 23.46)
        < 0.05
    )
    assert (
        abs(
            count_parameters(model_config(load_run_config(CONFIGS / "mozaik-300m-base.toml"))) / 1e6
            - 297.71
        )
        < 0.5
    )


def test_extends_merges_tables():
    sft = load_run_config(CONFIGS / "mozaik-300m-sft.toml")
    base = load_run_config(CONFIGS / "mozaik-300m-base.toml")
    assert sft.stage == "sft" and sft.lr == 2e-5 and sft.init.endswith("mozaik-300m-base.pt")
    assert sft.model == "mozaik-300m" and model_config(sft) == model_config(base)
    assert sft.beta2 == base.beta2  # inherited


def test_overrides_and_errors(tmp_path):
    cfg = load_run_config(CONFIGS / "pilot.toml", lr=1e-3, steps=None, out="x")
    assert cfg.lr == 1e-3 and cfg.steps == "auto" and cfg.out == "x"
    with pytest.raises(ValueError, match="unknown"):
        load_run_config(CONFIGS / "pilot.toml", nonsense=1)

    bad = tmp_path / "bad.toml"
    bad.write_text('name = "x"\n[train]\nlearning_rate = 1\n')
    with pytest.raises(ValueError, match=r"\[train\]"):
        load_run_config(bad)
    bad.write_text('name = "x"\n[model]\nwidth = 1\n')
    with pytest.raises(ValueError, match=r"\[model\]"):
        load_run_config(bad)
    loop = tmp_path / "loop.toml"
    loop.write_text('extends = "loop.toml"\n')
    with pytest.raises(ValueError, match="circular"):
        load_run_config(loop)
