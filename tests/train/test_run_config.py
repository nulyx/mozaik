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
    def millions(name: str) -> float:
        return count_parameters(model_config(load_run_config(CONFIGS / name))) / 1e6

    assert abs(millions("pilot.toml") - 24.12) < 0.01  # word-bounded blocks (default)
    assert abs(millions("pilot-fixed.toml") - 23.46) < 0.01  # fixed 16-byte blocks
    assert abs(millions("mozaik-300m-base.toml") - 300.34) < 0.01


def test_word_blocks_are_the_default_and_the_fixed_pilot_matches_it():
    word = model_config(load_run_config(CONFIGS / "pilot.toml"))
    fixed = model_config(load_run_config(CONFIGS / "pilot-fixed.toml"))
    for name in ("pilot.toml", "mozaik-300m-base.toml", "mozaik-300m-sft.toml", "tiny.toml"):
        cfg = model_config(load_run_config(CONFIGS / name))
        assert (cfg.block_mode, cfg.block_size, cfg.word_min_fill) == ("word", 24, 16), name
    assert (fixed.block_mode, fixed.block_size) == ("fixed", 16)
    assert word.max_blocks == fixed.max_blocks == 1024  # the same context in blocks
    same = {"block_mode", "units_per_block", "max_seq_len"}
    assert {k: v for k, v in word.to_dict().items() if k not in same} == {
        k: v for k, v in fixed.to_dict().items() if k not in same
    }
    pilot, pilot_fixed = (
        load_run_config(CONFIGS / "pilot.toml"),
        load_run_config(CONFIGS / "pilot-fixed.toml"),
    )
    assert pilot.seq_len == word.max_seq_len and pilot_fixed.seq_len == fixed.max_seq_len
    assert pilot_fixed.out != pilot.out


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
