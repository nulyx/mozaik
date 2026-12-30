import pytest

from mozaik.model import count_parameters, get_config

# Values from docs/tasarim/mimari.md: word-bounded blocks (the default) and fixed 16-byte blocks.
DOCUMENTED = {"mozaik-300m": 300.34e6, "mozaik-20m": 24.12e6}
DOCUMENTED_FIXED = {"mozaik-300m": 297.71e6, "mozaik-20m": 23.46e6}
FIXED = {"block_mode": "fixed", "units_per_block": 4, "max_seq_len": 16_384}


@pytest.mark.parametrize("name", sorted(DOCUMENTED))
def test_parameter_count_matches_docs(name):
    n = count_parameters(get_config(name))
    assert abs(n - DOCUMENTED[name]) / DOCUMENTED[name] < 0.0005, f"{name}: {n / 1e6:.2f}M"
    n = count_parameters(get_config(name, **FIXED))
    fixed = DOCUMENTED_FIXED[name]
    assert abs(n - fixed) / fixed < 0.0005, f"{name} (fixed): {n / 1e6:.2f}M"


def test_config_validation():
    with pytest.raises(ValueError):
        get_config("mozaik-tiny", d_global=65)
    with pytest.raises(ValueError, match="head_dim"):
        get_config("mozaik-tiny", d_global=60, global_heads=4)
    with pytest.raises(ValueError, match="rope_scale"):
        get_config("mozaik-tiny", rope_scale=0.5)
    with pytest.raises(ValueError, match="mtp_depth"):
        get_config("mozaik-tiny", mtp_depth=-1)
    with pytest.raises(ValueError, match="block mode"):
        get_config("mozaik-tiny", block_mode="syllable")
    with pytest.raises(ValueError, match="word_min_fill"):
        get_config("mozaik-tiny", word_min_fill=25)


def test_old_checkpoint_configs_load_as_fixed_blocks():
    from mozaik.model import MozaikConfig

    old = get_config("mozaik-20m", **FIXED).to_dict()
    del old["block_mode"], old["word_min_fill"]  # saved before word-bounded blocks existed
    cfg = MozaikConfig.from_dict(old)
    assert (cfg.block_mode, cfg.block_size, cfg.max_seq_len) == ("fixed", 16, 16_384)
    assert MozaikConfig.from_dict(get_config("mozaik-20m").to_dict()).block_mode == "word"
    with pytest.raises(KeyError):
        get_config("yok")


def test_init_weights_scales_residual_conv():
    import math

    import torch

    from mozaik.model.layers import ConvStack, init_weights

    torch.manual_seed(0)
    stack = ConvStack(layers=8, dim=256, hidden=256, kernel=7, eps=1e-5)
    init_weights(stack, std=0.02, residual_layers=8)
    expected = 0.02 / math.sqrt(16)
    conv_std = stack.blocks[0].conv.weight.std().item()
    assert abs(conv_std - expected) < 0.002
