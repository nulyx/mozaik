import pytest

from mozaik.model import count_parameters, get_config

# Values from docs/tasarim/mimari.md
DOCUMENTED = {"mozaik-300m": 297.71e6, "mozaik-20m": 23.46e6}


@pytest.mark.parametrize("name", sorted(DOCUMENTED))
def test_parameter_count_matches_docs(name):
    n = count_parameters(get_config(name))
    assert abs(n - DOCUMENTED[name]) / DOCUMENTED[name] < 0.005, f"{name}: {n / 1e6:.2f}M"


def test_config_validation():
    with pytest.raises(ValueError):
        get_config("mozaik-tiny", d_global=65)
    with pytest.raises(ValueError, match="head_dim"):
        get_config("mozaik-tiny", d_global=60, global_heads=4)
    with pytest.raises(ValueError, match="rope_scale"):
        get_config("mozaik-tiny", rope_scale=0.5)
    with pytest.raises(ValueError, match="mtp_depth"):
        get_config("mozaik-tiny", mtp_depth=-1)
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
