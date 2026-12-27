import pytest

from mozaik.model import count_parameters, get_config

# Values from docs/mimari.md
DOCUMENTED = {"mozaik-300m": 294.90e6, "mozaik-20m": 22.73e6}


@pytest.mark.parametrize("name", sorted(DOCUMENTED))
def test_parameter_count_matches_docs(name):
    n = count_parameters(get_config(name))
    assert abs(n - DOCUMENTED[name]) / DOCUMENTED[name] < 0.005, f"{name}: {n / 1e6:.2f}M"


def test_config_validation():
    with pytest.raises(ValueError):
        get_config("mozaik-tiny", d_global=65)
    with pytest.raises(KeyError):
        get_config("yok")
