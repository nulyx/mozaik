import pytest
import torch

from mozaik.model import MozaikModel, get_config

CFG = get_config("mozaik-tiny")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = MozaikModel(CFG).eval()
    # Make every path matter: larger random weights than the default init.
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


@pytest.mark.parametrize("cut", [1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 47, 63])
@torch.no_grad()
def test_future_does_not_change_past(model, cut):
    torch.manual_seed(cut)
    ids = torch.randint(0, 256, (1, 64))
    changed = ids.clone()
    changed[:, cut:] = torch.randint(0, 256, (1, 64 - cut))
    a = model(ids)
    b = model(changed)
    assert torch.allclose(a[:, :cut], b[:, :cut], atol=1e-5), "logits before the cut changed"
    # Sanity check: the cut position itself depends only on the past, the next one on the change.
    assert torch.allclose(a[:, cut], b[:, cut], atol=1e-5)
    if cut + 1 < 64:
        assert not torch.allclose(a[:, cut + 1 :], b[:, cut + 1 :], atol=1e-5)


@torch.no_grad()
def test_position_depends_on_previous_byte(model):
    ids = torch.randint(0, 256, (1, 32))
    changed = ids.clone()
    changed[0, 9] = (ids[0, 9] + 1) % 256
    a, b = model(ids), model(changed)
    assert not torch.allclose(a[0, 10], b[0, 10], atol=1e-6)
