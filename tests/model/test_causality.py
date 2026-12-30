import pytest
import torch

from block_modes import MODES, perturbed, tiny


@pytest.fixture(scope="module", params=MODES)
def model(request):
    return perturbed(tiny(request.param))


def _cuts(b: int) -> list[int]:
    return [1, 3, 4, 5, b - 1, b, b + 1, 2 * b - 1, 2 * b, 2 * b + 1, 3 * b - 1, 4 * b - 1]


@pytest.mark.parametrize("which", range(12))
@torch.no_grad()
def test_future_does_not_change_past(model, which):
    n = 4 * model.cfg.block_size
    cut = _cuts(model.cfg.block_size)[which]
    torch.manual_seed(cut)
    ids = torch.randint(0, 256, (1, n))
    changed = ids.clone()
    changed[:, cut:] = torch.randint(0, 256, (1, n - cut))
    a = model(ids)
    b = model(changed)
    assert torch.allclose(a[:, :cut], b[:, :cut], atol=1e-5), "logits before the cut changed"
    # Sanity check: the cut position itself depends only on the past, the next one on the change.
    assert torch.allclose(a[:, cut], b[:, cut], atol=1e-5)
    if cut + 1 < n:
        assert not torch.allclose(a[:, cut + 1 :], b[:, cut + 1 :], atol=1e-5)


@torch.no_grad()
def test_position_depends_on_previous_byte(model):
    ids = torch.randint(0, 256, (1, 2 * model.cfg.block_size))
    changed = ids.clone()
    changed[0, 9] = (ids[0, 9] + 1) % 256
    a, b = model(ids), model(changed)
    assert not torch.allclose(a[0, 10], b[0, 10], atol=1e-6)
