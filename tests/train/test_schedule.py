import pytest

from mozaik.train import cosine_lr, wsd_lr


def test_wsd_shape():
    total, peak = 1000, 1e-3
    assert wsd_lr(0, total, peak, warmup=100) == pytest.approx(1e-5)
    assert wsd_lr(99, total, peak, warmup=100) == pytest.approx(peak)
    assert wsd_lr(500, total, peak, warmup=100) == peak
    assert wsd_lr(899, total, peak, warmup=100, decay_fraction=0.1) == peak
    assert wsd_lr(950, total, peak, warmup=100, decay_fraction=0.1) == pytest.approx(peak * 0.5)
    assert wsd_lr(1000, total, peak, warmup=100, decay_fraction=0.1) == pytest.approx(0.0)
    # Short run where warmup > total - decay_steps stays continuous at step == warmup.
    assert wsd_lr(299, 350, peak, warmup=300, decay_fraction=0.2) == pytest.approx(peak)
    assert wsd_lr(300, 350, peak, warmup=300, decay_fraction=0.2) == pytest.approx(peak)
    assert wsd_lr(325, 350, peak, warmup=300, decay_fraction=0.2) == pytest.approx(peak * 0.5)


def test_cosine_shape():
    assert cosine_lr(9, 100, 1.0, warmup=10) == pytest.approx(1.0)
    assert cosine_lr(100, 100, 1.0, warmup=10, min_ratio=0.1) == pytest.approx(0.1)
    mid = cosine_lr(55, 100, 1.0, warmup=10, min_ratio=0.0)
    assert 0.45 < mid < 0.55
