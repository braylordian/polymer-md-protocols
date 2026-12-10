import numpy as np
import pytest

from polymd.tg import fit_tg


def hinge(T, tg=0.42, v0=1.0, glass=0.15, melt=0.55):
    return v0 + glass * (T - tg) + (melt - glass) * np.maximum(T - tg, 0)


def test_exact_hinge_is_recovered():
    T = np.arange(0.2, 0.81, 0.05)
    fit = fit_tg(T, hinge(T), grid_points=2000)
    assert fit.tg == pytest.approx(0.42, abs=2e-3)
    assert fit.slope_glass == pytest.approx(0.15, rel=1e-2)
    assert fit.slope_melt == pytest.approx(0.55, rel=1e-2)
    assert fit.rms_residual < 1e-3


def test_noisy_data():
    rng = np.random.default_rng(0)
    T = np.arange(0.2, 0.81, 0.05)
    v = hinge(T) + rng.normal(0, 0.002, size=T.size)
    assert fit_tg(T, v).tg == pytest.approx(0.42, abs=0.03)


def test_order_of_points_does_not_matter():
    T = np.arange(0.2, 0.81, 0.05)
    v = hinge(T)
    a = fit_tg(T, v).tg
    b = fit_tg(T[::-1], v[::-1]).tg
    assert a == pytest.approx(b)


def test_expansion_coefficients():
    T = np.arange(0.2, 0.81, 0.05)
    fit = fit_tg(T, hinge(T), grid_points=2000)
    assert fit.alpha_glass == pytest.approx(0.15 / fit.v_at_tg, rel=1e-2)
    assert fit.alpha_melt > fit.alpha_glass


def test_too_few_points():
    with pytest.raises(ValueError):
        fit_tg([0.3, 0.4, 0.5, 0.6, 0.7], [1, 1, 1, 1, 1])
