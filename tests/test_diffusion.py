import numpy as np
import pytest

from polymd.diffusion import fit_diffusion


def test_pure_diffusion():
    t = np.linspace(0, 500, 201)
    fit = fit_diffusion(t, 6 * 0.01 * t)
    assert fit.D == pytest.approx(0.01, rel=1e-9)
    assert fit.alpha == pytest.approx(1.0, abs=1e-6)


def test_late_window_ignores_subdiffusive_start():
    t = np.linspace(0.5, 1000, 400)
    msd = np.where(t < 50, 2.0 * t**0.5, 6 * 0.004 * t + 2.0 * 50**0.5 - 6 * 0.004 * 50)
    fit = fit_diffusion(t, msd, fit_fraction=0.5)
    assert fit.D == pytest.approx(0.004, rel=1e-6)


def test_subdiffusive_alpha_is_reported():
    t = np.linspace(1, 100, 100)
    fit = fit_diffusion(t, t**0.6)
    assert fit.alpha == pytest.approx(0.6, abs=1e-6)


def test_bad_fraction():
    with pytest.raises(ValueError):
        fit_diffusion([0, 1, 2, 3], [0, 1, 2, 3], fit_fraction=0)
