import numpy as np
import pytest

from polymd.tm import fit_tm


def heating_curve(tm=410.0, jump=0.12):
    T = np.arange(300, 481, 20.0)
    v = 1.0 + 4e-4 * (T - 300) + jump * (T > tm)
    return T, v


def test_jump_is_located():
    T, v = heating_curve(tm=410)
    fit = fit_tm(T, v)
    assert (fit.t_below, fit.t_above) == (400, 420)
    assert fit.tm == pytest.approx(410)
    assert fit.relative_jump > 0.1
    assert fit.contrast > 10


def test_no_jump_gives_low_contrast():
    T = np.arange(300, 481, 20.0)
    rng = np.random.default_rng(1)
    v = 1.0 + 4e-4 * (T - 300) + rng.normal(0, 1e-4, T.size)
    assert fit_tm(T, v).contrast < 3


def test_unsorted_input():
    T, v = heating_curve()
    idx = np.random.default_rng(0).permutation(T.size)
    assert fit_tm(T[idx], v[idx]).tm == pytest.approx(410)


def test_too_few_points():
    with pytest.raises(ValueError):
        fit_tm([300, 320], [1.0, 1.1])
