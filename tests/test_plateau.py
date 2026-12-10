import numpy as np
import pytest

from polymd.plateau import check_plateau


def test_flat_signal_passes():
    step = np.arange(0, 200001, 1000.0)
    rng = np.random.default_rng(0)
    rho = 0.85 + rng.normal(0, 0.002, step.size)
    chk = check_plateau(step, rho, window=100000)
    assert chk.passed and abs(chk.relative_drift) < 0.005


def test_drifting_signal_fails():
    step = np.arange(0, 200001, 1000.0)
    rho = 0.80 + 1e-7 * step  # density still climbing
    chk = check_plateau(step, rho, window=100000)
    assert not chk.passed
    assert chk.relative_drift == pytest.approx(1e-7 * 100000 / np.mean(rho[step >= 100000]), rel=1e-6)
    assert "drifting" in chk.note


def test_run_shorter_than_window_fails():
    step = np.arange(0, 50001, 1000.0)
    chk = check_plateau(step, np.full(step.size, 0.85), window=100000)
    assert not chk.passed and "shorter" in chk.note


def test_too_few_points():
    with pytest.raises(ValueError):
        check_plateau(np.array([0.0, 1000, 2000]), np.array([1.0, 1.0, 1.0]), window=2000)
