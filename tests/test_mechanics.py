import numpy as np
import pytest

from polymd.mechanics import analyze_tensile, moving_average, youngs_modulus


def synthetic_curve(E=20.0, sy=0.8, n=600, noise=0.0, seed=0):
    """Linear rise, overshoot at the yield point, then a softened plateau."""
    strain = np.linspace(0, 0.3, n)
    ey = sy / E
    stress = np.where(strain < ey, E * strain, sy - 2.0 * (strain - ey))
    stress = np.maximum(stress, 0.6)
    stress[strain < ey] = E * strain[strain < ey]
    if noise:
        stress = stress + np.random.default_rng(seed).normal(0, noise, n)
    return strain, stress


def test_modulus_exact():
    strain, stress = synthetic_curve()
    assert youngs_modulus(strain, stress, max_strain=0.02) == pytest.approx(20.0, rel=1e-6)


def test_yield_and_flow():
    strain, stress = synthetic_curve()
    res = analyze_tensile(strain, stress, smooth_window=1)
    assert res.yield_stress == pytest.approx(0.8, abs=0.02)
    assert res.yield_strain == pytest.approx(0.04, abs=0.002)
    assert res.flow_stress == pytest.approx(0.6, abs=1e-6)


def test_noisy_curve():
    strain, stress = synthetic_curve(noise=0.02)
    res = analyze_tensile(strain, stress, smooth_window=9)
    assert res.modulus == pytest.approx(20.0, rel=0.1)
    assert res.yield_stress == pytest.approx(0.8, abs=0.05)


def test_moving_average_keeps_length_and_constants():
    y = np.full(50, 3.0)
    out = moving_average(y, 7)
    assert out.shape == y.shape
    np.testing.assert_allclose(out, 3.0)


def test_too_few_small_strain_points():
    with pytest.raises(ValueError):
        youngs_modulus([0.0, 0.05, 0.1], [0.0, 1.0, 2.0], max_strain=0.02)


def test_toughness_and_no_break_within_range():
    strain, stress = synthetic_curve()
    res = analyze_tensile(strain, stress, smooth_window=1)
    expected = float(np.sum(0.5 * (stress[1:] + stress[:-1]) * np.diff(strain)))
    assert res.toughness == pytest.approx(expected)
    assert res.elongation_at_break is None  # stress never falls below half the peak


def test_elongation_at_break():
    strain = np.linspace(0, 0.5, 501)
    stress = np.where(strain < 0.05, 20 * strain, np.maximum(1.0 - 5 * (strain - 0.05), 0.0))
    res = analyze_tensile(strain, stress, smooth_window=1, break_fraction=0.5)
    assert res.elongation_at_break == pytest.approx(0.15, abs=0.002)
    # Toughness stops at the break point.
    full = float(np.sum(0.5 * (stress[1:] + stress[:-1]) * np.diff(strain)))
    assert res.toughness < full


def test_poisson_ratio():
    strain = np.linspace(0, 0.1, 200)
    stress = 20 * strain
    lateral = [-0.35 * strain, -0.45 * strain]
    res = analyze_tensile(strain, stress, lateral=lateral, smooth_window=1)
    assert res.poisson_ratio == pytest.approx(0.40, abs=1e-6)


def test_poisson_absent_without_lateral_data():
    strain, stress = synthetic_curve()
    assert analyze_tensile(strain, stress).poisson_ratio is None


def test_late_noise_spike_is_not_yield():
    strain = np.linspace(0, 0.3, 601)
    stress = np.where(strain < 0.05, 28 * strain, 1.4 - 1.5 * (strain - 0.05))
    stress = np.maximum(stress, 1.1)
    spike = (strain > 0.22) & (strain < 0.24)
    stress[spike] = 1.43  # flow noise slightly above the true yield
    res = analyze_tensile(strain, stress, smooth_window=1)
    assert res.yield_strain == pytest.approx(0.05, abs=0.002)
    assert res.yield_stress == pytest.approx(1.4, abs=0.01)
