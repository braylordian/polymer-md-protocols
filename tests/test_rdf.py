import numpy as np
import pytest

from polymd.rdf import analyze_rdf


def liquid_like(n=200):
    r = np.linspace(0.0125, 2.5, n)
    g = np.where(r < 0.9, 0.0,
                 1 + 1.6 * np.exp(-((r - 1.1) / 0.08) ** 2) - 0.45 * np.exp(-((r - 1.5) / 0.15) ** 2))
    coord = np.cumsum(g * r**2) * (r[1] - r[0]) * 4 * np.pi * 0.85
    return r, g, coord


def test_peak_minimum_and_coordination():
    r, g, coord = liquid_like()
    res = analyze_rdf(r, g, coord)
    assert res.r_peak == pytest.approx(1.1, abs=0.02)
    assert res.r_min == pytest.approx(1.5, abs=0.05)
    i = int(np.argmin(np.abs(r - res.r_min)))
    assert res.coordination == pytest.approx(coord[i])


def test_noise_on_falling_edge_is_not_a_minimum():
    r, g, coord = liquid_like()
    g = g.copy()
    k = int(np.argmin(np.abs(r - 1.2)))
    g[k] -= 0.15  # a dip on the falling edge, still above 1
    assert analyze_rdf(r, g, coord).r_min == pytest.approx(1.5, abs=0.05)


def test_no_minimum_found():
    r = np.linspace(0.1, 1.0, 50)
    res = analyze_rdf(r, np.linspace(0, 2, 50))
    assert res.r_min is None and res.coordination is None
