"""Glass transition temperature from a simulated cooling scan.

Specific volume v = 1/density is fit with a continuous two-segment line
(a "hinge"):

    v(T) = a + b*T + c*max(T - Tg, 0)

For each trial Tg on a fine grid the fit is linear least squares; the Tg with
the smallest residual wins. The glass slope is b and the melt slope is b + c,
which give the thermal expansion coefficients alpha = (dv/dT) / v at Tg.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TgFit:
    tg: float
    v_at_tg: float
    slope_glass: float
    slope_melt: float
    rms_residual: float

    @property
    def alpha_glass(self) -> float:
        return self.slope_glass / self.v_at_tg

    @property
    def alpha_melt(self) -> float:
        return self.slope_melt / self.v_at_tg

    def predict(self, temperature: np.ndarray) -> np.ndarray:
        t = np.asarray(temperature, dtype=float)
        return self.v_at_tg + self.slope_glass * (t - self.tg) + (
            self.slope_melt - self.slope_glass
        ) * np.maximum(t - self.tg, 0.0)


def _hinge_lstsq(t: np.ndarray, v: np.ndarray, tg: float):
    X = np.column_stack([np.ones_like(t), t, np.maximum(t - tg, 0.0)])
    coef, *_ = np.linalg.lstsq(X, v, rcond=None)
    resid = v - X @ coef
    return coef, float(resid @ resid)


def fit_tg(
    temperature: np.ndarray,
    specific_volume: np.ndarray,
    min_points_per_side: int = 3,
    grid_points: int = 400,
) -> TgFit:
    """Fit the hinge model and return the glass transition temperature."""
    t = np.asarray(temperature, dtype=float)
    v = np.asarray(specific_volume, dtype=float)
    if t.shape != v.shape:
        raise ValueError("temperature and volume must have the same length")
    order = np.argsort(t)
    t, v = t[order], v[order]
    k = min_points_per_side
    if len(t) < 2 * k:
        raise ValueError(f"need at least {2 * k} points for a Tg fit")

    lo, hi = t[k - 1], t[-k]
    best = None
    for tg in np.linspace(lo, hi, grid_points):
        coef, sse = _hinge_lstsq(t, v, tg)
        if best is None or sse < best[2]:
            best = (tg, coef, sse)
    tg, (a, b, c), sse = best
    return TgFit(
        tg=float(tg),
        v_at_tg=float(a + b * tg),
        slope_glass=float(b),
        slope_melt=float(b + c),
        rms_residual=float(np.sqrt(sse / len(t))),
    )
