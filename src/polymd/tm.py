"""Melting temperature from a simulated heating scan.

Melting shows up as a jump in specific volume over one temperature step,
unlike the gradual change in slope at Tg. Tm is taken as the midpoint of the
step with the steepest rise in specific volume.

``contrast`` compares that step with the typical step (median absolute
slope of the others). A value well above 1 means a clear discontinuity; a
value near 1 means there is no distinct melting step in the data (for
example, the crystal disordered before heating began).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TmFit:
    tm: float
    t_below: float
    t_above: float
    relative_jump: float
    contrast: float


def fit_tm(temperature: np.ndarray, specific_volume: np.ndarray) -> TmFit:
    t = np.asarray(temperature, dtype=float)
    v = np.asarray(specific_volume, dtype=float)
    if t.shape != v.shape:
        raise ValueError("temperature and volume must have the same length")
    if len(t) < 3:
        raise ValueError("need at least 3 points for a Tm estimate")
    order = np.argsort(t)
    t, v = t[order], v[order]

    slopes = np.diff(v) / np.diff(t)
    i = int(np.argmax(slopes))
    others = np.delete(np.abs(slopes), i)
    typical = float(np.median(others)) if others.size else float("nan")
    contrast = float(slopes[i] / typical) if typical > 0 else float("inf")
    return TmFit(
        tm=float(0.5 * (t[i] + t[i + 1])),
        t_below=float(t[i]),
        t_above=float(t[i + 1]),
        relative_jump=float((v[i + 1] - v[i]) / v[i]),
        contrast=contrast,
    )
