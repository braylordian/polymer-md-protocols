"""Radial distribution function g(r): first-shell structure.

Reports the first peak (position and height), the first minimum after it,
and the coordination number at that minimum (the average number of
neighbours in the first shell). Input is the r, g(r) and cumulative
coordination columns that LAMMPS ``compute rdf`` produces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RdfPeaks:
    r_peak: float
    g_peak: float
    r_min: float | None
    g_min: float | None
    coordination: float | None


def _smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return y
    padded = np.pad(y, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def analyze_rdf(r: np.ndarray, g: np.ndarray, coord: np.ndarray | None = None,
                smooth_window: int = 5) -> RdfPeaks:
    """First peak, then the first local minimum below g = 1 on a lightly smoothed curve.

    Smoothing and the g < 1 condition stop sampling noise on the falling edge
    of the peak from being mistaken for the first minimum.
    """
    r = np.asarray(r, dtype=float)
    g = np.asarray(g, dtype=float)
    gs = _smooth(g, smooth_window)
    i_peak = int(np.argmax(g))
    i_min = None
    for j in range(i_peak + 1, len(gs) - 1):
        if gs[j] < 1.0 and gs[j] <= gs[j - 1] and gs[j] < gs[j + 1]:
            i_min = j
            break
    coordination = None
    if i_min is not None and coord is not None:
        coordination = float(np.asarray(coord, dtype=float)[i_min])
    return RdfPeaks(
        r_peak=float(r[i_peak]),
        g_peak=float(g[i_peak]),
        r_min=float(r[i_min]) if i_min is not None else None,
        g_min=float(gs[i_min]) if i_min is not None else None,
        coordination=coordination,
    )
