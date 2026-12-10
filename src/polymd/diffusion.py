"""Diffusion coefficient from mean-squared displacement (MSD).

In three dimensions, MSD(t) -> 6 D t at long times. The fit uses the late
part of the curve. The log-log slope ``alpha`` over the same window checks
that the motion is really diffusive (alpha close to 1); for short polymer
runs it is often below 1, which means D is an upper-bound estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DiffusionFit:
    D: float
    intercept: float
    alpha: float
    t_start: float


def fit_diffusion(time: np.ndarray, msd: np.ndarray, fit_fraction: float = 0.5) -> DiffusionFit:
    t = np.asarray(time, dtype=float)
    m = np.asarray(msd, dtype=float)
    if not 0 < fit_fraction <= 1:
        raise ValueError("fit_fraction must be in (0, 1]")
    start = int(len(t) * (1 - fit_fraction))
    tw, mw = t[start:], m[start:]
    if len(tw) < 3:
        raise ValueError("not enough points in the fit window")
    slope, intercept = np.polyfit(tw, mw, 1)
    good = (tw > 0) & (mw > 0)
    alpha = float(np.polyfit(np.log(tw[good]), np.log(mw[good]), 1)[0]) if good.sum() >= 3 else float("nan")
    return DiffusionFit(D=float(slope / 6.0), intercept=float(intercept), alpha=alpha, t_start=float(tw[0]))
