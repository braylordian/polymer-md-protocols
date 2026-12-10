"""Check that a thermo quantity has reached a plateau before you measure.

A structure that is still relaxing (for example, density still climbing)
adds its own drift on top of the signal you want, which is a common source
of noisy or biased mechanical and thermal results. This check fits a line
to the last ``window`` timesteps of a thermo column and reports the drift
across that window relative to the mean. The run passes if the relative
drift is within ``tolerance``.

A useful bar for all-atom polymer systems is a flat density over 100,000+
steps before starting a production or mechanical test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PlateauCheck:
    window: float
    covered: float
    n_points: int
    mean: float
    slope_per_step: float
    relative_drift: float
    tolerance: float
    passed: bool
    note: str


def check_plateau(step: np.ndarray, values: np.ndarray, window: float, tolerance: float = 0.005) -> PlateauCheck:
    step = np.asarray(step, dtype=float)
    values = np.asarray(values, dtype=float)
    mask = step >= step[-1] - window
    covered = float(step[-1] - step[mask][0])
    n = int(mask.sum())
    if n < 5:
        raise ValueError("fewer than 5 thermo points in the window; lower `thermo` or shorten the window")
    slope, _ = np.polyfit(step[mask], values[mask], 1)
    mean = float(np.mean(values[mask]))
    rel = float(slope * window / abs(mean)) if mean else float("inf")
    note = ""
    passed = abs(rel) <= tolerance
    if covered < 0.9 * window:
        passed = False
        note = f"run is shorter than the window ({covered:.0f} of {window:.0f} steps)"
    elif not passed:
        note = "still drifting: extend the run before measuring"
    return PlateauCheck(window, covered, n, mean, float(slope), rel, tolerance, passed, note)
