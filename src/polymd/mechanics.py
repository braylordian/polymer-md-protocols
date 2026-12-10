"""Mechanical properties from a uniaxial stress-strain curve.

- Young's modulus: slope of a straight-line fit over the small-strain region.
- Yield point: the first peak of the smoothed stress curve that comes within
  ``peak_tolerance`` (5%) of the overall maximum. Glassy polymers in MD show
  a stress overshoot followed by strain softening, so this first peak is the
  usual yield definition. Taking the first such peak, rather than the global
  maximum, stops a noise spike later in plastic flow being reported as yield.
- Flow stress: mean stress over the last part of the curve (plastic flow).
- Elongation at break: first strain after the peak where the smoothed stress
  falls below ``break_fraction`` of the peak (None if it never does).
- Toughness: area under the stress-strain curve up to break (or to the end).
- Poisson's ratio: minus the slope of lateral strain vs axial strain over the
  small-strain region, averaged over the two lateral directions.

The fit settings (modulus strain range, smoothing window) change the answers
on noisy data, so record them next to every number you report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TensileResult:
    modulus: float
    yield_stress: float
    yield_strain: float
    flow_stress: float
    toughness: float
    elongation_at_break: float | None
    poisson_ratio: float | None


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return np.asarray(y, dtype=float)
    kernel = np.ones(window) / window
    padded = np.pad(np.asarray(y, dtype=float), (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _small_strain_mask(strain: np.ndarray, max_strain: float) -> np.ndarray:
    mask = strain <= max_strain
    if mask.sum() < 3:
        raise ValueError(f"fewer than 3 points below strain {max_strain}")
    return mask


def modulus_fit(strain: np.ndarray, stress: np.ndarray, max_strain: float = 0.02) -> tuple[float, float]:
    """Slope and intercept of a straight line through the small-strain region."""
    strain = np.asarray(strain, dtype=float)
    stress = np.asarray(stress, dtype=float)
    mask = _small_strain_mask(strain, max_strain)
    slope, intercept = np.polyfit(strain[mask], stress[mask], 1)
    return float(slope), float(intercept)


def youngs_modulus(strain: np.ndarray, stress: np.ndarray, max_strain: float = 0.02) -> float:
    return modulus_fit(strain, stress, max_strain)[0]


def first_major_peak(smooth: np.ndarray, peak_tolerance: float = 0.05) -> int:
    """Index of the highest point in the first stretch where the curve is within
    ``peak_tolerance`` of its global maximum."""
    above = smooth >= (1.0 - peak_tolerance) * float(np.max(smooth))
    start = int(np.argmax(above))
    end = start
    while end + 1 < len(smooth) and above[end + 1]:
        end += 1
    return start + int(np.argmax(smooth[start:end + 1]))


def poisson_ratio(strain: np.ndarray, lateral: list[np.ndarray], max_strain: float = 0.02) -> float:
    """-d(lateral strain)/d(axial strain) over the small-strain region, averaged."""
    strain = np.asarray(strain, dtype=float)
    mask = _small_strain_mask(strain, max_strain)
    slopes = [np.polyfit(strain[mask], np.asarray(lat, dtype=float)[mask], 1)[0] for lat in lateral]
    return float(-np.mean(slopes))


def analyze_tensile(
    strain: np.ndarray,
    stress: np.ndarray,
    lateral: list[np.ndarray] | None = None,
    modulus_max_strain: float = 0.02,
    smooth_window: int = 11,
    flow_fraction: float = 0.2,
    break_fraction: float = 0.5,
    peak_tolerance: float = 0.05,
) -> TensileResult:
    strain = np.asarray(strain, dtype=float)
    stress = np.asarray(stress, dtype=float)
    smooth = moving_average(stress, smooth_window)
    i_peak = first_major_peak(smooth, peak_tolerance)
    n_flow = max(1, int(len(stress) * flow_fraction))

    after = np.nonzero(smooth[i_peak:] < break_fraction * smooth[i_peak])[0]
    i_break = i_peak + int(after[0]) if after.size else None
    end = i_break if i_break is not None else len(strain) - 1

    return TensileResult(
        modulus=youngs_modulus(strain, stress, modulus_max_strain),
        yield_stress=float(smooth[i_peak]),
        yield_strain=float(strain[i_peak]),
        flow_stress=float(np.mean(stress[-n_flow:])),
        toughness=_trapezoid(stress[: end + 1], strain[: end + 1]),
        elongation_at_break=float(strain[i_break]) if i_break is not None else None,
        poisson_ratio=poisson_ratio(strain, lateral, modulus_max_strain) if lateral else None,
    )
