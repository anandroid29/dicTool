"""
stats.py — robust summary statistics for DIC result fields.

DIC fields are not clean. A correlation that lands on a specimen edge, a
reflection, or a decorrelated patch can return a displacement of hundreds of
pixels or a strain of several hundred percent while every neighbour reads a
fraction of a percent. Those points are a small fraction of the field and they
are not signal, but they dominate any statistic built on extremes -- min, max,
and the colour limits derived from them.

Field summaries distinguish robust percentiles from true extremes. Curve noise
also reports the RMS deviation from neighbour interpolation along a parameter
axis. Nothing modifies the data; these statistics only describe it.

This lives in core rather than beside the renderer because both the display
layer and the analysis layer need the same definitions, and core must not
depend on the UI.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .compact_field import finite_values

# Below this many points a percentile is not meaningfully different from the
# extremes it is meant to guard against, so the true range is used instead.
MIN_SAMPLES_FOR_PERCENTILE = 20


def curve_noise_summary(x, values) -> Optional[dict]:
    """RMS deviation from neighbour interpolation along a parameter curve.

    Each interior reading is compared with linear interpolation between its
    immediate neighbours, respecting uneven parameter spacing. Missing readings
    break the neighbourhood. Constant/linear trends contribute zero; curvature
    and outliers can contribute, so this measures jaggedness, not uncertainty or
    accuracy. Normalize by the absolute arithmetic mean of this line's finite
    readings. A zero or numerically near-zero mean leaves the percentage
    unavailable, while retaining the RMS deviation and mean.
    """
    x, values = np.asarray(x, dtype=np.float64), np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or values.ndim != 1 or x.size != values.size:
        raise ValueError("Curve coordinates and values must be matching 1-D arrays.")
    order = np.argsort(x)
    x, values = x[order], values[order]
    finite = np.isfinite(x) & np.isfinite(values)
    if x.size < 3:
        return None
    good = (finite[:-2] & finite[1:-1] & finite[2:] &
            (x[1:-1] > x[:-2]) & (x[2:] > x[1:-1]))
    if not good.any():
        return None
    left, center, right = x[:-2][good], x[1:-1][good], x[2:][good]
    weight = (center - left) / (right - left)
    prediction = (1.0 - weight) * values[:-2][good] + weight * values[2:][good]
    residual = values[1:-1][good] - prediction
    rms = float(np.sqrt(np.mean(residual ** 2)))
    mean = float(np.mean(values[finite]))
    tolerance = np.finfo(np.float64).eps * max(float(np.max(np.abs(values[finite]))),
                                             1e-30) * 32
    if rms <= tolerance:
        rms = 0.0
    percent = (100.0 * rms / abs(mean)
               if np.isfinite(mean) and abs(mean) > tolerance else None)
    return {"rms": rms, "percent": percent, "mean": mean,
            "count": int(finite.sum()), "neighbourhoods": int(good.sum())}


def robust_limits(values: np.ndarray,
                  coverage: float = 100.0) -> Optional[Tuple[float, float]]:
    """Limits spanning the central `coverage` percent of the finite values.

    100 returns the true min/max. Anything less trims symmetric tails: 98 spans
    the 1st to 99th percentile, ignoring the most extreme 1% at each end.

    Returns None when there is nothing finite to describe, so callers can
    distinguish "no data" from "a valid range that happens to be narrow".
    """
    finite = finite_values(values)
    if finite.size == 0:
        return None

    cov = float(np.clip(coverage, 1.0, 100.0))
    if cov >= 100.0 or finite.size < MIN_SAMPLES_FOR_PERCENTILE:
        return float(finite.min()), float(finite.max())

    tail = (100.0 - cov) / 2.0
    lo, hi = np.percentile(finite, [tail, 100.0 - tail])
    return float(lo), float(hi)


def field_summary(values: np.ndarray) -> Optional[dict]:
    """Descriptive statistics for one field, robust and non-robust side by side.

    Mean and standard deviation are reported because they are what people
    expect, but a single decorrelated subset moves both without bound. Median
    and the interquartile range are reported alongside precisely so that a
    disagreement between the two is visible: when mean and median diverge, the
    field has outliers and the mean is not describing the material.

    `p_low`/`p_high` are the 1st and 99th percentiles -- practical extremes that
    survive a handful of bad points, as opposed to `minimum`/`maximum`, which
    are the true extremes and may well be those bad points.
    """
    finite = finite_values(values)
    if finite.size == 0:
        return None

    finite = finite.astype(np.float64, copy=False)

    # One percentile call for every quantile needed, not one per group. Each
    # call runs its own O(n) partition over the whole field, and this runs on
    # every rendered frame -- two calls doubled the cost of the statistics
    # panel for no benefit, since the quantiles come from the same data.
    if finite.size >= MIN_SAMPLES_FOR_PERCENTILE:
        p_low, q1, med, q3, p_high = np.percentile(finite, [1, 25, 50, 75, 99])
    elif finite.size >= 4:
        q1, med, q3 = np.percentile(finite, [25, 50, 75])
        p_low, p_high = float(finite.min()), float(finite.max())
    else:
        q1 = q3 = np.nan
        med = float(np.median(finite))
        p_low, p_high = float(finite.min()), float(finite.max())

    return {
        "count":   int(finite.size),
        "mean":    float(finite.mean()),
        "std":     float(finite.std()),
        "median":  float(med),
        "iqr":     float(q3 - q1) if np.isfinite(q1) else float("nan"),
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
        "p_low":   float(p_low),
        "p_high":  float(p_high),
    }
