"""Stationary-pair benchmark in sensor coordinates, before display interpolation."""
import numpy as np


def compare_floor(current, unloaded):
    """Compare to the empirical P95 absolute error for the zero-motion null."""
    current = np.asarray(current, dtype=float)
    if current.ndim != 2:
        raise ValueError("Select an available numeric field.")
    common = np.ones(current.shape, bool)
    samples = []
    for field in unloaded:
        reference = np.asarray(field, dtype=float)
        if reference.shape != current.shape:
            raise ValueError("Baseline and measurement grids differ.")
        finite = np.isfinite(reference)
        common &= finite
        samples.append(np.abs(reference[finite]))
    common &= np.isfinite(current)
    if not samples or not common.any():
        raise ValueError("No shared finite centres. Check the ROI and baseline range.")
    errors = np.concatenate(samples)
    floor = float(np.percentile(errors, 95))
    excess = np.full(current.shape, np.nan)
    excess[common] = np.abs(current[common]) - floor
    return floor, excess
