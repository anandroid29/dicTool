"""Curve jaggedness is based on plotted readings, independent of field pixels."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from strainx.core.stats import curve_noise_summary


def test_linear_curve_with_uneven_spacing_and_flat_curve_have_zero_noise():
    x = np.array([0, 1, 3, 7, 8], float)
    assert curve_noise_summary(x, 4 + 3 * x)["percent"] == 0
    assert curve_noise_summary(x, np.full(5, 4))["percent"] == 0


def test_known_fluctuation_uses_the_lines_own_mean():
    x, y = np.arange(5), np.array([0, 1, 4, 3, 4], float)
    summary = curve_noise_summary(x, y)
    assert np.isclose(summary["rms"], np.sqrt(2))
    assert np.isclose(summary["mean"], 2.4)
    assert np.isclose(summary["percent"], 100 * np.sqrt(2) / 2.4)
    offset = curve_noise_summary(x, y + 10)
    assert np.isclose(offset["rms"], summary["rms"])
    assert np.isclose(offset["percent"], 100 * np.sqrt(2) / 12.4)
    negative = curve_noise_summary(x, -y)
    assert np.isclose(negative["mean"], -2.4)
    assert np.isclose(negative["percent"], summary["percent"])
    converted = curve_noise_summary(x, 1000 * y)
    assert np.isclose(converted["percent"], summary["percent"])
    assert np.isclose(converted["rms"], 1000 * summary["rms"])


def test_zero_or_near_zero_mean_retains_rms_without_a_percentage():
    x = np.arange(5)
    for y in (np.zeros(5), np.array([-2, -1, 2, -1, 2], float),
              np.array([-2, -1, 2, -1, 2], float) + 1e-15):
        summary = curve_noise_summary(x, y)
        assert summary["percent"] is None
        assert np.isfinite(summary["mean"])
        assert np.isfinite(summary["rms"])
    assert curve_noise_summary(x, np.zeros(5))["rms"] == 0
    assert curve_noise_summary(x, [-2, -1, 2, -1, 2])["rms"] > 0


def test_missing_readings_break_neighbourhoods_instead_of_being_bridged():
    assert curve_noise_summary(np.arange(5), [0, 1, np.nan, 3, 4]) is None
    summary = curve_noise_summary(np.arange(7), [0, 1, 2, np.nan, 4, 5, 6])
    assert summary["neighbourhoods"] == 2
    assert summary["mean"] == 3
    assert summary["percent"] == 0
    assert curve_noise_summary([1, 2], [3, 4]) is None
