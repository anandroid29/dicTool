"""
bspline.py — Biquintic (order-5) B-spline image interpolation.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import spline_filter, map_coordinates
import threading

BSPLINE_ORDER: int = 5          # quintic

class BSplineInterpolator:
    """Precomputed biquintic B-spline interpolator for a 2-D greyscale image."""

    def __init__(self, image: np.ndarray) -> None:
        if image.ndim != 2:
            raise ValueError("Expected 2-D greyscale image.")
        img = image.astype(np.float64, copy=False)
        self.coefficients: np.ndarray = spline_filter(
            img, order=BSPLINE_ORDER, mode="mirror", output=np.float64
        )
        self.shape: tuple[int, int] = img.shape

        self._local = threading.local()

    def _get_buffer(self, size: int) -> np.ndarray:

        buf = getattr(self._local, "coords_buffer", None)
        if buf is None or buf.shape[1] != size:
            buf = np.empty((2, size), dtype=np.float64)
            self._local.coords_buffer = buf
        return buf

    def eval(self, x, y) -> np.ndarray:
        """Interpolate at sub-pixel (column x, row y) coordinates."""
        xr, yr = x.ravel(), y.ravel()
        coords = self._get_buffer(xr.size)

        # Zero-allocation in-place copy (Thread-Safe)
        coords[0, :] = yr
        coords[1, :] = xr

        out = map_coordinates(
            self.coefficients, coords,
            order=BSPLINE_ORDER, mode="mirror", prefilter=False,
        )
        return out.reshape(x.shape)

    def gradient(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        xr, yr = x.ravel(), y.ravel()
        coords = self._get_buffer(xr.size)
        h = 1e-4

        def _eval_into(dx, dy):
            # Zero-allocation in-place math (Thread-Safe)
            np.add(yr, dy, out=coords[0])
            np.add(xr, dx, out=coords[1])
            return map_coordinates(
                self.coefficients, coords,
                order=BSPLINE_ORDER, mode="mirror", prefilter=False,
            )

        df_dx = (_eval_into(h, 0) - _eval_into(-h, 0)) / (2 * h)
        df_dy = (_eval_into(0, h) - _eval_into(0, -h)) / (2 * h)

        return df_dx.reshape(x.shape), df_dy.reshape(y.shape)

def image_gradient(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    img = image.astype(np.float64, copy=False)
    # At integer grid coordinates interpolation along the untouched axis is
    # the identity. Filter only the differentiated axis, using the same
    # centred finite difference of the quintic spline as eval(x +/- h).
    from scipy.ndimage import correlate1d, spline_filter1d
    h = 1e-4
    offsets = np.arange(-3, 4, dtype=float)
    impulse = np.zeros(15)
    impulse[7] = 1
    def weights(shift):
        return map_coordinates(impulse, [7 - offsets + shift], order=BSPLINE_ORDER,
                               mode="mirror", prefilter=False)
    kernel = (weights(h) - weights(-h)) / (2 * h)
    kernel = (kernel - kernel[::-1]) * .5

    def derivative(axis):
        coeff = spline_filter1d(img, order=BSPLINE_ORDER, axis=axis, mode="mirror")
        return correlate1d(coeff, kernel, axis=axis, mode="mirror")

    return derivative(1), derivative(0)


def circular_subset(radius: int) -> tuple[np.ndarray, np.ndarray]:
    r = int(radius)
    y_g, x_g = np.mgrid[-r:r + 1, -r:r + 1]
    inside = x_g ** 2 + y_g ** 2 <= r ** 2
    return x_g[inside], y_g[inside]
