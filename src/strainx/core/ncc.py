"""
ncc.py
------
Normalized Cross-Correlation (NCC) initial guess for DIC.
"""

from __future__ import annotations
import numpy as np

import cv2

def ncc_initial_guess(
    ref_image: np.ndarray,
    cur_image: np.ndarray,
    center_x: int,
    center_y: int,
    subset_radius: int,
    search_radius: int = 30,
    guess_u: float = 0.0,
    guess_v: float = 0.0,
    *, source_mask=None, destination_mask=None, minimum_support=.30,
) -> tuple[float, float, float]:

    H, W = ref_image.shape
    r = subset_radius

    # ---- Template from reference image ----
    r1 = max(0, center_y - r)
    r2 = min(H, center_y + r + 1)
    c1 = max(0, center_x - r)
    c2 = min(W, center_x + r + 1)

    template = ref_image[r1:r2, c1:c2].astype(np.float32)
    th, tw = template.shape
    if th < 3 or tw < 3:
        return guess_u, guess_v, 0.0

    # ---- Shifted search region in current image ----
    tgt_x = int(round(center_x + guess_u))
    tgt_y = int(round(center_y + guess_v))

    sr1 = max(0, tgt_y - r - search_radius)
    sr2 = min(H, tgt_y + r + search_radius + 1)
    sc1 = max(0, tgt_x - r - search_radius)
    sc2 = min(W, tgt_x + r + search_radius + 1)

    search = cur_image[sr1:sr2, sc1:sc2].astype(np.float32)

    if search.shape[0] < th or search.shape[1] < tw:
        return guess_u, guess_v, 0.0

    # OpenCV is a required application dependency. Use zero-mean NCC.
    if destination_mask is None:
        result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    else:
        # Evaluate normalized correlation on each candidate's *intersection*.
        # Six cross-correlations give the count and both restricted moments.
        y, x = np.ogrid[r1-center_y:r2-center_y, c1-center_x:c2-center_x]
        disk = x*x + y*y <= r*r
        a = np.float32(source_mask[r1:r2, c1:c2] & disk)
        b = np.float32(destination_mask[sr1:sr2, sc1:sc2])
        f = a * (template - template.mean())
        g = b * (search - search.mean())

        def cross(image, pattern):
            return cv2.matchTemplate(image, pattern, cv2.TM_CCORR).astype(np.float64)

        count = np.rint(cross(b, a))
        n = np.maximum(1, count)
        sf, sg = cross(b, f), cross(g, a)
        vf = np.maximum(0, cross(b, f*f) - sf*sf/n)
        vg = np.maximum(0, cross(g*g, a) - sg*sg/n)
        denom = np.sqrt(vf*vg)
        eligible = ((count >= max(6, minimum_support * disk.sum())) & (denom > 0)
                    & b[center_y-r1:center_y-r1+n.shape[0],
                        center_x-c1:center_x-c1+n.shape[1]].astype(bool))
        if not eligible.any():
            return guess_u, guess_v, 0.0
        result = np.full(n.shape, -np.inf)
        np.divide(cross(g, f)-sf*sg/n, denom, out=result, where=eligible)
    _, score, _, (col0, row0) = cv2.minMaxLoc(result)

    match_row = sr1 + row0
    match_col = sc1 + col0

    u0 = float(match_col - c1)
    v0 = float(match_row - r1)

    return u0, v0, float(score)
