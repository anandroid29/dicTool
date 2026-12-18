"""One threshold, colour and cleanup implementation for every ROI layer."""
from __future__ import annotations

from typing import Optional
import numpy as np

try:
    import cv2
    _HAVE_CV2 = True
except ImportError:
    _HAVE_CV2 = False


def _local_contrast(image: np.ndarray) -> np.ndarray:
    # At high brightness, one 16-bit intensity step can be smaller than
    # float32 roundoff in the difference of the two moments.
    mean = cv2.boxFilter(image, cv2.CV_64F, (9, 9))
    variance = cv2.sqrBoxFilter(image.astype(np.float64), cv2.CV_64F, (9, 9))
    variance -= np.square(mean, out=mean)
    np.maximum(variance, 0, out=variance)
    return np.sqrt(variance, out=variance).astype(np.float32)


def _sobel_magnitude(image: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)


class LayerDetector:
    """Classify frame texture using the zero-strain frame's scale and Otsu threshold.

    Hybrid uses the reference contrast and edge scales on every frame.
    """

    def __init__(self, method: str, keep_min_area_frac: float = 0.02,
                 threshold: Optional[float] = None,
                 include_mask: Optional[np.ndarray] = None,
                 exclude_mask: Optional[np.ndarray] = None,
                 roi_mask: Optional[np.ndarray] = None,
                 fill_holes: bool = True,
                 hysteresis: float = 0.0, selection=None):
        self.method = method
        self.selection = dict(selection or {})
        self.uses_colour = (method not in ("None", None) and
                            self.selection.get("colour_mode") in ("Keep", "Reject") and
                            self.selection.get("lab") is not None)
        self.hybrid_scales = None
        self.preview_score = None
        self.keep_min_area_frac = keep_min_area_frac
        self.fill_holes = bool(fill_holes)
        self.roi_mask = None if roi_mask is None else roi_mask.astype(bool)
        # None selects Otsu. Manual thresholds and hysteresis use [0, 1] units.
        self.threshold = threshold
        # A small Schmitt-trigger band stops borderline texture pixels from
        # alternating in/out on successive frames. It does not smooth geometry
        # or prevent a real scene change from moving the boundary.
        self.hysteresis = 0.0 if method in ("Colour", "Manual", "GrabCut") else max(0.0, float(hysteresis))
        self._previous_mask: Optional[np.ndarray] = None
        # Hard user overrides in image coordinates. During a pair they are
        # sampled at displaced subset centres, exactly like the texture mask.
        self.include_mask = include_mask
        self.exclude_mask = exclude_mask
        self.scale = None
        self.thresh = None
        self.auto_thresh = None
        self.enabled = method not in ("None", None) and _HAVE_CV2
        if method not in ("None", None) and not _HAVE_CV2:
            print("[Warning] cv2 not available for dynamic ROI. Ignoring.")

    def _metric(self, img: np.ndarray) -> Optional[np.ndarray]:
        work = np.asarray(img, dtype=np.float32)
        if self.method != "Colour" and work.max() == work.min():
            if self.method == "Hybrid" and self.hybrid_scales is None:
                self.hybrid_scales = (1.0, 1.0)
            return np.zeros_like(work)
        if self.method == "Contrast":
            return _local_contrast(work)
        if self.method == "Edge Detection":
            return _sobel_magnitude(work)
        if self.method == "Colour":
            return np.ones(work.shape, dtype=np.float32)
        if self.method == "Hybrid":
            contrast = _local_contrast(work)
            grad = _sobel_magnitude(work)
            if self.hybrid_scales is None:
                region = self.roi_mask
                if region is not None and region.any():
                    c, g = contrast[region], grad[region]
                else:
                    c, g = contrast, grad
                self.hybrid_scales = (max(float(c.std()), 1e-12), max(float(g.std()), 1e-12))
            weight = self.selection.get("weight", 50) / 50.0
            return ((2-weight)*contrast / self.hybrid_scales[0] +
                    weight*grad / self.hybrid_scales[1])
        return None

    def calibrate(self, ref_image: np.ndarray) -> None:
        if not self.enabled:
            return
        if self.method in ("Colour", "Manual", "GrabCut"):
            self.auto_thresh = 0.0
            self.set_threshold_normalised(None)
            return
        self.hybrid_scales = None
        m = self._metric(ref_image)
        if m is None:
            self.enabled = False
            return
        has_roi = self.roi_mask is not None and self.roi_mask.any()
        sel = m[self.roi_mask] if has_roi else m
        self.scale = float(np.percentile(sel, 99.0)) or 1.0
        m8 = self._metric8(ref_image, m)
        sel8 = m8[self.roi_mask] if has_roi else m8
        thr, _ = cv2.threshold(sel8.reshape(-1, 1), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        self.auto_thresh = float(thr)
        self.set_threshold_normalised(self.threshold)
        self._previous_mask = None

    def set_threshold_normalised(self, threshold: Optional[float]) -> None:
        """Select the threshold for the next frame without recalibrating scale."""
        self.threshold = threshold
        self.thresh = (self.auto_thresh if threshold is None
                       else float(np.clip(threshold, 0.0, 1.0)) * 255.0)

    def _metric8(self, img: np.ndarray, m: Optional[np.ndarray] = None):
        """Texture metric rescaled to uint8 against the calibrated scale."""
        if m is None:
            m = self._metric(img)
        if m is None:
            return None
        s = self.scale if self.scale else (float(np.percentile(m, 99.0)) or 1.0)
        m8 = np.clip(m / s * 255.0, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(m8, (5, 5), 0)

    def auto_threshold_normalised(self) -> Optional[float]:
        return None if self.auto_thresh is None else self.auto_thresh / 255.0

    def advance_history(self, image, threshold):
        """Replay just the Schmitt trigger when seeking through unshown frames."""
        self.set_threshold_normalised(threshold)
        self._threshold_mask(self._metric8(image), reference_frame=False)

    def _threshold_mask(self, m8, reference_frame):
        if (not reference_frame and self._previous_mask is not None and
                self._previous_mask.shape == m8.shape and self.hysteresis > 0.0):
            band = self.hysteresis * 255.0
            # Previously kept pixels use the lower exit threshold; previously
            # rejected pixels use the upper entry threshold.
            mask = np.where(
                self._previous_mask,
                m8 >= max(0.0, self.thresh - band),
                m8 >= min(255.0, self.thresh + band),
            ).astype(np.uint8) * 255
        else:
            mask = (m8 >= self.thresh).astype(np.uint8) * 255

        mask[m8 == 0] = 0
        if not reference_frame and self.hysteresis:
            self._previous_mask = mask != 0
        return mask

    def mask(self, cur_image: np.ndarray,
             reference_frame: bool = False, *, lab=None, capture_score=False,
             area=None, score=None, initial=None) -> Optional[np.ndarray]:
        """Return the texture mask in the coordinate system of ``cur_image``.

        ``roi_mask`` and manual overrides are image-space regions. During
        analysis, the unconstrained current-frame texture mask and all
        overrides are sampled at each previous-frame subset centre plus that
        pair's displacement by :func:`_dynamic_measurement_mask`.
        """
        if not self.enabled:
            return None
        if initial is not None:
            mask = np.uint8(initial) * 255
            m8 = None
        elif self.method in ("Colour", "Manual", "GrabCut"):
            m8 = np.full(cur_image.shape, 255, np.uint8)
            mask = m8.copy() if capture_score else m8
        else:
            if self.thresh is None:
                self.calibrate(cur_image)
            m8 = score if score is not None else self._metric8(cur_image)
            if m8 is None:
                return None
            mask = self._threshold_mask(m8, reference_frame)
        if capture_score:
            self.preview_score = m8
        if self.method == "Contrast" and self.selection.get("low_contrast"):
            mask = 255 - mask
        if self.method == "GrabCut" and initial is None:
            from .roi_timeline import segment_samples
            if self.include_mask is None or self.exclude_mask is None or not (
                    self.exclude_mask & ~self.include_mask).any():
                mask.fill(0)
            else:
                mask = np.uint8(segment_samples(cur_image, self.roi_mask,
                                                self.include_mask, self.exclude_mask)) * 255
        if self.method == "Colour" and not self.uses_colour:
            mask.fill(0)

        permitted = None
        seed = self.selection.get("side_seed") if self.method == "Edge Detection" else None
        if seed is not None:
            x, y = seed
            free = np.uint8(mask == 0)
            if self.roi_mask is not None:
                free[~self.roi_mask] = 0
            if 0 <= x < free.shape[1] and 0 <= y < free.shape[0] and free[y, x] and mask.any():
                cv2.floodFill(free, None, (x, y), 2, flags=4)
                permitted = free == 2
            else:
                permitted = np.zeros_like(mask, dtype=bool)
        if self.uses_colour:
            if lab is None or lab.shape != (*mask.shape, 3):
                raise ValueError("Colour selection requires a matching source frame.")
            delta = lab - np.asarray(self.selection["lab"], dtype=np.float32)
            close = np.einsum("ijk,ijk->ij", delta, delta) <= self.selection.get("tolerance", 15.0)**2
            colours = close if self.selection["colour_mode"] == "Keep" else ~close
            permitted = colours if permitted is None else permitted & colours

        if permitted is not None:
            if seed is not None:
                mask = np.uint8(permitted) * 255
            else:
                mask[~permitted] = 0

        if self.selection.get("invert"):
            mask = 255 - mask
            permitted = None
        if area is not None:
            mask[~area] = 0
        radius = int(self.selection.get("closing_radius", 7))
        if radius > 0:
            size = 2 * radius + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        out = mask != 0
        if area is not None:
            out &= area
        if reference_frame and self.roi_mask is not None:
            out &= self.roi_mask

        # Contour fill: anything fully surrounded by kept material becomes kept.
        # Unlike the morphological close above, this has no size limit -- a hole
        # is filled because it is enclosed, not because it is small.
        if self.fill_holes and out.any():
            from scipy.ndimage import binary_fill_holes
            filled = binary_fill_holes(out)
            limit = self.selection.get("hole_limit", 0)
            if limit:
                _, holes, sizes, _ = cv2.connectedComponentsWithStats(np.uint8(filled & ~out))
                out |= (holes > 0) & (sizes[holes, cv2.CC_STAT_AREA] <= limit)
            else:
                out = filled
            if reference_frame and self.roi_mask is not None:
                out = out & self.roi_mask

        if area is not None:
            out &= area
        if permitted is not None:
            out &= permitted
        minimum = self.selection.get("min_pixels", 0)
        if (minimum or self.keep_min_area_frac) and out.any():
            _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(out))
            areas = stats[:, cv2.CC_STAT_AREA]
            limit = minimum or self.keep_min_area_frac * float(areas[1:].max())
            out &= areas[labels] >= limit

        # Manual overrides take precedence over morphology, including hole fill.
        if reference_frame:
            if self.exclude_mask is not None:
                out = out & ~self.exclude_mask
            if self.include_mask is not None:
                out = out | self.include_mask
                if self.roi_mask is not None:
                    out = out & self.roi_mask
        return out
