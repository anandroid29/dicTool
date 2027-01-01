"""
render.py — pure numpy/OpenCV compositing of a result view.

Everything here works on arrays and returns arrays. Nothing touches a QWidget.

That is deliberate. ImageCanvas.paintEvent draws straight onto the widget with
`QPainter(self)` and scales by the live zoom/pan, so it can only ever produce
whatever the on-screen widget currently looks like at whatever size it happens
to be, on the GUI thread. Video export needs a fixed output resolution,
independent of the window, running on a worker thread, for hundreds of frames --
and QPixmap has thread affinity, so grabbing the widget from a worker is not an
option either.

So the field-to-RGBA step lives HERE and is called by both the on-screen overlay
and the exporter. That is the point: there is one implementation of "what does
this field look like", and the two paths cannot drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass, field as _dcfield
from functools import lru_cache
from typing import Optional, Sequence, Tuple

import numpy as np

# Colour limits are a display concern but the analysis layer needs the same
# definition for its sequence-wide range, so the primitive lives in core and
# both sides import it from there.
from strainx.core.stats import robust_limits
from strainx.core.compact_field import CompactField

try:
    import cv2
    _HAVE_CV2 = True
except ImportError:
    _HAVE_CV2 = False


@lru_cache(maxsize=8)
def _export_font(size: int):
    """Unicode-capable font for worker-thread image/video annotation."""
    from PIL import ImageFont
    try:
        # Matplotlib is already a rendering dependency and ships DejaVu Sans on
        # every supported platform, avoiding machine-specific font paths.
        from matplotlib import font_manager
        path = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
        return ImageFont.truetype(path, max(8, int(size)))
    except Exception:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", max(8, int(size)))
        except Exception:
            return ImageFont.load_default()


def _unicode_text_size(text: str, size: int) -> tuple[int, int]:
    from PIL import Image, ImageDraw
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    left, top, right, bottom = draw.textbbox(
        (0, 0), str(text), font=_export_font(size), stroke_width=0)
    return max(0, right - left), max(0, bottom - top)


def _draw_unicode_text(
        rgb: np.ndarray, text: str, xy: tuple[int, int], size: int,
        fill=(235, 235, 235), stroke_width: int = 0,
        stroke_fill=(0, 0, 0)) -> np.ndarray:
    """Draw UTF-8 labels without OpenCV turning each byte into a question mark."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.text(xy, str(text), font=_export_font(size), fill=fill,
              stroke_width=max(0, int(stroke_width)), stroke_fill=stroke_fill)
    return np.asarray(image).copy()


# ---------------------------------------------------------------------------
# Colour maps
# ---------------------------------------------------------------------------

def get_cmap(name: str, n: int = 256):
    """matplotlib colormap, tolerant of the 3.9 API change."""
    import matplotlib
    try:
        return matplotlib.colormaps[name].resampled(n)
    except (AttributeError, KeyError):
        import matplotlib.cm as cm
        return cm.get_cmap(name, n)


# ---------------------------------------------------------------------------
# Colour range
# ---------------------------------------------------------------------------

@dataclass
class RangeSpec:
    """How the colour limits for a field are chosen.

    mode:
      "auto"   - limits from the frame being shown
      "global" - limits from the whole sequence, so frames stay comparable
      "manual" - the numbers the user typed

    `percentile` is the central coverage used by auto and global (100 = raw
    min/max). It does not apply to manual, where the user has stated the limits
    outright.

    Manual limits are in DISPLAY units (what the colourbar is labelled with),
    because that is what the user is reading when they type them. Auto/global
    are derived from the already-converted array, so all three end up on the
    same footing and the overlay, colourbar and statistics agree.
    """
    mode: str = "auto"
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    symmetric: bool = False
    percentile: float = 100.0

    def resolve(self, arr: np.ndarray,
                global_range: Optional[Tuple[float, float]] = None
                ) -> Optional[Tuple[float, float]]:
        vmin = vmax = None
        if self.mode == "manual" and self.vmin is not None and self.vmax is not None:
            vmin, vmax = float(self.vmin), float(self.vmax)
        elif self.mode == "global" and global_range is not None:
            vmin, vmax = float(global_range[0]), float(global_range[1])
        else:
            if arr is None:
                return None
            limits = robust_limits(arr, self.percentile)
            if limits is None:
                return None
            vmin, vmax = limits

        if not (np.isfinite(vmin) and np.isfinite(vmax)):
            return None
        if vmin > vmax:
            vmin, vmax = vmax, vmin
        if self.symmetric:
            lim = max(abs(vmin), abs(vmax))
            vmin, vmax = -lim, lim
        if vmin == vmax:
            # A perfectly uniform field. Widen by a relative amount: the old
            # fixed 1e-12 was below the resolution of a value of order 1e3, so
            # normalising against it amplified float noise into full-scale
            # colour banding across what should read as one flat value.
            pad = max(abs(vmin) * 1e-6, 1e-12)
            vmin, vmax = vmin - pad, vmax + pad
        return vmin, vmax


# ---------------------------------------------------------------------------
# Field -> RGBA overlay
# ---------------------------------------------------------------------------

# Colours for values outside the chosen range. Deliberately outside every
# scientific colormap's gamut so clipping is unmistakable rather than being
# mistaken for a genuine extreme.
OVER_RANGE_RGB  = (255, 0, 255)     # magenta -- above vmax
UNDER_RANGE_RGB = (0, 255, 255)     # cyan    -- below vmin


def sample_colorbar(value: float, vmin: float, vmax: float,
                    colors: Sequence[tuple[int, int, int]],
                    mark_out_of_range: bool = False) -> tuple[int, int, int]:
    """Sample the same piecewise-linear gradient drawn by ResultColorBar."""
    if mark_out_of_range and value < vmin:
        return UNDER_RANGE_RGB
    if mark_out_of_range and value > vmax:
        return OVER_RANGE_RGB
    if not colors:
        return (255, 255, 255)
    if len(colors) == 1 or vmax <= vmin:
        return colors[0]
    position = max(0.0, min(1.0, (value - vmin) / (vmax - vmin))) * (
        len(colors) - 1)
    lower = int(position)
    upper = min(lower + 1, len(colors) - 1)
    fraction = position - lower
    return tuple(round(a + (b - a) * fraction)
                 for a, b in zip(colors[lower], colors[upper]))


def _expand_grid(grid, spacing):
    """Bilinear interpolation with samples exactly at (row*s, col*s)."""
    if spacing == 1:
        return grid
    # Image resizing assumes cell midpoints. Here the first and last centres
    # are the endpoints and each pair spans exactly s pixels.
    for axis in (1, 0):
        n = grid.shape[axis]
        if n == 1:
            continue
        left, remainder = np.divmod(np.arange((n - 1) * spacing + 1), spacing)
        weight = remainder.astype(np.float32) / spacing
        if axis == 0:
            weight = weight[:, None]
        grid = (np.take(grid, left, axis=axis) * (1 - weight) +
                np.take(grid, np.minimum(left + 1, n - 1), axis=axis) * weight)
    return grid


def _grid_overlay(small, valid, spacing, shape, ymin, xmin, roi_mask,
                  vmin, vmax, cmap_name, alpha, mark_out_of_range):
    """Interpolate measurements before clipping and looking up their colours."""
    values = _expand_grid(np.where(valid, small, 0), spacing)
    coverage = None
    if not valid.all():
        # Failed centres contribute no value and stay transparent.
        coverage = _expand_grid(valid.astype(np.float32), spacing)
        np.divide(values, coverage, out=values, where=coverage > 0)

    out = np.zeros((*shape, 4), dtype=np.uint8)
    h, w = values.shape
    window = out[ymin:ymin + h, xmin:xmin + w]
    cmap = get_cmap(cmap_name, 256)
    # Bound temporary colour lookup buffers on large frames.
    for start in range(0, h, 256):
        data = values[start:start + 256]
        block = window[start:start + 256]
        scaled = ((data - vmin) / (vmax - vmin) if vmax > vmin
                  else np.zeros_like(data, dtype=float))
        block[:] = cmap(np.clip(scaled, 0., 1.), bytes=True)
        if mark_out_of_range:
            block[data > vmax, :3] = OVER_RANGE_RGB
            block[data < vmin, :3] = UNDER_RANGE_RGB
        block[..., 3] = alpha if coverage is None else coverage[start:start + 256] * alpha
    if roi_mask is not None:
        window[~np.asarray(roi_mask, dtype=bool)[ymin:ymin + h, xmin:xmin + w], 3] = 0
    return out


def field_to_rgba(arr: np.ndarray, vmin: float, vmax: float, cmap_name: str,
                  roi_mask: Optional[np.ndarray] = None,
                  spacing: int = 3, alpha: int = 195,
                  mark_out_of_range: bool = False) -> Optional[np.ndarray]:
    """Colour-mapped RGBA overlay for a sparse field, as uint8 (H, W, 4).

    Interpolate the scalar field on its actual subset grid, then apply the
    display limits and colormap. Measured centres retain their original values
    and missing centres remain transparent.

    With `mark_out_of_range`, values beyond the limits are flagged in colours no
    colormap contains, so a scale that is hiding data says so.
    """
    if arr is None or not _HAVE_CV2:
        return None
    if isinstance(arr, CompactField):
        return _compact_field_to_rgba(
            arr, vmin, vmax, cmap_name, roi_mask=roi_mask,
            spacing=spacing, alpha=alpha,
            mark_out_of_range=mark_out_of_range)
    valid = np.isfinite(arr)
    if roi_mask is not None:
        valid &= np.asarray(roi_mask, dtype=bool)
    if not valid.any():
        return None

    # Bounding box by row/column reduction. np.where materialises one index per
    # valid pixel -- two arrays the size of the field -- purely to take four
    # extrema from them, which on a full-frame ROI was among the most expensive
    # steps in the whole render.
    rows = valid.any(axis=1)
    cols = valid.any(axis=0)
    ymin = int(rows.argmax())
    ymax = int(len(rows) - 1 - rows[::-1].argmax())
    xmin = int(cols.argmax())
    xmax = int(len(cols) - 1 - cols[::-1].argmax())

    # Slice straight to the correlation grid. Materialising the full-resolution
    # crop first and decimating afterwards allocated and copied `spacing`^2
    # times more data than is ever read -- at spacing 3 that is nine times the
    # pixels, on every rendered frame.
    s = max(1, int(spacing))
    small = arr[ymin:ymax + 1:s, xmin:xmax + 1:s]
    small_mask = valid[ymin:ymax + 1:s, xmin:xmax + 1:s]

    if not small_mask.any():
        return None

    return _grid_overlay(small, small_mask, s, arr.shape, ymin, xmin, roi_mask,
                         vmin, vmax, cmap_name, alpha, mark_out_of_range)


def _compact_field_to_rgba(
        arr: CompactField, vmin: float, vmax: float, cmap_name: str,
        roi_mask: Optional[np.ndarray] = None, spacing: int = 3,
        alpha: int = 195, mark_out_of_range: bool = False):
    """Reconstruct the occupied subset grid from a packed field."""
    if not arr.indices.size:
        return None

    values = arr.values
    keep = np.isfinite(values)
    width = arr.shape[1]
    ys = (arr.indices // width).astype(np.int64, copy=False)
    xs = (arr.indices % width).astype(np.int64, copy=False)
    if roi_mask is not None:
        keep &= np.asarray(roi_mask, dtype=bool)[ys, xs]
    if not keep.any():
        return None
    ys, xs, values = ys[keep], xs[keep], values[keep]
    ymin, ymax = int(ys.min()), int(ys.max())
    xmin, xmax = int(xs.min()), int(xs.max())
    s = max(1, int(spacing))
    gh = (ymax - ymin) // s + 1
    gw = (xmax - xmin) // s + 1
    gy = ((ys - ymin) // s).astype(np.intp, copy=False)
    gx = ((xs - xmin) // s).astype(np.intp, copy=False)
    small = np.full((gh, gw), vmin, dtype=np.float32)
    small_mask = np.zeros((gh, gw), dtype=bool)
    small[gy, gx] = values
    small_mask[gy, gx] = True

    return _grid_overlay(small, small_mask, s, arr.shape, ymin, xmin, roi_mask,
                         vmin, vmax, cmap_name, alpha, mark_out_of_range)


# ---------------------------------------------------------------------------
# Compositing
# ---------------------------------------------------------------------------

def gray_to_rgb(img: np.ndarray) -> np.ndarray:
    """A [0,1] or [0,255] greyscale image as uint8 RGB."""
    a = np.asarray(img, np.float64)
    if a.size and np.nanmax(a) <= 1.5:
        a = a * 255.0
    a = np.clip(np.nan_to_num(a, nan=0.0, posinf=255.0, neginf=0.0),
                0, 255).astype(np.uint8)
    return np.dstack([a, a, a])


def alpha_over(base_rgb: np.ndarray, rgba: Optional[np.ndarray]) -> np.ndarray:
    """Standard source-over composite of an RGBA layer onto an RGB base."""
    if rgba is None:
        return base_rgb
    a = (rgba[..., 3:4].astype(np.float32) / 255.0)
    return np.clip(base_rgb.astype(np.float32) * (1.0 - a)
                   + rgba[..., :3].astype(np.float32) * a, 0, 255).astype(np.uint8)


def draw_streaklines(rgb: np.ndarray, trajectories: Sequence[dict],
                     colors: Sequence[Tuple[int, int, int]],
                     thickness: float = 1.8,
                     halo: bool = True) -> np.ndarray:
    """Draw trajectory paths in image coordinates onto an RGB array."""
    if not _HAVE_CV2 or not trajectories:
        return rgb
    out = rgb
    t = max(1, int(round(thickness)))
    for i, tr in enumerate(trajectories):
        pts = tr.get("points") if isinstance(tr, dict) else tr
        if not pts or len(pts) < 2:
            continue
        arr = np.asarray(pts, np.float64)
        arr = arr[np.isfinite(arr).all(axis=1)]
        if len(arr) < 2:
            continue
        poly = np.round(arr).astype(np.int32).reshape(-1, 1, 2)
        if halo:
            cv2.polylines(out, [poly], False, (0, 0, 0),
                          max(1, int(round(t * 2.2))), cv2.LINE_AA)
        col = tuple(int(c) for c in colors[i % len(colors)]) if colors else (255, 80, 80)
        cv2.polylines(out, [poly], False, col, t, cv2.LINE_AA)
    return out


def draw_colorbar(rgb: np.ndarray, cmap_name: str, vmin: float, vmax: float,
                  unit: str = "", height: int = 12, margin: int = 12,
                  clipped_low: bool = False, clipped_high: bool = False
                  ) -> np.ndarray:
    """A horizontal colour ramp with end and midpoint labels, along the bottom.

    Drawn from the same colormap the field is coloured with, so a colour on the
    image and the same colour on the bar mean the same value.

    `clipped_low` / `clipped_high` add a cap in the out-of-range colour, so a
    figure taken out of the tool still says that the scale is hiding data
    rather than presenting a clipped extreme as the true one.
    """
    if not _HAVE_CV2:
        return rgb
    h, w = rgb.shape[:2]
    cap = 7 if (clipped_low or clipped_high) else 0
    # Never make the ramp wider than the image. The old 40-pixel minimum
    # overflowed small exported panels before they were fitted into a mosaic.
    bar_w = max(1, w - 2 * margin - 2 * cap)
    ramp = np.linspace(0.0, 1.0, bar_w, dtype=np.float32)[None, :]
    cols = (get_cmap(cmap_name, 256)(ramp)[..., :3] * 255).astype(np.uint8)
    bar = np.repeat(cols, height, axis=0)

    y0 = h - margin - height - 14
    if y0 < 0:
        return rgb
    x0 = margin + cap
    cv2.rectangle(rgb, (margin - 2, y0 - 2),
                  (margin + bar_w + 2 * cap + 2, y0 + height + 2), (25, 25, 25), -1)
    rgb[y0:y0 + height, x0:x0 + bar_w] = bar

    if clipped_low:
        rgb[y0:y0 + height, margin:x0] = UNDER_RANGE_RGB
    if clipped_high:
        rgb[y0:y0 + height, x0 + bar_w:x0 + bar_w + cap] = OVER_RANGE_RGB

    font_size = 13
    suffix = f" {unit}" if unit else ""
    mid = 0.5 * (vmin + vmax)
    lo, md, hi = f"{vmin:.4g}", f"{mid:.4g}", f"{vmax:.4g}{suffix}"
    ty = y0 + height + 12

    def _tw(s):
        return _unicode_text_size(s, font_size)[0]

    placements = [(lo, x0), (hi, x0 + bar_w - _tw(hi))]
    # Only label the midpoint when it fits without colliding with the ends.
    mid_x = x0 + bar_w // 2 - _tw(md) // 2
    if mid_x > x0 + _tw(lo) + 10 and mid_x + _tw(md) < x0 + bar_w - _tw(hi) - 10:
        placements.insert(1, (md, mid_x))

    # PIL/TrueType is used only for text. OpenCV Hershey fonts do not support
    # Unicode and rendered s⁻¹, Ėxy and µm as runs of question marks.
    for text, tx in placements:
        rgb = _draw_unicode_text(
            rgb, text, (tx, ty - font_size), font_size,
            stroke_width=2, stroke_fill=(0, 0, 0))
    return rgb


def draw_label(rgb: np.ndarray, text: str, margin: int = 10) -> np.ndarray:
    if not _HAVE_CV2 or not text:
        return rgb
    font_size = 15
    tw, tht = _unicode_text_size(text, font_size)
    cv2.rectangle(rgb, (margin - 5, margin - 4),
                  (margin + tw + 5, margin + tht + 6), (20, 20, 20), -1)
    return _draw_unicode_text(rgb, text, (margin, margin), font_size)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

BACKGROUND_CHOICES = ["Deformed frame", "Reference frame", "Solid colour", "Transparent"]


@dataclass
class PanelSpec:
    """What one cell of the exported mosaic shows.

    content:
      "image"       - just the frame, no overlay
      "field"       - a result field over the chosen background
      "streaklines" - trajectories only, over the chosen background
      "empty"       - blank cell
    """
    content: str = "field"
    # Result fields can independently use the normal or temporal sequence.
    # If any panel is temporal, the export timeline follows the temporal pairs
    # and normal-result panels are sampled at each pair's ending frame.
    result_sequence: str = "standard"
    field: str = "Eeff_rate"
    cmap: str = "turbo"
    background: str = "Deformed frame"
    solid_colour: Tuple[int, int, int] = (0, 0, 0)
    show_colorbar: bool = True
    show_label: bool = True
    label: str = ""
    # Draw trajectories on top of whatever else this panel shows. Implied by
    # content == "streaklines"; opt-in for an image or field panel so you can
    # get paths over a strain map in one cell.
    overlay_streaklines: bool = False
    # Draw values outside the colour range in the out-of-range colours instead
    # of at the end colour, where they read as legitimate extremes.
    mark_out_of_range: bool = False
    range_spec: RangeSpec = _dcfield(default_factory=RangeSpec)

    @property
    def wants_streaklines(self) -> bool:
        return self.overlay_streaklines or self.content == "streaklines"


def _background_rgb(spec: PanelSpec, deformed: Optional[np.ndarray],
                    reference: Optional[np.ndarray],
                    shape: Tuple[int, int]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Returns (rgb, alpha) — alpha is None unless the background is transparent."""
    h, w = shape
    if spec.background == "Reference frame" and reference is not None:
        return gray_to_rgb(reference), None
    if spec.background == "Deformed frame" and deformed is not None:
        return gray_to_rgb(deformed), None
    if spec.background == "Transparent":
        return (np.zeros((h, w, 3), np.uint8),
                np.zeros((h, w), np.uint8))
    c = np.asarray(spec.solid_colour, np.uint8)
    return np.tile(c.reshape(1, 1, 3), (h, w, 1)).copy(), None


def fit_into(img: np.ndarray, out_w: int, out_h: int,
             pad: Tuple[int, int, int] = (13, 17, 23)) -> np.ndarray:
    """Letterbox `img` into an (out_h, out_w) canvas, preserving aspect ratio."""
    if not _HAVE_CV2:
        return img
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.tile(np.asarray(pad, np.uint8).reshape(1, 1, 3), (out_h, out_w, 1))
    scale = min(out_w / w, out_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    ch = img.shape[2] if img.ndim == 3 else 1
    canvas = np.zeros((out_h, out_w, ch), img.dtype)
    if ch == 3:
        canvas[:] = np.asarray(pad, img.dtype)
    y0, x0 = (out_h - nh) // 2, (out_w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def compose_grid(panels: Sequence[np.ndarray], rows: int, cols: int,
                 cell_w: int, cell_h: int, gap: int = 4,
                 bg: Tuple[int, int, int] = (13, 17, 23)) -> np.ndarray:
    """Tile rendered panels into a rows x cols mosaic."""
    out_h = rows * cell_h + (rows + 1) * gap
    out_w = cols * cell_w + (cols + 1) * gap
    canvas = np.tile(np.asarray(bg, np.uint8).reshape(1, 1, 3), (out_h, out_w, 1))
    for i, p in enumerate(panels):
        if i >= rows * cols or p is None:
            continue
        r, c = divmod(i, cols)
        y = gap + r * (cell_h + gap)
        x = gap + c * (cell_w + gap)
        canvas[y:y + cell_h, x:x + cell_w] = fit_into(p, cell_w, cell_h, bg)
    return canvas


def enclosed_rate_preview(field, motion, roi, origin, spacing, *, bridge_untracked=False):
    """Solve the discrete Laplace equation only inside small, supported holes.

    Never bridge an ROI cut or exterior. By default every missing centre
    must have been tracked in at least one source frame. More permissive
    reconstruction requires explicit selection in the viewer.
    """
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    step = max(1, int(spacing))
    lattice = np.s_[origin::step, origin::step]
    data = np.asarray(field)
    grid = data[lattice]
    if not grid.size or motion is None:
        return field, 0
    measured = np.isfinite(grid)
    supported = (np.ones_like(measured) if bridge_untracked
                 else np.asarray(motion, bool)[lattice].copy())
    if roi is not None:
        supported &= np.asarray(roi, bool)[lattice]
        measured &= np.asarray(roi, bool)[lattice]
    missing = (~measured).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(missing, connectivity=8)
    allowed = stats[:, cv2.CC_STAT_AREA] <= (256 if bridge_untracked else 64)
    allowed[0] = False
    if roi is not None and step > 1:
        # A narrow exclusion can run between adjacent centres. A stencil
        # must not use samples across that cut, even in the wider preview.
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (2 * step + 1, 2 * step + 1))
        interior = cv2.erode(np.asarray(roi, dtype=np.uint8), kernel)
        supported &= interior[lattice].astype(bool)
    allowed[labels[~supported & ~measured]] = False
    allowed[labels[[0, -1], :]] = False
    allowed[labels[:, [0, -1]]] = False
    # Limit propagation distance even in the optional untracked preview.
    max_depth = 6 if bridge_untracked else 3
    allowed[labels[cv2.distanceTransform(missing, cv2.DIST_L1, 3) > max_depth]] = False
    y, x = np.nonzero(allowed[labels])
    if not y.size:
        return field, 0
    nodes = np.arange(y.size)
    ids = np.full(grid.shape, -1, np.int32)
    ids[y, x] = nodes
    yy = y[:, None] + np.array([-1, 0, 1, 0])
    xx = x[:, None] + np.array([0, 1, 0, -1])
    neighbours = ids[yy, xx]
    known = neighbours < 0
    rhs = np.where(known, grid[yy, xx], 0.).sum(axis=1, dtype=float)
    rows, directions = np.nonzero(~known)
    matrix = coo_matrix((np.r_[np.full(y.size, 4.), -np.ones(rows.size)],
                         (np.r_[nodes, rows], np.r_[nodes, neighbours[rows, directions]])),
                        shape=(y.size, y.size)).tocsr()
    preview = data.astype(np.float32, copy=True)
    preview[lattice][y, x] = spsolve(matrix, rhs)
    return preview, y.size
