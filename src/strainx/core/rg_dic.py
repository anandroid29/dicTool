"""
rg_dic.py — Parallel domain-decomposed RG-DIC matching Ncorr's multithreaded scheme.
"""
from __future__ import annotations
import heapq, os
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np


DYNAMIC_ROI_METHODS = ("None", "Layers")

_SOLVER_COMPONENTS = None


def _solver_components():
    """Import the heavy SciPy-backed solver stack on first analysis only."""
    global _SOLVER_COMPONENTS
    if _SOLVER_COMPONENTS is None:
        from .bspline import BSplineInterpolator, circular_subset, image_gradient
        from .ncc import ncc_initial_guess
        from .icgn import precompute_subset, run_icgn, infer_intensity_scale
        _SOLVER_COMPONENTS = (
            BSplineInterpolator, circular_subset, image_gradient,
            ncc_initial_guess, precompute_subset, run_icgn,
            infer_intensity_scale,
        )
    return _SOLVER_COMPONENTS


@dataclass
class DICParams:
    subset_radius:  int   = 21
    subset_spacing: int   = 3
    strain_window:  int   = 15
    max_iter:       int   = 50
    # In pixels of subset-edge motion per iteration (see icgn.run_icgn).
    conv_tol:       float = 1e-3
    # ZNSSD of two unit-normalised subsets lies in [0, 4] and equals
    # 2*(1 - ZNCC). A cutoff of 2.0 therefore accepts ZNCC >= 0, i.e. it
    # accepts everything. 0.3 corresponds to ZNCC >= 0.85.
    corr_cutoff:    float = 0.30
    # Half-width of the NCC template search used to SEED a frame.
    search_radius:  int   = 50
    # Half-width of the GPU solver's per-subset integer-shift rescue sweep.
    # Deliberately separate from search_radius and deliberately small: a wide
    # sweep over quasi-periodic speckle locks onto false ZNSSD minima. Raising
    # this trades robustness for reach; keep it narrow enough to avoid false
    # minima in quasi-periodic speckle.
    rescue_radius:  int   = 12
    # Optional second pass for failed subsets: "neighbour" extrapolates a
    # reliable adjacent affine solution, "ncc" performs a fresh integer search,
    # and "off" leaves first-pass failures untouched. Both retry modes still
    # require IC-GN and the normal correlation cutoff to pass.
    hole_recovery: str = "neighbour"
    # Maximum recovery passes. A sequence stops early as soon as a pass accepts
    # no additional subsets.
    hole_recovery_passes: int = 3
    dynamic_roi:    str   = "None"
    # Legacy session import only. New detector settings belong to individual masks.
    # Texture threshold for the dynamic ROI, normalised to [0, 1]. None keeps
    # the automatic (Otsu on the reference frame) choice.
    dynamic_roi_threshold: Optional[float] = None
    # Drop connected regions smaller than this fraction of the largest one.
    dynamic_roi_min_area_frac: float = 0.02
    # Keep regions the texture metric rejected when they are fully enclosed by
    # kept material -- a hole inside valid specimen is a local dropout, not a
    # gap in the material.
    dynamic_roi_fill_holes: bool = True
    # Optional temporal Schmitt trigger. Disabled by default so each frame's
    # Dynamic ROI is exactly the thresholded mask shown in the editor.
    dynamic_roi_hysteresis: bool = False
    # Restrict subset pixels to the ROI. Correct when the ROI outlines a
    # material boundary (specimen edge, hole, grip). Turn off when the ROI is
    # just a crop of a larger uniform speckle field, where the surrounding
    # pixels are valid data and masking only throws away support.
    mask_subsets_to_roi: bool = True
    minimum_support: float = 0.30  # Fraction of the original circular subset.
    # 1 = affine shape function (6 params), 2 = quadratic (12 params).
    # Second order captures curvature inside the subset and reduces systematic
    # error where the strain gradient is high, at the cost of substantially
    # higher noise sensitivity -- it needs a well-textured, reasonably large
    # subset to be worth using.
    shape_order: int = 1
    edge_offset: int = 0

    # strain_window is a half-width in PIXELS, but the least-squares plane fit
    # behind every strain field only ever sees correlation GRID points, which
    # sit subset_spacing apart. For a centred, symmetric window the exact number
    # per axis is 2*floor(strain_window/subset_spacing) + 1.  A 3-by-3 regular
    # neighbourhood supplies nine nominal samples, enough for strain.py's
    # six-sample plane fit. Smaller windows can silently produce an all-NaN
    # strain field, so clamp those and report the adjustment.
    MIN_STRAIN_PTS_PER_AXIS = 3

    def strain_points_per_axis(self, window: Optional[int] = None) -> int:
        """Return the exact regular-grid support inside a symmetric window."""
        sw = max(0, int(self.strain_window if window is None else window))
        spacing = max(1, int(self.subset_spacing))
        return 2 * (sw // spacing) + 1

    def effective_strain_window(
        self, warn: bool = True, window: Optional[int] = None
    ) -> int:
        spacing = max(1, int(self.subset_spacing))
        need = int(np.ceil((self.MIN_STRAIN_PTS_PER_AXIS - 1) / 2.0)) * spacing
        sw = int(self.strain_window if window is None else window)
        if self.strain_points_per_axis(sw) >= self.MIN_STRAIN_PTS_PER_AXIS:
            return sw
        if warn and not getattr(self, "_strain_window_warned", False):
            print(f"[Params] strain_window={sw} px spans only "
                  f"{self.strain_points_per_axis(sw)} grid points at "
                  f"subset_spacing={self.subset_spacing}; too few for a strain fit. "
                  f"Using {need} px instead.")
            object.__setattr__(self, "_strain_window_warned", True)
        return need


@dataclass
class DICResult:
    u: np.ndarray; v: np.ndarray
    du_dx: np.ndarray; du_dy: np.ndarray
    dv_dx: np.ndarray; dv_dy: np.ndarray
    corr: np.ndarray; analyzed: np.ndarray
    grid_x: np.ndarray; grid_y: np.ndarray


def _cuda_fields(solver, cur, params, gx, gy, seed_xy, guess, warm=False):
    x, y = seed_xy if seed_xy is not None else (gx.mean(), gy.mean())
    distances = (solver.gx_flat - x)**2 + (solver.gy_flat - y)**2
    seed = np.argmin(np.where(solver.valid_mask, distances, np.inf))
    fields = solver.solve_frame(cur, seed_idx=int(seed), seed_guess=guess, warm_start=warm)
    recovery = params.hole_recovery
    if recovery in ("neighbour", "ncc"):
        accepted = np.isfinite(fields[6][gy, gx]).sum()
        for _ in range(params.hole_recovery_passes):
            if accepted == len(gx):
                break
            fields = solver.recover_failed(*guess, strategy=recovery)
            count = np.isfinite(fields[6][gy, gx]).sum()
            if count <= accepted:
                break
            accepted = count
    return fields


class ReviewedCudaSequence:
    """Keep one native solver and its affine history for adjacent reviewed pairs."""

    def __init__(self, params):
        from .cuda_native import NativeCudaSolver
        self.solver = NativeCudaSolver(params)
        self.native = self.solver.supports_reviewed_masks
        self.params = params
        self.reset()

    def reset(self):
        self.previous_image = self.previous_mask = self.previous_extended = None
        self.accepted = None

    def close(self):
        self.reset()
        self.solver.close()

    def solve(self, ref, cur, source, destination, support, gx, gy, seed, guess, progress):
        solver = self.solver
        adjacent = self.previous_image is ref
        reuse = adjacent and np.array_equal(source, self.previous_mask)
        if not solver._initialized:
            solver.precompute_reference(_extend_material(ref, source), source)
        else:
            # The next source can be smaller than the previous destination
            # after clipping to the static ROI. Never promote an incompatible spline.
            solver.update_reference_image(self.previous_extended if reuse else
                                          _extend_material(ref, source))
        solver.set_masks(source, destination, support)
        warm = adjacent and self.accepted is not None and (self.accepted & source).any()
        mode = "affine warm start" if warm else "NCC seed search"
        _report(progress, 0., f"CUDA {mode} and masked IC-GN…")
        extended = _extend_material(cur, destination)
        fields = _cuda_fields(solver, extended, self.params, gx, gy, seed, guess, warm)
        valid = np.isfinite(fields[6]) & np.isfinite(fields[0]) & np.isfinite(fields[1])
        self.previous_image, self.previous_mask = cur, destination
        self.previous_extended, self.accepted = extended, valid
        _report(progress, 1., f"CUDA masked IC-GN accepted {valid.sum():,} of {len(gx):,} centres.")
        return DICResult(*fields, valid, gx, gy)


@lru_cache(maxsize=2)
def _nearest_material(shape, packed):
    # Key by the actual mask bits. In-place edits and moving edges invalidate it.
    from scipy.ndimage import distance_transform_edt
    outside = np.unpackbits(np.frombuffer(packed, np.uint8),
                            count=shape[0]*shape[1]).reshape(shape) == 0
    return tuple(distance_transform_edt(outside, return_distances=False, return_indices=True))


def _extend_material(image, mask):
    """Reuse only geometry, always sampling intensities from the current frame."""
    if mask.all():
        return image
    if mask.size <= 2_100_000:
        nearest = _nearest_material(mask.shape, np.packbits(mask).tobytes())
    else:
        from scipy.ndimage import distance_transform_edt
        nearest = tuple(distance_transform_edt(~mask, return_distances=False, return_indices=True))
    return image[nearest]


def _cuda_interior(ref, cur, source, destination, params, gx, gy, seed_xy, guess, progress_cb):
    """Accept native affine fits only when both complete disks are supported.

    Images have already been extended from permitted pixels. All boundary
    cases go to the masked CPU solver. Interior retries follow hole recovery.
    """
    from .cuda_native import NativeCudaSolver
    solver = NativeCudaSolver(params)
    try:
        solver.precompute_reference(ref, source)
        recovery = params.hole_recovery
        fields = _cuda_fields(solver, cur, params, gx, gy, seed_xy, guess)
    finally:
        solver.close()

    # Axis-aligned bounds of the warped disk contain every rounded sample.
    # A summed-area table makes this check independent of subset size.
    import cv2
    def inside(mask, x, y, rx, ry):
        h, w = mask.shape
        x0, x1 = np.rint(x - rx), np.rint(x + rx)
        y0, y1 = np.rint(y - ry), np.rint(y + ry)
        ok = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
        if mask.all():
            return ok
        table = cv2.integral(np.uint8(~mask))
        left, right = x0[ok].astype(int), x1[ok].astype(int) + 1
        top, bottom = y0[ok].astype(int), y1[ok].astype(int) + 1
        ok[ok] = (table[bottom, right] - table[top, right]
                  - table[bottom, left] + table[top, left]) == 0
        return ok

    u, v, ux, uy, vx, vy, score = (field[gy, gx] for field in fields)
    radius = params.subset_radius
    fitted = np.isfinite(score) & (score < params.corr_cutoff)
    # A failed native fit has no warp. Use the pair's initial translation
    # only to identify possible boundary work, never as a displacement result.
    full = inside(source, gx, gy, radius, radius)
    full &= inside(destination, gx + np.where(fitted, u, guess[0]),
                   gy + np.where(fitted, v, guess[1]),
                   radius * np.where(fitted, np.hypot(1 + ux, uy), 1.0),
                   radius * np.where(fitted, np.hypot(vx, 1 + vy), 1.0))
    good = fitted & full
    pending = ~full if recovery == "off" else ~good
    _report(progress_cb, 0.0, f"CUDA NCC + IC-GN complete. {good.sum():,} accepted from CUDA. "
            f"CPU queue: {(~full).sum():,} possible boundary subsets, "
            f"{(pending & full).sum():,} interior retries.")
    valid = np.zeros(source.shape, bool)
    valid[gy[good], gx[good]] = True
    for field in fields:
        field[~valid] = np.nan
    return DICResult(*fields, valid, gx, gy), pending


def run_rg_dic(
    ref_image: np.ndarray,
    cur_image: np.ndarray,
    roi_mask:  np.ndarray,
    params:    DICParams,
    seed_xy:   Optional[tuple] = None,
    progress_cb: Optional[Callable] = None,
    cancel_flag: Optional[list] = None,
    guess_u: float = 0.0,
    guess_v: float = 0.0,
    destination_mask=None, minimum_support=None, use_cuda=False, cuda_sequence=None,
) -> DICResult:
    (BSplineInterpolator, circular_subset, image_gradient, _, _, _,
     infer_intensity_scale) = _solver_components()
    if cancel_flag is None:
        cancel_flag = [False]

    if minimum_support is None:
        minimum_support = params.minimum_support
    if not 0.2 <= minimum_support <= 1.0:
        raise ValueError("Subset support must be between 20% and 100%.")
    if destination_mask is None and params.mask_subsets_to_roi:
        destination_mask = roi_mask
    H, W = ref_image.shape
    grid_x, grid_y = _build_grid(roi_mask, params.subset_radius, params.subset_spacing)
    n_total = len(grid_x)
    if destination_mask is not None:
        if not n_total or not destination_mask.any():
            if cuda_sequence is not None:
                cuda_sequence.reset()
            # An empty frame is a dropout, not a reason to abort the sequence.
            return DICResult(*(np.full((H, W), np.nan) for _ in range(7)),
                             np.zeros((H, W), bool), grid_x, grid_y)

        if use_cuda:
            sequence = cuda_sequence or ReviewedCudaSequence(params)
            try:
                if sequence.native:
                    return sequence.solve(ref_image, cur_image, roi_mask, destination_mask,
                                          minimum_support, grid_x, grid_y, seed_xy,
                                          (guess_u, guess_v), progress_cb)
            finally:
                if cuda_sequence is None:
                    sequence.close()
        ref_image = _extend_material(ref_image, roi_mask)
        cur_image = _extend_material(cur_image, destination_mask)
    if n_total == 0:
        raise ValueError("No valid subset centres. Reduce subset_radius or subset_spacing.")

    result = None
    if use_cuda and destination_mask is not None:
        _report(progress_cb, 0.0, "CUDA NCC seed search and affine IC-GN…")
        result, pending = _cuda_interior(ref_image, cur_image, roi_mask, destination_mask,
                                params, grid_x, grid_y, seed_xy, (guess_u, guess_v), progress_cb)
        grid_x, grid_y = grid_x[pending], grid_y[pending]
        n_total = len(grid_x)
        if not n_total or cancel_flag[0]:
            _report(progress_cb, 1.0, "Done.")
            return result
    else:
        _report(progress_cb, 0.0, "Precomputing B-spline coefficients…")
    ref_f64       = ref_image.astype(np.float64)
    cur_image_raw = cur_image.astype(np.float64)
    # Occlusion cutoffs in icgn.py are fractions of the intensity range, so the
    # solver has to be told what range this data actually uses.
    intensity_scale = infer_intensity_scale(ref_f64, cur_image_raw)
    # These operate on different, immutable images. Finish preparation
    # before growing domains, so the two pools never compete for cores.
    from .mac_backend import ENABLED
    limit = os.environ.get("CUTCORR_WORKERS", "")
    cores = os.cpu_count() or 1
    cap = max(1, int(limit)) if limit.isdecimal() else (max(1, cores // 2) if ENABLED else cores)
    if ref_f64.size >= 128000 and min(cores, cap) > 1:
        with ThreadPoolExecutor(max_workers=1) as prep:
            current = prep.submit(BSplineInterpolator, cur_image_raw)
            grad_x, grad_y = image_gradient(ref_f64)
            cur_interp = current.result()
    else:
        cur_interp = BSplineInterpolator(cur_image_raw)
        grad_x, grad_y = image_gradient(ref_f64)
    dx_sub, dy_sub = circular_subset(params.subset_radius)
    if seed_xy is None:
        ys_roi, xs_roi = np.where(roi_mask)
        seed_xy = (int(xs_roi.mean()), int(ys_roi.mean()))

    # Keep the seed domains stable even when limiting concurrent workers.
    # Changing the partition changes which seed points can initiate growth.
    partitions = (os.cpu_count() or 4) if n_total >= 200 else 1
    n_workers = max(1, min(partitions, n_total // 512))
    n_workers = min(n_workers, cap)

    order  = np.lexsort((grid_x, grid_y))
    gx_s, gy_s = grid_x[order], grid_y[order]
    splits = np.array_split(np.arange(n_total), partitions)
    # Propagation uses four neighbours. Seed every connected piece of each
    # worker's grid, including pieces separated by the worker partition.
    from scipy.ndimage import label
    domains = []
    for part in splits:
        if not part.size:
            continue
        x, y = gx_s[part], gy_s[part]
        ix = (x - x.min()) // params.subset_spacing
        iy = (y - y.min()) // params.subset_spacing
        occupied = np.zeros((iy.max() + 1, ix.max() + 1), dtype=bool)
        occupied[iy, ix] = True
        labels, count = label(occupied)
        if count == 1:
            domains.append((x, y))
        else:
            ids = labels[iy, ix]
            indices = np.argsort(ids, kind="stable")
            for group in np.split(indices, np.flatnonzero(np.diff(ids[indices])) + 1):
                domains.append((x[group], y[group]))
    n_workers = min(n_workers, len(domains))

    nearest = np.argmin((grid_x - seed_xy[0])**2 + (grid_y - seed_xy[1])**2)
    domain_seeds = []
    for dxg, dyg in domains:
        chosen = np.flatnonzero((dxg == grid_x[nearest]) & (dyg == grid_y[nearest]))
        if chosen.size:
            domain_seeds.append(int(chosen[0]))
        else:
            dist = (dxg - dxg.mean())**2 + (dyg - dyg.mean())**2
            domain_seeds.append(int(np.argmin(dist)))

    shape = (H, W)
    # Each domain owns distinct grid points. Workers write directly to their
    # own pixels in the final result, including during neighbour recovery.
    result = result or DICResult(
        u=np.full(shape, np.nan), v=np.full(shape, np.nan),
        du_dx=np.full(shape, np.nan), du_dy=np.full(shape, np.nan),
        dv_dx=np.full(shape, np.nan), dv_dy=np.full(shape, np.nan),
        corr=np.full(shape, np.nan), analyzed=np.zeros(shape, dtype=bool),
        grid_x=grid_x, grid_y=grid_y,
    )

    import threading
    shared_state = {"done": 0, "total": n_total}
    if use_cuda and destination_mask is not None:
        shared_state["cpu_centres"] = np.zeros(shape, bool)
    progress_lock = threading.Lock()

    args_list = [
        (ref_f64, cur_image_raw, cur_interp, grad_x, grad_y,
         dxg, dyg, dx_sub, dy_sub,
         params, seed, result, cancel_flag, progress_cb, shared_state, progress_lock,
         guess_u, guess_v, roi_mask, intensity_scale, destination_mask, minimum_support)
        for (dxg, dyg), seed in zip(domains, domain_seeds)
    ]

    n_workers = min(n_workers, len(args_list))
    if n_workers <= 1:
        for args in args_list:
            _run_domain(*args)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_run_domain, *args) for args in args_list]
            for future in as_completed(futures):
                future.result()

    if "cpu_centres" in shared_state:
        attempted = np.count_nonzero(shared_state["cpu_centres"])
        accepted = np.count_nonzero(result.analyzed[grid_y, grid_x])
        _report(progress_cb, 1.0, f"After CUDA, CPU IC-GN ran at {attempted:,} centres "
                f"and accepted {accepted:,} before destination-centre filtering.")
    _report(progress_cb, 1.0, "Done.")
    return result


def _run_domain(ref_f64, cur_image_raw, cur_interp, grad_x, grad_y,
                domain_gx, domain_gy, dx_sub, dy_sub,
                params, seed_idx, result, cancel_flag, progress_cb,
                shared_state, lock, guess_u, guess_v, roi_mask=None,
                intensity_scale=255.0, destination_mask=None, minimum_support=0.30):
    (_, _, _, ncc_initial_guess, precompute_subset, run_icgn,
     _) = _solver_components()

    ncc_options = {} if destination_mask is None else dict(
        source_mask=roi_mask, destination_mask=destination_mask,
        minimum_support=minimum_support)
    step = params.subset_spacing
    cutoff_disp = float(step + 1)
    n_pts = len(domain_gx)

    grid_map = {(int(domain_gx[i]), int(domain_gy[i])): i for i in range(n_pts)}

    solved   = np.zeros(n_pts, dtype=bool)
    attempts = np.zeros(n_pts, dtype=np.int8)
    best_cls = np.full(n_pts, np.inf)

    # precompute_subset is pure w.r.t. the reference image, so cache it. With
    # retries enabled a point can be visited several times and this keeps the
    # extra Cholesky factorisations from showing up in the runtime.
    sd_cache: dict[int, object] = {}

    def get_sd(idx, x, y):
        sd = sd_cache.get(idx)
        if sd is None:
            sd = precompute_subset(ref_f64, grad_x, grad_y, x, y, dx_sub, dy_sub,
                                   roi_mask if destination_mask is not None or params.mask_subsets_to_roi else None,
                                   order=int(getattr(params, 'shape_order', 1)),
                                   intensity_scale=intensity_scale)
            sd_cache[idx] = sd
        return sd

    def refine(interp, subset, guess, *args, **kwargs):
        if destination_mask is None:
            return run_icgn(interp, subset, guess, *args, **kwargs)
        from .icgn import warp_points

        x, y = subset.center_x, subset.center_y
        required = max(6, int(np.ceil(minimum_support * len(dx_sub))))
        dx, dy = subset.dx, subset.dy
        height, width = destination_mask.shape

        def supported(p):
            u, v = warp_points(p, dx, dy)
            xx, yy = np.rint(x + u), np.rint(y + v)
            keep = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
            keep[keep] = destination_mask[yy[keep].astype(int), xx[keep].astype(int)]
            return keep

        # Freeze support within each inverse-compositional solve. Rebuild
        # normalization and Hessian whenever the warp drops more pixels.
        keep = supported(guess)
        for _ in range(4):
            if keep.sum() < required:
                break
            if not keep.all():
                dx, dy = dx[keep], dy[keep]
                subset = precompute_subset(ref_f64, grad_x, grad_y, x, y, dx, dy,
                                           order=params.shape_order,
                                           intensity_scale=intensity_scale)
                if not subset.valid:
                    break
            if not np.isfinite(subset.cond) or subset.cond > 1e12:
                break
            if "cpu_centres" in shared_state:
                shared_state["cpu_centres"][y, x] = True
            guess, score, converged = run_icgn(interp, subset, guess, *args, **kwargs)
            if not np.isfinite(score):
                break
            keep = supported(guess)
            if keep.all():
                return guess, score, converged
        return guess, np.inf, False

    from .mac_backend import interior_solver
    fast = interior_solver(ref_f64, grad_x, grad_y, cur_interp, roi_mask,
                           destination_mask, dx_sub, dy_sub, params, intensity_scale)

    def try_point(idx, p_guess, disp_limit):
        """Run IC-GN at grid point idx. Returns (accepted, p, cls)."""
        x, y = int(domain_gx[idx]), int(domain_gy[idx])
        if fast is not None and attempts[idx] == 1 and idx not in sd_cache:
            hit = fast(x, y, p_guess)
            if hit is not None:
                if "cpu_centres" in shared_state:
                    shared_state["cpu_centres"][y, x] = True
                p_opt, cls_opt = hit
                good = (cls_opt < params.corr_cutoff and
                        abs(p_opt[0] - p_guess[0]) < disp_limit and
                        abs(p_opt[1] - p_guess[1]) < disp_limit)
                return bool(good), p_opt, cls_opt
        sd_nb = get_sd(idx, x, y)
        if not sd_nb.valid:
            return False, None, np.inf
        p_opt, cls_opt, _ = refine(cur_interp, sd_nb, p_guess,
                                        params.max_iter, params.conv_tol,
                                        intensity_scale=intensity_scale)
        good = (cls_opt < params.corr_cutoff and
                abs(p_opt[0] - p_guess[0]) < disp_limit and
                abs(p_opt[1] - p_guess[1]) < disp_limit)
        return bool(good), p_opt, cls_opt

    def commit(idx, p_opt, cls_opt):
        x, y = int(domain_gx[idx]), int(domain_gy[idx])
        result.u[y, x], result.v[y, x] = p_opt[:2]
        result.du_dx[y, x], result.du_dy[y, x] = p_opt[2:4]
        result.dv_dx[y, x], result.dv_dy[y, x] = p_opt[4:6]
        result.corr[y, x] = cls_opt
        result.analyzed[y, x] = True
        solved[idx] = True
        best_cls[idx] = cls_opt
        sd_cache.pop(idx, None)

    # ---------------- seed ----------------
    # A domain whose seed is bad produces nothing at all, so try several
    # candidates rather than trusting the first one unconditionally.
    def seed_candidates():
        yield seed_idx
        if n_pts <= 1:
            return
        # fall back to the highest-contrast subsets in the domain: contrast is
        # what actually determines whether a seed can converge
        contrast = np.array([
            ref_f64[max(0, int(domain_gy[i]) - 4):int(domain_gy[i]) + 5,
                    max(0, int(domain_gx[i]) - 4):int(domain_gx[i]) + 5].std()
            for i in range(0, n_pts, max(1, n_pts // 400))
        ])
        cand = np.arange(0, n_pts, max(1, n_pts // 400))[np.argsort(-contrast)]
        yield from (int(c) for c in cand[:12] if int(c) != seed_idx)

    for cand_idx in seed_candidates():
        if cancel_flag[0]:
            return
        cx_, cy_ = int(domain_gx[cand_idx]), int(domain_gy[cand_idx])
        u0, v0, _ = ncc_initial_guess(ref_f64, cur_image_raw, cx_, cy_,
                                      params.subset_radius, params.search_radius,
                                      guess_u, guess_v, **ncc_options)
        p0_guess = np.array([u0, v0, 0., 0., 0., 0.])
        sd0 = get_sd(cand_idx, cx_, cy_)
        if not sd0.valid:
            continue
        p0, cls0, conv0 = refine(cur_interp, sd0, p0_guess,
                                   params.max_iter, params.conv_tol,
                                   intensity_scale=intensity_scale)
        # The seed sets the initial guess for every other point in the domain,
        # so hold it to a stricter standard than ordinary points.
        if conv0 and cls0 < min(params.corr_cutoff, 0.5):
            commit(cand_idx, p0, cls0)
            seed_idx = cand_idx
            break
    else:
        return

    with lock:
        shared_state["done"] += 1

    heap = [(cls0, seed_idx, p0[:6].copy())]

    local_steps = 0
    report_interval = max(1, shared_state["total"] // 100)
    MAX_ATTEMPTS = 3

    def flush_progress(force=False):
        nonlocal local_steps
        if local_steps and (force or local_steps >= report_interval):
            with lock:
                shared_state["done"] += local_steps
                curr = shared_state["done"]
            _report(progress_cb, curr / shared_state["total"],
                    f"Analysing … {curr}/{shared_state['total']}")
            local_steps = 0

    # ---------------- reliability-guided propagation ----------------
    while heap and not cancel_flag[0]:
        _, pidx, p_par = heapq.heappop(heap)
        px, py = int(domain_gx[pidx]), int(domain_gy[pidx])

        for nx, ny in [(px + step, py), (px - step, py), (px, py + step), (px, py - step)]:
            nbidx = grid_map.get((nx, ny))
            if nbidx is None or solved[nbidx]:
                continue
            # A point that failed from one parent may still succeed from a
            # better one. Marking it done on first failure is what turns an
            # isolated bad subset into a wall the wavefront cannot cross.
            if attempts[nbidx] >= MAX_ATTEMPTS:
                continue
            attempts[nbidx] += 1

            ddx, ddy = float(nx - px), float(ny - py)
            u_i = p_par[0] + p_par[2] * ddx + p_par[3] * ddy
            v_i = p_par[1] + p_par[4] * ddx + p_par[5] * ddy
            p_i = np.array([u_i, v_i, p_par[2], p_par[3], p_par[4], p_par[5]])

            good, p_opt, cls_opt = try_point(nbidx, p_i, cutoff_disp)
            local_steps += 1

            if good:
                commit(nbidx, p_opt, cls_opt)
                heapq.heappush(heap, (cls_opt, nbidx, p_opt.copy()))

            flush_progress()

    # ---------------- optional second-pass hole recovery ----------------
    # Points still unsolved but bordering solved neighbours get one more chance,
    # seeded from their single most reliable neighbour. This recovers subsets
    # that were only ever attempted from a poor parent, and it repeats until no
    # further progress is made so recovered points can heal their own borders.
    recovery_mode = str(getattr(params, "hole_recovery", "neighbour")).lower()
    recovery_sweeps = (0 if recovery_mode == "off" else
                       max(1, int(getattr(params, "hole_recovery_passes", 3))))
    for _sweep in range(recovery_sweeps):
        if cancel_flag[0]:
            break
        pending = np.where(~solved)[0]
        if len(pending) == 0:
            break
        healed = 0
        for idx in pending:
            x, y = int(domain_gx[idx]), int(domain_gy[idx])
            best_nb, best_nb_cls = None, np.inf
            for nx, ny in [(x + step, y), (x - step, y), (x, y + step), (x, y - step)]:
                j = grid_map.get((nx, ny))
                if j is not None and solved[j] and best_cls[j] < best_nb_cls:
                    best_nb, best_nb_cls = j, best_cls[j]
            if best_nb is None:
                continue
            bx, by = int(domain_gx[best_nb]), int(domain_gy[best_nb])
            p_par = (result.u[by, bx], result.v[by, bx],
                     result.du_dx[by, bx], result.du_dy[by, bx],
                     result.dv_dx[by, bx], result.dv_dy[by, bx])
            ddx, ddy = float(x - bx), float(y - by)
            if recovery_mode == "ncc":
                u0, v0, _ = ncc_initial_guess(
                    ref_f64, cur_image_raw, x, y,
                    params.subset_radius, params.search_radius,
                    float(p_par[0]), float(p_par[1]), **ncc_options)
                p_i = np.array([u0, v0, p_par[2], p_par[3],
                                p_par[4], p_par[5]])
            else:
                p_i = np.array([
                    p_par[0] + p_par[2] * ddx + p_par[3] * ddy,
                    p_par[1] + p_par[4] * ddx + p_par[5] * ddy,
                    p_par[2], p_par[3], p_par[4], p_par[5]])
            good, p_opt, cls_opt = try_point(idx, p_i, cutoff_disp)
            local_steps += 1
            if good:
                commit(idx, p_opt, cls_opt)
                healed += 1
            flush_progress()
        if healed == 0:
            break

    flush_progress(force=True)


def _build_grid(roi_mask, radius, spacing):
    H, W = roi_mask.shape
    ys = np.arange(radius, H-radius, spacing, dtype=int)
    xs = np.arange(radius, W-radius, spacing, dtype=int)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    m = roi_mask[gy, gx]
    return gx[m], gy[m]


def _report(cb, frac, msg):
    if cb:
        try: cb(frac, msg)
        except Exception: pass
