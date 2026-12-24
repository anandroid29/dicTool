"""Optional Apple silicon backends. Only compiled once per process, outside the repo."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading

import numpy as np

ROOT = Path(__file__).resolve().parent / "native_mac"
ENABLED = (sys.platform == "darwin" and platform.machine() == "arm64"
           and not os.getenv("CUTCORR_DISABLE_MAC"))
_lock = threading.RLock()


def _build(source, flags):
    sdk = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True, timeout=10).strip()
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp) / "backend.dylib"
        subprocess.run(["xcrun", "--sdk", "macosx", "clang++", "-isysroot", sdk,
                        "-O3", "-std=c++17", "-ffp-contract=off", "-dynamiclib",
                        str(ROOT/source), *flags, "-o", str(out)], check=True, timeout=60)
        return ct.CDLL(str(out))


@lru_cache(maxsize=1)
def _affine_library():
    try:
        lib = _build("affine.cpp", [])
        lib.affine.argtypes = [ct.c_void_p]*9 + [ct.c_int]*4 + [ct.c_double]*4
        lib.interior.argtypes = [ct.c_void_p]*11 + [ct.c_int]*6 + [ct.c_double]*2
        return lib
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[CutCorr] Native IC-GN unavailable, using SciPy: {exc}")
        return None


def affine_library():
    if not ENABLED:
        return None
    with _lock:
        return _affine_library()


def affine(interp, subset, p, dx, dy, max_iter, tol, thresholds):
    lib = affine_library()
    if lib is None:
        return None
    c = interp.coefficients
    lower, is_lower = subset.L_fac
    n = dx.size
    if (not is_lower or lower.shape != (6,6) or subset.sd.shape != (n,6)
            or subset.f_norm.size != n or dy.size != n or p.size != 6
            or c.ndim != 2 or c.size >= 2**31 or c.shape != interp.shape
            or not c.flags.c_contiguous or c.dtype != np.float64):
        return None
    out = np.empty(7, float)
    arrays = [np.ascontiguousarray(a, np.float64) for a in
              (c, dx, dy, subset.f_norm, subset.sd, lower, p, out, thresholds)]
    ok = lib.affine(*(a.ctypes.data for a in arrays), c.shape[1], c.shape[0],
                    n, max_iter, subset.center_x, subset.center_y, subset.r_eff, tol)
    return out[:6], float(out[6]), bool(ok)


def interior_solver(ref, gx, gy, interp, mask, dest, dx, dy, params, scale):
    if not ENABLED or params.shape_order != 1 or mask is None or dest is None:
        return None
    from .icgn import OCCLUSION_FRACTION_LOW, OCCLUSION_FRACTION_HIGH, MAX_OCCLUDED_FRACTION, MAX_OCCLUDED_ASYMMETRY
    lib = affine_library()
    if lib is None:
        return None
    h,w = ref.shape
    images = (ref,gx,gy,interp.coefficients,mask,dest)
    if (ref.size >= 2**31 or any(a.shape != (h,w) or not a.flags.c_contiguous for a in images)
            or any(a.dtype != np.float64 for a in images[:4])
            or mask.dtype != bool or dest.dtype != bool or dx.size != dy.size
            or dx.size < 6 or dx.size > 1000000):
        return None
    offsets = [np.ascontiguousarray(a, float) for a in (dx,dy)]
    radius = max(1., float(np.hypot(*offsets).max()))
    limits = np.array([OCCLUSION_FRACTION_LOW*scale, OCCLUSION_FRACTION_HIGH*scale,
                       MAX_OCCLUDED_FRACTION, MAX_OCCLUDED_ASYMMETRY], float)
    # Retain every backing array for the lifetime of the domain.
    buffers = (*images, *offsets)
    ptrs = tuple(a.ctypes.data for a in buffers)
    out = np.empty(7)
    def solve(x,y,guess, _keep=buffers):
        p = np.array(guess[:6], dtype=float, copy=True, order="C")
        if p.size != 6:
            return None
        if lib.interior(*ptrs,p.ctypes.data,out.ctypes.data,limits.ctypes.data,
                        w,h,dx.size,params.max_iter,x,y,radius,params.conv_tol):
            return out[:6].copy(),float(out[6])
        return None
    return solve


@lru_cache(maxsize=1)
def _metal_library():
    try:
        lib = _build("plane.mm", ["-fobjc-arc", "-framework", "Foundation",
                                  "-framework", "Metal", "-Wno-deprecated-declarations"])
        if lib.start() == 0:
            lib.fit.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3
            return lib
    except (OSError, subprocess.SubprocessError, AttributeError) as exc:
        print(f"[CutCorr] Metal unavailable: {exc}")
    return None


_choices = {}


def fit_lattice(u, v, labels, radius, cpu):
    """Calibrate once per workload class, including packing and synchronisation."""
    import time
    if (not ENABLED or getattr(sys, "frozen", False) or os.getenv("CUTCORR_CPU_ONLY") or u.size < 8192
            or u.size >= 2**31 or not 1 <= radius <= 12
            or u.dtype != np.float32 or v.dtype != np.float32):
        return cpu()
    key = (u.size.bit_length(), radius, int(labels.max()).bit_length())
    with _lock:
        lib = _metal_library()
        choice = _choices.get(key)
    if lib is None or choice is False:
        return cpu()
    start = time.perf_counter()
    values = np.ascontiguousarray(np.stack((u, v), axis=-1))
    tags = np.ascontiguousarray(labels, dtype=np.int32)
    out = np.empty((*u.shape, 4), np.float32)
    if lib.fit(values.ctypes.data, tags.ctypes.data, out.ctypes.data,
               u.shape[1], u.shape[0], radius):
        with _lock:
            _choices[key] = False
        return cpu()
    fitted = [out[..., i].astype(float) for i in range(4)]
    if choice:
        return fitted
    elapsed = time.perf_counter() - start
    start = time.perf_counter()
    reference = cpu()
    faster = elapsed < 0.9 * (time.perf_counter() - start)
    accepted = faster and all(
        np.allclose(a, b, equal_nan=True, rtol=2e-5, atol=1e-9)
        for a, b in zip(fitted, reference))
    with _lock:
        _choices[key] = accepted and _choices.get(key, True)
    print("[CutCorr] Spatial fit selected", "Metal" if _choices[key] else "CPU", key)
    return reference
