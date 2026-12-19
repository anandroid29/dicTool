import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from strainx.core.cuda_native import (
    NativeCudaSolver, native_cuda_available, native_cuda_diagnostic,
    native_plane_fit,
)
from strainx.core.rg_dic import DICParams


pytestmark = pytest.mark.skipif(
    not native_cuda_available(), reason=native_cuda_diagnostic())


def test_native_plane_fit_is_exact_for_an_affine_velocity_field():
    yy, xx = np.mgrid[:96, :112]
    vx = 1.2 + 0.03 * xx - 0.02 * yy
    vy = -0.4 + 0.01 * xx + 0.04 * yy
    mask = np.ones(vx.shape, dtype=bool)

    fitted = native_plane_fit(vx, vy, mask, 7)
    core = np.s_[8:-8, 8:-8]
    for actual, expected in zip(fitted, (0.03, -0.02, 0.01, 0.04)):
        np.testing.assert_allclose(actual[core], expected, rtol=0, atol=2e-12)


def test_native_solver_translation_warm_start_and_reference_promotion():
    from scipy.ndimage import gaussian_filter, shift

    rng = np.random.default_rng(8)
    ref = gaussian_filter(rng.random((96, 104)), 1.0)
    cur = shift(ref, shift=(1.0, 2.0), order=3, mode="mirror")
    params = DICParams(
        subset_radius=7, subset_spacing=8, search_radius=4,
        max_iter=20, corr_cutoff=0.5, rescue_radius=2)
    solver = NativeCudaSolver(params)
    try:
        solver.precompute_reference(ref, np.ones(ref.shape, dtype=bool))
        seed = int(np.argmin(
            (solver.gx_flat - 52) ** 2 + (solver.gy_flat - 48) ** 2))
        fields = solver.solve_frame(
            cur, seed_idx=seed, seed_guess=(0.0, 0.0), warm_start=False)
        u, v = fields[:2]
        valid = np.isfinite(u) & np.isfinite(v)
        assert valid.sum() >= 70
        assert np.median(u[valid]) == pytest.approx(2.0, abs=0.05)
        assert np.median(v[valid]) == pytest.approx(1.0, abs=0.05)

        solver.update_reference_image(cur)
        next_frame = shift(cur, shift=(-1.0, 1.0), order=3, mode="mirror")
        next_fields = solver.solve_frame(next_frame, warm_start=True)
        valid = np.isfinite(next_fields[0]) & np.isfinite(next_fields[1])
        assert valid.sum() >= 70
        assert np.median(next_fields[0][valid]) == pytest.approx(1.0, abs=0.05)
        assert np.median(next_fields[1][valid]) == pytest.approx(-1.0, abs=0.05)
    finally:
        solver.close()


def test_native_solver_recovers_affine_displacement_gradients():
    from scipy.ndimage import affine_transform, gaussian_filter

    rng = np.random.default_rng(2)
    ref = gaussian_filter(rng.random((144, 144)), 1.0)
    transform_xy = np.array([[1.01, 0.004], [-0.003, 0.992]])
    translation_xy = np.array([1.5, -0.8])
    inverse = np.linalg.inv(transform_xy)
    cur = affine_transform(
        ref, inverse[::-1, ::-1],
        offset=(-inverse @ translation_xy)[::-1], order=3, mode="mirror")
    params = DICParams(
        subset_radius=11, subset_spacing=8, search_radius=5,
        max_iter=30, corr_cutoff=0.5, rescue_radius=2)
    solver = NativeCudaSolver(params)
    try:
        solver.precompute_reference(ref, np.ones(ref.shape, dtype=bool))
        seed = len(solver.gx_flat) // 2
        fields = solver.solve_frame(
            cur, seed_idx=seed, seed_guess=(2.0, -1.0))
        valid = np.logical_and.reduce([np.isfinite(field) for field in fields[:6]])
        valid[:24] = False; valid[-24:] = False
        valid[:, :24] = False; valid[:, -24:] = False
        expected = (0.01, 0.004, -0.003, -0.008)
        for actual, truth in zip(fields[2:6], expected):
            assert np.median(actual[valid]) == pytest.approx(truth, abs=5e-4)
    finally:
        solver.close()


def test_reviewed_cuda_keeps_allocations_and_resets_after_dropout(monkeypatch):
    from strainx.core.rg_dic import DICParams, ReviewedCudaSequence, run_rg_dic
    params = DICParams(subset_radius=7, subset_spacing=5, search_radius=4,
                       hole_recovery="off", mask_subsets_to_roi=False)
    sequence = ReviewedCudaSequence(params)
    try:
        if not sequence.native:
            pytest.skip("Requires native reviewed masks")
        solver = sequence.solver
        starts, allocations = [], []
        solve, prepare = solver.solve_frame, solver.precompute_reference
        def record_start(*args, **kwargs):
            starts.append(kwargs["warm_start"])
            return solve(*args, **kwargs)
        def record_setup(*args):
            allocations.append(1)
            return prepare(*args)
        monkeypatch.setattr(solver, "solve_frame", record_start)
        monkeypatch.setattr(solver, "precompute_reference", record_setup)
        image = np.random.default_rng(7).random((80, 96))
        full = np.ones(image.shape, bool)
        left = np.indices(image.shape)[1] < 48
        right = ~left
        empty = np.zeros_like(full)
        prev = image
        for src, dst in [(full, full), (left, full), (right, full),
                         (full, empty), (empty, full), (full, full)]:
            cur = np.roll(prev, 1, axis=1)
            r = run_rg_dic(prev, cur, src, params, destination_mask=dst,
                           use_cuda=True, cuda_sequence=sequence)
            assert not (r.analyzed & ~src).any()
            if src.any() and dst.any():
                assert r.analyzed.any()
                np.testing.assert_allclose(r.u[r.analyzed], 1., atol=.06)
            else:
                assert not r.analyzed.any()
            prev = cur
        assert starts == [False, True, False, False]
        assert allocations == [1]
    finally:
        sequence.close()


def test_reviewed_cuda_destination_hole_and_strict_support():
    from strainx.core.rg_dic import DICParams, ReviewedCudaSequence, run_rg_dic
    params = DICParams(subset_radius=7, subset_spacing=5, search_radius=4)
    seq = ReviewedCudaSequence(params)
    try:
        if not seq.native:
            pytest.skip("Requires native reviewed masks")
        image = np.random.default_rng(123).random((80, 96))
        src = np.ones(image.shape, bool)
        dst = src.copy()
        dst[:, 46:] = False
        for support in (.3, 1.):
            seq.reset()
            r = run_rg_dic(image, np.where(dst, np.roll(image, 1, 1), 1.), src,
                           params, destination_mask=dst, minimum_support=support,
                           use_cuda=True, cuda_sequence=seq)
            assert r.analyzed[:, 32].any()
            assert bool(r.analyzed[:, 42].any()) == (support < 1)
            assert not r.analyzed[:, 45:].any()
            np.testing.assert_allclose(r.u[r.analyzed], 1., atol=.06)
    finally:
        seq.close()


def test_reviewed_cuda_tracks_subpixel_motion_at_moving_boundaries():
    from scipy.ndimage import binary_erosion, gaussian_filter, shift
    from strainx.core.rg_dic import ReviewedCudaSequence, run_rg_dic

    params = DICParams(subset_radius=10, subset_spacing=3, search_radius=5)
    ref = gaussian_filter(np.random.default_rng(123).random((192, 224)), 1)
    y, x = np.indices(ref.shape)

    def mask(t):
        d2 = (x - 110 - t * 1.35)**2 + (y - 96 + t * .65)**2
        return (d2 < 82**2) & (d2 > 20**2)

    seq = ReviewedCudaSequence(params)
    try:
        if not seq.native:
            pytest.skip("Requires native reviewed masks")
        prev = ref
        for t in range(3):
            cur = shift(ref, (-.65 * (t + 1), 1.35 * (t + 1)), order=3)
            src, dst = mask(t), mask(t + 1)
            result = run_rg_dic(
                np.where(src, prev, 0.), np.where(dst, cur, 1.), src, params,
                destination_mask=dst, minimum_support=.3, use_cuda=True,
                cuda_sequence=seq)
            edge = result.analyzed & ~binary_erosion(src, iterations=10)
            error = np.hypot(result.u - 1.35, result.v + .65)
            assert edge.sum() > 550
            assert np.percentile(error[edge], 95) < .06
            assert np.percentile(error[result.analyzed], 95) < .04
            prev = cur
    finally:
        seq.close()
