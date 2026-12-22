import ctypes
import numpy as np
import pytest

from strainx.core import mac_backend as mac
from strainx.core.rg_dic import DICParams, run_rg_dic
from strainx.core.strain import compute_velocity_strains


@pytest.mark.parametrize("offset", [0, 3, 6])
def test_sparse_fit_preserves_cuts_and_edge_offsets(offset):
    rng = np.random.default_rng(128)
    valid = np.zeros((93, 119), bool)
    valid[1::3, 2::3] = True
    valid[:, 52:61] = False
    valid[5:16, 2:12] = False
    u, v = rng.normal(size=(2, *valid.shape))
    compact = compute_velocity_strains(u, v, valid, 10, 3, edge_offset=offset,
                                       gradients_only=True)
    assert len(compact) == 4
    from strainx.core.strain import connected_support_labels, _fit_planes, _offset_windows, _refine_boundary
    labels, count = connected_support_labels(valid, 3)
    dense = _fit_planes(u, v, valid, labels, count, 10, False)
    _offset_windows(dense, valid, labels, 10, 3, offset)
    _refine_boundary(dense, u, v, valid, 10, 3, offset)
    for field, reference in zip(compact.values(), dense):
        np.testing.assert_allclose(field, reference, atol=1e-12)


def test_metal_rejects_wrong_results_and_remembers(monkeypatch):
    class Invalid:
        calls = 0

        def fit(self, values, tags, out, width, height, radius):
            self.calls += 1
            ctypes.memset(out, 0, width * height * 16)
            return 0

    lib = Invalid()
    monkeypatch.setattr(mac, "ENABLED", True)
    monkeypatch.setattr(mac, "_choices", {})
    monkeypatch.setattr(mac, "_metal_library", lambda: lib)
    monkeypatch.delenv("CUTCORR_CPU_ONLY", raising=False)
    u = np.ones((100, 100), dtype=np.float32)
    for _ in range(2):
        assert mac.fit_lattice(u, u, u, 3, lambda: [u]*4)[0] is u
    assert lib.calls == 1


def test_mac_affine_matches_reference(monkeypatch):
    if mac.affine_library() is None:
        pytest.skip("Apple silicon compiler unavailable")
    from scipy.ndimage import gaussian_filter, shift
    ref = gaussian_filter(np.random.default_rng(70).uniform(30, 210, (80, 90)), 1.)
    cur = shift(ref, (0.22, -0.36), mode="mirror", order=5)
    mask = np.ones_like(ref, bool)
    mask[25:49, 45:51] = False
    params = DICParams(subset_radius=7, subset_spacing=5, search_radius=5)

    def solve():
        return run_rg_dic(ref, cur, mask, params, destination_mask=mask, minimum_support=.5)

    fast = solve()
    monkeypatch.setattr(mac, "ENABLED", False)
    reference = solve()
    assert fast.analyzed.sum() > 50
    np.testing.assert_array_equal(fast.analyzed, reference.analyzed)
    for field in ("u", "v", "corr"):
        np.testing.assert_allclose(getattr(fast, field), getattr(reference, field), atol=1e-10)


@pytest.mark.parametrize("auto,order,available,expected", [
    (True, 1, True, True), (True, 1, False, False),
    (True, 2, True, False), (False, 1, True, False)])
def test_auto_cuda_selection(monkeypatch, auto, order, available, expected):
    from types import SimpleNamespace
    from strainx.core import cuda_native
    from strainx.ui.pages.analysis_page import AnalysisPage
    calls = []
    monkeypatch.setattr(cuda_native, "native_cuda_available", lambda: available)
    analysis = SimpleNamespace(params=DICParams(shape_order=order),
                               run=lambda **kw: calls.append(kw["use_gpu"]))
    page = SimpleNamespace(_wizard=SimpleNamespace())
    AnalysisPage._run_analysis(page, analysis, None, auto)
    assert calls == [expected]
