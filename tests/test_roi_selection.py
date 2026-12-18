from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from strainx.core import analysis as core
from strainx.core.analysis import DICAnalysis, DynamicROI, _load_image, _load_lab
from strainx.core.parametric import write_sweep_source
from strainx.core.rg_dic import DICParams, run_rg_dic
from strainx.ui.pages.dynamic_roi_page import DynamicROIPage


@pytest.mark.parametrize("opencv", [True, False])
def test_preserves_all_16_bit_levels(tmp_path, monkeypatch, opencv):
    path = str(tmp_path / "ramp.png")
    image = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    assert cv2.imwrite(path, image)
    monkeypatch.setattr(core, "_HAVE_CV2", opencv)
    np.testing.assert_array_equal(_load_image(path), image.astype("f4") / 65535)


@pytest.mark.parametrize("method", ["Contrast", "Edge Detection", "Hybrid"])
def test_flat_frame_and_manual_include(method):
    image = np.full((48, 64), 0.4, dtype="f4")
    include = np.zeros_like(image, bool)
    include[4, 5] = True
    roi = DynamicROI(method, include_mask=include)
    roi.calibrate(image)
    assert not roi.mask(image).any()
    np.testing.assert_array_equal(roi.mask(image, reference_frame=True), include)


def test_bright_one_lsb_speckle_contrast():
    checker = np.indices((40, 40)).sum(axis=0) % 2
    image = ((65000 + checker) / 65535).astype(np.float32)
    metric = core._local_contrast(image)
    expected = np.std(image[16:25, 16:25], dtype=np.float64)
    assert metric[20, 20] == pytest.approx(expected, rel=1e-4)


def test_side_and_low_contrast():
    image = np.zeros((80, 100), dtype="f4")
    image[:, 50:] = 1
    roi = DynamicROI("Edge Detection", threshold=.2, selection={"side_seed": [12, 40]})
    roi.calibrate(image)
    left = roi.mask(image)
    assert left[40, 12] and not left[40, 75]
    roi.selection["side_seed"] = [75, 40]
    right = roi.mask(image)
    assert right[40, 75] and not right[40, 12]
    roi = DynamicROI("Contrast", threshold=.3, selection={"low_contrast": True},
                     fill_holes=False)
    noise = np.random.default_rng(8).random(image.shape, dtype="f4")
    noise[:, :50] = 0
    roi.calibrate(noise)
    mask = roi.mask(noise)
    assert mask[40, 15] and not mask[40, 75]


def test_cpu_seeds_disconnected_components(monkeypatch):
    from scipy.ndimage import gaussian_filter
    monkeypatch.setattr("os.cpu_count", lambda: 1)
    ref = gaussian_filter(np.random.default_rng(38).random((96, 152)), .7)
    roi = np.zeros(ref.shape, bool)
    roi[18:74, 12:54] = roi[18:74, 96:138] = True
    p = DICParams(subset_radius=6, subset_spacing=7, search_radius=4)
    result = run_rg_dic(ref, np.roll(ref, 1, axis=1), roi, p, seed_xy=(30, 40))
    assert result.analyzed[:, :70].sum() == result.analyzed[:, 70:].sum() == 48
    np.testing.assert_allclose(result.u[result.analyzed], 1, atol=.02)


def test_colour_picker_solver_and_saved_session(tmp_path, monkeypatch):
    import h5py
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "settings.json"))
    app = QApplication.instance() or QApplication([])
    bgr = np.zeros((48, 64, 3), np.uint8)
    bgr[:, :32, 2] = 220
    bgr[:, 32:, 1] = 180
    path = str(tmp_path / "colour.png")
    assert cv2.imwrite(path, bgr)
    a = DICAnalysis()
    a.set_reference(path)
    a.add_deformed(path)
    static = np.ones(bgr.shape[:2], bool)
    a.set_roi_mask(static)
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.on_enter()
    from unittest.mock import patch
    with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("Dynamic mask 1", True)):
        page._add_layer()
    page._whole()
    page._method.setCurrentText("Colour")
    page._pick_layer.click()
    canvas = page._canvas
    click = QPoint(round(canvas._pan_x + 12.5 * canvas._zoom),
                   round(canvas._pan_y + 16.5 * canvas._zoom))
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=click)
    lab = _load_lab(path)
    np.testing.assert_allclose(a.fixed_layers[0]["config"]["lab"], lab[16, 12])
    zero = np.zeros(static.shape)
    for mode in ("Keep", "Reject"):
        page._options["invert"].setChecked(mode == "Reject")
        page._refresh()
        roi = a._live_masks()
        mask = a._apply_pair_roi(roi, 1, a.reference_image, static, zero, zero)
        expect = np.indices(static.shape)[1] < 32
        if mode == "Reject":
            expect = ~expect
        np.testing.assert_array_equal(mask, expect)
        np.testing.assert_array_equal(a.reference_analysis_mask(), expect)
    with h5py.File(write_sweep_source(a, tmp_path / "sweep.h5"), "r") as handle:
        np.testing.assert_array_equal(handle["fixed_dynamic_roi"][:], expect)
    saved = str(tmp_path / "session.h5")
    a.export_hdf5(saved)
    loaded = DICAnalysis()
    try:
        loaded.load_hdf5(saved)
        assert loaded.dynamic_selection == a.dynamic_selection
        np.testing.assert_array_equal(loaded.reference_analysis_mask(), expect)
    finally:
        loaded._release_loaded_hdf5()
        page.close()


def test_hysteresis_sequence_matches_reference_after_backward_seek(tmp_path, monkeypatch):
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "settings.json"))
    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(18)
    ref = rng.random((60, 80), dtype="f4")
    frames = [ref * gain for gain in (1, .6, .58, .7, .4, .62)]
    a = DICAnalysis()
    a.params = DICParams(dynamic_roi="Contrast", dynamic_roi_threshold=.5,
                         dynamic_roi_hysteresis=True, dynamic_roi_fill_holes=False)
    a._ref_image = ref
    a.def_paths = list(map(str, range(5)))
    a.frame_image = frames.__getitem__
    a.set_roi_mask(np.ones(ref.shape, bool))
    sequence = a._live_masks()
    expected = [sequence.mask(i, frame) for i, frame in enumerate(frames)]
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.on_enter()
    assert page._options["hysteresis"].isChecked()
    from strainx.core.roi_timeline import generate
    reviewed = generate(a, "Independent", .3, lambda n: None, lambda: False)
    for i in (5, 2, 3, 0, 4):
        np.testing.assert_array_equal(reviewed.mask(i), expected[i])
    page.close()
