import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from strainx.core.analysis import DICAnalysis
from strainx.core.rg_dic import DICParams, run_rg_dic
from strainx.core.roi_timeline import MaskTimeline, generate, subset_scores


def scene():
    from scipy.ndimage import gaussian_filter
    image = gaussian_filter(np.random.default_rng(42).random((80, 91)), .7)
    source = np.indices(image.shape)[1] <= 42
    destination = np.roll(source, 1, axis=1)
    destination[:, 0] = False
    p = DICParams(subset_radius=7, subset_spacing=5, search_radius=4)
    return image, source, destination, p


@pytest.mark.parametrize("gpu", [False, True])
def test_static_roi_support_at_corner_edge_and_interior(gpu):
    if gpu:
        from strainx.core.cuda_native import native_cuda_available
        if not native_cuda_available():
            pytest.skip("CUDA unavailable")
    image, roi, _, params = scene()
    roi[44:] = False
    coverage, _ = subset_scores(image, roi, params.subset_radius)
    assert .3 < coverage[42, 42] < .5 < coverage[27, 42] < 1
    for threshold in (.3, .5, 1.):
        params.minimum_support = threshold
        result = run_rg_dic(image, image, roi, params, use_cuda=gpu)
        assert result.analyzed[27, 27]
        assert bool(result.analyzed[27, 42]) == (threshold <= .5)
        assert bool(result.analyzed[42, 42]) == (threshold == .3)
        assert not result.analyzed[coverage < threshold - 1e-6].any()


def test_boundary_and_background_invariance():
    image, src, dst, params = scene()
    def solve(bg, support=.30):
        return run_rg_dic(np.where(src, image, bg), np.where(dst, np.roll(image, 1, 1), 1-bg),
                          src, params, destination_mask=dst, minimum_support=support)
    a, b = solve(0), solve(1)
    np.testing.assert_equal(a.u, b.u)
    assert a.analyzed[:, 42].any()
    np.testing.assert_allclose(a.u[a.analyzed], 1., atol=.05)
    strict = solve(0, 1.)
    assert not strict.analyzed[:, 42].any()
    assert strict.analyzed.any()
    empty = run_rg_dic(image, image, src, params, destination_mask=~np.ones_like(src))
    assert not empty.analyzed.any()
    coverage, quality = subset_scores(image, src, 7)
    assert .5 < coverage[30, 42] < .6 and quality[30, 42] > 0


def test_review_round_trip(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.pages.roi_review import Review, build_masks
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    image, src, dst, params = scene()
    path = str(tmp_path / "frame.png")
    assert cv2.imwrite(path, np.uint8(image*255))
    a = DICAnalysis()
    a.set_reference(path)
    a.add_deformed(path)
    a.set_roi_mask(np.ones_like(src))
    a.params = params
    params.dynamic_roi = "Contrast"
    a.dynamic_frame_overrides = {0: dict(replace=True, include=src),
                                 1: dict(replace=True, include=dst)}
    assert generate(a, "Independent", .3, print, lambda: True) is None
    for mode in ("Independent", "Smart"):
        masks = build_masks(None, a, mode, .3)
        np.testing.assert_equal(masks.mask(1), dst)
        np.testing.assert_equal(masks.mask(0), src)
    review = Review(None, a, masks, 0)
    for view in range(review.view.count()):
        review.view.setCurrentIndex(view)
        review.step()
    review.test_pair()
    assert "accepted" in review.legend.text()
    review.close()
    a.approved_masks = masks
    from strainx import CPU_ONLY
    from strainx.core.cuda_native import native_cuda_available
    gpu = not CPU_ONLY and native_cuda_available()
    a.run(use_gpu=gpu, postprocess=False)
    if gpu:
        from strainx.core.cuda_native import NativeCudaSolver
        native = NativeCudaSolver(params)
        try:
            assert a.last_backend == ("gpu" if native.supports_reviewed_masks else "hybrid")
        finally:
            native.close()
    else:
        assert a.last_backend == "cpu"
    assert np.asarray(a.results[0].valid).any()
    file = str(tmp_path / "result.h5")
    a.export_hdf5(file)
    import subprocess
    import sys
    from pathlib import Path
    labels = tmp_path / "labels"
    labels.mkdir()
    assert cv2.imwrite(str(labels / "frame_000001.png"), np.uint8(dst)*255)
    script = Path(__file__).parents[1] / "scripts" / "benchmark_roi_masks.py"
    report = subprocess.check_output([sys.executable, str(script), file, str(labels)], text=True)
    assert "1,1.0,1.0,1.0,1.0,1.0,1.0" in report
    loaded = DICAnalysis()
    loaded.load_hdf5(file)
    np.testing.assert_equal(loaded.approved_masks.mask(1), dst)
    loaded._release_loaded_hdf5()
    a.set_roi_mask(src)
    assert a.approved_masks is None

def test_editor_approval_and_undo(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    from strainx.ui.pages.roi_review import Review
    from strainx.core.parametric import write_sweep_source
    import h5py

    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    image, src, dst, params = scene()
    path = str(tmp_path / "frame.png")
    assert cv2.imwrite(path, np.uint8(image*255))
    a = DICAnalysis()
    a.set_reference(path)
    a.add_deformed(path)
    a.set_roi_mask(np.ones_like(src))
    a.params = params
    params.dynamic_roi = "Manual"
    advanced = []
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None,
                                         go_params=lambda: advanced.append(1)))
    page.on_enter()
    page._start_cut()
    page._canvas.set_roi_mask(~src)
    page._on_canvas_roi(~src)
    page._frame_slider.setValue(1)
    page._undo()
    assert a.dynamic_exclude_mask is None
    page._undo(True)
    np.testing.assert_equal(a.dynamic_exclude_mask, ~src)
    monkeypatch.setattr(Review, "exec", lambda self: 1)
    page._on_continue()
    assert advanced
    page.on_leave()
    np.testing.assert_equal(a.approved_masks.mask(1), src)
    with h5py.File(write_sweep_source(a, tmp_path / "sweep.h5"), "r") as handle:
        masks = MaskTimeline.load(handle, a.roi_mask)
        np.testing.assert_equal(masks.mask(0), src)
    page.on_enter()
    page._remove_layer()
    assert a.approved_masks is None
    page.close()


def test_interpolation_and_sample_segmentation():
    from strainx.core.roi_timeline import between_keys, segment_samples
    image, src, dst, params = scene()
    square = np.zeros_like(src)
    square[20:30, 20:30] = True
    entries = {1: dict(include=square), 5: dict(include=np.roll(square, 24, axis=1))}
    np.testing.assert_equal(between_keys(entries, 3)["include"], np.roll(square, 12, axis=1))
    sample = segment_samples(src.astype(float), np.ones_like(src), square,
                             np.roll(square, 40, axis=1))
    np.testing.assert_equal(sample, src)


def test_fixed_layers_priority_persistence_and_refresh(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication, QInputDialog
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    image, src, _, params = scene()
    path = str(tmp_path / "sample.png")
    assert cv2.imwrite(path, np.uint8(image * 255))
    a = DICAnalysis()
    a.set_reference(path)
    a.add_deformed(path)
    a.set_full_roi()
    a.params = params
    a.params.dynamic_roi = "Layers"
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.on_enter()
    from unittest.mock import patch
    with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("Dynamic mask 1", True)):
        page._add_layer()
    page._whole()
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Tool", True))
    page._add_layer()
    page._canvas.set_roi_mask(src)
    page._on_canvas_roi(src)
    page._done_btn.click()
    page._operation.setCurrentText("Exclude")
    page._refresh()
    assert not a.reference_analysis_mask()[src].any()
    from PyQt6.QtCore import Qt
    page._stack.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert a.reference_analysis_mask().all()
    page._stack.item(1).setCheckState(Qt.CheckState.Checked)
    up = page._layer_buttons.itemAt(2).widget()
    down = page._layer_buttons.itemAt(3).widget()
    assert up.text() == "↑" and up.accessibleName() == "Move mask up"
    assert down.text() == "↓" and down.accessibleName() == "Move mask down"
    assert not up.isEnabled() and down.isEnabled()
    down.click()
    assert a.reference_analysis_mask().all()
    assert up.isEnabled() and not down.isEnabled()
    up.click()
    np.testing.assert_equal(a.reference_analysis_mask(), ~src)
    page.on_leave()
    session = str(tmp_path / "layers.h5")
    a.export_hdf5(session)
    loaded = DICAnalysis()
    loaded.load_hdf5(session)
    assert [layer["name"] for layer in loaded.fixed_layers] == ["Dynamic mask 1", "Tool"]
    np.testing.assert_equal(loaded.reference_analysis_mask(), ~src)
    loaded._release_loaded_hdf5()
    page.close()


def test_background_preview_latest_frame_wins(monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtTest import QTest
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    from strainx.core.analysis import DynamicROI
    app = QApplication.instance() or QApplication([])
    frames = [np.random.default_rng(i).random((280, 300)).astype("f") for i in range(3)]
    frames[-1].fill(.5)
    a = DICAnalysis()
    a._ref_image = frames[0]
    a.def_paths = ["first", "second"]
    a.frame_image = frames.__getitem__
    a.params = DICParams(dynamic_roi="Contrast")
    a.set_full_roi()
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.on_enter()
    page._frame_slider.setValue(1)
    page._frame_slider.setValue(2)
    for _ in range(100):
        if page._layer_job is None:
            break
        QTest.qWait(20)
    assert page._engine.frame == 2
    assert not page._decision_overlay.any()
    def forbidden(*args, **kwargs):
        raise AssertionError("Drawing should reuse the detected material.")
    monkeypatch.setattr(DynamicROI, "mask", forbidden)
    from PyQt6.QtWidgets import QInputDialog
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Drawing", True))
    page._add_layer()
    page._whole()
    for _ in range(100):
        if page._layer_job is None:
            break
        QTest.qWait(20)
    assert (page._decision_overlay == 4).all()
    page.on_leave()
    page.close()


def test_edit_reselected_mask_with_mouse(tmp_path, monkeypatch):
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtTest import QTest
    from types import SimpleNamespace
    from strainx.ui.image_canvas import ROITool
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage

    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    image, _, _, params = scene()
    a = DICAnalysis()
    a._ref_image = image
    a.set_full_roi()
    a.params = params
    params.dynamic_roi = "Manual"
    original = np.zeros(image.shape, bool)
    original[10:30, 10:30] = True
    original[12:15, 12:15] = False
    original[60:70, 50:60] = True
    a.dynamic_exclude_mask = original.copy()
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.resize(1200, 750)
    page.on_enter()
    page.show()
    app.processEvents()
    canvas = page._canvas
    canvas.fit_image()
    page._stack.setCurrentRow(1)
    assert page._channel == "exclude"
    page._edit_boundary_btn.click()
    assert canvas._tool == ROITool.EDIT_MASK

    def point(x, y):
        return QPoint(round(canvas._pan_x+x*canvas._zoom), round(canvas._pan_y+y*canvas._zoom))

    def drag(start, end):
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=point(*start))
        QTest.mouseMove(canvas, point(*end))
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=point(*end))

    drag((20, 20), (40, 20))
    expected = original.copy()
    expected[10:30, 10:30] = False
    expected[10:30, 30:50] = original[10:30, 10:30]
    np.testing.assert_equal(a.dynamic_exclude_mask, expected)
    drag((50, 30), (60, 40))
    assert a.dynamic_exclude_mask[39, 59] and a.dynamic_exclude_mask[65, 55]
    page._undo()
    np.testing.assert_equal(a.dynamic_exclude_mask, expected)
    page._stack.setCurrentRow(2)
    page._stack.setCurrentRow(1)
    drag((40, 20), (20, 20))
    np.testing.assert_equal(a.dynamic_exclude_mask, original)
    page.close()


def test_independent_layer_properties_and_review(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path/"prefs.json"))
    app = QApplication.instance() or QApplication([])
    image = np.tile(np.arange(100, dtype=np.uint8)*2, (80,1))
    path = str(tmp_path/"gradient.png")
    assert cv2.imwrite(path, image)
    a = DICAnalysis()
    a.set_reference(path)
    a.add_deformed(path)
    a.set_full_roi()
    a.params.dynamic_roi = "Layers"
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda:None))
    page.on_enter()
    from unittest.mock import patch
    with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("Dynamic mask 1", True)):
        page._add_layer()
    assert page._stack.count() == 2
    assert a.reference_analysis_mask().all()
    assert page._operation.findText("Replace") == -1
    page._stack.setCurrentRow(1)
    page._whole()
    page._method.setCurrentText("Intensity")
    page._level.setValue(20)
    assert page._operation.currentText() == "Intersect"
    page._done_btn.click()
    page._duplicate()
    assert page._view.currentText() == "This mask"
    page._view.setCurrentIndex(0)
    page._level.setValue(60)
    page._operation.setCurrentText("Exclude")
    page._refresh()
    QTest.qWait(150)
    expected = (image >= 51) & (image < 153)
    np.testing.assert_equal(page._decision_overlay == 2, expected)
    page._stack.setCurrentRow(2)
    assert page._level.value() == 20
    page._view.setCurrentIndex(1)
    QTest.qWait(120)
    np.testing.assert_equal(page._decision_overlay == 4, image >= 51)
    timeline = generate(a,"Independent",.3,lambda n:None,lambda:False)
    np.testing.assert_equal(timeline.mask(1),expected)
    a.approved_masks = timeline
    file = str(tmp_path/"dynamic.h5")
    a.export_hdf5(file)
    b = DICAnalysis()
    b.load_hdf5(file)
    assert [m["config"]["threshold"] for m in b.fixed_layers] == [20,60]
    np.testing.assert_equal(b.approved_masks.mask(0),expected)
    b._release_loaded_hdf5()
    page.close()


def test_remove_area_manual_click_drag_restore(tmp_path, monkeypatch):
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtTest import QTest
    from types import SimpleNamespace
    from strainx.ui.image_canvas import ROITool
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path/"prefs.json"))
    app = QApplication.instance() or QApplication([])
    image, _, _, params = scene()
    a = DICAnalysis()
    a._ref_image = image
    a.set_full_roi()
    a.params = params
    params.dynamic_roi = "Manual"
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda:None))
    page.resize(1300, 780)
    page.on_enter()
    page.show()
    app.processEvents()
    page._remove_area.click()
    canvas = page._canvas
    canvas.fit_image()
    def at(x):
        return QPoint(round(canvas._pan_x+x*canvas._zoom), round(canvas._pan_y+35*canvas._zoom))
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(canvas, left, pos=at(20))
    QTest.mouseMove(canvas, at(60))
    QTest.mouseRelease(canvas, left, pos=at(60))
    assert not a.reference_analysis_mask()[35, 20:61].any()
    assert a.reference_analysis_mask()[5, 5]
    page._tool_buttons[ROITool.ERASE].click()
    QTest.mouseClick(canvas, left, pos=at(40))
    assert a.reference_analysis_mask()[35, 40]
    page._undo()
    assert not a.reference_analysis_mask()[35, 40]
    assert not generate(a, "Independent", .3, lambda i:None, lambda:False).mask(0)[35, 40]
    page._stack.setCurrentRow(0)
    page._remove_area.click()
    QTest.mouseClick(canvas, left, pos=at(75))
    assert not a.reference_analysis_mask()[35, 75]
    page.close()


def test_legacy_import_is_editable_and_does_not_recreate_detector(tmp_path, monkeypatch):
    import h5py
    from types import SimpleNamespace
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    image, src, _, _ = scene()
    a = DICAnalysis()
    a._ref_image = image
    static = np.ones_like(src)
    approved = MaskTimeline(src.shape)
    approved.append(src, static)
    with h5py.File(tmp_path / "old.h5", "w") as saved:
        saved.attrs.update(dynamic_roi="Hybrid", dynamic_roi_threshold=.43,
                           dynamic_roi_selection='{"closing_radius": 3}')
        saved.create_dataset("roi_mask", data=static)
        approved.save(saved)
        a.restore_roi_setup(saved)
    frozen = a.approved_masks
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    for _ in range(2):
        page.on_enter()
        assert page._stack.count() == 2
        assert page._method.currentText() == "Hybrid"
        assert page._level.value() == 43
        assert page._options["closing"].value() == 3
        assert a.approved_masks is frozen
        np.testing.assert_equal(a.reference_analysis_mask(), src)
        page.on_leave()
    page.on_enter()
    page._stack.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert a.approved_masks is None
    assert not a.reference_analysis_mask().any()
    assert not generate(a, "Independent", .3, lambda n: None, lambda: False).mask(0).any()
    page.on_leave()
    page.close()


def test_old_preference_does_not_inject_detector_into_new_project(tmp_path, monkeypatch):
    prefs = tmp_path / "prefs.json"
    prefs.write_text('{"schema_version":2,"dynamic_roi":"Hybrid"}')
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(prefs))
    a = DICAnalysis()
    a._ref_image = scene()[0]
    a.set_full_roi()
    assert a.params.dynamic_roi == "Layers"
    assert not a._live_masks().layers
    assert a.reference_analysis_mask().all()


def test_full_roi_and_selected_exclusion(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    a = DICAnalysis()
    image, static, _, _ = scene()
    static[20:30, 10:20] = False
    expected = static.copy()
    a._ref_image = image
    a.set_roi_mask(static)
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.on_enter()
    from unittest.mock import patch
    with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("Dynamic mask 1", True)):
        page._add_layer()
    assert page._view.currentText() == "This mask"
    assert not (page._decision_overlay == 2).any()
    page._view.setCurrentIndex(0)
    np.testing.assert_equal(page._decision_overlay == 2, static)
    np.testing.assert_equal(page._decision_overlay == 1, ~static)
    from PyQt6.QtCore import QPoint
    assert page._canvas._drawing_clip.contains(QPoint(5, 5))
    assert not page._canvas._drawing_clip.contains(QPoint(12, 24))
    page._on_canvas_roi(np.ones_like(static))
    np.testing.assert_equal(page._decision_overlay == 1, ~static)
    page._whole()
    np.testing.assert_equal(page._decision_overlay == 4, expected)
    page._method.setCurrentText("Intensity")
    page._level.setValue(0)
    page._operation.setCurrentText("Exclude")
    page._view.setCurrentIndex(1)
    page._refresh()
    page._on_canvas_roi(np.ones_like(static))
    np.testing.assert_equal(page._decision_overlay == 1, ~static)
    np.testing.assert_equal(page._decision_overlay == 3, expected)
    assert not (page._decision_overlay == 4).any()
    page._remove_layer()
    np.testing.assert_equal(a.roi_mask, expected)
    page.on_leave()
    page.close()


def test_mask_options_and_drawing_button_widths(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    a = DICAnalysis()
    a._ref_image = scene()[0]
    a.set_full_roi()
    a.def_paths = ["unused"]
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.resize(1250, 760)
    page.on_enter()
    from unittest.mock import patch
    with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("Dynamic mask 1", True)):
        page._add_layer()
    page.show()
    try:
        for row, buttons in [(0, page._frame_tool_buttons), (1, page._tool_buttons)]:
            page._stack.setCurrentRow(row)
            app.processEvents()
            for button in buttons.values():
                assert button.width() >= button.fontMetrics().horizontalAdvance(button.text()) + 8
        top = page._boundary_bar
        assert top.isAncestorOf(page._done_btn)
        assert all(top.isAncestorOf(b) for b in page._tool_buttons.values())
        assert page._operation.isVisible()
        page._shortcuts["exclude"].activated.emit()
        assert page._operation.currentText() == "Include"
        assert page._properties.isVisible()
        page._done_btn.click()
        assert page._properties.isVisible()
        page._full_roi_btn.click()
        from PyQt6.QtWidgets import QDialog, QPushButton
        preview = page.findChild(QDialog, "regionPreview")
        assert preview.isVisible()
        assert not page._include.any()
        preview.findChild(QPushButton, "applyRegion").click()
        assert page._properties.isVisible()
        assert page._done_btn.isVisible()
        page._done_btn.click()
        assert page._properties.isVisible()
        assert page._operation.isVisible()
        assert not page._done_btn.isVisible()
        assert page._mask_options.isHidden()
        page._method.setCurrentText("Colour")
        page._mask_options.click()
        assert page._mask_extra.isVisible()
        assert page._key_btn.isHidden()
        assert page._use_keys.isHidden()
        assert page._clear_key_btn.isHidden()
        assert page._options["track"].isHidden()
        assert page._tracking.findData("Smart") == -1
        # Hidden controls still preserve existing keyed masks.
        page._use_keys.click()
        assert page._key_btn.isEnabled()
        assert not page._clear_key_btn.isEnabled()
        page._key_btn.click()
        assert page._clear_key_btn.isEnabled()
        page._use_keys.click()
        assert not page._keyed()
        page._use_keys.click()
        assert page._keyed()
        page._options["invert"].click()
        page._method.setCurrentText("Manual")
        page._refresh()
        assert page._mask_extra.isHidden() and page._mask_options.isHidden()
        assert not page._keyed()
        assert a.reference_analysis_mask().all()
    finally:
        page.close()


def test_exclusion_only_static_base_round_trip(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    image, static, _, _ = scene()
    static[10:20, 10:20] = False
    path = str(tmp_path / "frame.png")
    assert cv2.imwrite(path, np.uint8(image * 255))
    a = DICAnalysis()
    a.set_reference(path)
    a.add_deformed(path)
    a.set_roi_mask(static.copy())
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.on_enter()
    from unittest.mock import patch
    with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("Dynamic mask 1", True)):
        page._add_layer()
    cut = np.zeros_like(static)
    cut[30:40, :] = True
    page._canvas.set_roi_mask(cut)
    page._on_canvas_roi(cut)
    page._done_btn.click()
    page._shortcuts["exclude"].activated.emit()
    page._refresh()
    expected = static & ~cut
    page._view.setCurrentIndex(0)
    np.testing.assert_equal(page._decision_overlay == 2, expected)
    np.testing.assert_equal(page._decision_overlay == 3, static & cut)
    page._view.setCurrentIndex(1)
    assert not (page._decision_overlay == 2).any()
    page.on_leave()
    page.close()
    np.testing.assert_equal(a.roi_mask, static)
    np.testing.assert_equal(generate(a, "Independent", .3, lambda n: None, lambda: False).mask(1), expected)
    saved = str(tmp_path / "cuts.h5")
    a.export_hdf5(saved)
    b = DICAnalysis()
    b.load_hdf5(saved)
    try:
        np.testing.assert_equal(b.reference_analysis_mask(), expected)
    finally:
        b._release_loaded_hdf5()


def test_empty_stack_add_remove_undo_and_outline(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication, QInputDialog
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    a = DICAnalysis()
    a._ref_image, static, _, _ = scene()
    a.set_roi_mask(static)
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.on_enter()
    assert not a.fixed_layers and page._properties.isHidden()
    np.testing.assert_equal(page._decision_overlay == 2, static)
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kw: ("Tool", True))
    page._layer_buttons.itemAt(0).widget().click()
    page._method.setCurrentText("Contrast")
    page._operation.setCurrentText("Exclude")
    page._whole()
    page._stack.setCurrentRow(0)
    assert page._canvas._clip_drawing
    page._stack.setCurrentRow(1)
    assert not page._canvas._clip_drawing
    assert page._canvas._roi_border_color.name() == "#fdd874"
    page._layer_buttons.itemAt(4).widget().click()
    assert not a.fixed_layers
    np.testing.assert_equal(a.reference_analysis_mask(), static)
    page._undo()
    assert a.fixed_layers[0]["name"] == "Tool"
    page._undo(True)
    page.on_leave()
    page.on_enter()
    assert not a.fixed_layers and page._properties.isHidden()
    page._start_cut()
    assert [layer["name"] for layer in a.fixed_layers] == ["Manual cuts"]
    page.close()


def test_reviewed_cuda_interiors_and_truncated_boundaries(monkeypatch):
    from strainx.core.cuda_native import native_cuda_available
    from strainx.core import rg_dic
    if not native_cuda_available():
        pytest.skip("Native CUDA unavailable")
    image, src, dst, params = scene()
    from strainx.core.cuda_native import NativeCudaSolver
    native = NativeCudaSolver(params)
    try:
        if not native.supports_reviewed_masks:
            pytest.skip("Rebuild native CUDA to test two-frame masking")
    finally:
        native.close()

    def forbid_fallback(*args, **kwargs):
        pytest.fail("Reviewed native solve unexpectedly used CPU boundary fitting")
    monkeypatch.setattr(rg_dic, "_cuda_interior", forbid_fallback)
    monkeypatch.setattr(rg_dic, "_run_domain", forbid_fallback)
    def solve(background, support=.3):
        return run_rg_dic(np.where(src, image, background),
                          np.where(dst, np.roll(image, 1, axis=1), 1-background),
                          src, params, destination_mask=dst, minimum_support=support,
                          use_cuda=True)
    a, b = solve(0), solve(1)
    assert a.analyzed[:, 42].any()
    np.testing.assert_equal(a.analyzed, b.analyzed)
    np.testing.assert_allclose(a.u, b.u, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(a.u[a.analyzed], 1., atol=.05)
    strict = solve(0, 1.)
    assert strict.analyzed.any() and not strict.analyzed[:, 42].any()


def test_separable_gradient_matches_mirrored_quintic():
    from strainx.core.bspline import BSplineInterpolator, image_gradient
    image = np.random.default_rng(18).random((65, 72))
    y, x = np.indices(image.shape, dtype=float)
    expected = BSplineInterpolator(image).gradient(x, y)
    np.testing.assert_allclose(image_gradient(image), expected, atol=2e-9)


def test_reviewed_no_recovery_only_sends_boundary_to_cpu(monkeypatch):
    from strainx.core import cuda_native
    from strainx.core.rg_dic import _build_grid, _cuda_interior
    image, source, _, params = scene()
    params.hole_recovery = "off"
    gx, gy = _build_grid(source, params.subset_radius, params.subset_spacing)

    class Unresolved:
        def __init__(self, params):
            self.gx_flat, self.gy_flat = gx, gy
            self.valid_mask = np.ones_like(gx, bool)

        def precompute_reference(self, ref, mask):
            pass

        def solve_frame(self, *args, **kwargs):
            return tuple(np.full(image.shape, np.nan) for _ in range(7))

        def close(self):
            pass

    monkeypatch.setattr(cuda_native, "NativeCudaSolver", Unresolved)
    target = source.copy()
    target[32, 22] = False
    result, pending = _cuda_interior(image, image, source, target, params, gx, gy,
                                      None, (0, 0), None)
    assert not result.analyzed.any()
    assert pending[gx == 42].all()
    assert pending[(gx == 22) & (gy == 32)].item()
    assert not pending[(gx == 22) & (gy == 57)].item()

def test_canvas_keeps_raw_pixels_and_draws_yellow_above_decisions():
    from PyQt6.QtGui import QColor
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.image_canvas import ImageCanvas

    app = QApplication.instance() or QApplication([])
    canvas = ImageCanvas()
    canvas.resize(400, 300)
    canvas.show()
    app.processEvents()
    pixels = np.indices((80, 100))[1] % 2
    canvas.set_image(pixels)
    canvas._zoom = 4.
    canvas._pan_x = canvas._pan_y = 0.
    image = canvas.grab().toImage()
    assert [image.pixelColor(x, 30).red() for x in range(8)] == [0]*4 + [255]*4

    drawing = np.zeros_like(pixels, bool)
    drawing[20:60, 10:90] = True
    yellow = QColor("#fdd874")
    canvas.set_roi_colors(QColor("transparent"), yellow, clip=False)
    canvas.set_roi_mask(drawing)
    palette = [QColor("blue"), QColor("green"), QColor("red")]
    canvas.set_result_overlay_indexed(np.indices(pixels.shape)[1] // 34, palette)
    for zoom in (.5, 4.):
        canvas._zoom = zoom
        image = canvas.grab().toImage()
        for column in (20, 50, 80):
            assert image.pixelColor(int(column * zoom), int(20 * zoom)) == yellow
    canvas.close()


def test_return_to_intensity_restores_preview_and_edits(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication, QInputDialog
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    a = DICAnalysis()
    image = scene()[0]
    path = str(tmp_path / "sample.png")
    assert cv2.imwrite(path, np.uint8(image * 255))
    a.set_reference(path)
    a.add_deformed(path)
    a.set_full_roi()
    a.params.dynamic_roi = "Layers"
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None))
    page.resize(1200,720)
    page.show()
    page.on_enter()
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Material", True))
    page._add_layer()
    page._method.setCurrentText("Intensity")
    page._upper_level.setValue(84)
    assert page._upper.value() == 84
    page._lower.setValue(22)
    assert page._upper.minimum() == 22
    page._upper_level.setValue(10)
    assert page._upper_level.value() == page._upper.value() == 22
    page._upper.setValue(84)
    assert page._level.value() == 22 and page._lower.isVisible()
    page._whole()
    page._done_btn.click()
    page._frame_slider.setValue(1)
    page.on_leave()
    page._canvas.release_display_buffers()
    page.on_enter()
    assert page._preview_frame == 1
    assert page._upper_level.value() == page._upper.value() == 84
    assert page._lower.value() == 22
    assert page._undo_btn.isEnabled()
    page.on_leave()
    a.dynamic_frame_overrides = {1: {"exclude": image > 0.5}}
    a.set_roi_mask(image > 0.2)
    assert 1 in a.dynamic_frame_overrides
    page.shutdown()
    page.close()


def test_entire_image_preview_cancel_apply_undo(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QApplication, QDialog, QPushButton
    from strainx.ui.pages.roi_page import ROIPage
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))
    app = QApplication.instance() or QApplication([])
    image, src, _, _ = scene()
    a = DICAnalysis()
    a._ref_image = image
    a.set_roi_mask(src.copy())
    page = ROIPage(SimpleNamespace(analysis=a, go_welcome=lambda: None,
                                   go_after_roi=lambda: None, seed_xy=None))
    page.on_enter()
    page._full_btn.click()
    dialog = page.findChild(QDialog, "regionPreview")
    np.testing.assert_equal(a.roi_mask, src)
    dialog.reject()
    np.testing.assert_equal(a.roi_mask, src)
    page._full_btn.click()
    dialog = next(d for d in page.findChildren(QDialog, "regionPreview") if d.isVisible())
    dialog.findChild(QPushButton, "applyRegion").click()
    assert a.roi_mask.all()
    page._undo()
    np.testing.assert_equal(a.roi_mask, src)
    page.close()
    app.processEvents()
