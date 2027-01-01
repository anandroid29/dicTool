from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QDialogButtonBox, QLabel, QProgressBar, QPushButton,
)

from strainx.core.units import Calibration
from strainx.core.analysis import DICAnalysis, DynamicROI
from strainx.core.rg_dic import DICParams
from strainx.ui.pages.params_page import ParamsPage
from strainx.ui.pages.roi_page import ROIPage
from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
from strainx.ui.pages.analysis_page import AnalysisPage
from strainx.ui.pages.results_page import FIELDS, FIELD_GROUPS
from strainx.ui.image_canvas import ImageCanvas, ROITool, _polyline_mask
from strainx.ui.components import FooterButton
from strainx.ui.pages.welcome_page import (
    ImageLoadSettingsDialog, WelcomePage, _deduplicate_image_paths,
)
from strainx.ui.video_importer import VideoImporterDialog


class ImportCalibrationUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_roi_eraser_matches_screen_radius_at_any_zoom(self):
        canvas = ImageCanvas()
        canvas.set_image(np.zeros((201, 201), dtype=float))
        canvas._erase_radius = 20

        for zoom, expected_image_radius in ((0.5, 40.0), (1.0, 20.0), (2.0, 10.0)):
            canvas._zoom = zoom
            canvas.set_roi_mask(np.ones((201, 201), dtype=bool))
            canvas._erase_pts = [QPointF(100.0, 100.0)]
            canvas._apply_erase()

            self.assertAlmostEqual(canvas._erase_image_radius(), expected_image_radius)
            self.assertFalse(canvas.roi_mask[100, int(100 + expected_image_radius)])
            self.assertTrue(canvas.roi_mask[100, int(101 + expected_image_radius)])

        canvas.close()

    def test_welcome_sources_and_reference_preview(self):
        wizard = SimpleNamespace(analysis=SimpleNamespace(), go_roi=lambda: None)
        page = WelcomePage(wizard)
        text = " ".join(label.text() for label in page.findChildren(QLabel))
        for emoji in ("🎬", "🖼", "🗄", "🗄️"):
            self.assertNotIn(emoji, text)
        commands = {b.text() for b in page.findChildren(QPushButton)}
        self.assertTrue({"Open video…", "Open image sequence…", "Open HDF5…"} <= commands)
        self.assertFalse(page._next_btn.isEnabled())
        wizard.analysis.calibration = Calibration()
        wizard.analysis._ref_image = np.full((30, 40), 0.5, dtype=np.float32)
        page._update_status("frames/ref.png", ["a.png", "b.png"], 100)
        self.assertEqual(page._status_ref.text(), "ref.png")
        self.assertEqual(page._status_def.text(), "2")
        self.assertIn("100 fps", page._status_fps.text())
        self.assertTrue(page._next_btn.isEnabled())
        self.assertFalse(page._preview.pixmap().isNull())
        page.reset_page()
        self.assertTrue(page._preview.pixmap().isNull())
        self.assertFalse(page._next_btn.isEnabled())
        page.close()

    def test_welcome_status_labels_have_transparent_backgrounds(self):
        wizard = SimpleNamespace(analysis=SimpleNamespace(), go_roi=lambda: None)
        page = WelcomePage(wizard)

        self.assertIn("QWidget#welcomePage{background:", page.styleSheet())
        for label in page._status_box.findChildren(QLabel):
            style = label.styleSheet().replace(" ", "")
            self.assertIn("background:transparent", style)

        page.close()

    def test_video_importer_prefills_and_writes_pixel_mapping(self):
        calibration = Calibration.from_pixel_size(8.25, "µm")
        dialog = VideoImporterDialog(initial_calibration=calibration)
        self.assertAlmostEqual(dialog.get_calibration().pixel_size_in("µm"), 8.25)

        with tempfile.TemporaryDirectory() as td:
            frame = Path(td) / "frame_000000.png"
            frame.write_bytes(b"")
            dialog._capture_fps_spin.setValue(2000.0)
            dialog._step_spin.setValue(4)
            dialog._on_done([str(frame)])
            metadata = json.loads((Path(td) / "dic_metadata.json").read_text())

        restored = Calibration.from_dict(metadata["calibration"])
        self.assertAlmostEqual(metadata["fps"], 500.0)
        self.assertAlmostEqual(restored.pixel_size_in("µm"), 8.25)
        dialog.close()

    def test_image_importer_prefills_cached_pixel_mapping(self):
        calibration = Calibration.from_pixel_size(0.04, "mm")
        dialog = ImageLoadSettingsDialog(
            ["reference.png", "deformed.png"], ".",
            initial_calibration=calibration)
        restored = dialog.get_calibration()
        self.assertAlmostEqual(restored.pixel_size_in("mm"), 0.04)
        self.assertEqual(restored.display_unit, "mm")
        dialog.close()

    def test_image_folder_deduplicates_same_frame_in_multiple_formats(self):
        paths = [
            os.path.join("frames", "frame_000002.png"),
            os.path.join("frames", "frame_000001.png"),
            os.path.join("frames", "frame_000001.tiff"),
            os.path.join("frames", "frame_000002.tif"),
            os.path.join("frames", "frame_000003.jpg"),
        ]

        unique, ignored = _deduplicate_image_paths(paths)

        self.assertEqual(ignored, 2)
        self.assertEqual(
            [os.path.basename(path) for path in unique],
            ["frame_000001.tiff", "frame_000002.tif", "frame_000003.jpg"],
        )

    def test_image_importer_previews_exact_start_sample_and_limit(self):
        files = [f"frame_{index:03d}.png" for index in reversed(range(12))]
        dialog = ImageLoadSettingsDialog(files, ".", fps_from_meta=100.0)

        dialog.start_spin.setValue(2)
        dialog.end_spin.setValue(9)
        dialog.step_spin.setValue(2)
        dialog.reference_spin.setValue(1)
        dialog.limit_check.setChecked(True)
        dialog.max_frames_spin.setValue(1)

        self.assertEqual(dialog.selected_source_indices(), [4, 6])
        self.assertEqual(
            [os.path.basename(path) for path in dialog.selected_paths()],
            ["frame_004.png", "frame_006.png"])
        self.assertAlmostEqual(dialog.effective_fps(), 50.0)
        self.assertEqual(dialog._preview_slider.maximum(), 1)
        self.assertIn("1 reference + 1 deformed", dialog._selection_summary.text())
        self.assertTrue(
            dialog._buttons.button(
                QDialogButtonBox.StandardButton.Ok).isEnabled())
        dialog.close()

    def test_results_exposes_one_strain_family_without_gdot(self):
        self.assertIn("Strain", FIELD_GROUPS)
        self.assertNotIn("Infinitesimal strain", FIELD_GROUPS)
        self.assertNotIn("Green-Lagrange strain", FIELD_GROUPS)
        self.assertNotIn("Gxy_rate", FIELDS)
        self.assertNotIn("Gxy_gl", FIELDS)
        self.assertEqual(
            FIELD_GROUPS["Strain"],
            ["Exx_gl", "Eyy_gl", "Exy_gl", "Eeff_gl"])

    def test_all_parameter_controls_update_model_and_reentry_restores_it(self):
        analysis = object.__new__(DICAnalysis)
        analysis.params = DICParams()
        analysis.results = [object()]
        analysis._ref_image = None
        analysis._roi_mask = None
        analysis.dynamic_include_mask = None
        analysis.dynamic_exclude_mask = None

        class Wizard:
            use_gpu = False
            seed_xy = None
            def __init__(self, model): self.analysis = model
            def go_before_params(self): pass
            def go_dynamic_roi(self): pass
            def go_analysis(self): pass

        wizard = Wizard(analysis)
        page = ParamsPage(wizard)
        self.assertEqual(
            (page._field_radius.width(), page._field_radius.height()),
            (104, 30))

        wizard.analysis_mode = "parametric"
        page.on_enter()
        self.assertEqual(
            (page._field_radius.width(), page._field_radius.height()),
            (254, 48))
        wizard.analysis_mode = None

        page._support.setCurrentIndex(page._support.findData(.5))
        self.assertEqual(analysis.params.minimum_support, .5)
        page._sp_strain.setValue(31)
        page._sp_maxiter.setValue(65)
        page._sp_tol.setValue(0.002)
        page._sp_cutoff.setValue(0.45)
        page._sp_search.setValue(90)
        page._cb_hole_recovery.setCurrentIndex(
            page._cb_hole_recovery.findData("ncc"))
        page._sp_hole_passes.setValue(7)
        self.assertEqual(analysis.params.strain_window, 31)
        self.assertEqual(analysis.params.max_iter, 65)
        self.assertAlmostEqual(analysis.params.conv_tol, 0.002)
        self.assertAlmostEqual(analysis.params.corr_cutoff, 0.45)
        self.assertEqual(analysis.params.search_radius, 90)
        self.assertEqual(analysis.params.hole_recovery, "ncc")
        self.assertEqual(analysis.params.hole_recovery_passes, 7)
        self.assertEqual(analysis.results, [])

        analysis.params.strain_window = 43
        analysis.params.max_iter = 80
        analysis.params.hole_recovery = "off"
        analysis.params.hole_recovery_passes = 9
        page.on_enter()
        self.assertEqual(page._sp_strain.value(), 43)
        self.assertEqual(page._sp_maxiter.value(), 80)
        self.assertEqual(page._cb_hole_recovery.currentData(), "off")
        self.assertEqual(page._sp_hole_passes.value(), 9)
        self.assertFalse(page._sp_hole_passes.isEnabled())
        self.assertEqual(page._support.currentData(), .5)
        approved = SimpleNamespace(support=.5)
        analysis.approved_masks = approved
        analysis.results = [object()]
        page._support.setCurrentIndex(page._support.findData(1.))
        self.assertIs(analysis.approved_masks, approved)
        self.assertEqual(approved.support, 1.)
        self.assertEqual(analysis.results, [])
        page.close()

    def test_strain_window_warning_matches_actual_grid_support(self):
        analysis = object.__new__(DICAnalysis)
        analysis.params = DICParams(strain_window=3, subset_spacing=2)
        analysis.results = []
        analysis._ref_image = None
        analysis._roi_mask = None
        analysis.dynamic_include_mask = None
        analysis.dynamic_exclude_mask = None

        class Wizard:
            use_gpu = False
            seed_xy = None
            def __init__(self, model): self.analysis = model
            def go_before_params(self): pass
            def go_dynamic_roi(self): pass
            def go_analysis(self): pass

        page = ParamsPage(Wizard(analysis))
        page.on_enter()
        self.assertTrue(page._strain_warn.isHidden())

        page._sp_spacing.setValue(4)
        self.assertFalse(page._strain_warn.isHidden())
        self.assertIn("spans only 1 grid point", page._strain_warn.text())
        self.assertIn("4 px will be used instead", page._strain_warn.text())
        page.close()

    def test_strain_warning_updates_during_keyboard_entry(self):
        analysis = object.__new__(DICAnalysis)
        analysis.params = DICParams(strain_window=5, subset_spacing=4)
        analysis.results = [object()]
        analysis._ref_image = None
        analysis._roi_mask = None
        analysis.dynamic_include_mask = None
        analysis.dynamic_exclude_mask = None

        class Wizard:
            use_gpu = False
            seed_xy = None
            def __init__(self, model): self.analysis = model
            def go_before_params(self): pass
            def go_dynamic_roi(self): pass
            def go_analysis(self): pass

        page = ParamsPage(Wizard(analysis))
        page.on_enter()
        editor = page._sp_strain.lineEdit()
        editor.setFocus()
        QTest.keyClick(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(editor, "3")
        self.assertFalse(page._strain_warn.isHidden())
        self.assertIn("3 px spans only 1 grid point", page._strain_warn.text())

        QTest.keyClick(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(editor, "5")
        self.assertTrue(page._strain_warn.isHidden())
        page.close()

    def test_dynamic_roi_choices_are_persistent_and_default_to_include_rect(self):
        analysis = object.__new__(DICAnalysis)
        analysis.params = DICParams(dynamic_roi="Edge Detection")
        analysis.results = []
        analysis._ref_image = None
        analysis._roi_mask = None
        analysis.dynamic_include_mask = None
        analysis.dynamic_exclude_mask = None

        class Wizard:
            def __init__(self, model): self.analysis = model
            def go_roi(self): pass
            def go_params(self): pass

        page = DynamicROIPage(Wizard(analysis))
        self.assertIsInstance(page._options["fill"], QCheckBox)
        self.assertFalse(page._options["fill"].isChecked())
        self.assertTrue(page._operation.currentText() == "Include")
        self.assertTrue(page._tool_buttons[ROITool.RECTANGLE].isChecked())

        self.assertIn("Shortcut: G", page._global_mode_btn.toolTip())
        self.assertIn("Shortcut: C", page._copy_prev_btn.toolTip())
        self.assertIn("Shortcut: Ctrl+Shift+F",
                      page._clear_future_btn.toolTip())
        page._shortcuts["frame_mode"].activated.emit()
        self.assertTrue(page._boundary_bar.isHidden())
        self.assertTrue(page._frame_btn_inc.isEnabled())
        page._frame_tool_buttons[ROITool.CIRCLE].click()
        page._frame_btn_exc.click()
        self.assertEqual(page._canvas._tool, ROITool.CIRCLE)

        page._shortcuts["global_mode"].activated.emit()
        self.assertFalse(page._frame_btn_inc.isEnabled())
        self.assertTrue(page._operation.currentText() == "Include")
        self.assertTrue(page._tool_buttons[ROITool.RECTANGLE].isChecked())
        self.assertEqual(page._canvas._tool, ROITool.RECTANGLE)

        self.assertIn(ROITool.ERASE, page._frame_tool_buttons)
        page.close()

    def test_dynamic_roi_scrub_reuses_calibration_and_applies_pending_edits(self):
        analysis = DICAnalysis()
        analysis.params = DICParams(dynamic_roi="Contrast")
        ref = np.random.default_rng(8).random((48, 64)).astype(np.float32)
        frames = [ref, ref[::-1].copy(), ref[:, ::-1].copy()]
        analysis._ref_image = ref
        analysis.def_paths = ["a", "b"]
        analysis.strain_start_frame = 1
        analysis.frame_image = frames.__getitem__
        analysis.set_roi_mask(np.ones_like(ref, dtype=bool))
        page = DynamicROIPage(SimpleNamespace(analysis=analysis, go_roi=lambda: None))
        self.addCleanup(page.close)
        with patch.object(DynamicROI, "calibrate", autospec=True,
                          side_effect=DynamicROI.calibrate) as calibrate:
            page.on_enter()
            first = page._engine
            page._frame_slider.setValue(2)
            self.assertIs(page._engine, first)
            page._automatic.setChecked(False)
            page._level.setValue(73)
            page._frame_slider.setValue(0)
            cfg = analysis.fixed_layers[0]["config"]
            self.assertEqual(cfg["threshold"], 73)
            self.assertFalse(cfg["auto"])
            self.assertEqual(calibrate.call_count, 1)
            np.testing.assert_array_equal(calibrate.call_args.args[1], frames[1])

            page._method.setCurrentText("Edge Detection")
            page._refresh()
            self.assertEqual(calibrate.call_count, 2)
            page.on_leave()
            analysis.strain_start_frame = 2
            page.on_enter()
            self.assertEqual(calibrate.call_count, 3)
            np.testing.assert_array_equal(calibrate.call_args.args[1], frames[2])

    def test_dynamic_roi_frame_toolbar_owns_exact_frame_edits(self):
        shape = (16, 20)
        analysis = SimpleNamespace(
            params=DICParams(dynamic_roi="None"),
            results=[],
            def_paths=["frame1", "frame2", "frame3", "frame4"],
            fps=25.0,
            strain_start_frame=0,
            dynamic_include_mask=None,
            dynamic_exclude_mask=None,
            dynamic_frame_overrides={},
            dynamic_future_overrides={},
            roi_mask=np.ones(shape, dtype=bool),
            strain_reference_image=lambda: np.zeros(shape, dtype=float),
            frame_image=lambda index: np.full(shape, index, dtype=float),
        )

        class Wizard:
            def __init__(self): self.analysis = analysis
            def go_roi(self): pass
            def go_params(self): pass

        page = DynamicROIPage(Wizard())
        page.on_enter()
        page.show()
        page.setFocus()
        QApplication.processEvents()
        QTest.keyClick(page, Qt.Key.Key_Right)
        self.assertEqual(page._frame_slider.value(), 1)
        self.assertIn("Shortcut: Left", page._prev_btn.toolTip())
        self.assertIn("Shortcut: Right", page._next_btn.toolTip())
        page._frame_override_lbl.click()
        page._frame_btn_inc.click()
        include = np.zeros(shape, dtype=bool)
        include[5:8, 7:10] = True
        page._on_canvas_roi(include)
        page._commit_to_analysis()

        self.assertNotIn(0, analysis.dynamic_frame_overrides)
        entry = analysis.dynamic_frame_overrides[1]
        self.assertTrue(np.array_equal(entry["include"], include))
        page._set_future_btn.click()
        future = analysis.dynamic_future_overrides[2]
        self.assertTrue(np.array_equal(future["include"], include))

        # Clearing at frame 2 preserves the default on frame 2 and terminates
        # it only from frame 3 onward.
        page._frame_slider.setValue(2)
        page._clear_future_btn.click()
        self.assertIn(2, analysis.dynamic_future_overrides)
        self.assertEqual(
            analysis.dynamic_future_overrides[3], {"reset": True})
        self.assertTrue(np.array_equal(
            page._effective_local_override(2)["include"], include))
        self.assertNotIn("include", page._effective_local_override(3))
        self.assertEqual(
            page.layout().itemAt(page.layout().count() - 1).widget(),
            page._frame_slider.parentWidget())
        page._frame_slider.setValue(4)
        page._play_btn.click()
        self.assertEqual(page._preview_frame, 0)
        self.assertTrue(page._play_timer.isActive())
        self.assertEqual(page._play_btn.accessibleName(), "Pause")
        self.assertFalse(page._play_btn.icon().isNull())
        page._play_next_frame()
        page._play_btn.click()
        self.assertFalse(page._play_timer.isActive())
        self.assertEqual(page._preview_frame, 1)
        page._play_btn.click()
        self.assertEqual(page._preview_frame, 1)
        page._frame_slider.setValue(3)
        page._play_next_frame()
        self.assertEqual(page._preview_frame, 4)
        self.assertFalse(page._play_timer.isActive())
        self.assertEqual(page._play_btn.accessibleName(), "Play")
        page.close()

    def test_roi_page_requires_and_preserves_spatial_strain_origin(self):
        analysis = object.__new__(DICAnalysis)
        analysis.params = DICParams(dynamic_roi="None")
        analysis.results = []
        analysis._ref_image = np.zeros((12, 14), dtype=float)
        analysis.def_paths = []
        analysis._roi_mask = np.zeros((12, 14), dtype=bool)
        analysis._roi_mask[1:-1, 1:-1] = True
        analysis._strain_origin_mask = None
        analysis.strain_start_frame = 0
        analysis.dynamic_include_mask = None
        analysis.dynamic_exclude_mask = None

        class Wizard:
            seed_xy = None
            def __init__(self, model): self.analysis = model
            def go_welcome(self): pass
            def go_after_roi(self): pass

        page = ROIPage(Wizard(analysis))
        page.on_enter()
        self.assertEqual(page._cb_dynamic.currentText(), "Disabled")
        with patch.object(analysis, "save_settings"):
            page._cb_dynamic.setCurrentText("Enabled")
            self.assertEqual(analysis.params.dynamic_roi, "Layers")
            self.assertEqual(page._next_btn.text(), "Set strain origin")
            page._cb_dynamic.setCurrentText("Disabled")
            self.assertEqual(analysis.params.dynamic_roi, "None")
            self.assertEqual(page._next_btn.text(), "Set strain origin")
        self.assertTrue(page._next_btn.isEnabled())
        self.assertTrue(page._tool_btns[ROITool.RECTANGLE].isChecked())
        self.assertEqual(page._canvas._tool, ROITool.RECTANGLE)

        page._next_btn.click()
        self.assertFalse(page._next_btn.isEnabled())
        self.assertEqual(page._canvas._tool, ROITool.POLYLINE)
        self.assertFalse(page._tool_btns[ROITool.POLYLINE].isHidden())
        self.assertTrue(page._tool_btns[ROITool.RECTANGLE].isHidden())
        self.assertTrue(page._finish_line_btn.isHidden())
        self.assertFalse(page._next_btn.isHidden())
        self.assertIsInstance(page._finish_line_btn, FooterButton)
        footer_layout = page._finish_line_btn.parentWidget().layout()
        self.assertIs(footer_layout.itemAt(footer_layout.count() - 1).widget(),
                      page._finish_line_btn)
        self.assertGreaterEqual(page._finish_line_btn.minimumWidth(), 120)
        self.assertTrue(np.array_equal(
            page._canvas._context_mask, analysis.roi_mask))
        # The base image and combined ROI overlay are the only retained pixmaps.
        buffers = vars(page._canvas)
        self.assertEqual({k for k, v in buffers.items() if isinstance(v, QPixmap)},
                         {"_image_px", "_roi_px"})
        self.assertFalse(any(isinstance(v, QImage) for v in buffers.values()))
        self.assertFalse(any(isinstance(v, np.ndarray) and v.dtype == np.uint8
                             for v in buffers.values()))
        overlay = page._canvas._roi_px.toImage()
        self.assertGreater(overlay.pixelColor(5, 5).alpha(), 0)
        self.assertEqual(overlay.pixelColor(0, 0).alpha(), 0)
        self.assertTrue(np.array_equal(
            page._canvas._constraint_mask, analysis.roi_mask))

        from PyQt6.QtCore import QPointF
        page._canvas._poly_pts = [QPointF(2, 3), QPointF(10, 3)]
        page._canvas.shape_drawing_changed.emit(True)
        self.assertFalse(page._finish_line_btn.isHidden())
        self.assertTrue(page._next_btn.isHidden())
        page._finish_line_btn.click()
        self.assertTrue(analysis.strain_origin_mask[3, 2:11].all())
        self.assertEqual(page._canvas._poly_pts, [])
        self.assertTrue(page._finish_line_btn.isHidden())
        self.assertFalse(page._next_btn.isHidden())

        origin = np.zeros((12, 14), dtype=bool)
        origin[1:-1, 2] = True
        page._on_roi_changed(origin)
        self.assertTrue(page._origin_channel_btn.isChecked())
        self.assertTrue(np.array_equal(analysis.strain_origin_mask, origin))
        self.assertTrue(page._next_btn.isEnabled())

        crossing = np.zeros((12, 14), dtype=bool)
        crossing[5, :] = True
        page._canvas._roi_mask = None
        page._canvas._merge_mask(crossing)
        self.assertFalse(analysis.strain_origin_mask[5, 0])
        self.assertFalse(analysis.strain_origin_mask[5, -1])
        self.assertTrue(analysis.strain_origin_mask[5, 1:-1].all())
        page._canvas.release_display_buffers()
        self.assertIsNone(page._canvas._image_px)
        self.assertIsNone(page._canvas._roi_px)
        self.assertIsNone(page._canvas.roi_mask)
        page.close()

    def test_strain_origin_polyline_is_open_and_one_pixel_wide(self):
        from PyQt6.QtCore import QPointF
        points = [QPointF(2, 2), QPointF(8, 2), QPointF(8, 7)]

        mask = _polyline_mask(points, 12, 14)

        self.assertTrue(mask[2, 2:9].all())
        self.assertTrue(mask[2:8, 8].all())
        self.assertFalse(mask[7, 2])  # no closing segment
        self.assertLessEqual(int(mask.sum()), 13)

    def test_parameters_preview_uses_dynamic_reference_mask(self):
        analysis = object.__new__(DICAnalysis)
        analysis.params = DICParams(dynamic_roi="Edge Detection")
        analysis.results = []
        analysis._ref_image = np.zeros((12, 14), dtype=float)
        analysis._roi_mask = np.ones((12, 14), dtype=bool)
        analysis.dynamic_include_mask = None
        analysis.dynamic_exclude_mask = None
        preview = np.zeros((12, 14), dtype=bool)
        preview[3:9, 4:11] = True
        analysis.reference_analysis_mask = lambda: preview.copy()

        class Wizard:
            use_gpu = False
            seed_xy = None
            def __init__(self, model): self.analysis = model
            def go_before_params(self): pass
            def go_dynamic_roi(self): pass
            def go_analysis(self): pass

        page = ParamsPage(Wizard(analysis))
        page.on_enter()
        self.assertTrue(np.array_equal(page._canvas.roi_mask, preview))
        self.assertTrue(np.array_equal(page._preview_roi_mask, preview))
        page.close()

    def test_analysis_thumbnail_uses_displayed_frame_material_even_with_sparse_results(self):
        static = np.ones((8, 9), dtype=bool)
        static[0] = False
        frames = [np.roll(np.eye(8, 9, dtype=bool), i, axis=1) for i in range(3)]
        analysis = SimpleNamespace(
            roi_mask=static, results=[None, None],
            params=SimpleNamespace(dynamic_roi="None"), approved_masks=None)
        page = AnalysisPage(SimpleNamespace(analysis=analysis))
        for idx in (0, 1):
            np.testing.assert_array_equal(page._thumbnail_source_mask(idx), static)
        analysis.params.dynamic_roi = "Layers"
        analysis.approved_masks = SimpleNamespace(mask=frames.__getitem__)
        for idx in (0, 1):
            np.testing.assert_array_equal(page._thumbnail_source_mask(idx), static & frames[idx+1])
        analysis.approved_masks = None
        analysis._live_preview_masks = ((2, frames[2]),)
        self.assertIsNone(page._thumbnail_source_mask(0))
        np.testing.assert_array_equal(page._thumbnail_source_mask(1), static & frames[2])
        page.close()

    def test_analysis_poll_waits_for_thread_stop_before_opening_results(self):
        analysis = SimpleNamespace(results=[object()], cancel=lambda: None)

        class Wizard:
            def __init__(self):
                self.analysis = analysis
                self.results_opened = 0

            def go_results(self):
                self.results_opened += 1

        wizard = Wizard()
        page = AnalysisPage(wizard)
        class WorkerThread:
            alive = True

            def is_alive(self):
                return self.alive

            def join(self, _timeout=0):
                pass

        worker_thread = WorkerThread()
        page._thread = worker_thread
        page._poll_worker()
        self.assertEqual(wizard.results_opened, 0)

        worker_thread.alive = False
        page._poll_worker()
        self.assertEqual(wizard.results_opened, 1)
        page.close()

    def test_analysis_python_thread_hands_off_to_results_once(self):
        class Analysis:
            def __init__(self):
                self.results = []

            def run(self, progress_cb, seed_xy, use_gpu):
                self.results.append(object())

            def cancel(self):
                pass

        class Wizard:
            seed_xy = None
            use_gpu = False

            def __init__(self):
                self.analysis = Analysis()
                self.results_opened = 0

            def go_results(self):
                self.results_opened += 1

        wizard = Wizard()
        page = AnalysisPage(wizard)
        page.on_enter()
        for _ in range(20):
            QTest.qWait(10)
            if wizard.results_opened:
                break
        self.assertEqual(wizard.results_opened, 1)
        self.assertIsNone(page._thread)
        self.assertIsNone(page._worker)
        page.close()

    def test_analysis_page_uses_one_progress_bar_and_timestamped_logs(self):
        wizard = SimpleNamespace(analysis=SimpleNamespace(results=[]))
        page = AnalysisPage(wizard)

        self.assertEqual(len(page.findChildren(QProgressBar)), 1)
        self.assertEqual(page._log_toggle.text(), "Show logs")
        self.assertEqual(
            (page._elapsed_lbl.width(), page._elapsed_lbl.height()),
            (150, 74))

        page._on_progress(0.25, 0.90, "Initializing GPU solver")
        self.assertEqual(page._process_pbar.value(), 250)
        self.assertRegex(
            page._log.toPlainText(),
            r"^\[\d{2}:\d{2}:\d{2}\] Initializing GPU solver$")

        page._log_toggle.setChecked(True)
        self.assertEqual(page._log_toggle.text(), "Hide logs")
        page.close()

    def test_wizard_moves_from_analysis_to_results_after_worker_exit(self):
        from strainx.ui.wizard import Wizard

        wizard = Wizard()
        wizard.analysis.run = lambda progress_cb, seed_xy, use_gpu: None
        wizard.go_analysis()
        for _ in range(20):
            QTest.qWait(10)
            if wizard._stack.currentIndex() == 6:
                break
        self.assertEqual(wizard._stack.currentIndex(), 6)
        wizard.close()


if __name__ == "__main__":
    unittest.main()
