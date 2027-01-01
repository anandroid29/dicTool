import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import Qt, QPoint, QPointF
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from strainx.core.strain import compute_velocity_strains, iter_velocity_strains_multi_window
from strainx.core.noise_floor import compare_floor
from strainx.ui.image_canvas import ImageCanvas, ROITool
from strainx.ui.quality_report import QualityReport


def test_fixed_floor_and_missing_coordinates():
    a = np.array([[1, -2, np.nan], [0, 0, 4]])
    b = np.array([[0, 0, 1], [0, 0, 4]])
    current = np.array([[10, 0, 0], [np.nan, -10, np.nan]])
    floor, excess = compare_floor(current, [a, b])
    assert floor == 4
    np.testing.assert_allclose(excess, [[6, -4, np.nan], [np.nan, 6, np.nan]])
    with pytest.raises(ValueError):
        compare_floor(current, [np.full_like(current, np.nan)])


@pytest.mark.parametrize("step", [1, 3])
def test_edge_window_recovers_affine_corners_preserves_gap_and_resolves_peak(step):
    y, x = np.indices((42, 48))
    valid = np.zeros_like(x, bool)
    valid[1::step, 1::step] = True
    valid[:, 24:30] = False
    v = .01*y
    u = .02*x + .03*y
    base = compute_velocity_strains(u, v, valid, step, step)
    assert np.isnan(base["dVx_dx"][1, 1])
    fit = compute_velocity_strains(u, v, valid, step, step, edge_offset=step)
    np.testing.assert_allclose(fit["dVx_dx"][valid], .02, atol=1e-10)
    assert np.isnan(fit["Eeff_rate"][~valid]).all()
    u = 1 - np.exp(-(x-1)/(step*3))
    base = compute_velocity_strains(u, v, valid, 3*step, step)
    edge = compute_velocity_strains(u, v, valid, 3*step, step, edge_offset=step)
    assert base["dVx_dx"][1+5*step, 1] < edge["dVx_dx"][1+5*step, 1] < 1/(3*step)
    multi = dict(iter_velocity_strains_multi_window(u, v, valid, [3*step], step,
                                                   edge_offset=step))[3*step]
    np.testing.assert_allclose(multi["Eeff_rate"], edge["Eeff_rate"], atol=1e-10)


def test_quality_dialog_compares_only_disjoint_ranges():
    app = QApplication.instance() or QApplication([])
    d = QualityReport(None, "Velocity", "px/s", ["r 5"], 1, 3,
                      lambda case, i: np.ones((4, 4)) * i)
    d.show()
    d.run.click()
    app.processEvents()
    assert "100.0% above floor" in d.status.text()
    d.last.setValue(2)
    d.run.click()
    assert "excluding" in d.status.text()
    d.close()


def test_tap_seed_and_zero_delta_zoom():
    app = QApplication.instance() or QApplication([])
    canvas = ImageCanvas()
    canvas.resize(400, 400)
    canvas.show()
    app.processEvents()
    canvas.set_image(np.zeros((100, 100), np.float32))
    canvas.set_roi_mask(np.ones((100, 100), bool))
    canvas.set_roi_tool(ROITool.SEED)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(200, 200))
    assert canvas._seed_xy == (50, 50)
    state = canvas.view_state()
    canvas.wheelEvent(QWheelEvent(QPointF(20, 20), QPointF(20, 20), QPoint(), QPoint(),
                                  Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                  Qt.ScrollPhase.ScrollEnd, False))
    assert canvas.view_state() == state
    canvas.close()


def test_saved_noise_range_requires_disjoint_complete_spans():
    from strainx.core.noise_floor import parse_pairs
    with pytest.raises(ValueError, match="complete measurement"):
        parse_pairs("2-3", 4, (2,))
    app = QApplication.instance() or QApplication([])
    calls = []
    def read(case, i):
        calls.append(i)
        return np.full((3, 3), i, dtype=float)
    report = QualityReport(None, "Velocity", "px/s", ["span 2"], 2, 6, read,
                           unloaded=(1, 2), interval=lambda case, i: (i, i+1))
    report.saved.click()
    assert "overlaps" in report.status.text()
    report.pair.setValue(4)
    calls.clear()
    report.saved.click()
    assert calls == [3, 1]
    assert "100.0% above floor" in report.status.text()
    report.close()


def test_roi_backspace_removes_one_vertex_and_click_does_not_seed():
    from strainx.ui.image_canvas import ImageCanvas, ROITool
    app = QApplication.instance() or QApplication([])
    c = ImageCanvas()
    c.resize(500, 400)
    c.set_image(np.zeros((80, 100)))
    c.set_roi_mask(np.ones((80, 100), bool))
    c.set_tool(ROITool.RECTANGLE)
    QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(100,100))
    QTest.mouseClick(c, Qt.MouseButton.RightButton, pos=QPoint(110,110))
    assert c._seed_xy is None and not c.can_undo()
    c.set_tool(ROITool.POLYLINE)
    for x in [90, 140, 190]:
        QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(x, 100))
    QTest.keyClick(c, Qt.Key.Key_Backspace)
    assert len(c._poly_pts) == 2 and c.roi_mask.all()
    c.close()
