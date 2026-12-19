"""Material masks learned from painted strokes."""
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from strainx.core import roi_paint
from strainx.core.analysis import DICAnalysis
from strainx.core.roi_layers import LayerEngine
from strainx.core.roi_timeline import generate


def frame(shift, padding=0):
    """Dark air, a textured material block that moves, and a smooth grey tool."""
    rng = np.random.default_rng(shift)
    image = rng.normal(40, 2, (240, 320))
    material = np.zeros(image.shape, bool)
    material[160:] = True
    material[60:160, 90+shift:150+shift] = True
    image[material] = rng.normal(130, 35, material.sum())
    image[20:150, 250:] = rng.normal(125, 2, (130, 70))
    image = np.clip(image, 5, 255)
    if padding:
        image[:, :padding] = 0
        image[:padding] = 0
        material[:, :padding] = False
    return np.uint8(image), material


def strokes(shift=0):
    labels = np.zeros((240, 320), np.uint8)
    labels[190:200, 20:300] = roi_paint.MATERIAL
    labels[70:150, 115+shift:123+shift] = roi_paint.MATERIAL
    labels[30:40, 20:200] = roi_paint.AIR
    labels[60:150, 40:48] = roi_paint.AIR
    labels[40:130, 280:290] = roi_paint.TOOL
    return labels


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def sequence(tmp_path, count=3, **kwargs):
    paths = []
    for i in range(count):
        paths.append(str(tmp_path / f"frame_{i}.png"))
        assert cv2.imwrite(paths[-1], frame(i*8, **kwargs)[0])
    a = DICAnalysis()
    a.set_reference(paths[0])
    for path in paths[1:]:
        a.add_deformed(path)
    a.set_full_roi()
    a.params.dynamic_roi = "Layers"
    return a


def paint_layer(labels, index=0, shape=(240, 320)):
    return dict(name="Material", enabled=True, include=np.zeros(shape, bool), exclude=np.zeros(shape, bool),
                config=dict(id="paint", method="Paint", operation="Intersect",
                            strokes={str(index): roi_paint.encode_labels(labels)}))


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "prefs.json"))


def test_labels_round_trip_and_reject_another_size():
    labels = strokes()
    text = roi_paint.encode_labels(labels)
    np.testing.assert_equal(roi_paint.decode_labels(text, labels.shape), labels)
    assert not roi_paint.decode_labels(None, labels.shape).any()
    with pytest.raises(ValueError):
        roi_paint.decode_labels(text, (10, 10))


def test_strokes_on_one_frame_segment_later_frames(tmp_path):
    a = sequence(tmp_path, 4)
    a.fixed_layers = [paint_layer(strokes())]
    masks = generate(a, "Independent", .3, lambda n: None, lambda: False)
    for i in range(4):
        assert iou(masks.mask(i), frame(i*8)[1]) > .93


def test_preview_engine_matches_review_after_unrelated_training(tmp_path):
    a = sequence(tmp_path)
    a.fixed_layers = [paint_layer(strokes())]
    baked = generate(a, "Independent", .3, lambda n: None, lambda: False)
    engine = LayerEngine(a.strain_reference_image())
    # Earlier strokes and OpenCV random draws must leave no trace on the result.
    engine.compose([paint_layer(np.fliplr(strokes()).copy())], a.frame_image(1), 1, a, 0, False)
    cv2.randu(np.zeros((9, 9), np.uint8), 0, 255)
    for i in (2, 0, 1):
        mask, _, _ = engine.compose(a.fixed_layers, a.frame_image(i), i, a, None, False)
        np.testing.assert_equal(mask, baked.mask(i))


def test_stabilisation_padding_is_not_material(tmp_path):
    a = sequence(tmp_path, 2, padding=24)
    a.fixed_layers = [paint_layer(strokes())]
    mask = generate(a, "Independent", .3, lambda n: None, lambda: False).mask(1)
    assert not mask[:, :24].any()
    assert iou(mask, frame(8, 24)[1]) > .9


def test_correction_on_another_frame_retrains(tmp_path):
    a = sequence(tmp_path)
    labels = strokes()
    labels[labels == roi_paint.TOOL] = 0
    layer = paint_layer(labels)
    engine = LayerEngine(a.strain_reference_image())
    tool = np.s_[30:140, 260:310]
    run = lambda: engine.compose([layer], a.frame_image(2), 2, a, 0, False)[0]
    before = run()[tool].mean()
    fix = np.zeros_like(labels)
    fix[40:130, 280:290] = roi_paint.TOOL
    layer["config"]["strokes"]["2"] = roi_paint.encode_labels(fix)
    assert run()[tool].mean() < .05 and run()[tool].mean() <= before


@pytest.mark.parametrize("winner, loser", [(roi_paint.TOOL, roi_paint.MATERIAL),
                                           (roi_paint.MATERIAL, roi_paint.AIR)])
def test_a_big_stroke_outweighs_dots_on_the_same_surface(tmp_path, winner, loser):
    a = sequence(tmp_path, 2)
    labels = strokes()
    labels[:, 250:] = 0
    labels[40:130, 275:295] = winner
    # Away from the edges, which look different and so may keep a label of their own.
    for y in (60, 85, 110):
        labels[y:y+4, 300:304] = loser
    a.fixed_layers = [paint_layer(labels)]
    mask = generate(a, "Independent", .3, lambda n: None, lambda: False).mask(1)
    kept = mask[30:140, 260:310].mean()
    assert kept > .9 if winner == roi_paint.MATERIAL else kept < .1


def test_stray_dots_barely_change_the_mask():
    first, later = (np.float32(frame(i)[0]) / 255 for i in (0, 8))
    trained, shown = roi_paint.prepare(first), roi_paint.prepare(later)
    scores = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        labels = strokes()
        for x, y in zip(rng.integers(15, 80, 8), rng.integers(45, 150, 8)):
            if not labels[y-1:y+2, x-1:x+2].any():      # accidental clicks in the air
                labels[y-1:y+2, x-1:x+2] = roi_paint.MATERIAL
        model = roi_paint.PaintModel({"0": roi_paint.encode_labels(labels)}, labels.shape, lambda i: trained)
        scores.append(iou(model.mask(shown, labels.shape), frame(8)[1]))
    assert np.mean(scores) > .95, scores


@pytest.mark.parametrize("radius", [2, 5])
def test_one_click_on_a_new_surface_still_counts(tmp_path, radius):
    a = sequence(tmp_path, 2)
    labels = strokes()
    labels[labels == roi_paint.TOOL] = 0
    cv2.circle(labels, (285, 85), radius, roi_paint.TOOL, -1)
    a.fixed_layers = [paint_layer(labels)]
    mask = generate(a, "Independent", .3, lambda n: None, lambda: False).mask(1)
    assert mask[30:140, 260:310].mean() < .1


def test_incomplete_strokes_leave_the_stack_unchanged(tmp_path):
    a = sequence(tmp_path)
    only_material = np.where(strokes() == roi_paint.MATERIAL, roi_paint.MATERIAL, 0).astype(np.uint8)
    a.fixed_layers = [paint_layer(only_material)]
    assert a.reference_analysis_mask().all()


def test_strokes_on_a_frame_that_is_not_loaded_are_reported(tmp_path):
    a = sequence(tmp_path)
    a.fixed_layers = [paint_layer(strokes(), index=9)]
    with pytest.raises(ValueError, match="Frame 9 .* not loaded"):
        a.reference_analysis_mask()


def test_page_paints_undoes_saves_and_reopens(tmp_path):
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.image_canvas import ROITool
    from strainx.ui.pages.dynamic_roi_page import DynamicROIPage
    app = QApplication.instance() or QApplication([])
    a = sequence(tmp_path)
    page = DynamicROIPage(SimpleNamespace(analysis=a, go_roi=lambda: None, go_params=lambda: None))
    page.resize(1300, 800)
    page.show()
    page.on_enter()

    def settle():
        for _ in range(1000):
            if page._layer_job is None and not page._refresh_timer.isActive():
                return
            QTest.qWait(10)
        raise AssertionError("Preview did not finish")

    def stroke(*points):
        c = page._canvas
        at = lambda x, y: QPoint(round(x*c._zoom + c._pan_x), round(y*c._zoom + c._pan_y))
        QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=at(*points[0]))
        for p in points[1:]:
            # QTest.mouseMove sends no pressed button, so finish with the release point.
            QTest.mouseMove(c, at(*p))
        QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=at(*points[-1]))

    try:
        boundary_brush = page._canvas._erase_radius
        page._paint_btn.click()
        assert page._painting() and page._canvas._tool == ROITool.BRUSH
        assert page._canvas._erase_radius < boundary_brush
        assert page._operation.currentText() == "Intersect"
        assert not page._edit_boundary_btn.isVisible() and page._paint_panel.isVisible()
        stroke((20, 195), (300, 195))
        stroke((119, 75), (119, 150))
        settle()
        assert a.reference_analysis_mask().all()        # nothing to compare with yet
        page._on_continue()
        assert a.approved_masks is None and "before review" in page._stats.text()
        page._paint_buttons[2].click()
        assert page._canvas.roi_mask is None            # material strokes belong to another class
        stroke((20, 35), (200, 35))
        page._shortcuts["paint_tool"].activated.emit()
        stroke((285, 45), (285, 125))
        settle()
        assert iou(page._decision_overlay == 4, frame(0)[1]) > .8
        shown = a.reference_analysis_mask()
        assert iou(shown, frame(0)[1]) > .93

        page._frame_slider.setValue(2)
        settle()
        assert page._canvas.roi_mask is None            # strokes stay on their own frame
        stroke((100, 35), (220, 35))
        settle()
        assert set(a.fixed_layers[0]["config"]["strokes"]) == {"0", "2"}
        page._undo()
        settle()
        assert set(a.fixed_layers[0]["config"]["strokes"]) == {"0"}
        page._frame_slider.setValue(0)
        page._undo()
        settle()
        assert 3 not in roi_paint.painted_classes(a.fixed_layers[0]["config"]["strokes"], (240, 320))
        page._undo(True)
        settle()
        np.testing.assert_equal(a.reference_analysis_mask(), shown)

        next(b for b in page._paint_panel.findChildren(type(page._paint_btn))
             if b.text() == "Draw tool shape").click()
        assert [layer["name"] for layer in a.fixed_layers] == ["Material", "Tool"]
        assert page._canvas._tool == ROITool.POLYGON and page._canvas._erase_radius == boundary_brush
        area = np.zeros((240, 320), bool)
        area[:151, 245:] = True
        c = page._canvas
        # The tool runs off the picture, so two corners are clicked outside it.
        for x, y in ((245, -5), (245, 150), (330, 150), (330, -5)):
            QTest.mouseClick(c, Qt.MouseButton.LeftButton,
                             pos=QPoint(round(x*c._zoom + c._pan_x), round(y*c._zoom + c._pan_y)))
        QTest.keyClick(c, Qt.Key.Key_Return)
        settle()
        drawn = a.fixed_layers[1]["exclude"]
        assert iou(drawn, area) > .97
        area = drawn
        expected = a.reference_analysis_mask()
        np.testing.assert_equal(expected, shown & ~area)

        # Switching the method away and back keeps the strokes.
        page._paint_btn.click()
        assert len(a.fixed_layers) == 2
        page._method.setCurrentText("Contrast")
        assert not page._painting()
        page._method.setCurrentText("Paint")
        settle()
        np.testing.assert_equal(a.reference_analysis_mask(), expected)
        page.on_leave()
    finally:
        page.close()

    saved = str(tmp_path / "paint.h5")
    a.export_hdf5(saved)
    b = DICAnalysis()
    b.load_hdf5(saved)
    try:
        np.testing.assert_equal(b.reference_analysis_mask(), expected)
    finally:
        b._release_loaded_hdf5()
