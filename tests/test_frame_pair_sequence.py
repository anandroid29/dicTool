import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QPushButton


ROOT = os.path.dirname(os.path.dirname(__file__))
STRAINX = os.path.join(ROOT, "src")
if STRAINX not in sys.path:
    sys.path.insert(0, STRAINX)

from strainx.core.analysis import DICAnalysis, PairResult
from strainx.core.rg_dic import DICParams
from strainx.core.temporal import TemporalResultSequence, save_temporal_result
from strainx.ui.pages.frame_pair_dialog import FramePairDialog
from strainx.ui.pages.results_page import ResultsPage
from strainx.ui.pages.video_export_dialog import VideoExportDialog
from strainx.ui.render import PanelSpec
from strainx.ui.video_export import ExportSpec, ViewRenderer, export_video
from strainx.ui.wizard import Wizard


APP = QApplication.instance() or QApplication([])


def _wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        APP.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    APP.processEvents()
    return bool(predicate())


def test_only_consecutive_blocks_are_offered():
    dialog = FramePairDialog(11, fps=1000.0)
    dialog._bulk_span.setValue(3)
    assert dialog.pairs() == [(0, 2), (3, 5), (6, 8)]
    assert "Frames 10–11 excluded" in dialog._range_note.text()
    assert not any("sliding" in b.text().lower() for b in dialog.findChildren(QPushButton))
    dialog.close()


def test_bulk_non_overlapping_pairs_are_contiguous_without_skips():
    dialog = FramePairDialog(10, fps=1000.0)
    dialog._bulk_from.setValue(1)
    dialog._bulk_to.setValue(10)
    dialog._bulk_span.setValue(3)

    dialog._rebuild_pairs()

    assert dialog.pairs() == [(0, 2), (3, 5), (6, 8)]
    assert dialog.sequence_mode() == "frame_mean"
    dialog.close()


def test_average_uses_original_fit_and_covers_all_100_frames():
    dialog = FramePairDialog(100, fps=30, strain_window=3, grid_spacing=4)
    dialog._bulk_span.setValue(2)
    assert dialog.strain_window() == 4
    assert len(dialog.pairs()) == 50
    assert dialog.pairs()[-1] == (98, 99)
    assert dialog._range_note.isHidden()
    dialog._bulk_to.setValue(1)
    assert not dialog._ok_btn.isEnabled()
    dialog.close()


def _increment(shape, radius, spacing, u_at_grid, v_at_grid):
    u = np.full(shape, np.nan, dtype=np.float32)
    v = np.full(shape, np.nan, dtype=np.float32)
    ys = np.arange(radius, shape[0] - radius, spacing)
    xs = np.arange(radius, shape[1] - radius, spacing)
    gx, gy = np.meshgrid(xs, ys)
    u[gy, gx] = u_at_grid(gx, gy)
    v[gy, gx] = v_at_grid(gx, gy)
    valid = np.isfinite(u) & np.isfinite(v)
    nan = np.full(shape, np.nan, dtype=np.float32)
    return PairResult(
        image_path="synthetic",
        u=u,
        v=v,
        Exx=nan,
        Exy=nan,
        Eyy=nan,
        Eeff=nan,
        du_dx=nan,
        du_dy=nan,
        dv_dx=nan,
        dv_dy=nan,
        corr=nan,
        valid=valid,
    )


def test_pair_green_lagrange_uses_selected_history_endpoint(monkeypatch):
    shape, radius, spacing = (81, 81), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=10)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis.fps = 1000.0

    stretch = 0.01
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: stretch * x,
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame, frame]
    captured = {}

    def selected_history(_window, use_gpu=False, progress_cb=None,
                         cancel_flag=None, min_frame=None, max_frame=None):
        captured["range"] = (min_frame, max_frame)
        return tuple({
            name: np.full(shape, 0.1 * index + 0.01 * offset,
                          dtype=np.float32)
            for offset, name in enumerate(
                ("Exx_gl", "Eyy_gl", "Exy_gl", "Eeff_gl"))
        } for index in range(max_frame + 1))

    monkeypatch.setattr(
        analysis, "_temporal_accumulated_strains", selected_history)

    pair = analysis.pair_kinematics(0, 3)
    assert captured["range"] == (1, 3)
    assert np.nanmedian(pair.Exx_gl) == pytest.approx(0.3)


def test_pair_rigid_translation_has_zero_green_lagrange_strain():
    shape, radius, spacing = (81, 81), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=10)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis.fps = 1000.0
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.4, dtype=float),
        lambda _x, y: np.full_like(y, -0.2, dtype=float),
    )
    analysis.results = [frame, frame, frame, frame]

    pair = analysis.pair_kinematics(0, 3)

    assert np.nanmax(np.abs(pair.Exx_gl)) < 1e-6
    assert np.nanmax(np.abs(pair.Exy_gl)) < 1e-6
    assert np.nanmax(np.abs(pair.Eyy_gl)) < 1e-6


def test_pair_rate_comes_from_composed_end_to_end_motion():
    from strainx.core.strain import compute_velocity_strains

    shape, radius, spacing = (81, 81), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=10)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis.fps = 1000.0

    frames = []
    stretches = (0.0, 0.01, -0.01, 0.004)
    for stretch in stretches:
        frame = _increment(
            shape, radius, spacing,
            lambda x, _y, amount=stretch: amount * x,
            lambda _x, y: np.zeros_like(y, dtype=float),
        )
        frames.append(frame)
    analysis.results = frames

    pair = analysis.pair_kinematics(0, 3)
    values = pair.Exx_rate[np.isfinite(pair.Exx_rate)]

    # Pair 0→3 consumes increments 1..3.  Rate is Grad(U_total)/dt, where the
    # total material map is composed multiplicatively.
    total_f11 = np.prod([1.0 + value for value in stretches[1:]])
    expected = (total_f11 - 1.0) / pair.elapsed
    assert np.median(values) == pytest.approx(expected, rel=2e-3, abs=2e-3)
    direct = compute_velocity_strains(
        np.asarray(pair.Vx), np.asarray(pair.Vy), np.asarray(pair.valid),
        10, spacing)
    for name in ("Exx_rate", "Exy_rate", "Eyy_rate", "Eeff_rate"):
        assert np.allclose(
            np.asarray(getattr(pair, name)), np.asarray(direct[name]),
            rtol=3e-3, atol=2e-5, equal_nan=True)


def test_changed_pair_window_refits_spatial_strain_and_rate(monkeypatch):
    from strainx.core import strain as strain_module

    shape, radius, spacing = (61, 61), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis.fps = 1000.0
    analysis.results = [
        _increment(
            shape, radius, spacing,
            lambda x, _y: 0.001 * x,
            lambda _x, y: np.zeros_like(y, dtype=float),
        ) for _ in range(3)
    ]
    original = strain_module.compute_velocity_strains
    calls = []

    def recording_fit(*args, **kwargs):
        calls.append((args[3], kwargs.get("use_gpu", False)))
        return original(*args, **kwargs)

    monkeypatch.setattr(strain_module, "compute_velocity_strains", recording_fit)
    result = analysis.pair_kinematics(0, 2, strain_window=15)

    # Pair 0→2 has two selected history increments. A third fit differentiates
    # the temporally averaged velocity itself.
    assert calls == [
        (15, False), (15, False), (15, False)]
    assert np.isfinite(result.Exx_rate).any()
    assert np.isfinite(result.Exx_gl).any()


def test_temporal_history_stops_at_selected_pair_endpoint():
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis.results = [
        _increment(
            shape, radius, spacing,
            lambda x, _y: 0.001 * x,
            lambda _x, y: np.zeros_like(y, dtype=float),
        ) for _ in range(8)
    ]
    messages = []

    analysis.pair_kinematics(
        0, 2, strain_window=9,
        progress_cb=lambda _fraction, message: messages.append(message))

    history = [message for message in messages
               if message.startswith("Strain history")]
    assert history == [
        "Strain history 1/2", "Strain history 2/2"]


def test_bulk_hides_rates_until_each_averaged_velocity_is_derived(monkeypatch):
    from strainx.core import strain as strain_module

    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: 0.001 * x,
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame, frame]
    events = []
    original_pair = analysis.pair_kinematics
    original_fit = strain_module.compute_velocity_strains
    first_started = threading.Event()
    allow_first = threading.Event()
    second_started = threading.Event()
    allow_second = threading.Event()
    fit_count = [0]

    def record_pair(a, b, **kwargs):
        events.append(("velocity", a, b))
        return original_pair(a, b, **kwargs)

    def controlled_fit(*args, **kwargs):
        fit_count[0] += 1
        events.append(("rate", fit_count[0]))
        if fit_count[0] == 1:
            first_started.set()
            assert allow_first.wait(2.0)
        elif fit_count[0] == 2:
            second_started.set()
            assert allow_second.wait(2.0)
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(analysis, "pair_kinematics", record_pair)
    monkeypatch.setattr(strain_module, "compute_velocity_strains", controlled_fit)
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._pair_list = [(0, 2), (1, 3)]
    page._pair_mode = True
    page._pair_sequence_mode = "sliding"
    page._pair_strain_window = 9
    page._begin_pair_bulk()

    try:
        assert _wait_until(first_started.is_set)
        assert len(page._pair_rate_ready) == 2
        assert page._pair_store[0].Exx_rate.values.size == 0
        assert page._pair_store[1].Exx_rate.values.size == 0

        allow_first.set()
        assert _wait_until(second_started.is_set)
        assert _wait_until(lambda: 0 in page._pair_bulk_ready)
        saved_first = page._pair_store[0]
        assert np.isfinite(saved_first.Exx_rate.values).any()
        assert page._pair_store[1].Exx_rate.values.size == 0
        assert page._pair_avg is not None
        assert np.allclose(
            np.asarray(page._pair_avg.Exx_rate),
            np.asarray(saved_first.Exx_rate), equal_nan=True)
        direct = original_fit(
            np.asarray(saved_first.Vx), np.asarray(saved_first.Vy),
            np.asarray(saved_first.valid), 9, spacing)
        assert np.allclose(
            np.asarray(saved_first.Exx_rate), direct["Exx_rate"],
            rtol=3e-3, atol=2e-5, equal_nan=True)

        allow_second.set()
        assert _wait_until(lambda: len(page._pair_bulk_ready) == 2)
        assert [event[0] for event in events] == [
            "velocity", "velocity", "rate", "rate"]
    finally:
        allow_first.set()
        allow_second.set()
        page._invalidate_pair_jobs()
        page._pair_pool.waitForDone(3000)
        page.close()


def test_results_pair_sequence_keeps_timeline_and_restores_single_frame():
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    analysis.fps = 1000.0
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.1, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame, frame]
    analysis.def_paths = []
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._single_frame_before_pairs = 2
    page._pair_list = [(0, 2), (1, 3)]
    page._pair_mode = True
    page._slider.setMaximum(1)
    page._sync_pair_ui()

    page._slider.setValue(1)
    page._scrub_timer.stop()
    page._scrub_timer.timeout.emit()

    assert page._slider.isEnabled()
    assert page._play_btn.isEnabled()
    assert _wait_until(lambda: page._pair_avg is not None)
    assert page._pair_avg.pair_start == 1
    assert page._pair_avg.pair_end == 3
    assert "Pair 2 / 2" in page._frame_lbl.text()

    generation = page._pair_generation
    retained_pairs = list(page._pair_list)
    page._clear_pair_average()

    assert not page._pair_mode
    assert page._pair_generation == generation
    assert page._pair_list == retained_pairs
    assert page._slider.maximum() == 3
    # Leaving temporal mode stays on the endpoint image of the selected pair.
    assert page._slider.value() == 3

    page._resume_pair_sequence()
    assert page._pair_mode
    assert page._slider.value() == 1
    assert _wait_until(lambda: page._pair_avg is not None)
    assert page._pair_avg.pair_start == 1

    page._discard_pair_data()
    assert not page._pair_list
    assert page._pair_generation == generation + 1
    page._pair_pool.waitForDone(3000)
    page.close()


def test_temporal_mode_streakline_uses_the_pair_endpoint():
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    analysis.fps = 1000.0
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.1, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame, frame]
    analysis.def_paths = []
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._pair_list = [(0, 2), (1, 3)]
    page._pair_mode = True
    page._frame = 1
    page._canvas.set_markers([(radius, radius)])
    page._streak_chk.blockSignals(True)
    page._streak_chk.setChecked(True)
    page._streak_chk.blockSignals(False)
    page._render_trajectories(1)

    assert page._trajectory_source_index(1) == 3
    assert _wait_until(lambda: len(page._canvas._streak_paths) == 1)
    trajectories, _draw_points = next(iter(page._traj_cache.values()))
    assert len(trajectories[0]["points"]) == 5
    assert trajectories[0]["points"][-1][0] == pytest.approx(radius + 0.4)
    page._pair_pool.waitForDone(3000)
    page.close()


def test_unmappable_marker_stays_at_click_and_starts_on_current_frame(monkeypatch):
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    analysis.results = [
        _increment(shape, radius, spacing,
                   lambda x, _y: np.full_like(x, 0.1, dtype=float),
                   lambda _x, y: np.zeros_like(y, dtype=float))
        for _ in range(4)]
    analysis.def_paths = []
    monkeypatch.setattr(analysis, "reference_from_current", lambda *_, **__: None)
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._frame = 2
    page._streak_chk.setChecked(True)

    page._on_marker_requested(17.25, 23.75)

    assert page._canvas.markers == [(17.25, 23.75)]
    assert page._marker_specs() == [(17.25, 23.75, 3)]
    drawn = page._canvas._marker_render_pt(0)
    assert (drawn.x(), drawn.y()) == pytest.approx((17.25, 23.75))
    assert analysis.marker_positions(page._marker_specs(), 1) == [None]
    assert analysis.marker_positions(page._marker_specs(), 2)[0] == pytest.approx(
        (17.25, 23.75))
    page._pair_pool.waitForDone(3000)
    page.close()


def test_marker_graph_offers_all_families_and_computes_on_demand():
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    analysis.results = [
        _increment(shape, radius, spacing,
                   lambda x, _y: np.full_like(x, 0.1, dtype=float),
                   lambda _x, y: np.zeros_like(y, dtype=float))
        for _ in range(3)]
    analysis.def_paths = []
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._canvas.set_markers([(radius, radius), (radius + spacing, radius)])
    page._show_marker_history()
    dialog = page._marker_plot_dialog

    assert [dialog.group_combo.itemText(i) for i in range(dialog.group_combo.count())] == [
        "Position", "Velocity", "Strain", "Strain rate"]
    assert dialog.marker_list.count() == 2
    assert _wait_until(lambda: dialog.update_btn.isEnabled())
    assert len(dialog.figure.axes) == 2
    assert dialog.figure.axes[-1].get_xlabel() == "Time [s]"
    dialog.close()
    page._pair_pool.waitForDone(3000)
    page.close()


def test_results_export_menu_groups_output_formats():
    page = ResultsPage(SimpleNamespace(analysis=DICAnalysis(), new_session=lambda: None))
    actions = [a.text() for a in page._export_btn.menu().actions() if not a.isSeparator()]
    assert len(actions) == 4
    assert sum("CSV" in a for a in actions) == 2
    assert any("HDF5" in a for a in actions)
    assert any("Video" in a for a in actions)
    page.close()


def test_video_export_selects_sequences_and_custom_labels_per_panel():
    dialog = VideoExportDialog(
        {"u": ("Horizontal displacement", "px")}, ["turbo"], 20,
        "u", "turbo", source_size=(1920, 1080),
        temporal_n_frames=7, default_sequence="temporal")

    assert (dialog.cell_w.value(), dialog.cell_h.value()) == (1920, 1080)
    first = dialog._editors[0]
    assert first.result_sequence.currentData() == "temporal"
    assert first.result_sequence.currentText() == "Temporal result sequence"
    assert (dialog.first.maximum(), dialog.last.maximum()) == (7, 7)
    first.custom_label.setText("Measured displacement")
    assert dialog.spec().panels[0].result_sequence == "temporal"
    assert dialog.spec().panels[0].label == "Measured displacement"
    first.result_sequence.setCurrentIndex(
        first.result_sequence.findData("standard"))
    assert (dialog.first.maximum(), dialog.last.maximum()) == (20, 20)
    dialog.cols.setValue(2)
    second = dialog._editors[1]
    second.content.setCurrentIndex(second.content.findData("field"))
    second.result_sequence.setCurrentIndex(
        second.result_sequence.findData("temporal"))
    assert (dialog.first.maximum(), dialog.last.maximum()) == (7, 7)
    spec = dialog.spec()
    assert [panel.result_sequence for panel in spec.panels] == [
        "standard", "temporal"]
    choices = [first.content.itemData(i)
               for i in range(first.content.count())]
    assert "streaklines" not in choices
    assert "image" in choices
    assert first.streaks.text() == "Overlay streaklines"
    dialog.close()


def test_streakline_toggle_never_traces_on_the_ui_thread(monkeypatch):
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.1, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame]
    analysis.def_paths = []
    original = analysis.get_trajectories_from_seeds

    def delayed_trace(*args, **kwargs):
        time.sleep(0.15)
        return original(*args, **kwargs)

    monkeypatch.setattr(analysis, "get_trajectories_from_seeds", delayed_trace)
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._frame = 2
    page._canvas.set_markers([(radius, radius)])
    assert not page._canvas.show_marker_heads

    started = time.monotonic()
    page._streak_chk.setChecked(True)
    returned_in = time.monotonic() - started

    assert returned_in < 0.1
    assert page._canvas.show_marker_heads
    assert len(page._canvas._streak_paths) == 0
    assert _wait_until(lambda: len(page._canvas._streak_paths) == 1)

    # Disabling streaklines hides the visual head and label, but retains the
    # seed so enabling the feature again can retrace it.
    page._streak_chk.setChecked(False)
    assert not page._canvas.show_marker_heads
    assert page._canvas.markers == [(radius, radius)]
    page._streak_chk.setChecked(True)

    # Clearing while a different path is still running must not let that stale
    # worker completion put a deleted marker back on the canvas.
    page._canvas.set_markers([(radius + spacing, radius)])
    page._canvas.clear_markers()
    assert _wait_until(lambda: page._traj_active_request is None)
    assert len(page._canvas._streak_paths) == 0
    page._pair_pool.waitForDone(3000)
    page.close()


def test_pair_calculation_is_queued_without_blocking_the_ui(monkeypatch):
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    analysis.fps = 1000.0
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.1, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame]
    analysis.def_paths = []
    original = analysis.pair_kinematics
    received_windows = []

    def delayed_pair(a, b, strain_window=None, use_gpu=False,
                     progress_cb=None, cancel_flag=None,
                     include_strain=True, include_rate=True):
        received_windows.append(strain_window)
        time.sleep(0.15)
        return original(
            a, b, strain_window=strain_window, use_gpu=use_gpu,
            progress_cb=progress_cb, cancel_flag=cancel_flag,
            include_strain=include_strain, include_rate=include_rate)

    monkeypatch.setattr(analysis, "pair_kinematics", delayed_pair)
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._pair_list = [(0, 2)]
    page._pair_mode = True
    page._pair_strain_window = 17

    started = time.monotonic()
    page._show_pair_average()
    returned_in = time.monotonic() - started

    assert returned_in < 0.1
    assert page._pair_avg is None
    assert _wait_until(lambda: page._pair_avg is not None)
    assert received_windows == [17]
    page._clear_pair_average()
    page._pair_pool.waitForDone(3000)
    page.close()


def test_new_session_cancels_temporal_worker_without_render_reentry(monkeypatch):
    wizard = Wizard()
    analysis = wizard.analysis
    shape, radius, spacing = (41, 41), 5, 5
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.1, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame]

    started = threading.Event()

    def waits_for_cancel(_a, _b, strain_window=None, use_gpu=False,
                         progress_cb=None, cancel_flag=None,
                         include_strain=True, include_rate=True):
        started.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not cancel_flag[0]:
            time.sleep(0.005)
        raise RuntimeError("Temporal calculation cancelled.")

    monkeypatch.setattr(analysis, "pair_kinematics", waits_for_cancel)
    page = wizard._results
    page._pair_list = [(0, 2)]
    page._pair_mode = True
    page._pair_sequence_mode = "sliding"
    page._pair_strain_window = 9
    page._begin_pair_bulk()
    assert started.wait(1.0)

    then = time.monotonic()
    wizard.new_session()
    elapsed = time.monotonic() - then

    assert elapsed < 0.1
    assert wizard._stack.currentIndex() == 0
    assert wizard.analysis is not analysis
    assert page._canvas.markers == []
    assert page._pair_pool.waitForDone(1000)
    wizard.close()


def test_temporal_global_colour_range_pools_the_whole_sequence(tmp_path):
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.1, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame]
    for name in ("Exx_rate", "Exy_rate", "Eyy_rate", "Eeff_rate",
                 "Exx_gl", "Exy_gl", "Eyy_gl", "Eeff_gl"):
        setattr(frame, name, np.where(frame.valid, 0.0, np.nan).astype(np.float32))
    second = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 10.0, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    for name in ("Exx_rate", "Exy_rate", "Eyy_rate", "Eeff_rate",
                 "Exx_gl", "Exy_gl", "Eyy_gl", "Eeff_gl"):
        setattr(second, name, np.where(second.valid, 0.0, np.nan).astype(np.float32))
    store_dir = tmp_path / "global_temporal"
    store_dir.mkdir()
    sequence = TemporalResultSequence(str(store_dir), [(0, 1), (0, 1)])
    save_temporal_result(sequence.path_for(0), frame)
    save_temporal_result(sequence.path_for(1), second)
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._pair_mode = True
    page._pair_list = [(0, 1), (0, 1)]
    page._pair_store = sequence
    page._pair_bulk_ready = {0, 1}
    page._field = "u"
    page._scale_global_rb.setChecked(True)
    page._pair_avg = sequence[0]

    first = np.where(frame.valid, frame.u, np.nan)
    page._apply_overlay(first)
    limits = page._temporal_global_range("u", 100.0)

    assert page._scale_global_rb.text() == "Global"
    assert limits == pytest.approx((0.1, 10.0))
    page._clear_pair_average()
    page.close()


def test_generated_temporal_sequence_bulk_precomputes_for_seeking():
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    analysis.fps = 1000.0
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.1, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame, frame]
    analysis.def_paths = []
    page = ResultsPage(SimpleNamespace(analysis=analysis, new_session=lambda: None))
    page._pair_list = [(0, 2), (1, 3)]
    page._pair_sequence_mode = "sliding"
    page._pair_mode = True
    page._slider.setMaximum(1)
    page._invalidate_pair_jobs()
    page._begin_pair_bulk()
    store = page._pair_store
    generation = page._pair_generation
    page._clear_pair_average()

    assert _wait_until(lambda: len(page._pair_bulk_ready) == 2, timeout=5.0)
    assert not page._pair_mode
    assert page._pair_generation == generation
    assert page._pair_store is store
    assert page._pair_store.completed_count() == 2
    assert page._export_progress.value() == 100

    page._resume_pair_sequence()
    page._pair_cache.clear()
    page._frame = 1
    loaded = page._pair_result_at(1)
    assert loaded is not None
    assert loaded.pair_start == 1
    assert loaded.pair_end == 3
    page._discard_pair_data()
    page._pair_pool.waitForDone(3000)
    page.close()


def test_hdf5_export_contains_complete_temporal_sequence(tmp_path):
    import h5py

    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis.fps = 1000.0
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.1, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame]
    pairs = [(0, 2)]
    store_dir = tmp_path / "temporal"
    store_dir.mkdir()
    sequence = TemporalResultSequence(str(store_dir), pairs)
    result = analysis.pair_kinematics(0, 2)
    save_temporal_result(sequence.path_for(0), result)
    output = tmp_path / "with_temporal.h5"

    analysis.export_hdf5(
        str(output), temporal_results=sequence, temporal_pairs=pairs,
        temporal_metadata={"mode": "sliding", "strain_window": 11})

    with h5py.File(output, "r") as handle:
        group = handle["temporal_sequence"]
        assert bool(group.attrs["complete"])
        assert int(group.attrs["schema"]) == 4
        assert group.attrs["strain_semantics"] == (
            "green_lagrange_history_of_temporally_averaged_frames")
        assert group.attrs["mode"] == "sliding"
        assert int(group.attrs["strain_window"]) == 11
        assert group["pairs"][:].tolist() == [[0, 2]]
        pair = group["pair_000000"]
        assert "u" in pair
        assert "Exx_rate" in pair
        assert "Exx_gl" in pair

    reopened = DICAnalysis()
    reopened.load_hdf5(str(output))
    assert reopened.temporal_pairs == pairs
    assert reopened.temporal_metadata["mode"] == "sliding"
    restored = reopened.temporal_results[0]
    assert restored.pair_start == 0
    assert restored.pair_end == 2
    assert np.isfinite(restored.Exx_gl.values).any()


def test_video_renderer_reads_temporal_results_and_pair_endpoint(tmp_path):
    shape, radius, spacing = (41, 41), 5, 5
    analysis = DICAnalysis()
    analysis.params = DICParams(
        subset_radius=radius, subset_spacing=spacing, strain_window=5)
    analysis._roi_mask = np.ones(shape, dtype=bool)
    analysis._ref_image = np.zeros(shape, dtype=float)
    analysis.fps = 1000.0
    frame = _increment(
        shape, radius, spacing,
        lambda x, _y: np.full_like(x, 0.2, dtype=float),
        lambda _x, y: np.zeros_like(y, dtype=float),
    )
    analysis.results = [frame, frame, frame]
    pair = analysis.pair_kinematics(0, 2)
    store_dir = tmp_path / "video_temporal"
    store_dir.mkdir()
    sequence = TemporalResultSequence(str(store_dir), [(0, 2)])
    save_temporal_result(sequence.path_for(0), pair)

    renderer = ViewRenderer(
        analysis, temporal_results=sequence, temporal_pairs=[(0, 2)],
        temporal_timeline=True)
    values, _unit = renderer.field_array(0, "u", "temporal")
    standard_values, _ = renderer.field_array(0, "u", "standard")

    assert renderer._source_index(0) == 2
    stored = np.nanmedian(np.asarray(sequence[0].u))
    factor, _ = analysis.calibration.factor_and_unit("u", "px")
    assert stored == pytest.approx(0.4, rel=1e-5)
    assert np.nanmedian(np.asarray(values)) == pytest.approx(
        stored * factor, rel=1e-5)
    assert np.nanmedian(np.asarray(standard_values)) == pytest.approx(
        0.2 * factor, rel=1e-5)

    spec = ExportSpec(
        panels=[PanelSpec(field="u", result_sequence="temporal",
                          background="Reference frame")],
        cell_w=96, cell_h=72, codec="PNG image sequence",
        first=0, last=0)
    output = export_video(
        analysis, spec, str(tmp_path / "temporal.png"),
        results=sequence, pairs=[(0, 2)])
    assert os.path.isfile(os.path.join(output, "frame_00000.png"))


def test_fixed_grid_block_means_match_samples_and_reload(tmp_path):
    from strainx.core.temporal import frame_mean
    a = DICAnalysis()
    a.fps = 100
    a._roi_mask = np.ones((12, 12), bool)
    a.results = []
    for value in (1., 5., 3., 7.):
        f = _increment((12, 12), 1, 1, lambda x, y: x*0 + value, lambda x, y: y*0)
        for name in ('Exx_rate','Exy_rate','Eyy_rate','Eeff_rate','Exx_gl','Exy_gl','Eyy_gl','Eeff_gl'):
            setattr(f, name, f.u.copy())
        a.results.append(f)
    a.results[0].valid[1, 1] = False
    result = frame_mean(a, 0, 1, [False])
    assert np.isnan(result.Eeff_rate[1,1])
    assert result.Eeff_rate[2,2] == 3
    assert result.Eeff_gl[2,2] == 5
    assert result.Vx[2,2] == 300
    assert result.elapsed == pytest.approx(.02)
    page = ResultsPage(SimpleNamespace(analysis=a, new_session=lambda: None))
    page._pair_list = [(0,1), (2,3)]
    page._pair_sequence_mode = 'frame_mean'
    page._pair_mode = True
    page._begin_pair_bulk()
    assert _wait_until(lambda: len(page._pair_bulk_ready) == 2)
    assert page._pair_store[1].Eeff_rate[2,2] == 5
    assert page._pair_avg.Eeff_rate[2,2] == 3
    assert 'Mean 1/2' in page._frame_lbl.text()
    path = str(tmp_path/'means.h5')
    a.export_hdf5(path, temporal_results=page._pair_store, temporal_pairs=page._pair_list,
                  temporal_metadata={'mode':'frame_mean'})
    b = DICAnalysis()
    b.load_hdf5(path)
    assert b.temporal_metadata['mode'] == 'frame_mean'
    assert b.temporal_metadata["motion_support"] == "any_observed"
    assert b.temporal_results[0].observed_motion[1, 1]
    assert not b.temporal_results[0].valid[1, 1]
    assert b.temporal_results[0].rate_support[2,2] == 2
    assert b.temporal_results[0].Eeff_rate[2,2] == 3
    assert b.temporal_results[0].Vx[2,2] == 300
    page.shutdown()
    page.close()


def test_export_layout_switch_does_not_reset_range_or_overlay_editors():
    dlg = VideoExportDialog({"u": ("Horizontal displacement", "px")}, ["turbo"], 20,
                            "u", "turbo")
    dlg.show()
    dlg.last.setValue(13)
    for n in (3, 1, 4, 1):
        dlg.cols.setValue(n)
        dlg._panel_select.setCurrentIndex(n - 1)
        APP.processEvents()
        assert dlg._panel_lay.count() == n
        assert [i for i, e in enumerate(dlg._editors) if e.isVisible()] == [n-1]
        assert dlg.last.value() == 13
    dlg.close()


def test_sweep_holds_only_complete_blocks(tmp_path):
    import h5py
    from strainx.core.parametric import ParametricCase, ParametricSweep
    path = tmp_path / "correlation.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs["fps"] = 10
        frames = handle.create_group("correlations")
        for index, value in enumerate((1, 3, 7, 9, 99)):
            frame = frames.create_group(f"frame_{index:06d}")
            frame.attrs["field_shape"] = (2, 2)
            frame.attrs["image_path"] = str(index)
            frame["valid_indices"] = [0, 1]
            frame["u"] = [value, value]
            frame["v"] = [0, 0]
    case = ParametricCase(path, 1, 1, 5, 1, 0)
    sweep = ParametricSweep([case], manifest_path=None, reference_image="",
                            strain_windows=(), temporal_spans=(2,))
    for i, expected, endpoint in ((1, 20, 1), (2, 20, 1), (3, 80, 3), (4, 80, 3)):
        field, image = sweep.frame_data(0, i, "Vx", temporal_span=2)
        assert image == str(endpoint)
        np.testing.assert_equal(field.values, [expected, expected])


def test_mean_rate_uses_shared_majority_and_preserves_endpoint():
    from strainx.core.temporal import frame_mean
    a = DICAnalysis()
    a.fps = 100
    a.results = []
    for value in (1., 3., 8., 100., 200.):
        f = _increment((12, 12), 1, 1, lambda x, y: x*0 + value, lambda x, y: y*0)
        for name in ('Exx_rate','Exy_rate','Eyy_rate','Eeff_rate','Exx_gl','Exy_gl','Eyy_gl','Eeff_gl'):
            setattr(f, name, f.u.copy())
        if value >= 100:
            f.Exy_rate[2, 2] = np.nan
        if value >= 8:
            f.valid[3, 3] = False
        a.results.append(f)
    mean = frame_mean(a, 0, 4, [False])
    assert mean.rate_support[2, 2] == 3
    assert mean.Eeff_rate[2, 2] == 4
    assert mean.Eeff_gl[2, 2] == 200
    assert np.isnan(mean.Eeff_rate[3, 3])


def test_enclosed_rate_preview_recovers_plane_only_with_motion_and_roi():
    from strainx.ui.render import enclosed_rate_preview
    y, x = np.indices((25, 25))
    field = (2*x + y).astype(float)
    field[4:7, 4:7] = np.nan
    field[:2, 14] = np.nan
    field[10:20, 10:20] = np.nan
    motion = np.ones_like(field, bool)
    roi = motion.copy()
    result, count = enclosed_rate_preview(field, motion, roi, 0, 1)
    assert count == 9 and result[5, 5] == 15
    assert np.isnan(field[5, 5]) and np.isnan(result[1, 14]) and np.isnan(result[14, 14])
    for mask in (motion, roi):
        mask[5, 5] = False
        assert enclosed_rate_preview(field, motion, roi, 0, 1)[1] == 0
        mask[5, 5] = True


def test_tensor_mean_cancels_reversal_and_keeps_motion_evidence(tmp_path):
    from strainx.core.temporal import frame_mean, load_temporal_result
    from strainx.core.strain import von_mises_equivalent
    a = DICAnalysis()
    a.fps = 100
    a.results = []
    for value in (2., -2., 1., -1., 0.):
        f = _increment((12, 12), 1, 1, lambda x, y: x*0 + value, lambda x, y: y*0)
        f.Exx_rate, f.Exy_rate, f.Eyy_rate = f.u, f.v, f.v
        f.Eeff_rate = von_mises_equivalent(f.u, f.v, f.v)
        if value != 0:
            f.valid[5, 5] = False
        a.results.append(f)
    scalar = frame_mean(a, 0, 4, [False])
    tensor = frame_mean(a, 0, 4, [False], tensor_first=True)
    assert scalar.Eeff_rate[4, 4] == pytest.approx(1.2 * 2 / np.sqrt(3))
    assert tensor.Eeff_rate[4, 4] == 0
    assert np.isnan(tensor.Eeff_rate[5, 5])
    assert not tensor.valid[5, 5] and tensor.observed_motion[5, 5]
    path = str(tmp_path / "block.npz")
    save_temporal_result(path, tensor)
    restored = load_temporal_result(path)
    assert restored.observed_motion[5, 5] and not restored.valid[5, 5]


def test_untracked_preview_never_overwrites_data_or_fills_roi_cut():
    from strainx.ui.render import enclosed_rate_preview
    data = np.full((31, 31), np.nan)
    data[1::2, 1::2] = 4.
    data[9:22:2, 9:22:2] = np.nan
    motion = np.isfinite(data)
    roi = np.ones_like(motion)
    assert enclosed_rate_preview(data, motion, roi, 1, 2)[1] == 0
    preview, n = enclosed_rate_preview(data, motion, roi, 1, 2, bridge_untracked=True)
    assert n == 49 and preview[15, 15] == 4 and np.isnan(data[15, 15])
    roi[15, 15] = False
    assert enclosed_rate_preview(data, motion, roi, 1, 2, bridge_untracked=True)[1] == 0
    roi[15, 15] = True
    roi[15, 16] = False
    assert enclosed_rate_preview(data, motion, roi, 1, 2, bridge_untracked=True)[1] == 0
