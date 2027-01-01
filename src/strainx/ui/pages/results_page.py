"""
results_page.py — Step 6: Results viewer with correct frame synchronisation.

Critical fix: every time the temporal scrubber moves to frame N, we:
  1. Load the actual deformed image for frame N and set it as the canvas background
  2. Render the selected field (strain rate by default) as a semi-transparent overlay
  3. Update the colorbar and statistics panel

This is the correct behaviour — the canvas must show the deformed frame,
not the fixed reference image.
"""
from __future__ import annotations
import os
import shutil
import tempfile
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Optional
import numpy as np
from PyQt6.QtCore import (
    Qt, QTimer, pyqtSlot, QThread, pyqtSignal, QObject, QRunnable, QThreadPool,
)
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QDialog,
    QSlider, QComboBox, QCheckBox, QFrame, QSizePolicy, QScrollArea,
    QFileDialog, QMessageBox, QSpinBox, QToolButton, QProgressBar,
    QListWidget, QListWidgetItem, QGridLayout, QDoubleSpinBox,
    QRadioButton, QButtonGroup, QMenu,
)

from strainx.core.stats import field_summary, robust_limits
from strainx.core.compact_field import finite_values, CompactField
from strainx.core.units import LENGTH_UNIT_ORDER
from strainx.ui import render
from strainx.ui.components import ResultColorBar
from strainx.ui.render import RangeSpec
from strainx.ui.result_controls import (
    CMAPS, DEFAULT_CMAP, DEFAULT_COVERAGE_TEXT, FieldFamilySelector,
    RESULT_FIELDS as FIELDS, RESULT_FIELD_GROUPS as FIELD_GROUPS,
    field_short as _field_short,
)

if TYPE_CHECKING:
    from strainx.ui.wizard import Wizard

from strainx.ui.image_canvas import ImageCanvas, marker_color

from strainx.ui.theme import (
    C_ACCENT, C_BORDER, C_CARD, C_RAISED, C_SUCCESS,
    C_SURFACE, C_TEXT, C_TEXT2, C_TEXT3,
)



_ACCUMULATED_STRAIN_FIELDS = {
    "Exx_inf", "Eyy_inf", "Exy_inf", "Gxy_inf", "Eeff_inf",
    "Exx_gl", "Eyy_gl", "Exy_gl", "Gxy_gl", "Eeff_gl",
}

def _interpolate_between_subset_centres(
        arr: np.ndarray, x: int, y: int, spacing: int, origin: int
        ) -> Optional[float]:
    """Bilinearly interpolate a sparse regular-grid field at ``(x, y)``.

    Every contributing subset centre must contain a finite value.  This is
    deliberately stricter than nearest-neighbour filling: a failed correlation,
    dynamic-ROI hole, or specimen boundary must not be painted over with an
    apparently trustworthy number.
    """
    if arr is None or arr.ndim != 2:
        return None
    h, w = arr.shape
    if not (0 <= x < w and 0 <= y < h):
        return None

    s = max(1, int(spacing))
    o = int(origin)
    gx = (x - o) / s
    gy = (y - o) / s
    ix0, ix1 = int(np.floor(gx)), int(np.ceil(gx))
    iy0, iy1 = int(np.floor(gy)), int(np.ceil(gy))

    # A missing value at an actual subset centre is a failed/unsupported
    # measurement, not a gap that interpolation is allowed to conceal.
    if ix0 == ix1 and iy0 == iy1:
        sample = arr[y, x]
        return float(sample) if np.isfinite(sample) else None

    x0, x1 = o + ix0 * s, o + ix1 * s
    y0, y1 = o + iy0 * s, o + iy1 * s
    if x0 < 0 or x1 >= w or y0 < 0 or y1 >= h:
        return None

    x_terms = [(x0, 1.0)] if x0 == x1 else [
        (x0, (x1 - x) / s), (x1, (x - x0) / s)]
    y_terms = [(y0, 1.0)] if y0 == y1 else [
        (y0, (y1 - y) / s), (y1, (y - y0) / s)]

    value = 0.0
    for sy, wy in y_terms:
        for sx, wx in x_terms:
            sample = arr[sy, sx]
            if not np.isfinite(sample):
                return None
            value += float(sample) * wx * wy
    return value if np.isfinite(value) else None


class ExportWorker(QThread):
    finished_export = pyqtSignal(bool, str)
    progress_export = pyqtSignal(int)

    def __init__(self, analysis, path, temporal_results=None,
                 temporal_pairs=None, temporal_metadata=None, parent=None):
        super().__init__(parent)
        self.analysis = analysis
        self.path = path
        self.temporal_results = temporal_results
        self.temporal_pairs = temporal_pairs
        self.temporal_metadata = dict(temporal_metadata or {})

    def run(self):
        try:
            def prog_cb(frac):
                self.progress_export.emit(int(frac * 100))
            self.analysis.export_hdf5(
                self.path, progress_cb=prog_cb,
                temporal_results=self.temporal_results,
                temporal_pairs=self.temporal_pairs,
                temporal_metadata=self.temporal_metadata)
            self.finished_export.emit(True, self.path)
        except Exception as e:
            self.finished_export.emit(False, str(e))


class _VideoWorker(QThread):
    """Renders and writes the export off the GUI thread.

    Safe to do here precisely because rendering is pure numpy/OpenCV -- no
    QPixmap or QWidget is touched, so there is no thread-affinity problem.
    """
    progress = pyqtSignal(int)
    done = pyqtSignal(bool, str)

    def __init__(self, analysis, spec, path, markers,
                 temporal_results=None, temporal_pairs=None, parent=None):
        super().__init__(parent)
        self._analysis = analysis
        self._spec = spec
        self._path = path
        self._markers = list(markers or [])
        self._temporal_results = temporal_results
        self._temporal_pairs = temporal_pairs
        self.cancel_flag = [False]

    def run(self):
        try:
            from strainx.ui.video_export import export_video
            out = export_video(
                self._analysis, self._spec, self._path, markers=self._markers,
                results=self._temporal_results, pairs=self._temporal_pairs,
                progress_cb=lambda f, _m: self.progress.emit(int(f * 100)),
                cancel_flag=self.cancel_flag)
            self.done.emit(True, out)
        except Exception as e:
            self.done.emit(False, str(e))


class _PairTaskSignals(QObject):
    done = pyqtSignal(int, int, object, str)
    progress = pyqtSignal(int, int, int, str)


class _PairTask(QRunnable):
    """One pair calculation; emits data only and never touches a QWidget."""

    def __init__(self, analysis, generation: int, index: int, pair,
                 strain_window: int, use_gpu: bool,
                 cancel_flag: list,
                 include_strain: bool = True,
                 include_rate: bool = True,
                 cache_path: Optional[str] = None, frame_mean: bool = False,
                 tensor_first: bool = False) -> None:
        super().__init__()
        self.signals = _PairTaskSignals()
        self._analysis = analysis
        self._generation = int(generation)
        self._index = int(index)
        self._pair = pair
        self._strain_window = int(strain_window)
        self._use_gpu = bool(use_gpu)
        self._cancel_flag = cancel_flag
        self._include_strain = bool(include_strain)
        self._include_rate = bool(include_rate)
        self._cache_path = cache_path
        self._tensor_first = tensor_first
        self._frame_mean = frame_mean

    def run(self) -> None:
        try:
            a, b = self._pair
            if self._frame_mean:
                from strainx.core.temporal import frame_mean
                result = frame_mean(self._analysis, a, b, self._cancel_flag,
                                    tensor_first=self._tensor_first)
            else:
                result = self._analysis.pair_kinematics(
                    a, b, strain_window=self._strain_window,
                    use_gpu=self._use_gpu,
                    progress_cb=lambda fraction, message: self.signals.progress.emit(
                        self._generation, self._index,
                        int(np.clip(fraction, 0.0, 1.0) * 100), message),
                    cancel_flag=self._cancel_flag,
                    include_strain=self._include_strain,
                    include_rate=self._include_rate)
            if self._cancel_flag[0]:
                raise RuntimeError("Temporal calculation cancelled.")
            if self._cache_path:
                from strainx.core.temporal import save_temporal_result
                result = save_temporal_result(self._cache_path, result)
            self.signals.done.emit(
                self._generation, self._index, result, "")
        except Exception as exc:
            self.signals.done.emit(
                self._generation, self._index, None, str(exc))


class _TrajectoryTaskSignals(QObject):
    done = pyqtSignal(int, object, object, str)


class _TrajectoryTask(QRunnable):
    """Trace markers without blocking Qt's event loop."""

    def __init__(self, analysis, request_id: int, key, seeds, endpoint: int,
                 trail: int) -> None:
        super().__init__()
        self.signals = _TrajectoryTaskSignals()
        self.analysis = analysis
        self.request_id = int(request_id)
        self.key = key
        self.seeds = list(seeds)
        self.endpoint = int(endpoint)
        self.trail = int(trail)

    def run(self) -> None:
        try:
            trajectories = self.analysis.get_trajectories_from_seeds(
                self.seeds, self.endpoint, self.trail)
            draw_points = [
                self.analysis.marker_positions([seed], self.endpoint)[0]
                for seed in self.seeds]
            self.signals.done.emit(
                self.request_id, self.key,
                (trajectories, draw_points), "")
        except Exception as exc:
            self.signals.done.emit(
                self.request_id, self.key, None, str(exc))


class _MarkerHistorySignals(QObject):
    done = pyqtSignal(int, object, str)


class _MarkerHistoryTask(QRunnable):
    """Sample only the marker fields requested by the open graph."""

    def __init__(self, analysis, request_id: int, seeds, fields, labels) -> None:
        super().__init__()
        self.signals = _MarkerHistorySignals()
        self.analysis = analysis
        self.request_id = request_id
        self.seeds = list(seeds)
        self.fields = tuple(fields)
        self.labels = list(labels)

    def run(self) -> None:
        try:
            history = self.analysis.marker_timeseries(
                self.seeds, fields=self.fields, labels=self.labels)
            self.signals.done.emit(self.request_id, history, "")
        except Exception as exc:
            self.signals.done.emit(self.request_id, None, str(exc))


class MarkerHistoryDialog(QDialog):
    """On-demand position and field plots for any chosen trajectory markers."""

    GROUPS = (
        ("Position", ("x", "y")),
        ("Velocity", ("Vx", "Vy", "Veff")),
        ("Strain", ("Exx_gl", "Eyy_gl", "Exy_gl", "Eeff_gl")),
        ("Strain rate", ("Exx_rate", "Eyy_rate", "Exy_rate", "Eeff_rate")),
    )

    def __init__(self, analysis, seeds, parent=None) -> None:
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure

        self.analysis = analysis
        self.seeds = list(seeds)
        self._request_id = 0
        self._tasks = {}
        self.setWindowTitle("Streakline time history")
        self.resize(980, 720)
        layout = QVBoxLayout(self)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Graph:"))
        self.group_combo = QComboBox()
        for label, fields in self.GROUPS:
            self.group_combo.addItem(label, fields)
        controls.addWidget(self.group_combo)
        controls.addWidget(QLabel("Streaklines:"))
        self.marker_list = QListWidget()
        self.marker_list.setFixedHeight(72)
        for index in range(len(self.seeds)):
            item = QListWidgetItem(f"M{index + 1}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setForeground(marker_color(index))
            self.marker_list.addItem(item)
        controls.addWidget(self.marker_list, 1)
        self.update_btn = QPushButton("Compute selected")
        self.update_btn.clicked.connect(self.refresh)
        controls.addWidget(self.update_btn)
        layout.addLayout(controls)

        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)
        self.status = QLabel("Choose any markers and graph type.")
        layout.addWidget(self.status)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)

        QTimer.singleShot(0, self.refresh)

    def refresh(self) -> None:
        selected = [i for i in range(self.marker_list.count())
                    if self.marker_list.item(i).checkState() == Qt.CheckState.Checked]
        if not selected:
            self.status.setText("Select at least one streakline.")
            return
        requested = tuple(self.group_combo.currentData())
        sample_fields = () if requested == ("x", "y") else requested
        self._request_id += 1
        request_id = self._request_id
        task = _MarkerHistoryTask(
            self.analysis, request_id, [self.seeds[i] for i in selected],
            sample_fields, [f"M{i + 1}" for i in selected])
        task.signals.done.connect(self._history_ready)
        self._tasks[request_id] = task
        self.update_btn.setEnabled(False)
        self.status.setText("Computing selected streaklines…")
        QThreadPool.globalInstance().start(task)

    @pyqtSlot(int, object, str)
    def _history_ready(self, request_id: int, history, error: str) -> None:
        self._tasks.pop(request_id, None)
        if request_id != self._request_id:
            return
        self.update_btn.setEnabled(True)
        if history is None:
            self.status.setText(f"Could not compute graph: {error}")
            return
        self._draw(history)

    def _draw(self, history) -> None:
        requested = tuple(self.group_combo.currentData())
        units = history["units"]
        self.figure.clear()
        self.figure.set_facecolor(C_CARD)
        axes = self.figure.subplots(len(requested), 1, sharex=True, squeeze=False)[:, 0]
        any_data = False
        styles = ("-", "--", "-.", ":")
        for axis, field in zip(axes, requested):
            axis.set_facecolor(C_SURFACE)
            axis.tick_params(colors=C_TEXT2, labelsize=8)
            for spine in ("top", "right"):
                axis.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                axis.spines[spine].set_color(C_BORDER)
            unit = history["position_unit"] if field in ("x", "y") else units.get(field, "")
            for marker_index, marker in enumerate(history["markers"]):
                values = (marker[field] if field in ("x", "y") else
                          marker["fields"].get(
                              field, np.full_like(marker["time"], np.nan)))
                finite = np.isfinite(values)
                if finite.any():
                    color = marker_color(int(marker["label"][1:]) - 1).name()
                    axis.plot(marker["time"], values, styles[marker_index % len(styles)],
                              color=color, linewidth=1.6, label=marker["label"])
                    any_data = True
            axis.set_ylabel(f"{field}\n[{unit}]" if unit else field,
                            color=C_TEXT2, fontsize=9)
            axis.grid(True, color=C_BORDER, linestyle="--", linewidth=0.6, alpha=0.55)
        axes[-1].set_xlabel("Time [s]" if history["time_unit"] == "s" else "Frame",
                            color=C_TEXT2, fontsize=9)
        if len(history["markers"]) <= 20 and any_data:
            legend = axes[0].legend(
                loc="best", ncols=min(4, len(history["markers"])),
                facecolor=C_CARD, edgecolor=C_BORDER, fontsize=8)
            for text in legend.get_texts():
                text.set_color(C_TEXT)
        self.canvas.draw_idle()
        count = len(history["markers"])
        self.status.setText(
            f"Computed {count} selected streakline{'s' if count != 1 else ''}."
            if any_data else "No valid samples exist for this selection yet.")


class _TemporalHistorySignals(QObject):
    progress = pyqtSignal(int, int, str)
    item_ready = pyqtSignal(int, int)
    done = pyqtSignal(int, bool, str)


class _TemporalHistoryTask(QRunnable):
    """Derive rate and accumulated strain from averaged velocity frames."""

    def __init__(self, analysis, generation: int, pairs, strain_window: int,
                 use_gpu: bool, cancel_flag: list, store) -> None:
        super().__init__()
        self.signals = _TemporalHistorySignals()
        self._analysis = analysis
        self._generation = int(generation)
        self._pairs = list(pairs)
        self._strain_window = int(strain_window)
        self._use_gpu = bool(use_gpu)
        self._cancel_flag = cancel_flag
        self._store = store

    def run(self) -> None:
        try:
            from strainx.core.compact_field import CompactField
            from strainx.core.strain import compute_velocity_strains
            from strainx.core.strain_accum import StrainPathTracker
            from strainx.core.temporal import save_temporal_result

            shape = tuple(int(value) for value in self._store[0].u.shape)
            roi = np.asarray(self._analysis._roi_mask, dtype=bool)
            origin = getattr(self._analysis, "_strain_origin_mask", None)
            if origin is None or not np.any(origin):
                origin = roi
            tracker = StrainPathTracker(
                shape, origin, roi,
                self._analysis.params.subset_radius,
                self._analysis.params.subset_spacing)
            persistent = (
                "Exx_inf", "Eyy_inf", "Exy_inf", "Eeff_inf",
                "Exx_gl", "Eyy_gl", "Exy_gl")
            swept = {name: np.full(shape, np.nan, dtype=np.float32)
                     for name in persistent}
            encountered = np.zeros(shape, dtype=bool)

            def deposit(snapshot) -> None:
                new = roi & ~encountered
                for name in persistent:
                    new &= np.isfinite(np.asarray(snapshot[name]))
                if not new.any():
                    return
                for name in persistent:
                    swept[name][new] = np.asarray(snapshot[name])[new]
                encountered[new] = True

            def accumulated_fields():
                values = {
                    "Exx_gl": swept["Exx_gl"],
                    "Eyy_gl": swept["Eyy_gl"],
                    "Exy_gl": swept["Exy_gl"],
                    "Eeff_gl": swept["Eeff_inf"],
                }
                complete = np.logical_and.reduce(
                    [np.isfinite(values[name]) for name in values])
                indices = np.flatnonzero(complete.reshape(-1)).astype(
                    np.uint32, copy=False)
                return {
                    name: CompactField.from_dense(field, indices=indices)
                    for name, field in values.items()
                }

            total = max(1, len(self._pairs))
            previous_endpoint = None
            for index, (_start, endpoint) in enumerate(self._pairs):
                if self._cancel_flag[0]:
                    raise RuntimeError("Temporal calculation cancelled.")
                result = self._store[index]
                valid = np.asarray(result.valid, dtype=bool)
                rates = compute_velocity_strains(
                    np.asarray(result.Vx), np.asarray(result.Vy), valid,
                    self._strain_window,
                    self._analysis.params.subset_spacing,
                    edge_offset=self._analysis.params.edge_offset, use_gpu=self._use_gpu)
                for name in ("dVx_dx", "dVx_dy", "dVy_dx", "dVy_dy",
                             "Exx_rate", "Exy_rate", "Eyy_rate",
                             "Eeff_rate"):
                    setattr(result, name, np.asarray(rates[name], np.float32))
                result.Gxy_rate = np.asarray(
                    2.0 * rates["Exy_rate"], np.float32)

                # Consecutive non-overlapping blocks advance by each block's
                # exact elapsed duration (no overlapping double-count).
                step_dt = float(result.elapsed)
                if previous_endpoint is not None and _start != previous_endpoint:
                    # Legacy files can contain overlapping windows. Only
                    # advance through intervals not integrated previously.
                    if not _start < previous_endpoint < endpoint:
                        raise ValueError("Rebuild the sequence with consecutive blocks.")
                    step_dt = (endpoint - previous_endpoint) / self._analysis.fps
                if not np.isfinite(step_dt) or step_dt <= 0:
                    raise ValueError("Check acquisition FPS and block duration.")
                step_u = np.asarray(result.Vx) * step_dt
                step_v = np.asarray(result.Vy) * step_dt
                tracker.seed(valid)
                deposit(tracker.snapshot())
                tracker.advance(
                    step_u, step_v,
                    np.asarray(rates["dVx_dx"]) * step_dt,
                    np.asarray(rates["dVx_dy"]) * step_dt,
                    np.asarray(rates["dVy_dx"]) * step_dt,
                    np.asarray(rates["dVy_dy"]) * step_dt)
                deposit(tracker.snapshot())
                state = accumulated_fields()
                for name in ("Exx_gl", "Eyy_gl", "Exy_gl", "Eeff_gl"):
                    setattr(result, name, state[name])
                result.Exx = result.Exx_gl
                result.Eyy = result.Eyy_gl
                result.Exy = result.Exy_gl
                result.Eeff = result.Eeff_gl
                save_temporal_result(self._store.path_for(index), result)
                previous_endpoint = endpoint
                self.signals.progress.emit(
                    self._generation, int(100 * (index + 1) / total),
                    f"Strain rates {index + 1}/{len(self._pairs)}")
                self.signals.item_ready.emit(self._generation, index)
            self.signals.done.emit(self._generation, True, "")
        except Exception as exc:
            self.signals.done.emit(self._generation, False, str(exc))


class ResultsPage(QWidget):
    """Step 6 — results viewer with correct frame-by-frame image updates."""

    def __init__(self, wizard: "Wizard") -> None:
        super().__init__()
        self._wizard = wizard
        self._frame  = 0
        self._field  = "Eeff_rate"
        self._unit_scale_cache: dict = {}
        # Frame-pair sequence. Each selected interval owns one timeline item;
        # `_pair_avg` is retained as the current pair result for the existing
        # display/export paths, not as one average collapsed across all pairs.
        self._pair_mode = False
        self._pair_avg = None
        self._pair_list: list = []
        self._pair_cache: "OrderedDict[int, object]" = OrderedDict()
        self._PAIR_CACHE_MAX = 4
        self._pair_strain_window = int(
            getattr(getattr(self._wizard.analysis, "params", None),
                    "strain_window", 5))
        self._pair_generation = 0
        self._pair_cancel_flag = [False]
        self._pair_queue: "OrderedDict[int, None]" = OrderedDict()
        self._pair_active: set[tuple[int, int]] = set()
        self._pair_tasks: dict[tuple[int, int], _PairTask] = {}
        self._pair_global_ranges: dict[tuple, tuple[float, float]] = {}
        self._legacy_rate_support = False
        self._tensor_first = False
        self._pair_sequence_mode = "custom"
        self._pair_store = None
        self._pair_store_dirs: dict[int, str] = {}
        self._pair_retained_generations: set[int] = set()
        self._pair_bulk_ready: set[int] = set()
        self._pair_rate_ready: set[int] = set()
        self._pair_rates_only = False
        self._pair_history_active = False
        self._pair_history_task = None
        self._pending_hdf5_path: Optional[str] = None
        self._pair_pool = QThreadPool(self)
        self._pair_pool.setMaxThreadCount(max(1, min(3, os.cpu_count() or 1)))
        self._single_frame_before_pairs = 0
        self._pair_frame_before_single = 0
        # Decoded background frames, keyed by path. Playback and scrubbing both
        # revisit frames constantly, and decoding a PNG per tick is what makes
        # play stutter -- the decode alone outlasts the frame interval at any
        # useful rate. Bounded so a long sequence cannot exhaust memory.
        self._img_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._IMG_CACHE_MAX = 48
        # Trajectories for (frame, trail, markers). Recomputing them walks the
        # whole displacement history per frame, which is the second thing that
        # makes playback with streaklines on unusable.
        self._traj_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._TRAJ_CACHE_MAX = 64
        self._traj_request_id = 0
        self._traj_tasks: dict[int, _TrajectoryTask] = {}
        self._traj_active_request: Optional[int] = None
        self._traj_pending = None
        self._traj_latest_key = None
        self._marker_start_intervals: list[int] = []
        self._last_marker_points: list[tuple[float, float]] = []
        self._marker_plot_dialog = None
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.setInterval(200)
        self._play_timer.timeout.connect(self._advance)
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(35)
        self._scrub_timer.timeout.connect(self._refresh_overlay)
        # Colour-scale mode. Radio buttons, not checkboxes: the three are
        # mutually exclusive, and as checkboxes they suggested combinations that
        # do not exist (ticking both "Static" and "Range" only ever meant
        # "Range"). Sym is a separate modifier and stays a checkbox.
        self._scale_group = QButtonGroup(self)
        self._scale_auto_rb = QRadioButton("Auto")
        self._scale_global_rb = QRadioButton("Global")
        self._scale_manual_rb = QRadioButton("Range")
        for rb, tip in (
            (self._scale_auto_rb, "Rescale to each frame's own min/max."),
            (self._scale_global_rb, "Fix the scale to the min/max across the whole sequence."),
            (self._scale_manual_rb, "Pin the scale to explicit limits, in the units\n"
                                    "shown on the colourbar."),
        ):
            rb.setToolTip(tip)
            self._scale_group.addButton(rb)
        self._scale_auto_rb.setChecked(True)
        self._scale_group.buttonToggled.connect(self._on_scale_mode_changed)
        self._build_ui()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top toolbar ───────────────────────────────────────────────
        # Two rows, split by what they control: the first selects WHAT is being
        # looked at, the second controls HOW it is drawn. As one row this held
        # roughly twenty widgets and simply ran off the edge of the window --
        # "New Session", "Streaklines" and "Flag clipped" were all truncated at
        # 1500 px, and a fixed-height QHBoxLayout gives no indication that
        # anything is missing.
        top = QWidget()
        top.setObjectName("resultsTopBar")
        top.setStyleSheet(
            f"QWidget#resultsTopBar{{background:{C_SURFACE};"
            f"border-bottom:1px solid {C_BORDER};}}")
        top_outer = QVBoxLayout(top)
        top_outer.setContentsMargins(16, 8, 16, 8)
        top_outer.setSpacing(8)

        top_lay = QHBoxLayout()        # row 1 — what is displayed
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(8)
        top_outer.addLayout(top_lay)

        row_sep = QFrame()
        row_sep.setFrameShape(QFrame.Shape.HLine)
        row_sep.setStyleSheet(f"background:{C_BORDER}; max-height:1px; border:none;")
        top_outer.addWidget(row_sep)

        display = QWidget()
        disp_lay = QHBoxLayout(display)       # row 2 — how it is drawn
        disp_lay.setContentsMargins(0, 0, 0, 0)
        disp_lay.setSpacing(8)
        top_outer.addWidget(display)
        display.hide()
        row_sep.hide()

        session = QPushButton("Session")
        session_menu = QMenu(session)
        go_params = getattr(self._wizard, "go_params", None)
        if callable(go_params):
            session_menu.addAction("Edit parameters…", go_params)
        self._remove_average = session_menu.addAction("Remove averages…", self._confirm_discard)
        self._remove_average.setEnabled(False)
        session_menu.addSeparator()
        session_menu.addAction("New session…", self._wizard.new_session)
        session.setMenu(session_menu)
        top_lay.addWidget(session)
        top_lay.addSpacing(8)

        self._field_selector = FieldFamilySelector(
            FIELDS, FIELD_GROUPS, self._field)
        self._field_selector.field_changed.connect(self._select_field)
        top_lay.addWidget(self._field_selector)
        # Compatibility aliases keep the page's existing enable/disable logic
        # small while both result screens share the selector implementation.
        self._cat_combo = self._field_selector.category_combo
        self._field_btns = self._field_selector.buttons

        # ─── PROMINENT STREAKLINES BLOCK (Just after Eff) ───
        top_lay.addSpacing(12)

        vsep1 = QFrame()
        vsep1.setFrameShape(QFrame.Shape.VLine)
        vsep1.setStyleSheet(f"background:{C_BORDER}; max-width:1px;")
        top_lay.addWidget(vsep1)
        top_lay.addSpacing(12)

        self._streak_chk = QCheckBox("Streaklines")
        self._streak_chk.setToolTip(
            "Trace trajectories from markers placed on the image.")
        self._streak_chk.setStyleSheet(f"color:{C_TEXT}; font-size:12px;")
        self._streak_chk.toggled.connect(self._on_streak_toggled)
        top_lay.addWidget(self._streak_chk)

        self._place_btn = QPushButton("Place markers")
        self._place_btn.setCheckable(True)
        self._place_btn.setMinimumHeight(32)
        self._place_btn.setToolTip("Click to place a marker, drag to move it, or press Delete to remove it.")
        self._place_btn.setStyleSheet(
            f"QPushButton{{background:{C_CARD}; color:{C_TEXT}; border:1px solid {C_BORDER};"
            f" padding:3px 10px; border-radius:3px; font-size:11px;}}"
            f"QPushButton:checked{{background:{C_ACCENT}; color:#ffffff; border:1px solid {C_ACCENT};"
            f" font-weight:700;}}")
        self._place_btn.toggled.connect(self._on_place_toggled)
        top_lay.addWidget(self._place_btn)

        self._marker_count_lbl = QLabel("0 markers")
        self._marker_count_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        top_lay.addWidget(self._marker_count_lbl)

        self._clear_markers_btn = QPushButton("Clear")
        self._clear_markers_btn.setFixedHeight(28)
        self._clear_markers_btn.setToolTip("Remove all markers.")
        self._clear_markers_btn.setStyleSheet(
            f"background:{C_CARD}; color:{C_TEXT2}; border:1px solid {C_BORDER};"
            f" padding:3px 10px; border-radius:3px; font-size:11px;")

        self._trail_lbl = QLabel("Trail:")
        self._trail_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")

        self._trail_combo = QComboBox()
        self._trail_combo.addItem("Full", 0)
        for n in (10, 25, 50, 100):
            self._trail_combo.addItem(f"{n} frames", n)
        self._trail_combo.setToolTip("How much trajectory history to draw.")
        self._trail_combo.setFixedWidth(96)
        self._trail_combo.currentIndexChanged.connect(
            lambda _index: self._render_trajectories(self._frame))

        for w in (self._place_btn, self._marker_count_lbl, self._clear_markers_btn,
                  self._trail_lbl, self._trail_combo):
            w.setVisible(False)

        top_lay.addStretch()
        self._display_btn = QPushButton("Display")
        self._display_btn.setCheckable(True)
        self._display_btn.toggled.connect(display.setVisible)
        self._display_btn.toggled.connect(row_sep.setVisible)
        top_lay.addWidget(self._display_btn)
        self._export_btn = QPushButton("Export")
        menu = QMenu(self._export_btn)
        menu.addAction("Current frame or block (CSV)…", self._export_csv)
        menu.addAction("Analysis (HDF5)…", self._export_hdf5)
        menu.addAction("Video or image sequence…", self._export_video)
        menu.addSeparator()
        marker_action = menu.addAction("Marker history, individual frames (CSV)…", self._export_marker_timeseries)
        menu.aboutToShow.connect(lambda: marker_action.setEnabled(bool(self._canvas.markers)))
        self._export_btn.setMenu(menu)
        top_lay.addWidget(self._export_btn)
        for action in (session, self._display_btn, self._export_btn):
            action.setFixedSize(108, 32)

        # Colormap
        cmap_lbl = QLabel("Colormap:")
        cmap_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        disp_lay.addWidget(cmap_lbl)

        self._cmap_combo = QComboBox()
        self._cmap_combo.addItems(CMAPS)
        self._cmap_combo.setCurrentText(DEFAULT_CMAP)
        self._cmap_combo.setFixedWidth(100)
        self._cmap_combo.currentTextChanged.connect(self._refresh_overlay)
        disp_lay.addWidget(self._cmap_combo)

        self._sym_chk = QCheckBox("Symmetric")
        self._sym_chk.setToolTip("Centre the colour scale on zero.")
        self._sym_chk.stateChanged.connect(self._refresh_overlay)
        disp_lay.addWidget(self._sym_chk)

        scale_lbl = QLabel("Scale:")
        scale_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        disp_lay.addWidget(scale_lbl)
        for rb in (self._scale_auto_rb, self._scale_global_rb, self._scale_manual_rb):
            disp_lay.addWidget(rb)

        self._range_min_spin = QDoubleSpinBox()
        self._range_max_spin = QDoubleSpinBox()
        for sb, tip in ((self._range_min_spin, "Lower colour limit"),
                        (self._range_max_spin, "Upper colour limit")):
            sb.setDecimals(6)
            sb.setRange(-1e12, 1e12)
            sb.setFixedWidth(96)
            sb.setToolTip(tip)
            sb.setEnabled(False)
            sb.hide()
            sb.setKeyboardTracking(False)   # only fire on commit, not per digit
            sb.valueChanged.connect(self._refresh_overlay)
            disp_lay.addWidget(sb)

        self._range_fit_btn = QPushButton("Fit")
        self._range_fit_btn.setMinimumWidth(48)
        self._range_fit_btn.setToolTip(
            "Set the limits from this frame, then keep them fixed.")
        self._range_fit_btn.setEnabled(False)
        self._range_fit_btn.hide()
        self._range_fit_btn.clicked.connect(self._fit_range_to_frame)
        disp_lay.addWidget(self._range_fit_btn)

        # ── Robust scaling ────────────────────────────────────────────
        # A few subsets always converge onto noise at an edge or a dropout, and
        # their values can be orders of magnitude outside the real range. On a
        # raw min/max scale those pixels own the whole colourbar and the actual
        # field flattens to one colour, so the default trims the tails.
        cov_lbl = QLabel("Coverage:")
        cov_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        disp_lay.addWidget(cov_lbl)

        self._coverage_combo = QComboBox()
        for text, val in (("100%", 100.0), ("99.5%", 99.5), ("99%", 99.0),
                          ("98%", 98.0), ("95%", 95.0), ("90%", 90.0)):
            self._coverage_combo.addItem(text, val)
        self._coverage_combo.setCurrentText(DEFAULT_COVERAGE_TEXT)
        self._coverage_combo.setFixedWidth(74)
        self._coverage_combo.setToolTip(
            "Share of the data the colour scale spans.\n\n"
            "100% uses the true minimum and maximum, so a single bad\n"
            "correlation can flatten the map. 98% ignores the most extreme\n"
            "1% at each end.\n\n"
            "Affects the colours only. Statistics and exports report the\n"
            "true values."
        )
        self._coverage_combo.currentIndexChanged.connect(self._refresh_overlay)
        disp_lay.addWidget(self._coverage_combo)

        self._clip_chk = QCheckBox("Flag clipped")
        self._clip_chk.setChecked(True)
        self._clip_chk.setToolTip(
            "Draw values above the range in magenta and below it in cyan,\n"
            "so clipping is visible instead of blending into the end\n"
            "colours.")
        self._clip_chk.stateChanged.connect(self._refresh_overlay)
        disp_lay.addWidget(self._clip_chk)
        disp_lay.addStretch()

        root.addWidget(top)

        # ── Body: canvas + right sidebar ──────────────────────────────
        body = QWidget()
        body_lay = QHBoxLayout(body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)

        # Canvas
        self._canvas = ImageCanvas()
        self._clear_markers_btn.clicked.connect(self._canvas.clear_markers)
        self._canvas.set_marker_heads_visible(self._streak_chk.isChecked())
        self._canvas.seed_enabled = False  # Disable seed placement here
        self._canvas.marker_requested.connect(self._on_marker_requested)
        self._canvas.markers_changed.connect(self._on_markers_changed)
        self._canvas.marker_selected.connect(self._on_marker_selected)
        self._canvas.cursor_moved.connect(self._on_cursor_moved)
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding,
                                   QSizePolicy.Policy.Expanding)
        body_lay.addWidget(self._canvas, 1)

        # Right sidebar (scrollable so opening Streaklines + Temporal Sequence
        # never clips controls off the bottom on compact screens).
        sidebar = QWidget()
        sidebar.setObjectName("resultsSidebar")
        sidebar.setStyleSheet(
            f"QWidget#resultsSidebar{{background:{C_SURFACE};}}"
            "QWidget#resultsSidebar QLabel{background:transparent;}"
        )
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(14, 16, 14, 16)
        sb_lay.setSpacing(10)

        self._timeline = QComboBox()
        self._timeline.hide()
        self._timeline.addItems(["Individual frames", "Block averages"])
        self._timeline.setAccessibleName("Displayed sequence")
        self._timeline.activated.connect(self._select_timeline)
        self._timeline.setMinimumHeight(32)
        sb_lay.addWidget(self._timeline)
        self._pair_btn = QPushButton("Average frames…")
        self._pair_btn.setMinimumHeight(32)
        self._pair_btn.setToolTip("Average consecutive frames at fixed grid points")
        self._pair_btn.clicked.connect(self._open_pair_dialog)
        sb_lay.addWidget(self._pair_btn)
        self._gap_preview = QComboBox()
        self._gap_preview.setAccessibleName("Strain rate gap display")
        self._gap_preview.addItems(["Measured only", "Fill tracked gaps", "Fill enclosed gaps"])
        self._gap_preview.setToolTip(
            "Tracked gaps require motion in at least one frame. Enclosed gaps may include "
            "untracked regions. Estimates are excluded from statistics and exports.")
        self._gap_preview.setCurrentIndex(1)
        self._gap_preview.currentIndexChanged.connect(self._refresh_overlay)
        self._gap_preview.hide()
        sb_lay.addWidget(self._gap_preview)
        self._support_note = QLabel()
        self._support_note.setWordWrap(True)
        self._support_note.setStyleSheet(f"color:{C_TEXT2};font-size:11px;")
        self._support_note.hide()
        sb_lay.addWidget(self._support_note)
        self._preview_rates = None
        sb_lay.addWidget(self._sep())

        # Stats
        stats_head_row = QHBoxLayout()
        stats_head_row.setContentsMargins(0, 0, 0, 0)
        stats_hdr = QLabel("STATISTICS")
        stats_hdr.setStyleSheet(
            f"color:{C_TEXT3}; font-size:11px; font-weight:700; letter-spacing:0.3px;"
        )
        stats_head_row.addWidget(stats_hdr)
        stats_head_row.addStretch()
        self._stats_unit_lbl = QLabel("")
        self._stats_unit_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._stats_unit_lbl.setStyleSheet(
            f"color:{C_TEXT2}; font-size:11px; font-style:italic;")
        stats_head_row.addWidget(self._stats_unit_lbl)
        sb_lay.addLayout(stats_head_row)

        # Robust and non-robust statistics side by side. Mean/std are what
        # people expect; median and IQR are what survive a decorrelated subset.
        # Showing both means a disagreement between them is visible, and that
        # disagreement is the signal that the field contains outliers.
        self._stat_labels: dict[str, QLabel] = {}
        stats_grid = QGridLayout()
        stats_grid.setContentsMargins(0, 0, 0, 0)
        stats_grid.setHorizontalSpacing(8)
        stats_grid.setVerticalSpacing(3)
        stat_items = (
            ("Mean",    "Arithmetic mean. One decorrelated subset can shift "
                        "it without bound."),
            ("Median",  "Middle value, unaffected by a minority of bad points.\n"
                        "Where it differs markedly from the mean, trust this one."),
            ("Std Dev", "Standard deviation. Like the mean, sensitive to outliers."),
            ("IQR",     "Interquartile range: the spread of the middle 50%.\n"
                        "A robust alternative to standard deviation."),
            ("P1–P99",  "1st to 99th percentile: the practical extremes,\n"
                        "with the most extreme 1% at each end set aside."),
            ("Min/Max", "True extremes, including any failed correlations.\n"
                        "Compare with P1–P99 to see how far the tails reach."),
            ("Points",  "Number of correlated subsets contributing to these\n"
                        "statistics."),
        )
        for index, (stat, tip) in enumerate(stat_items):
            cell = QWidget()
            cell.setObjectName("statisticsCell")
            cell.setStyleSheet(
                "QWidget#statisticsCell{background:transparent;border:none;}")
            row = QHBoxLayout(cell)
            row.setContentsMargins(0, 1, 0, 1)
            row.setSpacing(8)
            k_lbl = QLabel(stat)
            k_lbl.setStyleSheet(
                f"color:{C_TEXT2}; font-size:10px; "
                "background:transparent; border:none;")
            k_lbl.setToolTip(tip)
            row.addWidget(k_lbl)
            v_lbl = QLabel("—")
            v_lbl.setStyleSheet(
                f"color:{C_TEXT}; font-size:11px; "
                f"font-family:'Fira Code','Cascadia Mono','Consolas',monospace; "
                "background:transparent; border:none;"
            )
            v_lbl.setToolTip(tip)
            v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(v_lbl, 1)
            stats_grid.addWidget(cell, index, 0)
            self._stat_labels[stat] = v_lbl
        sb_lay.addLayout(stats_grid)

        # ── Value probe ───────────────────────────────────────────────
        # Reading a number off a colourbar is an estimate. This reports the
        # stored value at the pixel under the cursor, which is the only way to
        # get the actual number at a point without exporting the whole field.
        self._probe_lbl = QLabel("Hover the image to read a value")
        self._probe_lbl.setWordWrap(True)
        self._probe_lbl.setStyleSheet(
            f"color:{C_TEXT2}; font-size:10px; background:{C_CARD};"
            f" border:1px solid {C_BORDER}; border-radius:3px; padding:6px;"
            f" font-family:'Fira Code','Cascadia Code',monospace;")
        sb_lay.addWidget(self._probe_lbl)
        self._quality = QPushButton("Quality report")
        self._quality.clicked.connect(self._quality_report)
        sb_lay.addWidget(self._quality)

        sb_lay.addWidget(self._sep())

        # Colorbar
        cb_head_row = QHBoxLayout()
        cb_head_row.setContentsMargins(0, 0, 0, 0)
        cb_hdr = QLabel("COLORBAR")
        cb_hdr.setStyleSheet(
            f"color:{C_TEXT3}; font-size:11px; font-weight:700; letter-spacing:0.3px;"
        )
        cb_head_row.addWidget(cb_hdr)
        cb_head_row.addStretch()
        self._colorbar_unit_lbl = QLabel("")
        self._colorbar_unit_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._colorbar_unit_lbl.setStyleSheet(
            f"color:{C_TEXT2}; font-size:11px; font-style:italic;")
        cb_head_row.addWidget(self._colorbar_unit_lbl)
        sb_lay.addLayout(cb_head_row)
        self._colorbar = ResultColorBar()
        sb_lay.addWidget(self._colorbar)

        sb_lay.addWidget(self._sep())

        # ── Marker panel (visible only while Streaklines is on) ──
        self._marker_panel = QWidget()
        mp_lay = QVBoxLayout(self._marker_panel)
        mp_lay.setContentsMargins(0, 0, 0, 0)
        mp_lay.setSpacing(6)

        mk_hdr = QLabel("TRAJECTORY MARKERS")
        mk_hdr.setStyleSheet(
            f"color:{C_TEXT3}; font-size:10px; font-weight:800; letter-spacing:1px;")
        mp_lay.addWidget(mk_hdr)
        marker_tools = QHBoxLayout()
        marker_tools.setSpacing(8)
        marker_tools.addWidget(self._trail_lbl)
        marker_tools.addWidget(self._trail_combo)
        marker_tools.addStretch()
        marker_tools.addWidget(self._clear_markers_btn)
        mp_lay.addLayout(marker_tools)

        self._marker_hint = QLabel(
            "Enable <b>Place markers</b> and click the image to add a point to track.")
        self._marker_hint.setWordWrap(True)
        self._marker_hint.setStyleSheet(
            f"color:{C_TEXT2}; font-size:10px; background:{C_CARD};"
            f" border:1px dashed {C_BORDER}; border-radius:3px; padding:7px;")
        mp_lay.addWidget(self._marker_hint)

        self._marker_list = QListWidget()
        self._marker_list.setFixedHeight(132)
        self._marker_list.setStyleSheet(
            f"QListWidget{{background:{C_CARD}; border:1px solid {C_BORDER};"
            f" border-radius:3px; font-size:10px; padding:2px;}}"
            f"QListWidget::item{{padding:3px 2px;}}"
            f"QListWidget::item:selected{{background:{C_RAISED}; border-left:2px solid {C_ACCENT};}}")
        self._marker_list.currentRowChanged.connect(self._canvas.select_marker)
        mp_lay.addWidget(self._marker_list)

        self._del_marker_btn = QPushButton("Remove selected")
        self._del_marker_btn.setFixedHeight(26)
        self._del_marker_btn.setStyleSheet(
            f"background:{C_CARD}; color:{C_TEXT2}; border:1px solid {C_BORDER};"
            f" border-radius:3px; font-size:10px;")
        self._del_marker_btn.clicked.connect(
            lambda: self._canvas.remove_marker(self._canvas.selected_marker))
        mp_lay.addWidget(self._del_marker_btn)

        self._marker_plot_btn = QPushButton("Graph temporal data…")
        self._marker_plot_btn.setFixedHeight(28)
        self._marker_plot_btn.setToolTip(
            "Plot position, velocity, strain or strain rate against time.\n"
            "Only checked streaklines and the chosen field family are computed.")
        self._marker_plot_btn.setStyleSheet(
            f"background:{C_ACCENT}; color:#ffffff; border:none;"
            f" border-radius:3px; font-size:10px; font-weight:700;")
        self._marker_plot_btn.clicked.connect(self._show_marker_history)
        mp_lay.addWidget(self._marker_plot_btn)

        self._marker_panel.setVisible(False)

        # Marker controls belong after the temporal controls: trajectories can
        # be used in either timeline, while the temporal sequence determines
        # which underlying endpoint a marker is drawn at.
        sb_lay.addWidget(self._marker_panel)

        self._export_progress = QProgressBar()
        self._export_progress.setFixedHeight(24)
        self._export_progress.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._export_progress.setStyleSheet(
            f"QProgressBar {{ background: {C_CARD}; border: 1px solid {C_BORDER}; border-radius:3px; color: {C_TEXT}; }}"
            f"QProgressBar::chunk {{ background: {C_ACCENT}; border-radius: 3px; }}"
        )
        self._export_progress.hide()
        sb_lay.addWidget(self._export_progress)

        sb_lay.addStretch()
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setFixedWidth(264)
        sidebar_scroll.setStyleSheet(
            f"QScrollArea{{background:{C_SURFACE};border-left:1px solid {C_BORDER};}}")
        sidebar_scroll.setWidget(sidebar)
        body_lay.addWidget(sidebar_scroll)
        root.addWidget(body, 1)

        # ── Bottom: temporal scrubber ─────────────────────────────────
        bottom = QWidget()
        bottom.setFixedHeight(62)
        bottom.setObjectName("resultsTransport")
        bottom.setStyleSheet(
            f"QWidget#resultsTransport{{background:{C_SURFACE};"
            f"border-top:1px solid {C_BORDER};}}"
        )
        bot_lay = QHBoxLayout(bottom)
        bot_lay.setContentsMargins(16, 0, 16, 0)
        bot_lay.setSpacing(10)

        # ── NEW: Reset Zoom Button ────────────────────────────────────
        self._reset_view_btn = QPushButton("Reset zoom")
        self._reset_view_btn.setFixedHeight(30)
        self._reset_view_btn.clicked.connect(self._canvas.fit_image)
        bot_lay.addWidget(self._reset_view_btn)
        # ──────────────────────────────────────────────────────────────

        self._prev_btn = self._nav_btn("‹", self._prev_frame)
        self._prev_btn.setAccessibleName("Previous frame")
        bot_lay.addWidget(self._prev_btn)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(0)
        self._slider.valueChanged.connect(self._on_slider)
        bot_lay.addWidget(self._slider, 1)

        self._next_btn = self._nav_btn("›", self._next_frame)
        self._next_btn.setAccessibleName("Next frame")
        bot_lay.addWidget(self._next_btn)

        bot_lay.addSpacing(12)

        self._frame_lbl = QLabel("Frame — / —")
        self._frame_lbl.setStyleSheet(
            f"color:{C_TEXT2}; font-size:11px; "
            f"font-family:'Fira Code','Cascadia Code',monospace; min-width:90px;"
        )
        bot_lay.addWidget(self._frame_lbl)

        self._play_btn = QPushButton("Play")
        self._play_btn.setCheckable(True)
        self._play_btn.setMinimumWidth(76)
        self._play_btn.setFixedHeight(30)
        self._play_btn.toggled.connect(self._toggle_play)
        bot_lay.addWidget(self._play_btn)

        fps_lbl = QLabel("Playback")
        fps_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        bot_lay.addWidget(fps_lbl)

        self._fps_spin = QSpinBox()
        self._fps_spin.setRange(1, 30)
        self._fps_spin.setValue(5)
        self._fps_spin.setSuffix(" fps")
        self._fps_spin.setFixedWidth(82)
        # The rate is read fresh on every tick by _advance, so changing it
        # mid-playback takes effect at the next frame without restarting.
        self._fps_spin.setToolTip(
            "Playback speed for review only. The capture rate used for\n"
            "velocity and strain rate is set separately.")
        bot_lay.addWidget(self._fps_spin)

        # ── Scale: pixel size and the unit to report in ───────────────
        # Placed here next to frame rate: together they are the two physical
        # calibrations (space and time) that turn pixel results into engineering
        # quantities, and both can be set after the fact without re-running.
        bot_lay.addSpacing(16)
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet(f"background:{C_BORDER}; max-width:1px;")
        bot_lay.addWidget(sep)
        bot_lay.addSpacing(16)

        scale_lbl = QLabel("1 px =")
        scale_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        scale_lbl.setToolTip(
            "Physical size of one pixel. Displacement and velocity are then\n"
            "reported in real units. Strain and strain rate are ratios and\n"
            "are unaffected.")
        bot_lay.addWidget(scale_lbl)

        self._px_size_spin = QDoubleSpinBox()
        self._px_size_spin.setDecimals(6)
        self._px_size_spin.setRange(0.0, 1e9)
        self._px_size_spin.setValue(0.0)
        self._px_size_spin.setSpecialValueText("— none —")
        self._px_size_spin.setFixedWidth(104)
        self._px_size_spin.setToolTip("0 leaves results in pixels.")
        self._px_size_spin.valueChanged.connect(self._on_calibration_changed)
        bot_lay.addWidget(self._px_size_spin)

        self._unit_combo = QComboBox()
        self._unit_combo.addItems(LENGTH_UNIT_ORDER)
        self._unit_combo.setCurrentText("mm")
        self._unit_combo.setFixedWidth(66)
        self._unit_combo.setToolTip(
            "Unit for the pixel size. Results move up to the next unit "
            "once values reach 100.")
        self._unit_combo.currentTextChanged.connect(self._on_calibration_changed)
        bot_lay.addWidget(self._unit_combo)

        from strainx.ui.components import ControlsToggle
        self._controls_toggle = ControlsToggle(self._set_controls_hidden)
        self._control_panels = (top, sidebar_scroll)
        bot_lay.addSpacing(8)
        bot_lay.addWidget(self._controls_toggle)
        root.addWidget(bottom)

    def _set_controls_hidden(self, hidden):
        # A hidden placement tool must never consume a click or Backspace.
        self._canvas.set_marker_mode(not hidden and self._place_btn.isChecked())
        for panel in self._control_panels:
            panel.setVisible(not hidden)

    def _on_calibration_changed(self, *_):
        if getattr(self, "_syncing_calibration", False):
            return
        from strainx.core.units import Calibration
        unit = self._unit_combo.currentText()
        val = float(self._px_size_spin.value())
        self._wizard.analysis.calibration = (
            Calibration.from_pixel_size(val, unit) if val > 0 else Calibration(None, unit))
        self._unit_scale_cache.clear()
        try:
            self._wizard.analysis.save_settings()
        except Exception:
            pass
        self._refresh_overlay()

    def _sync_calibration_controls(self) -> None:
        cal = self._wizard.analysis.calibration
        self._syncing_calibration = True
        self._unit_combo.setCurrentText(cal.display_unit)
        self._px_size_spin.setValue(cal.pixel_size_in(cal.display_unit) or 0.0)
        self._syncing_calibration = False

    # ------------------------------------------------------------------
    # Public API — called by wizard
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Trajectory markers
    # ------------------------------------------------------------------
    def _on_streak_toggled(self, on: bool) -> None:
        self._canvas.set_marker_heads_visible(on)
        for w in (self._place_btn, self._marker_count_lbl, self._clear_markers_btn,
                  self._trail_lbl, self._trail_combo):
            w.setVisible(on)
        self._marker_panel.setVisible(on)
        if not on:
            self._place_btn.setChecked(False)
            self._canvas.set_marker_mode(False)
        # Toggling trajectories does not change the field or background. A full
        # overlay refresh can scan a lazy long-sequence HDF5 global range and
        # can also enqueue a temporal pair, all on what should be a cheap UI
        # action. Update only the trajectory layer.
        self._render_trajectories(self._frame)

    def _on_place_toggled(self, on: bool) -> None:
        self._canvas.set_marker_mode(on and not self._controls_toggle.isChecked())
        self._place_btn.setText("Stop placing" if on else "Place markers")

    def _on_marker_requested(self, x: float, y: float) -> None:
        """
        Canvas click -> reference-frame marker.

        The canvas shows the DEFORMED frame, so a click at frame N is a current
        position. Markers are stored in reference coordinates, so map it back;
        otherwise a marker placed while scrubbed forward would follow the wrong
        material point.
        """
        analysis = self._wizard.analysis
        if not analysis.results:
            return
        source = self._trajectory_source_index(self._frame)
        # Reverse mapping is linear in the number of prior intervals. Far into
        # a long recording, anchor on the clicked frame immediately; this is
        # both exact on screen and avoids freezing the UI for a historical seed.
        mapped = (analysis.reference_from_current(
            x, y, source, exhaustive=False) if source <= 120 else None)
        if mapped is not None and mapped[1] <= 1.0:
            (seed_x, seed_y), _residual = mapped
            start_interval = 0
        else:
            # Keep the click exact. This marker begins on the displayed frame
            # and waits at this spatial point until a later DIC interval can
            # track it, instead of being rejected because early history is absent.
            seed_x, seed_y = float(x), float(y)
            start_interval = source + 1
        self._marker_start_intervals.append(start_interval)
        self._canvas.add_marker(seed_x, seed_y, draw_position=(x, y))

    def _on_markers_changed(self, pts) -> None:
        points = [(float(x), float(y)) for x, y in pts]
        old = self._last_marker_points
        starts = self._marker_start_intervals
        if len(points) < len(old):
            removed = next((i for i, pair in enumerate(zip(old, points))
                            if pair[0] != pair[1]), len(points))
            if removed < len(starts):
                starts.pop(removed)
        elif len(points) == len(old):
            # Dragging edits a point in the coordinates currently on screen.
            # Re-anchor only the changed marker at this displayed frame.
            start = self._trajectory_source_index(self._frame) + 1
            for i, (before, after) in enumerate(zip(old, points)):
                if before != after and i < len(starts):
                    starts[i] = start
        while len(starts) < len(points):
            starts.append(0)
        del starts[len(points):]
        self._last_marker_points = points
        n = len(pts)
        self._marker_count_lbl.setText("1 marker" if n == 1 else f"{n} markers")
        self._rebuild_marker_list()
        # Marker edits only affect the trajectory layer. In particular, avoid
        # rerunning the (potentially lazy HDF5-backed) field overlay pipeline.
        self._render_trajectories(self._frame)

    def _on_marker_selected(self, i: int) -> None:
        if 0 <= i < self._marker_list.count() and self._marker_list.currentRow() != i:
            self._marker_list.blockSignals(True)
            self._marker_list.setCurrentRow(i)
            self._marker_list.blockSignals(False)
        self._del_marker_btn.setEnabled(i >= 0)

    def reset_markers(self) -> None:
        """Drop all marker state. Called when a new session starts."""
        self._traj_cache.clear()
        self._place_btn.setChecked(False)
        self._streak_chk.setChecked(False)
        self._canvas.set_marker_heads_visible(False)
        self._trail_combo.setCurrentIndex(0)
        self._canvas.set_marker_mode(False)
        # clear_markers() emits markers_changed, whose slot immediately tries
        # to render trajectories. Wizard.new_session has already replaced the
        # analysis model at this point, so that re-entrant render mixes the old
        # Results canvas with an empty new model and can native-crash Qt. Reset
        # this page-owned state silently, as on_enter() already does.
        self._canvas.set_markers([])
        self._marker_start_intervals.clear()
        self._last_marker_points.clear()
        self._canvas.set_marker_draw_positions([])
        self._canvas.set_streaklines(None)
        self._marker_list.clear()
        self._del_marker_btn.setEnabled(False)
        self._marker_hint.setVisible(True)
        self._marker_count_lbl.setText("0 markers")

    def _rebuild_marker_list(self, trajs=None) -> None:
        self._marker_list.blockSignals(True)
        self._marker_list.clear()
        pts = self._canvas.markers
        trajs = trajs or []
        for i, (x, y) in enumerate(pts):
            start = self._marker_start_intervals[i] if i < len(
                self._marker_start_intervals) else 0
            if i < len(trajs) and trajs[i].get("started_at") is None:
                status = f"waiting from frame {max(1, start)}"
            elif i < len(trajs) and trajs[i]["lost_at"] is not None:
                status = f"lost @ frame {trajs[i]['lost_at']}"
            elif i < len(trajs):
                npts = len(trajs[i]["points"])
                status = f"{npts} pts"
            else:
                status = "—"
            it = QListWidgetItem(f"  {i+1}.   x={x:.0f}, y={y:.0f}    {status}")
            it.setForeground(marker_color(i))
            self._marker_list.addItem(it)
        sel = self._canvas.selected_marker
        if 0 <= sel < self._marker_list.count():
            self._marker_list.setCurrentRow(sel)
        self._marker_list.blockSignals(False)
        self._marker_hint.setVisible(len(pts) == 0)

    def _marker_specs(self):
        """Canvas points paired with their reference or late-start interval."""
        pts = [(float(x), float(y)) for x, y in self._canvas.markers]
        while len(self._marker_start_intervals) < len(pts):
            self._marker_start_intervals.append(0)
        del self._marker_start_intervals[len(pts):]
        self._last_marker_points = pts
        return [(x, y, self._marker_start_intervals[i])
                for i, (x, y) in enumerate(pts)]

    def _show_marker_history(self) -> None:
        specs = self._marker_specs()
        if not specs:
            QMessageBox.warning(
                self, "No streaklines",
                "Place one or more streakline markers before opening a graph.")
            return
        self._marker_plot_dialog = MarkerHistoryDialog(
            self._wizard.analysis, specs, self)
        self._marker_plot_dialog.show()

    def _render_trajectories(self, idx: int) -> None:
        analysis = self._wizard.analysis
        if not self._streak_chk.isChecked():
            self._traj_latest_key = None
            self._traj_pending = None
            self._canvas.set_streaklines(None)
            self._canvas.set_marker_draw_positions([])
            return
        specs = self._marker_specs()
        if not specs:
            self._traj_latest_key = None
            self._traj_pending = None
            self._canvas.set_marker_draw_positions([])
            self._canvas.set_streaklines(None)
            return
        trail = self._trail_combo.currentData() or 0
        source = self._trajectory_source_index(idx)
        marker_key = tuple((round(x, 3), round(y, 3), start)
                           for x, y, start in specs)
        results = analysis.results
        result_token = (id(analysis), len(results),
                        id(results[0]) if results else 0,
                        id(results[-1]) if results else 0)
        key = (result_token, source, int(trail), marker_key)
        self._traj_latest_key = key
        hit = self._traj_cache.get(key)
        if hit is not None:
            self._traj_cache.move_to_end(key)
            self._apply_trajectory_result(*hit)
            return

        self._traj_request_id += 1
        request = (self._traj_request_id, key, specs, source, int(trail))
        if self._traj_active_request is not None:
            # Playback may request many frames faster than one trace completes.
            # Keep only the newest request instead of building a work queue.
            self._traj_pending = request
            return
        self._start_trajectory_task(request)

    def _start_trajectory_task(self, request) -> None:
        request_id, key, pts, source, trail = request
        task = _TrajectoryTask(
            self._wizard.analysis, request_id, key, pts, source, trail)
        task.signals.done.connect(self._on_trajectory_ready)
        self._traj_tasks[request_id] = task
        self._traj_active_request = request_id
        self._pair_pool.start(task)

    def _apply_trajectory_result(self, trajs, draw_pts) -> None:
        self._canvas.set_marker_draw_positions(draw_pts)
        self._canvas.set_streaklines(
            [t["points"] for t in trajs],
            colors=[marker_color(i) for i in range(len(trajs))],
            lost_flags=[t["lost_at"] is not None for t in trajs],
        )
        self._rebuild_marker_list(trajs)

    @pyqtSlot(int, object, object, str)
    def _on_trajectory_ready(self, request_id: int, key, value, error: str) -> None:
        self._traj_tasks.pop(request_id, None)
        if self._traj_active_request == request_id:
            self._traj_active_request = None
        if value is not None:
            self._traj_cache[key] = value
            self._traj_cache.move_to_end(key)
            while len(self._traj_cache) > self._TRAJ_CACHE_MAX:
                self._traj_cache.popitem(last=False)
            if key == self._traj_latest_key and self._streak_chk.isChecked():
                self._apply_trajectory_result(*value)
        elif error:
            print(f"Trajectory calculation failed: {error}")

        pending = self._traj_pending
        self._traj_pending = None
        if pending is not None and pending[1] == self._traj_latest_key:
            hit = self._traj_cache.get(pending[1])
            if hit is not None:
                self._apply_trajectory_result(*hit)
            else:
                self._start_trajectory_task(pending)

    def on_before_show(self) -> None:
        """Cheap synchronous blanking so no stale frame is ever painted."""
        self._controls_toggle.setChecked(False)
        try:
            self._play_timer.stop()
            self._scrub_timer.stop()
            if self._play_btn.isChecked():
                self._play_btn.setChecked(False)
            self._invalidate_pair_jobs()
            self._canvas.clear_result_overlay()
            self._canvas.set_streaklines(None)
            self._canvas.set_markers([])
            self._marker_start_intervals.clear()
            self._last_marker_points.clear()
            self._canvas.set_marker_mode(False)
            self._marker_list.clear()
            self._place_btn.setChecked(False)
            self._slider.setValue(0)
            self._frame = 0
            self._pair_mode = False
            self._timeline.hide()
            self._remove_average.setEnabled(False)
            self._export_progress.hide()
            self._probe_lbl.setText("Hover the image to read a value")
            for lbl in getattr(self, "_stat_labels", {}).values():
                lbl.setText("—")
        except Exception:
            pass

    def on_leave(self) -> None:
        self._play_timer.stop()
        self._scrub_timer.stop()
        self._play_btn.setChecked(False)
        self._invalidate_pair_jobs()

    def shutdown(self) -> None:
        self._play_timer.stop()
        self._scrub_timer.stop()
        self._invalidate_pair_jobs()
        self._pair_pool.waitForDone(1500)
        for attr in ("_export_worker", "_video_worker"):
            worker = getattr(self, attr, None)
            if worker is not None and worker.isRunning():
                worker.wait(2000)

    def on_enter(self) -> None:
        """Refresh after analysis completes."""
        n = len(self._wizard.analysis.results)
        self._unit_scale_cache.clear()
        # Both caches are keyed by path and frame index, which a new run reuses
        # while their contents differ. Clearing here is what stops the previous
        # sequence's frames and trajectories being served for this one.
        self._invalidate_caches()
        # Markers are indexed against the previous run's displacement fields, so
        # they are meaningless for a new sequence.
        # Do this silently: clear_markers() emits markers_changed, whose slot
        # renders frame 0 re-entrantly while this page is only half initialised.
        # That nested QPixmap/render path caused Qt6Core fast-fail exits during
        # the Analysis -> Results transition.
        self._canvas.set_markers([])
        self._marker_start_intervals.clear()
        self._last_marker_points.clear()
        self._canvas.set_streaklines(None)
        self._marker_list.clear()
        # Same reasoning for a stored pair sequence: its frame indices and its
        # arrays belong to the run that produced them. Keeping it across a
        # re-analysis would silently show the previous run's numbers.
        self._pair_avg = None
        self._pair_mode = False
        self._gap_preview.blockSignals(True)
        self._gap_preview.setCurrentIndex(1)
        self._gap_preview.blockSignals(False)
        self._pair_list = []
        self._legacy_rate_support = False
        self._tensor_first = False
        self._pair_sequence_mode = "custom"
        self._pair_strain_window = int(
            getattr(getattr(self._wizard.analysis, "params", None),
                    "strain_window", 5))
        self._invalidate_pair_jobs()
        saved_temporal = getattr(self._wizard.analysis, "temporal_results", None)
        saved_pairs = list(getattr(
            self._wizard.analysis, "temporal_pairs", []) or [])
        if saved_temporal is not None and saved_pairs:
            metadata = dict(getattr(
                self._wizard.analysis, "temporal_metadata", {}) or {})
            self._tensor_first = bool(metadata.get("tensor_first", False))
            self._pair_list = saved_pairs
            self._pair_sequence_mode = str(metadata.get("mode", "custom"))
            self._pair_strain_window = int(metadata.get(
                "strain_window", self._pair_strain_window))
            self._pair_mode = True
            if int(metadata.get("schema", 0)) >= 4:
                self._legacy_rate_support = metadata.get("motion_support") != "any_observed"
                self._pair_store = saved_temporal
                self._pair_bulk_ready = set(range(len(saved_pairs)))
            else:
                # Older temporal files either reset finite strain at every
                # window or replayed frames outside the selected range.
                # Preserve the pair definition but regenerate schema-4 data.
                self._begin_pair_bulk()
        self._sync_pair_ui()
        self._sync_calibration_controls()
        timeline_n = len(self._pair_list) if self._pair_mode else n
        self._slider.setMaximum(max(0, timeline_n - 1))
        self._slider.setValue(0)
        self._frame = 0
        if self._pair_mode:
            self._show_pair_average()
        else:
            self._show_frame(0)

    # ------------------------------------------------------------------
    # Caches
    # ------------------------------------------------------------------
    # Scrubbing and playback revisit the same frames repeatedly. Both caches
    # are bounded and keyed by exactly what the result depends on, so a stale
    # entry cannot be served after the thing it was derived from changes.

    def _background_image(self, path: str):
        """Decoded frame for `path`, from cache when possible."""
        hit = self._img_cache.get(path)
        if hit is not None:
            self._img_cache.move_to_end(path)
            return hit
        try:
            from strainx.core.analysis import _load_image
            img = _load_image(path)
        except Exception as exc:
            print(f"Failed to load image {path}: {exc}")
            return None
        self._img_cache[path] = img
        while len(self._img_cache) > self._IMG_CACHE_MAX:
            self._img_cache.popitem(last=False)
        return img

    def _trajectory_source_index(self, idx: int) -> int:
        """Underlying single-frame endpoint represented by this timeline item."""
        if self._pair_mode and self._pair_list:
            idx = max(0, min(int(idx), len(self._pair_list) - 1))
            return int(self._pair_list[idx][1])
        return max(0, min(int(idx), len(self._wizard.analysis.results) - 1))

    def _invalidate_caches(self) -> None:
        """Drop cached frames and trajectories.

        Called whenever the underlying sequence changes. Trajectories also
        depend on the displacement fields, so a re-analysis must clear them
        even though the marker positions may be identical.
        """
        self._img_cache.clear()
        self._traj_cache.clear()
        self._traj_request_id += 1
        self._traj_latest_key = None
        self._traj_pending = None
        self._pair_cache.clear()

    def _quality_report(self):
        from strainx.ui.quality_report import QualityReport
        self._play_btn.setChecked(False)
        analysis = self._wizard.analysis
        count = len(self._pair_list if self._pair_mode else analysis.results)
        if not count:
            return
        field = self._field
        factor, unit = self._unit_factor()

        def read(case, i):
            if self._pair_mode:
                if self._pair_list[i][1] - self._pair_list[i][0] != span:
                    raise ValueError("Compare pairs with the same temporal span.")
                result = self._pair_result_at(i)
                if result is None:
                    raise ValueError("Pair is computing. Retry when ready.")
            else:
                result = analysis.results[i]
            return np.asarray(getattr(result, field), dtype=float) * factor

        span = (self._pair_list[self._frame][1] - self._pair_list[self._frame][0]
                if self._pair_mode else 1)
        params = analysis.params
        window = self._pair_strain_window if self._pair_mode else params.strain_window
        label = (f"Radius {params.subset_radius} px   Grid {params.subset_spacing} px   "
                 f"Window {window} px   Span {span + int(self._pair_mode and self._pair_sequence_mode == 'frame_mean')}   Offset {params.edge_offset} px")
        if self._pair_mode and self._pair_sequence_mode == "frame_mean" and field == "Eeff_rate":
            label += "   " + ("Equivalent of mean tensor" if self._tensor_first else "Mean of equivalent rates")
        dialog = QualityReport(self, FIELDS[field][0], unit, [label], self._frame,
                               count, read, field not in _ACCUMULATED_STRAIN_FIELDS and field not in ("corr", "valid"),
                               unloaded=getattr(analysis, "unloaded_pairs", ()),
                               interval=(lambda case, i: (self._pair_list[i][0] + (1 if self._pair_sequence_mode == "frame_mean" else 2),
                                                          self._pair_list[i][1] + 1))
                               if self._pair_mode else None)
        dialog.exec()
        dialog.deleteLater()

    def _show_frame(self, idx: int) -> None:
        """
        Load the actual deformed image for frame `idx` and display it as
        the canvas background, then render the field overlay on top.
        """
        analysis = self._wizard.analysis
        n = len(analysis.results)
        if n == 0 or idx >= n:
            return

        # 1. ── Load and display the deformed image ──────────────────
        if idx < len(getattr(analysis, 'def_paths', ())):
            img = self._background_image(analysis.def_paths[idx])

            if img is not None:
                keep = self._canvas._image_arr is not None
                # Dim only the pixmap; retain the compact float32 source for
                # cursor values without allocating a second full image.
                self._canvas.set_image(
                    img, keep_view=keep, display_scale=0.45)
            else:
                self._canvas.clear_result_overlay()

        # 2. ── Render field overlay ──────────────────────────────────
        result = analysis.results[idx]
        arr, _ = self._display_array(result)
        if arr is not None and finite_values(arr).size:
            # _apply_overlay internally checks if static_scale_chk is enabled
            self._apply_overlay(arr)
        else:
            self._canvas.set_result_overlay_rgba(None)

        # 3. ── Render marker trajectories ───────────────────────────
        self._render_trajectories(idx)

        # 4. ── Update sidebar ────────────────────────────────────────
        self._update_stats(result)
        self._frame_lbl.setText(f"Frame {idx + 1} / {n}")

    def _on_scale_mode_changed(self, *_):
        """Enable the manual boxes only in Range mode, then re-render once.

        buttonToggled fires twice per change (off for the old button, on for the
        new one), so act only on the checked signal or every switch renders the
        frame twice.
        """
        if len(_) >= 2 and _[1] is False:
            return
        manual = self._scale_manual_rb.isChecked()
        for w in (self._range_min_spin, self._range_max_spin, self._range_fit_btn):
            w.setEnabled(manual)
            w.setVisible(manual)
        if manual and self._range_min_spin.value() == self._range_max_spin.value():
            # Seed from what is on screen rather than making the user guess.
            self._fit_range_to_frame()
        else:
            self._refresh_overlay()

    def _fit_range_to_frame(self) -> None:
        """Load the current frame's actual limits into the manual boxes."""
        results = self._wizard.analysis.results
        if not results:
            return
        if self._pair_mode:
            result = self._pair_result_at(self._frame)
        else:
            idx = max(0, min(self._frame, len(results) - 1))
            result = results[idx]
        if result is None:
            return
        arr, _ = self._display_array(result)
        if arr is None:
            return
        vals = finite_values(arr)
        if not vals.size:
            return
        blocked = (self._range_min_spin.blockSignals(True),
                   self._range_max_spin.blockSignals(True))
        self._range_min_spin.setValue(float(vals.min()))
        self._range_max_spin.setValue(float(vals.max()))
        self._range_min_spin.blockSignals(False)
        self._range_max_spin.blockSignals(False)
        self._refresh_overlay()

    def _update_range_placeholders(self, vmin: float, vmax: float) -> None:
        """Keep the disabled boxes showing the range actually in use.

        Ticking Range then starts from what you were already looking at instead
        of from zero.
        """
        if self._scale_manual_rb.isChecked():
            return
        for sb, v in ((self._range_min_spin, vmin), (self._range_max_spin, vmax)):
            sb.blockSignals(True)
            sb.setValue(float(v))
            sb.blockSignals(False)

    def current_range_spec(self) -> "RangeSpec":
        """How the colour limits are currently chosen.

        Manual wins over the static global scale, which wins over per-frame
        auto. Manual limits are read in DISPLAY units because that is what the
        colourbar is labelled with and therefore what the user typed against.
        """
        mode = "auto"
        vmin = vmax = None
        if self._scale_manual_rb.isChecked():
            mode = "manual"
            vmin, vmax = self._range_min_spin.value(), self._range_max_spin.value()
        elif self._scale_global_rb.isChecked():
            mode = "global"
        return RangeSpec(mode=mode, vmin=vmin, vmax=vmax,
                         symmetric=self._sym_chk.isChecked(),
                         percentile=self.current_coverage())

    def current_coverage(self) -> float:
        """Central share of the data the colour scale must span, in percent."""
        val = self._coverage_combo.currentData()
        return 100.0 if val is None else float(val)

    def _apply_overlay(self, arr: np.ndarray) -> None:
        """Colour-map the selected field onto the canvas.

        The pixel work lives in ui/render.py so that the video exporter renders
        through exactly the same code and the two can never drift apart.
        """
        analysis = self._wizard.analysis
        spec = self.current_range_spec()
        self._preview_rates = None
        show_rates = (self._pair_mode and self._pair_sequence_mode == "frame_mean"
                      and self._field.endswith("_rate") and self._pair_avg is not None)
        self._gap_preview.setVisible(show_rates)
        self._support_note.setVisible(show_rates)
        if show_rates:
            self._support_note.setText("No supported strain rates")

        # get_global_range works on the stored (pixel) arrays, but `arr` arrives
        # already converted, so the fixed scale has to be converted too or the
        # colourbar and the image disagree.
        global_rng = None
        if spec.mode == "global" and self._pair_avg is None:
            factor, _ = self._unit_factor()
            lo, hi = analysis.get_global_range(self._field, spec.percentile)
            global_rng = (lo * factor, hi * factor)
        elif spec.mode == "global":
            # Temporal fields have different interval semantics from stored
            # single-frame fields, so pool the actual temporal sequence. This is
            # a true sequence-global scale, not the old first-pair snapshot.
            factor, _ = self._unit_factor(result=self._pair_avg)
            native_rng = self._temporal_global_range(
                self._field, spec.percentile)
            if native_rng is not None:
                global_rng = (native_rng[0] * factor,
                              native_rng[1] * factor)

        rng = spec.resolve(arr, global_rng)
        if rng is None:
            self._canvas.set_result_overlay_rgba(None)
            return
        vmin, vmax = rng
        cmap_name = self._cmap_combo.currentText()

        try:
            display = arr
            if show_rates:
                support = getattr(self._pair_avg, "rate_support", None)
                a, b = self._pair_list[self._frame]
                n = b - a + 1
                notes = []
                if self._field == "Eeff_rate":
                    notes.append("Equivalent of mean tensor" if self._tensor_first
                                 else "Mean of equivalent rates")
                if support is not None:
                    partial = int(np.count_nonzero(support.values < n))
                    notes.append(f"{partial:,} centres with partial support (minimum {n//2 + 1}/{n})"
                                 if partial else f"Full support at all measured centres ({n} frames)")
                else:
                    notes.append("Legacy average. Reapply to recover partial readings.")
                if self._gap_preview.currentIndex():
                    display, filled = render.enclosed_rate_preview(
                        arr, getattr(self._pair_avg, "observed_motion", self._pair_avg.valid),
                        analysis.roi_mask,
                        analysis.params.subset_radius, analysis.params.subset_spacing,
                        bridge_untracked=self._gap_preview.currentIndex() == 2)
                    if filled:
                        self._preview_rates = display
                    notes.append(f"{filled:,} interpolated centres (display only)")
                    if self._gap_preview.currentIndex() == 2:
                        notes.append("Untracked regions may be estimated.")
                    if not hasattr(self._pair_avg, "observed_motion") and support is not None:
                        notes.append("Reapply averages to update gap detection.")
                self._support_note.setText("\n".join(notes))
                self._support_note.show()
            rgba = render.field_to_rgba(
                display, vmin, vmax, cmap_name,
                roi_mask=analysis.roi_mask,
                spacing=analysis.params.subset_spacing,
                mark_out_of_range=self._clip_chk.isChecked())
            self._canvas.set_result_overlay_rgba(rgba)

            # How much of the field the scale is actually showing. Reported
            # rather than inferred, so a trimmed scale is never mistaken for
            # the full data range.
            finite = finite_values(arr)
            below = int(np.count_nonzero(finite < vmin))
            above = int(np.count_nonzero(finite > vmax))
            self._update_colorbar(render.get_cmap(cmap_name, 256), vmin, vmax,
                                  below=below, above=above, total=finite.size)
            self._update_range_placeholders(vmin, vmax)
        except Exception as exc:
            print(f"Overlay error: {exc}")
            self._canvas.set_result_overlay_rgba(None)

    def _temporal_global_range(
            self, field: str, coverage: float) -> Optional[tuple[float, float]]:
        """Pool a field across every currently completed temporal result."""
        store = self._pair_store
        if store is None:
            return None
        ready = len(self._pair_bulk_ready)
        completed = (len(store) if ready == len(store)
                     else store.completed_count())
        key = (self._pair_generation, field, float(coverage), completed, ready)
        cached = self._pair_global_ranges.get(key)
        if cached is not None:
            return cached

        cov = float(np.clip(coverage, 1.0, 100.0))
        if cov >= 100.0:
            lo, hi = float("inf"), float("-inf")
            for index in range(len(store)):
                if not store.has(index):
                    continue
                field_values = getattr(store[index], field, None)
                if field_values is None:
                    continue
                values = finite_values(field_values)
                if values.size:
                    lo = min(lo, float(values.min()))
                    hi = max(hi, float(values.max()))
            limits = None if lo == float("inf") else (lo, hi)
        else:
            pooled = []
            for index in range(len(store)):
                if not store.has(index):
                    continue
                field_values = getattr(store[index], field, None)
                if field_values is None:
                    continue
                values = finite_values(field_values)
                if values.size > 50_000:
                    values = values[::values.size // 50_000 + 1]
                if values.size:
                    pooled.append(values)
            limits = robust_limits(np.concatenate(pooled), cov) if pooled else None

        if limits is not None:
            # Drop superseded snapshots for this field: while preprocessing is
            # active the completed/ready counts grow and the range must follow.
            for old_key in list(self._pair_global_ranges):
                if old_key[:3] == key[:3]:
                    self._pair_global_ranges.pop(old_key, None)
            self._pair_global_ranges[key] = limits
        return limits

    # ------------------------------------------------------------------
    # Physical units
    # ------------------------------------------------------------------
    # Results are computed and stored in pixels. Everything the user reads --
    # overlay range, colourbar, statistics -- goes through this one conversion
    # so the number and its unit can never disagree.

    def _unit_factor(self, result=None, native_arr=None) -> tuple:
        analysis = self._wizard.analysis
        cal = analysis.calibration
        base = FIELDS.get(self._field, ("", ""))[1]
        results = analysis.results
        lazy = bool(getattr(analysis, "hdf5_lazy", False))
        if result is None and lazy and results:
            result = (self._pair_avg if self._pair_avg is not None else
                      results[max(0, min(self._frame, len(results) - 1))])
        key = (
            self._field, cal.metres_per_pixel, cal.display_unit, len(results),
            id(result) if lazy else (id(results[0]) if results else None),
            None if lazy else (id(results[-1]) if results else None),
        )
        cached = self._unit_scale_cache.get(key)
        if cached is not None:
            return cached

        factor_unit = cal.factor_and_unit(self._field, base)
        if cal.calibrated and results:
            if lazy and result is not None:
                values = (np.asarray(native_arr) if native_arr is not None else
                          np.asarray(getattr(result, self._field, np.zeros(0))))
                finite = np.abs(values[np.isfinite(values)])
                magnitude = (float(np.percentile(finite, 99.0))
                             if finite.size else 0.0)
            else:
                lo, hi = analysis.get_global_range(self._field, 99.0)
                magnitude = max(abs(float(lo)), abs(float(hi)))
            factor_unit = cal.compact_factor_and_unit(
                self._field, magnitude, base)
        self._unit_scale_cache.clear()
        self._unit_scale_cache[key] = factor_unit
        return factor_unit

    def _display_array(self, result):
        """The selected field in display units, plus its unit label."""
        arr = getattr(result, self._field, None)
        if (arr is not None and
                bool(getattr(self._wizard.analysis, "hdf5_lazy", False)) and
                not isinstance(arr, np.ndarray)):
            arr = np.asarray(arr)
        factor, unit = self._unit_factor(result, arr)
        if arr is None or factor == 1.0:
            return arr, unit
        return arr * factor, unit

    def _update_colorbar(self, cmap, vmin, vmax,
                         below: int = 0, above: int = 0, total: int = 0):
        n_bar = 64
        bar_colors = []
        for i in range(n_bar):
            r, g, b, _ = cmap(i / (n_bar - 1))
            bar_colors.append((int(r * 255), int(g * 255), int(b * 255)))
        _, unit = self._unit_factor()
        self._colorbar_unit_lbl.setText(unit)
        self._colorbar.update_bar(vmin, vmax, unit, bar_colors,
                                  below=below, above=above, total=total)

    def _update_stats(self, result) -> None:
        arr, unit = self._display_array(result)
        self._stats_unit_lbl.setText(unit)
        summary = field_summary(arr) if arr is not None else None
        if summary is None:
            for v in self._stat_labels.values():
                v.setText("—")
            return

        # Units are section metadata, not part of every value. Keeping the
        # values numeric prevents the label/value collision seen for the long
        # word "dimensionless" and makes the rows easier to scan.
        self._stat_labels["Mean"].setText(f"{summary['mean']:.4g}")
        self._stat_labels["Median"].setText(f"{summary['median']:.4g}")
        self._stat_labels["Std Dev"].setText(f"{summary['std']:.4g}")
        self._stat_labels["IQR"].setText(f"{summary['iqr']:.4g}")
        self._stat_labels["P1–P99"].setText(
            f"{summary['p_low']:.3g} … {summary['p_high']:.3g}")
        self._stat_labels["Min/Max"].setText(
            f"{summary['minimum']:.3g} … {summary['maximum']:.3g}")
        self._stat_labels["Points"].setText(f"{summary['count']:,}")

        # Flag a mean the outliers have run away with. The threshold compares
        # the mean-median gap against the robust spread, so it fires on genuine
        # skew rather than on any field that merely is not symmetric.
        iqr = summary["iqr"]
        skewed = (np.isfinite(iqr) and iqr > 0 and
                  abs(summary["mean"] - summary["median"]) > 0.5 * iqr)
        self._stat_labels["Mean"].setStyleSheet(
            f"color:{C_TEXT}; font-size:10px; "
            f"font-family:'Fira Code','Cascadia Code',monospace; "
            "background:transparent; border:none;")
        self._stat_labels["Mean"].setToolTip(
            "Mean and median differ by more than half the interquartile "
            "range. Check the distribution before interpreting the mean."
            if skewed else
            "Arithmetic mean. One decorrelated subset can shift it "
            "without bound.")

    # ------------------------------------------------------------------
    # Value probe
    # ------------------------------------------------------------------

    def _on_cursor_moved(self, x: int, y: int, _v: float) -> None:
        """Report the field value at the pixel under the cursor.

        Stored subset-centre values are reported exactly. Pixels between subset
        centres use bilinear interpolation and are visibly marked approximate;
        values are never inferred by inverting the rendered colour.
        """
        result = self._pair_avg
        if result is None:
            results = self._wizard.analysis.results
            if not results or not (0 <= self._frame < len(results)):
                return
            result = results[self._frame]

        arr, unit = self._display_array(result)
        if arr is None or arr.ndim != 2:
            return
        h, w = arr.shape
        if not (0 <= y < h and 0 <= x < w):
            self._probe_lbl.setText(f"x={x}  y={y}\noutside field")
            return

        analysis = self._wizard.analysis
        roi = analysis.roi_mask
        if roi is not None and roi.shape == arr.shape and not roi[y, x]:
            self._probe_lbl.setText(f"x={x}  y={y}\noutside ROI")
            return

        val = arr[y, x]
        short = _field_short(self._field)
        suffix = f" {unit}" if unit else ""
        if np.isfinite(val):
            support = getattr(result, "rate_support", None)
            note = ""
            if support is not None and self._field.endswith("_rate"):
                note = f"\n{int(support[y,x])}/{result.pair_end - result.pair_start + 1} frames"
            self._probe_lbl.setText(f"x={x}  y={y}\n{short} = {val:.6g}{suffix}{note}")
        else:
            params = analysis.params
            spacing = max(1, int(getattr(params, "subset_spacing", 1)))
            origin = int(getattr(params, "subset_radius", 0))
            estimate = _interpolate_between_subset_centres(
                arr, x, y, spacing, origin)
            if estimate is not None:
                self._probe_lbl.setText(
                    f"x={x}  y={y}\n{short} ≈ {estimate:.6g}{suffix}"
                    "\n(interpolated between subset centres)")
                return

            if self._pair_mode and self._preview_rates is not None and self._field.endswith("_rate"):
                preview = self._preview_rates
                value = preview[y, x]
                if not np.isfinite(value):
                    value = _interpolate_between_subset_centres(preview, x, y, spacing, origin)
                if value is not None and np.isfinite(value):
                    self._probe_lbl.setText(f"x={x}  y={y}\n{short} ≈ {value:.6g}{suffix}\nInterpolated (display only)")
                    return
            on_grid = ((x - origin) % spacing == 0 and
                       (y - origin) % spacing == 0)
            if on_grid:
                valid = getattr(result, "valid", None)
                failed = (valid is not None and valid.shape == arr.shape and
                          not bool(valid[y, x]))
                reason = ("not correlated here" if failed else
                          "no valid field value at this subset centre")
            else:
                reason = "insufficient surrounding subset data"
            self._probe_lbl.setText(
                f"x={x}  y={y}\n{short} = no data\n({reason})")

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_slider(self, val: int) -> None:
        self._frame = val
        # Loading, colouring and uploading a full-resolution frame for every
        # intermediate slider event makes scrubbing lag behind the pointer.
        # Render the most recent position after a very short coalescing window.
        self._scrub_timer.start()

    def _select_field(self, key: str) -> None:
        self._field = key
        self._field_selector.set_field(key, emit=False)
        self._refresh_overlay()

    def _refresh_overlay(self, *_) -> None:
        if self._pair_mode:
            self._show_pair_average()
        else:
            self._show_frame(self._frame)

    # ------------------------------------------------------------------
    # Smoothed frame-pair sequence
    # ------------------------------------------------------------------

    def _confirm_discard(self):
        if QMessageBox.question(self, "Remove averages", "Remove the averaged sequence from this session?",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes:
            self._discard_pair_data()

    def _select_timeline(self, index):
        if bool(index) == self._pair_mode:
            return
        self._play_btn.setChecked(False)
        self._scrub_timer.stop()
        if index:
            self._resume_pair_sequence()
        else:
            self._clear_pair_average()

    def _resume_pair_sequence(self) -> None:
        """Return to the retained temporal timeline without recalculating it."""
        if not self._pair_list:
            self._open_pair_dialog()
            return
        self._single_frame_before_pairs = max(
            0, min(self._slider.value(),
                   max(0, len(self._wizard.analysis.results) - 1)))
        self._pair_mode = True
        index = max(0, min(self._pair_frame_before_single,
                           len(self._pair_list) - 1))
        self._slider.blockSignals(True)
        self._slider.setMaximum(max(0, len(self._pair_list) - 1))
        self._slider.setValue(index)
        self._slider.blockSignals(False)
        self._frame = index
        self._sync_pair_ui()
        self._show_pair_average()

    def _open_pair_dialog(self) -> None:
        self._play_btn.setChecked(False)
        self._scrub_timer.stop()
        analysis = self._wizard.analysis
        n = len(analysis.results)
        if n < 2:
            QMessageBox.information(
                self, "strainX",
                "Frame-pair averaging needs at least two analysed frames.")
            return

        from strainx.ui.pages.frame_pair_dialog import FramePairDialog
        dlg = FramePairDialog(
            n, analysis.fps, self._pair_list,
            strain_window=analysis.params.strain_window,
            grid_spacing=analysis.params.subset_spacing,
            existing_mode=self._pair_sequence_mode, tensor_first=self._tensor_first,
            parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        pairs = dlg.pairs()
        if not pairs:
            return
        new_window = dlg.strain_window()
        sequence_mode = dlg.sequence_mode()
        tensor_first = dlg.rate_method.currentIndex() == 1
        if (pairs == self._pair_list and tensor_first == self._tensor_first and
                new_window == self._pair_strain_window and
                sequence_mode == self._pair_sequence_mode and
                (sequence_mode != "frame_mean" or
                 (self._pair_bulk_ready and not self._legacy_rate_support))):
            if not self._pair_mode:
                self._resume_pair_sequence()
            self._sync_pair_ui()
            return
        self._pair_strain_window = new_window
        if not self._pair_mode:
            self._single_frame_before_pairs = max(
                0, min(self._slider.value(), len(analysis.results) - 1))
        self._pair_list = pairs
        self._legacy_rate_support = False
        self._tensor_first = tensor_first
        self._pair_sequence_mode = sequence_mode
        self._pair_mode = True
        self._invalidate_pair_jobs()
        self._scrub_timer.stop()
        self._slider.blockSignals(True)
        self._slider.setMaximum(max(0, len(pairs) - 1))
        self._slider.setValue(0)
        self._slider.blockSignals(False)
        self._frame = 0

        self._sync_pair_ui()
        if self._pair_sequence_mode in ("frame_mean", "sliding", "non_overlapping"):
            self._begin_pair_bulk()
        self._refresh_overlay()

    def _clear_pair_average(self) -> None:
        """Display single frames while retaining temporal data and workers."""
        if self._play_btn.isChecked():
            self._play_btn.setChecked(False)
        self._pair_frame_before_single = self._frame
        endpoint = (self._pair_list[self._frame][1]
                    if self._pair_list and 0 <= self._frame < len(self._pair_list)
                    else self._single_frame_before_pairs)
        self._pair_mode = False
        self._pair_avg = None
        n = len(self._wizard.analysis.results)
        # "Back to single frames" now shows the single frame whose image was
        # already under the current temporal result instead of jumping to the
        # unrelated frame that happened to be open before temporal mode.
        restored = max(0, min(endpoint, max(0, n - 1)))
        self._slider.blockSignals(True)
        self._slider.setMaximum(max(0, n - 1))
        self._slider.setValue(restored)
        self._slider.blockSignals(False)
        self._frame = restored
        self._sync_pair_ui()
        self._refresh_overlay()

    def _discard_pair_data(self) -> None:
        """Explicit UI action that permanently drops the temporal cache."""
        if self._pair_mode:
            self._clear_pair_average()
        self._invalidate_pair_jobs()
        self._pair_list = []
        self._export_progress.hide()
        self._legacy_rate_support = False
        self._tensor_first = False
        self._pair_sequence_mode = "custom"
        self._pair_frame_before_single = 0
        self._sync_pair_ui()

    def _sync_pair_ui(self) -> None:
        """Show pair-sequence state while keeping its timeline interactive."""
        active = self._pair_mode
        if not active or self._pair_avg is None:
            self._support_note.hide()
            self._gap_preview.hide()
            self._preview_rates = None
        self._timeline.setVisible(bool(self._pair_list))
        self._timeline.setItemText(1, "Block averages" if self._pair_sequence_mode == "frame_mean"
                                   else "Saved interval results")
        self._timeline.setCurrentIndex(int(active))
        self._remove_average.setEnabled(bool(self._pair_list))
        self._pair_btn.setText("Edit averages…" if self._pair_sequence_mode == "frame_mean"
                               and self._pair_list else "Average frames…")

        for w in (self._slider, self._play_btn, self._prev_btn, self._next_btn):
            w.setEnabled(True)

        for k, btn in self._field_btns.items():
            if k in _ACCUMULATED_STRAIN_FIELDS:
                btn.setEnabled(True)
                btn.setToolTip("")

    def _invalidate_pair_jobs(self) -> None:
        """Forget work whose sequence or spatial window is no longer current."""
        self._pending_hdf5_path = None
        old_generation = self._pair_generation
        # Running QRunnables cannot be removed from QThreadPool. Give them a
        # cooperative stop token so New Session and pair edits return promptly
        # instead of leaving a full strain-history replay consuming the GUI's
        # process for minutes.
        self._pair_cancel_flag[0] = True
        self._pair_cancel_flag = [False]
        self._pair_generation += 1
        self._pair_queue.clear()
        self._pair_cache.clear()
        self._pair_global_ranges.clear()
        self._pair_avg = None
        self._pair_store = None
        self._pair_bulk_ready.clear()
        self._pair_rate_ready.clear()
        self._pair_rates_only = False
        self._pair_history_active = False
        self._pair_history_task = None
        self._cleanup_pair_store_dirs(exclude_generation=old_generation)

    def _cleanup_pair_store_dirs(self, exclude_generation: Optional[int] = None) -> None:
        """Remove retired exact temp directories once no worker can write them."""
        for generation, directory in list(self._pair_store_dirs.items()):
            if generation == self._pair_generation:
                continue
            if generation in self._pair_retained_generations:
                continue
            if generation == exclude_generation and any(
                    key[0] == generation for key in self._pair_active):
                continue
            if any(key[0] == generation for key in self._pair_active):
                continue
            shutil.rmtree(directory, ignore_errors=True)
            self._pair_store_dirs.pop(generation, None)

    def _begin_pair_bulk(self) -> None:
        """Queue every generated temporal pair and expose aggregate progress."""
        from strainx.core.temporal import TemporalResultSequence

        directory = tempfile.mkdtemp(prefix="strainx_temporal_")
        self._pair_store = TemporalResultSequence(directory, self._pair_list)
        self._pair_store_dirs[self._pair_generation] = directory
        self._pair_bulk_ready.clear()
        self._pair_rate_ready.clear()
        self._pair_rates_only = self._pair_sequence_mode != "frame_mean"
        self._pair_history_active = False
        self._export_progress.show()
        self._export_progress.setValue(0)
        self._export_progress.setFormat(
            f"Temporal 0/{len(self._pair_list)}    %p%")
        for index in range(len(self._pair_list)):
            self._request_pair(index, priority=(index == self._frame))
        self._sync_pair_ui()

    def _pair_use_gpu(self) -> bool:
        from strainx import CPU_ONLY

        if CPU_ONLY:
            return False
        analysis = self._wizard.analysis
        if not (getattr(analysis, "prefer_gpu", False) and
                getattr(analysis, "last_backend", "cpu") == "gpu" and
                getattr(analysis, "results", None)):
            return False
        from strainx.core.cuda_native import native_cuda_available
        return native_cuda_available()

    def _pair_worker_limit(self) -> int:
        analysis = self._wizard.analysis
        # A changed spatial window replays one shared accumulated-strain
        # history. Additional workers would only wait on that cache lock and
        # waste memory; after the replay, the queued pair products are cheap.
        if (not self._pair_rates_only and
                int(self._pair_strain_window) !=
                int(analysis.params.effective_strain_window())):
            return 1
        # h5py-backed lazy fields share one open file handle. They still run off
        # the GUI thread, but concurrent reads are deliberately serialized.
        if bool(getattr(analysis, "hdf5_lazy", False)) or (
                self._pair_sequence_mode != "frame_mean" and self._pair_use_gpu()):
            return 1
        return max(1, min(3, (os.cpu_count() or 2) // 2 or 1))

    def _request_pair(self, index: int, priority: bool = True) -> None:
        if not self._pair_list or (not self._pair_mode and self._pair_store is None):
            return
        index = max(0, min(int(index), len(self._pair_list) - 1))
        key = (self._pair_generation, index)
        if index in self._pair_cache or key in self._pair_active:
            return
        if self._pair_store is not None and self._pair_store.has(index):
            return
        if index in self._pair_queue:
            if priority:
                self._pair_queue.move_to_end(index, last=False)
        else:
            self._pair_queue[index] = None
            if priority:
                self._pair_queue.move_to_end(index, last=False)
        self._pump_pair_workers()

    def _pump_pair_workers(self) -> None:
        limit = self._pair_worker_limit()
        while self._pair_queue and len(self._pair_active) < limit:
            index, _ = self._pair_queue.popitem(last=False)
            if (not self._pair_list or
                    (not self._pair_mode and self._pair_store is None) or
                    not (0 <= index < len(self._pair_list))):
                continue
            generation = self._pair_generation
            key = (generation, index)
            if key in self._pair_active or index in self._pair_cache:
                continue
            task = _PairTask(
                self._wizard.analysis, generation, index,
                self._pair_list[index], self._pair_strain_window,
                self._pair_sequence_mode != "frame_mean" and self._pair_use_gpu(),
                self._pair_cancel_flag,
                include_strain=not self._pair_rates_only,
                include_rate=not self._pair_rates_only,
                frame_mean=self._pair_sequence_mode == "frame_mean",
                tensor_first=self._tensor_first,
                cache_path=(self._pair_store.path_for(index)
                            if self._pair_store is not None else None))
            task.signals.done.connect(self._on_pair_ready)
            task.signals.progress.connect(self._on_pair_progress)
            self._pair_active.add(key)
            self._pair_tasks[key] = task
            self._pair_pool.start(task)

    @pyqtSlot(int, int, int, str)
    def _on_pair_progress(self, generation: int, _index: int,
                          percent: int, message: str) -> None:
        if generation != self._pair_generation or self._pair_store is None:
            return
        self._export_progress.show()
        self._export_progress.setValue(max(0, min(100, int(percent))))
        self._export_progress.setFormat(f"{message}    %p%")

    def _start_temporal_history_phase(self) -> None:
        if (self._pair_history_active or not self._pair_rates_only or
                self._pair_store is None or
                len(self._pair_rate_ready) != len(self._pair_list)):
            return
        self._pair_history_active = True
        self._export_progress.setValue(0)
        self._export_progress.setFormat("Strain rates 0/"
                                        f"{len(self._pair_list)}    %p%")
        self._pair_global_ranges.clear()
        task = _TemporalHistoryTask(
            self._wizard.analysis, self._pair_generation, self._pair_list,
            self._pair_strain_window, self._pair_use_gpu(),
            self._pair_cancel_flag, self._pair_store)
        task.signals.progress.connect(self._on_temporal_history_progress)
        task.signals.item_ready.connect(self._on_temporal_derived_item_ready)
        task.signals.done.connect(self._on_temporal_history_done)
        self._pair_history_task = task
        self._pair_pool.start(task)

    @pyqtSlot(int, int, str)
    def _on_temporal_history_progress(self, generation: int, percent: int,
                                      message: str) -> None:
        if generation != self._pair_generation:
            return
        self._export_progress.setValue(max(0, min(100, int(percent))))
        self._export_progress.setFormat(f"{message}    %p%")

    @pyqtSlot(int, int)
    def _on_temporal_derived_item_ready(self, generation: int,
                                        index: int) -> None:
        """Expose each newly calculated rate/strain frame immediately."""
        if generation != self._pair_generation:
            return
        self._pair_bulk_ready.add(int(index))
        self._pair_cache.pop(int(index), None)
        if self._pair_mode and int(index) == self._frame:
            result = self._pair_result_at(index)
            if result is not None:
                self._render_pair_result(index, result)
        self._sync_pair_ui()

    @pyqtSlot(int, bool, str)
    def _on_temporal_history_done(self, generation: int, ok: bool,
                                  error: str) -> None:
        if generation != self._pair_generation:
            return
        self._pair_history_active = False
        self._pair_history_task = None
        if not ok:
            self._export_progress.setFormat("Temporal strain rate failed")
            if self._pair_mode:
                self._frame_lbl.setText(
                    f"Temporal strain-rate failed: {error}")
            return
        self._pair_rates_only = False
        self._pair_bulk_ready = set(range(len(self._pair_list)))
        self._pair_cache.clear()
        self._export_progress.setValue(100)
        self._export_progress.setFormat("Temporal sequence ready")
        QTimer.singleShot(2500, self._export_progress.hide)
        strain_cache = getattr(
            self._wizard.analysis, "_temporal_strain_cache", None)
        if strain_cache is not None:
            strain_cache.clear()
        if self._pair_mode:
            self._show_pair_average()
        if self._pending_hdf5_path:
            path = self._pending_hdf5_path
            self._pending_hdf5_path = None
            self._start_hdf5_worker(path)
        self._sync_pair_ui()

    @pyqtSlot(int, int, object, str)
    def _on_pair_ready(self, generation: int, index: int,
                       result, error: str) -> None:
        key = (generation, index)
        self._pair_active.discard(key)
        self._pair_tasks.pop(key, None)
        self._cleanup_pair_store_dirs()
        if generation != self._pair_generation:
            self._pump_pair_workers()
            return

        if error:
            if self._pair_mode and index == self._frame:
                self._pair_avg = None
                self._frame_lbl.setText(
                    f"Pair {index + 1} failed: {error}")
                self._canvas.set_result_overlay_rgba(None)
                if self._play_btn.isChecked():
                    self._play_btn.setChecked(False)
            if self._pair_store is not None:
                self._export_progress.setFormat("Temporal preprocessing failed")
            self._pump_pair_workers()
            return

        if self._pair_store is not None and self._pair_rates_only:
            self._pair_rate_ready.add(index)
            total = max(1, len(self._pair_list))
            ready = len(self._pair_rate_ready)
            self._export_progress.setValue(int(100 * ready / total))
            self._export_progress.setFormat(
                f"Velocity averages {ready}/{total}    %p%")
            self._sync_pair_ui()
        elif self._pair_store is not None:
            self._pair_bulk_ready.add(index)
            if self._pair_sequence_mode == "frame_mean":
                count = len(self._pair_bulk_ready)
                self._export_progress.setValue(int(100 * count / len(self._pair_list)))
                self._export_progress.setFormat(f"Averaging {count}/{len(self._pair_list)}")
                if count == len(self._pair_list):
                    self._export_progress.hide()
                    self._pair_global_ranges.clear()
                    if self._pending_hdf5_path:
                        path, self._pending_hdf5_path = self._pending_hdf5_path, None
                        self._start_hdf5_worker(path)

        self._pair_cache[index] = result
        self._pair_cache.move_to_end(index)
        while len(self._pair_cache) > self._PAIR_CACHE_MAX:
            self._pair_cache.popitem(last=False)

        if self._pair_mode and index == self._frame:
            self._render_pair_result(index, result)
            self._prefetch_pair_neighbors(index)
            if self._play_btn.isChecked():
                self._play_timer.start(
                    int(1000.0 / max(1, self._fps_spin.value())))
        self._start_temporal_history_phase()
        self._pump_pair_workers()

    def _prefetch_pair_neighbors(self, index: int) -> None:
        n = len(self._pair_list)
        if n < 2:
            return
        self._request_pair((index + 1) % n, priority=False)
        if n > 2:
            self._request_pair((index - 1) % n, priority=False)

    def _pair_result_at(self, index: int):
        """Return a cached pair immediately or queue it without blocking Qt."""
        if not self._pair_mode or not self._pair_list:
            return None
        index = max(0, min(int(index), len(self._pair_list) - 1))
        hit = self._pair_cache.get(index)
        if hit is not None:
            self._pair_cache.move_to_end(index)
            return hit
        if self._pair_store is not None and self._pair_store.has(index):
            try:
                hit = self._pair_store[index]
                self._pair_cache[index] = hit
                self._pair_cache.move_to_end(index)
                while len(self._pair_cache) > self._PAIR_CACHE_MAX:
                    self._pair_cache.popitem(last=False)
                return hit
            except Exception as exc:
                self._frame_lbl.setText(f"Could not read temporal pair: {exc}")
        self._request_pair(index, priority=True)
        return None

    def _show_pair_average(self) -> None:
        """Render the current smoothed pair on its ending-frame image."""
        analysis = self._wizard.analysis
        res = self._pair_result_at(self._frame)
        self._preview_rates = None
        if res is None:
            self._support_note.hide()
            self._gap_preview.hide()
            self._pair_avg = None
            a, b = self._pair_list[self._frame]
            img = (self._background_image(analysis.def_paths[b])
                   if b < len(getattr(analysis, 'def_paths', ())) else analysis.reference_image)
            if img is not None:
                self._canvas.set_image(
                    img, keep_view=self._canvas._image_arr is not None,
                    display_scale=0.45)
            self._canvas.set_result_overlay_rgba(None)
            for stat in self._stat_labels.values():
                stat.setText("—")
            self._frame_lbl.setText(
                f"Calculating block {self._frame + 1} / {len(self._pair_list)}"
                f"    {a + 1}→{b + 1}…")
            self._render_trajectories(self._frame)
            return
        self._render_pair_result(self._frame, res)
        self._prefetch_pair_neighbors(self._frame)

    def _render_pair_result(self, index: int, res) -> None:
        """Render an already-computed pair; this always runs on Qt's thread."""
        analysis = self._wizard.analysis
        self._pair_avg = res
        self._preview_rates = None

        a, b = self._pair_list[index]
        img = (self._background_image(analysis.def_paths[b])
               if b < len(getattr(analysis, 'def_paths', ())) else analysis.reference_image)
        if img is not None:
            keep = self._canvas._image_arr is not None
            self._canvas.set_image(
                img, keep_view=keep, display_scale=0.45)

        arr, _ = self._display_array(res)
        if arr is not None and finite_values(arr).size:
            self._apply_overlay(arr)
        else:
            self._support_note.hide()
            self._gap_preview.hide()
            self._canvas.set_result_overlay_rgba(None)

        self._render_trajectories(index)

        self._update_stats(res)
        n = len(self._pair_list)
        if self._pair_sequence_mode == "frame_mean":
            kind = ("Endpoint" if self._field in _ACCUMULATED_STRAIN_FIELDS else
                    "Sum" if self._field in ("u", "v", "mag_inc") else "Mean")
            self._frame_lbl.setText(f"{kind} {index + 1}/{n}    Frames {a + 1}–{b + 1}")
            return
        self._frame_lbl.setText(
            f"Pair {index + 1} / {n}    {a + 1}→{b + 1}")

    def _prev_frame(self) -> None:
        self._slider.setValue(max(0, self._slider.value() - 1))

    def _next_frame(self) -> None:
        self._slider.setValue(min(self._slider.maximum(), self._slider.value() + 1))

    def _advance(self) -> None:
        """Render one playback frame and deduct its render time from the next delay."""
        if not self._play_btn.isChecked():
            return

        started = time.perf_counter()
        nxt = self._slider.value() + 1
        if nxt > self._slider.maximum():
            nxt = 0
        self._slider.setValue(nxt)
        # Slider changes are normally coalesced for interactive dragging. During
        # playback, render this tick synchronously so a costly pair calculation
        # cannot be skipped by the next timer tick repeatedly restarting the
        # scrub timer. The elapsed render time is deducted below.
        self._scrub_timer.stop()
        self._refresh_overlay()

        # An uncached pair is now running on a worker. Do not queue timer ticks
        # while it is pending; _on_pair_ready resumes playback after rendering
        # the requested item. This prevents playback from racing ahead and
        # showing a result under the wrong slider position.
        if self._pair_mode and self._pair_avg is None:
            return

        target = 1000.0 / max(1, self._fps_spin.value())
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        # A floor of one tick keeps the event loop breathing even when the
        # render already exceeds the requested interval.
        self._play_timer.start(int(max(1.0, target - elapsed_ms)))

    def _toggle_play(self, checked: bool) -> None:
        if checked:
            self._play_btn.setText("Pause")
            if self._slider.value() >= self._slider.maximum():
                self._advance()
                return
            if self._pair_mode and self._pair_result_at(self._frame) is None:
                self._show_pair_average()
            else:
                self._play_timer.start(
                    int(1000.0 / max(1, self._fps_spin.value())))
        else:
            self._play_btn.setText("Play")
            self._play_timer.stop()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _export_csv(self) -> None:
        self._play_btn.setChecked(False)
        if self._scrub_timer.isActive():
            self._scrub_timer.stop()
            self._refresh_overlay()
        if self._pair_mode and self._pair_avg is None:
            QMessageBox.information(self, "Export", "Wait for the current block to finish.")
            return
        directory = QFileDialog.getExistingDirectory(self, "Export Directory")
        if not directory:
            return
        try:
            target = self._pair_avg if self._pair_avg is not None else self._frame
            self._wizard.analysis.export_csv(target, directory)
            QMessageBox.information(self, "Exported", f"CSV files saved to:\n{directory}")
        except Exception as e:
            QMessageBox.warning(self, "Export failed", str(e))

    def _export_marker_timeseries(self) -> None:
        """Write the per-frame history of every marker to one spreadsheet."""
        analysis = self._wizard.analysis
        specs = self._marker_specs()
        if not specs:
            QMessageBox.warning(
                self, "No markers",
                "Enable Place markers, then click the point you want to follow.")
            return
        if not analysis.results:
            QMessageBox.warning(self, "Nothing to export", "Run an analysis first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Marker Time Series", "marker_timeseries.csv",
            "CSV files (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            labels = [f"M{i + 1}" for i in range(len(specs))]
            rows = analysis.export_marker_timeseries(specs, path, labels=labels)
            QMessageBox.information(
                self, "Exported",
                f"{rows} rows for {len(specs)} marker(s) written to:\n{path}\n\n"
                "One row per frame per marker. Filter on the marker column, "
                "then plot any field against time_s.")
        except Exception as e:
            QMessageBox.warning(self, "Export Error", str(e))

    def _export_video(self) -> None:
        analysis = self._wizard.analysis
        if not analysis.results:
            QMessageBox.warning(self, "Nothing to export", "Run an analysis first.")
            return

        from strainx.ui.pages.video_export_dialog import VideoExportDialog
        from strainx.ui.video_export import CODECS, export_video

        temporal_available = bool(self._pair_store is not None and self._pair_list)
        temporal_count = len(self._pair_list) if temporal_available else 0

        shape = analysis._ref_shape
        source_size = ((int(shape[1]), int(shape[0]))
                       if shape is not None else None)
        dlg = VideoExportDialog(
            FIELDS, CMAPS, len(analysis.results),
            self._field, self._cmap_combo.currentText(),
            fps=float(self._fps_spin.value()), parent=self,
            source_size=source_size,
            temporal_n_frames=temporal_count,
            default_sequence=("temporal" if self._pair_mode and temporal_available
                              else "standard"))
        # Carry the on-screen colour range into panel 1 so "export what I'm
        # looking at" is the default rather than something to reconstruct.
        rng = self.current_range_spec()
        if dlg._editors:
            e = dlg._editors[0]
            i = e.range_mode.findData(rng.mode)
            if i >= 0:
                e.range_mode.setCurrentIndex(i)
            if rng.vmin is not None:
                e.vmin.setValue(rng.vmin)
                e.vmax.setValue(rng.vmax)
            e.symmetric.setChecked(rng.symmetric)

        if dlg.exec() == 0:
            return
        spec = dlg.spec()
        temporal_export = any(
            panel.content == "field" and
            panel.result_sequence == "temporal"
            for panel in spec.panels)
        if temporal_export and (
                self._pair_store is None or
                len(self._pair_bulk_ready) != len(self._pair_list)):
            if self._pair_store is not None:
                for index in range(len(self._pair_list)):
                    if not self._pair_store.has(index):
                        self._request_pair(index, priority=False)
            QMessageBox.information(
                self, "Temporal preprocessing",
                "The temporal sequence is still being calculated. The progress "
                "bar reads Temporal sequence ready when averaged video "
                "export becomes available.")
            return

        # Coverage and clip-flagging have no per-panel control in the export
        # dialog, so they inherit the viewer's settings. Without this an export
        # would silently fall back to raw min/max and look nothing like the
        # frame the user was looking at when they hit Export.
        for panel in spec.panels:
            panel.range_spec.percentile = rng.percentile
            panel.mark_out_of_range = self._clip_chk.isChecked()

        ext = CODECS.get(spec.codec, (".mp4", None))[0]
        start = getattr(analysis, "last_hdf5_directory", os.path.expanduser("~"))
        default = os.path.join(start, "dic_view" + (".png" if spec.writes_sequence else ext))
        path, _ = QFileDialog.getSaveFileName(self, "Export video", default,
                                              f"*{ext}")
        if not path:
            return

        self._export_progress.show()
        self._export_progress.setValue(0)
        self._export_progress.setFormat("Rendering… %p%")
        markers = self._marker_specs()
        trail = self._trail_combo.currentData() or 0
        spec.trail = trail

        self._video_worker = _VideoWorker(
            analysis, spec, path, markers,
            temporal_results=(self._pair_store if temporal_export else None),
            temporal_pairs=(self._pair_list if temporal_export else None),
            parent=self)
        self._video_store_generation = (
            self._pair_generation if temporal_export else None)
        if self._video_store_generation is not None:
            self._pair_retained_generations.add(self._video_store_generation)
        self._video_worker.progress.connect(self._export_progress.setValue)
        self._video_worker.done.connect(self._on_video_done)
        self._video_worker.start()

    def _on_video_done(self, ok: bool, msg: str) -> None:
        generation = getattr(self, "_video_store_generation", None)
        if generation is not None:
            self._pair_retained_generations.discard(generation)
            self._video_store_generation = None
            self._cleanup_pair_store_dirs()
        self._export_progress.setValue(100 if ok else 0)
        self._export_progress.setFormat("Video export complete" if ok else "Video export failed")
        QTimer.singleShot(2500, self._export_progress.hide)
        if ok:
            QMessageBox.information(self, "Exported", f"Written to:\n{msg}")
        else:
            QMessageBox.warning(self, "Export Error", msg)

    def _export_hdf5(self) -> None:
        # Use shared memory directory
        start_dir = getattr(self._wizard.analysis, "last_hdf5_directory", os.path.expanduser("~"))
        default_path = os.path.join(start_dir, "dic_results.h5")

        path, _ = QFileDialog.getSaveFileName(
            self, "Save HDF5", default_path, "HDF5 files (*.h5 *.hdf5)"
        )
        if not path:
            return

        # Save memory
        self._wizard.analysis.last_hdf5_directory = os.path.dirname(path)
        self._wizard.analysis.save_settings()

        if self._pair_mode and (
                self._pair_store is None or
                len(self._pair_bulk_ready) != len(self._pair_list)):
            self._pending_hdf5_path = path
            if self._pair_store is None:
                self._begin_pair_bulk()
            else:
                for index in range(len(self._pair_list)):
                    if not self._pair_store.has(index):
                        self._request_pair(index, priority=False)
            self._export_progress.show()
            self._export_progress.setFormat("Preparing temporal HDF5 data… %p%")
            return

        self._start_hdf5_worker(path)

    def _start_hdf5_worker(self, path: str) -> None:
        self._export_progress.show()
        self._export_progress.setValue(0)
        self._export_progress.setFormat("Exporting HDF5…  %p%")
        self._export_progress.setStyleSheet(
            f"QProgressBar {{ background: {C_CARD}; border: 1px solid {C_BORDER}; border-radius:3px; color: {C_TEXT}; }}"
            f"QProgressBar::chunk {{ background: {C_ACCENT}; border-radius: 3px; }}"
        )

        temporal_results = self._pair_store if self._pair_mode else None
        metadata = ({
            "mode": self._pair_sequence_mode,
            "strain_window": self._pair_strain_window,
        } if temporal_results is not None else {})
        if metadata.get("mode") == "frame_mean":
            metadata.update(semantics="inclusive_fixed_grid_blocks",
                            tensor_first=self._tensor_first,
                            rate_semantics=("equivalent_of_mean_tensor" if self._tensor_first
                                            else "mean_of_valid_rates_strict_majority"),
                            strain_semantics="accumulated_strain_at_final_frame")
        self._export_worker = ExportWorker(
            self._wizard.analysis, path,
            temporal_results=temporal_results,
            temporal_pairs=(self._pair_list if temporal_results is not None else None),
            temporal_metadata=metadata, parent=self)
        self._hdf_store_generation = (
            self._pair_generation if temporal_results is not None else None)
        if self._hdf_store_generation is not None:
            self._pair_retained_generations.add(self._hdf_store_generation)
        self._export_worker.progress_export.connect(self._export_progress.setValue)
        self._export_worker.finished_export.connect(self._on_export_finished)
        self._export_worker.start()

    def _on_export_finished(self, success, result_str):
        generation = getattr(self, "_hdf_store_generation", None)
        if generation is not None:
            self._pair_retained_generations.discard(generation)
            self._hdf_store_generation = None
            self._cleanup_pair_store_dirs()
        if success:
            self._export_progress.setValue(100)
            self._export_progress.setFormat("Export complete")
            self._export_progress.setStyleSheet(
                f"QProgressBar {{ background: {C_CARD}; border: 1px solid {C_BORDER}; border-radius:3px; color: {C_TEXT}; }}"
                f"QProgressBar::chunk {{ background: {C_SUCCESS}; border-radius: 3px; }}"
            )
        else:
            self._export_progress.setFormat("Export failed")
            self._export_progress.setStyleSheet(
                f"QProgressBar {{ background: {C_CARD}; border: 1px solid {C_BORDER}; border-radius:3px; color: red; }}"
                f"QProgressBar::chunk {{ background: {C_CARD}; }}"
            )
            QMessageBox.warning(self, "Export Error", result_str)
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sep(self) -> QFrame:
        f = QFrame()
        f.setFrameShape(QFrame.Shape.HLine)
        f.setStyleSheet(f"background:{C_BORDER}; max-height:1px;")
        return f

    def _nav_btn(self, icon: str, slot) -> QToolButton:
        btn = QToolButton()
        btn.setText(icon)
        btn.setFixedSize(30, 30)
        btn.clicked.connect(slot)
        btn.setStyleSheet(
            f"QToolButton {{ background:{C_CARD}; color:{C_TEXT2}; "
            f"border:1px solid {C_BORDER}; border-radius:3px; font-size:13px; }} "
            f"QToolButton:hover {{ background:{C_BORDER}; color:{C_TEXT}; }}"
        )
        return btn
