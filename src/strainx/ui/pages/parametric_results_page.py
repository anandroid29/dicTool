"""Interactive comparison viewer for lazily loaded parametric DIC caches."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import queue
import threading

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QAbstractSpinBox, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMenu, QMessageBox, QPushButton, QRadioButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QVBoxLayout, QWidget, QSplitter,
    QStackedWidget, QProgressDialog, QLineEdit,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from strainx.core.compact_field import CompactField, finite_values
from strainx.core.parametric import ParametricSweep
from strainx.core.stats import field_summary, robust_limits, curve_noise_summary
from strainx.core.units import Calibration, LENGTH_UNIT_ORDER
from strainx.ui import render
from strainx.ui.components import ResultColorBar
from strainx.ui.curve_noise_plot import CurveNoisePlot
from strainx.ui.image_canvas import ImageCanvas
from strainx.ui.parametric_plot_3d import ParametricPlot3D
from strainx.ui.pages.results_page import _interpolate_between_subset_centres
from strainx.ui.result_controls import (
    CMAPS, DEFAULT_CMAP, DEFAULT_COVERAGE_TEXT, FieldFamilySelector,
)
from strainx.ui.theme import (
    C_BG, C_BORDER, C_CARD, C_SURFACE, C_TEXT, C_TEXT2, C_TEXT3,
)


PARAMETRIC_FIELDS = {
    "u": ("Horizontal displacement u", "px"),
    "v": ("Vertical displacement v", "px"),
    "magnitude": ("Displacement magnitude", "px"),
    "Vx": ("Horizontal velocity Vx", "px/s"),
    "Vy": ("Vertical velocity Vy", "px/s"),
    "Veff": ("Velocity magnitude", "px/s"),
    "Eeff_rate": ("Equivalent strain rate", "s⁻¹"),
    "Eeff_gl": ("Accumulated equivalent strain", ""),
    "corr": ("ZNSSD correlation cost", ""),
    "valid": ("Valid coverage", ""),
}

PARAMETRIC_FIELD_GROUPS = {
    "Displacement": ["u", "v", "magnitude"],
    "Velocity": ["Vx", "Vy", "Veff"],
    "Strain rate": ["Eeff_rate"],
    "Strain": ["Eeff_gl"],
    "Quality": ["corr", "valid"],
}


def _bar_colors(cmap_name: str) -> list[tuple[int, int, int]]:
    cmap = render.get_cmap(cmap_name, 64)
    return [tuple(int(channel * 255) for channel in cmap(i / 63)[:3])
            for i in range(64)]


class _ComparisonPanel(QFrame):
    def __init__(self, case_index: int, parent=None):
        super().__init__(parent)
        self.setObjectName("comparisonPanel")
        self.case_index = case_index
        self.values = self.rendered_rgb = None
        self.title_text = self.unit = ""
        self.spacing = 1
        self.origin = 0
        self.limits = (0.0, 1.0)
        self.cmap_name = DEFAULT_CMAP
        self._stats_primary = ""
        self._stats_secondary = ""
        self.setStyleSheet(
            f"QFrame#comparisonPanel{{background:{C_CARD};border:1px solid {C_BORDER};"
            "border-radius:4px;}QLabel{background:transparent;border:none;}")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(3)
        self.heading = QLabel()
        self.heading.setSizePolicy(QSizePolicy.Policy.Ignored,
                                   QSizePolicy.Policy.Fixed)
        self.heading.setMinimumWidth(0)
        self.heading.setStyleSheet(
            f"color:{C_TEXT};font-size:11px;font-weight:700;"
            "background:transparent;border:none;")
        layout.addWidget(self.heading)

        self.canvas = ImageCanvas()
        self.canvas.seed_enabled = False
        self.canvas.show_cursor_readout = False
        self.canvas.probe_corner_readout = True
        self.set_probe_frozen(False)
        self.canvas.setMinimumSize(220, 150)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding,
                                  QSizePolicy.Policy.Expanding)
        self.canvas.set_linked_view(True)
        layout.addWidget(self.canvas, 1)

        self.stats = QLabel()
        self.stats.setWordWrap(True)
        self.stats.setStyleSheet(
            f"color:{C_TEXT2};font-size:11px;background:transparent;border:none;"
            "font-family:'Cascadia Mono','Consolas',monospace;")
        layout.addWidget(self.stats)

    def update_content(self, *, title: str, values, background: np.ndarray,
                       overlay: np.ndarray, rgb: np.ndarray,
                       limits: tuple[float, float], cmap_name: str, unit: str,
                       coverage: float, corr: float, spacing: int = 1,
                       origin: int = 0) -> None:
        self.values, self.rendered_rgb = values, rgb
        self.title_text, self.unit = title, unit
        self.spacing, self.origin = int(spacing), int(origin)
        self.limits, self.cmap_name = limits, cmap_name
        self._update_heading_layout()
        self.heading.setToolTip(title)
        self.canvas.set_image(
            background.astype(np.float32) / 255.0,
            keep_view=self.canvas._image_arr is not None)
        self.canvas.set_result_overlay_rgba(overlay)
        summary = field_summary(values)
        if summary is None:
            self._stats_primary = "No finite values on this frame."
            self._stats_secondary = ""
        else:
            suffix = f" {unit}" if unit else ""
            self._stats_primary = (
                f"mean {summary['mean']:.5g}{suffix}   "
                f"median {summary['median']:.5g}{suffix}   "
                f"std {summary['std']:.4g}{suffix}")
            self._stats_secondary = (
                f"P1–P99 {summary['p_low']:.4g}…{summary['p_high']:.4g}   "
                f"points {summary['count']:,}   valid {coverage:.1%}   "
                f"ZNSSD {corr:.5g}")
        self._update_stats_layout()
        self.canvas.probe_annotation = None

    def _update_stats_layout(self) -> None:
        separator = "   " if self.width() >= 620 else "\n"
        self.stats.setText(separator.join(
            text for text in (self._stats_primary, self._stats_secondary)
            if text))

    def show_probe(self, coordinate) -> None:
        text = None
        if coordinate is not None and self.values is not None:
            x, y = coordinate
            value = _interpolate_between_subset_centres(
                self.values, x, y, self.spacing, self.origin)
            reading = (f"{value:.6g}" + (f" {self.unit}" if self.unit else "")
                       if value is not None else "no valid sample")
            text = f"x={x}  y={y}  {reading}"
        if self.canvas.probe_annotation != text:
            self.canvas.probe_annotation = text
            self.canvas.update()

    def set_probe_frozen(self, frozen, coordinate=None) -> None:
        hint = "← / →: previous / next frame\nF: freeze point · R: release"
        if frozen and coordinate is not None:
            hint += f"\nPoint frozen at x={coordinate[0]}, y={coordinate[1]}"
        self.canvas.controls_hint = hint
        self.canvas.update()

    def _update_heading_layout(self) -> None:
        width = max(0, self.heading.width())
        self.heading.setText(self.heading.fontMetrics().elidedText(
            self.title_text, Qt.TextElideMode.ElideRight, width))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_heading_layout()
        self._update_stats_layout()


class ParametricResultsPage(QWidget):
    def __init__(self, wizard):
        super().__init__()
        self._wizard = wizard
        self._sweep = None
        self._calibration = Calibration()
        self._panels: dict[int, _ComparisonPanel] = {}
        self._linked_state = None
        self._page_index = 0
        self._row_splitters = []
        self._column_sizes = []
        self._row_sizes = []
        self._loaded_key, self._loaded = None, []
        self._global_ranges: dict[tuple, tuple[float, float]] = {}
        self._image_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._compute_queue = queue.SimpleQueue()
        self._compute_progress_queue = queue.SimpleQueue()
        self._compute_thread = None
        self._compute_request = None
        self._compute_cancel = None
        self._compute_completed = 0
        self._compute_total = 0
        self._compute_display_completed = -1
        self._compute_display_percent = -1
        self._compute_percent = 0
        self._compute_label = "Computing selected results"
        self._compute_progress = None
        self._compute_poll = QTimer(self)
        self._compute_poll.setInterval(50)
        self._compute_poll.timeout.connect(self._poll_compute)
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._advance)
        self._probe_plot_timer = QTimer(self)
        self._probe_plot_timer.setSingleShot(True)
        self._probe_plot_timer.setInterval(60)
        self._probe_plot_timer.timeout.connect(
            lambda: self._update_plot(self._loaded, self._selected()))
        self._plot_axes = None
        self._curve_noise_results = []
        self._probe_frozen = False
        self._latest_probe_coordinate = None
        self._grid_shape_timer = QTimer(self)
        self._grid_shape_timer.setSingleShot(True)
        self._grid_shape_timer.timeout.connect(self._apply_grid_shape)
        self._force_background_load = False
        self._defer_next_sweep_load = False
        self._build_ui()
        self._keyboard_shortcuts = []
        for key, action in ((Qt.Key.Key_Left, lambda: self._step_frame(-1)),
                            (Qt.Key.Key_Right, lambda: self._step_frame(1)),
                            (Qt.Key.Key_F, lambda: self._set_probe_frozen(True)),
                            (Qt.Key.Key_R, lambda: self._set_probe_frozen(False))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(key in (Qt.Key.Key_Left, Qt.Key.Key_Right))
            shortcut.activated.connect(action)
            self._keyboard_shortcuts.append(shortcut)
        QApplication.instance().focusChanged.connect(self._update_keyboard_shortcuts)
        self._update_keyboard_shortcuts()

    def _update_keyboard_shortcuts(self, *_args):
        focus = QApplication.focusWidget()
        editing = False
        if focus is not None and self.isAncestorOf(focus):
            while focus is not None and focus is not self:
                if isinstance(focus, (QLineEdit, QAbstractSpinBox, QComboBox)):
                    editing = True
                    break
                focus = focus.parentWidget()
        for shortcut in self._keyboard_shortcuts:
            shortcut.setEnabled(not editing)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        top = QWidget()
        top.setObjectName("parametricTopBar")
        top.setStyleSheet(
            f"QWidget#parametricTopBar{{background:{C_SURFACE};"
            f"border-bottom:1px solid {C_BORDER};}}")
        rows = QVBoxLayout(top)
        rows.setContentsMargins(16, 8, 16, 8)
        rows.setSpacing(8)
        select_row = QHBoxLayout()
        select_row.setSpacing(8)
        rows.addLayout(select_row)
        display = QWidget()
        display_row = QHBoxLayout(display)
        display_row.setContentsMargins(0, 0, 0, 0)
        display_row.setSpacing(8)
        rows.addWidget(display)
        display.hide()

        home = QPushButton("Session")
        menu = QMenu(home)
        menu.addAction("Add HDF5…", self._add_hdf5)
        menu.addSeparator()
        menu.addAction("New session…", self._wizard.new_session)
        home.setMenu(menu)
        select_row.addWidget(home)
        select_row.addSpacing(8)
        summary_row = QHBoxLayout()
        summary_row.setSpacing(8)
        rows.addLayout(summary_row)
        self._sidebar_toggle = QPushButton("Hide parameters")
        self._sidebar_toggle.setCheckable(True)
        self._sidebar_toggle.toggled.connect(self._set_sidebar_collapsed)
        summary_row.addWidget(self._sidebar_toggle)
        self._plot_toggle = QPushButton("Hide graph")
        self._plot_toggle.setCheckable(True)
        self._plot_toggle.toggled.connect(self._set_plot_collapsed)
        summary_row.addWidget(self._plot_toggle)
        self._field_selector = FieldFamilySelector(
            PARAMETRIC_FIELDS, PARAMETRIC_FIELD_GROUPS, "u")
        self._field_selector.field_changed.connect(self._field_changed)
        select_row.addWidget(self._field_selector)
        self._cat_combo = self._field_selector.category_combo
        self._field_btns = self._field_selector.buttons

        select_row.addStretch()
        cols_lbl = QLabel("Cols:")
        cols_lbl.setStyleSheet(f"color:{C_TEXT2};font-size:11px;background:transparent;")
        select_row.addWidget(cols_lbl)
        self._columns = QSpinBox()
        self._columns.setRange(1, 6)
        self._columns.setValue(2)
        self._columns.setFixedWidth(54)
        self._columns.setKeyboardTracking(False)
        self._columns.setToolTip(
            "Columns per page. Drag a vertical divider between cards to resize them.")
        self._columns.valueChanged.connect(self._queue_grid_shape_change)
        select_row.addWidget(self._columns)
        rows_lbl = QLabel("Rows:")
        rows_lbl.setStyleSheet(f"color:{C_TEXT2};font-size:11px;background:transparent;")
        select_row.addWidget(rows_lbl)
        self._rows = QSpinBox()
        self._rows.setRange(1, 6)
        self._rows.setValue(3)
        self._rows.setFixedWidth(54)
        self._rows.setKeyboardTracking(False)
        self._rows.setToolTip(
            "Rows per page. Drag a horizontal divider between rows to resize them.")
        self._rows.valueChanged.connect(self._queue_grid_shape_change)
        select_row.addWidget(self._rows)
        self._fit_all_button = QPushButton("Fit all")
        self._fit_all_button.setFixedHeight(28)
        self._fit_all_button.setToolTip("Centre and fit every visible panel.")
        self._fit_all_button.clicked.connect(self._fit_all)
        select_row.addWidget(self._fit_all_button)
        self._page_back = QPushButton("‹")
        self._page_back.setFixedSize(32, 32)
        self._page_back.setAccessibleName("Previous page")
        self._page_back.clicked.connect(lambda: self._change_page(-1))
        select_row.addWidget(self._page_back)
        self._page_text = QLabel("1 / 1")
        self._page_text.setStyleSheet(
            f"color:{C_TEXT2};font-size:11px;font-family:'Cascadia Mono','Consolas',monospace;")
        select_row.addWidget(self._page_text)
        self._page_forward = QPushButton("›")
        self._page_forward.setFixedSize(32, 32)
        self._page_forward.setAccessibleName("Next page")
        self._page_forward.clicked.connect(lambda: self._change_page(1))
        select_row.addWidget(self._page_forward)
        self._summary = QLabel()
        self._summary.setStyleSheet(f"color:{C_TEXT2};font-size:10px;")
        self._summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._summary.setMinimumWidth(100)
        summary_row.addWidget(self._summary, 1)

        display_row.addWidget(QLabel("Colormap:"))
        self._cmap = QComboBox()
        self._cmap.addItems(CMAPS)
        self._cmap.setCurrentText(DEFAULT_CMAP)
        self._cmap.setFixedWidth(108)
        self._cmap.currentTextChanged.connect(self.refresh)
        display_row.addWidget(self._cmap)
        display_row.addWidget(QLabel("Scale:"))
        self._scale_group = QButtonGroup(self)
        self._frame_scale = QRadioButton("Frame")
        self._global_scale = QRadioButton("Sequence")
        self._manual_scale = QRadioButton("Range")
        self._frame_scale.setToolTip("One shared scale for all shown cases on this frame.")
        self._global_scale.setToolTip(
            "One shared scale across every frame of the selected cases. Computed on demand.")
        self._manual_scale.setToolTip("Use the limits entered here.")
        for button in (self._frame_scale, self._global_scale, self._manual_scale):
            self._scale_group.addButton(button)
            display_row.addWidget(button)
        self._frame_scale.setChecked(True)
        self._scale_group.buttonToggled.connect(self._scale_changed)

        self._range_min, self._range_max = QDoubleSpinBox(), QDoubleSpinBox()
        for box in (self._range_min, self._range_max):
            box.setDecimals(6)
            box.setRange(-1e12, 1e12)
            box.setFixedWidth(96)
            box.setEnabled(False)
            box.hide()
            box.setKeyboardTracking(False)
            box.valueChanged.connect(self.refresh)
            display_row.addWidget(box)
        self._fit_range = QPushButton("Fit range")
        self._fit_range.setFixedWidth(72)
        self._fit_range.setEnabled(False)
        self._fit_range.hide()
        self._fit_range.setToolTip("Use this frame's shared limits as a fixed range.")
        self._fit_range.clicked.connect(self._fit_current_range)
        display_row.addWidget(self._fit_range)
        self._symmetric = QCheckBox("Sym")
        self._symmetric.setToolTip("Centre the shared colour scale on zero.")
        self._symmetric.stateChanged.connect(self.refresh)
        display_row.addWidget(self._symmetric)
        display_row.addWidget(QLabel("Coverage:"))
        self._coverage = QComboBox()
        for text, value in (("100%", 100.0), ("99.5%", 99.5), ("99%", 99.0),
                            ("98%", 98.0), ("95%", 95.0), ("90%", 90.0)):
            self._coverage.addItem(text, value)
        self._coverage.setCurrentText(DEFAULT_COVERAGE_TEXT)
        self._coverage.setFixedWidth(74)
        self._coverage.setToolTip(
            "Share of finite samples covered by automatic colour limits.")
        self._coverage.currentIndexChanged.connect(self.refresh)
        display_row.addWidget(self._coverage)
        self._flag_clipped = QCheckBox("Flag clipped")
        self._flag_clipped.setChecked(True)
        self._flag_clipped.setToolTip(
            "Show values outside the chosen range in cyan or magenta.")
        self._flag_clipped.stateChanged.connect(self.refresh)
        display_row.addWidget(self._flag_clipped)
        display_row.addStretch()
        self._display_btn = QPushButton("Display")
        self._display_btn.setCheckable(True)
        self._display_btn.toggled.connect(display.setVisible)
        select_row.addSpacing(8)
        select_row.addWidget(self._display_btn)
        export_grid = QPushButton("Export…")
        export_grid.setToolTip("Save the visible comparison page")
        export_grid.clicked.connect(self._export_grid)
        select_row.addWidget(export_grid)
        for control in (home, self._display_btn, export_grid):
            control.setFixedSize(108, 32)
        root.addWidget(top)

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        self._sidebar = QWidget()
        self._sidebar.setObjectName("parametricSidebar")
        self._sidebar.setFixedWidth(256)
        self._sidebar.setStyleSheet(
            f"QWidget#parametricSidebar{{background:{C_SURFACE};"
            f"border-right:1px solid {C_BORDER};}}")
        sidebar_outer = QVBoxLayout(self._sidebar)
        sidebar_outer.setContentsMargins(0, 0, 0, 0)
        sidebar_outer.setSpacing(0)
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        side_scroll.setStyleSheet(f"QScrollArea{{background:{C_SURFACE};border:none;}}")
        side_content = QWidget()
        side_content.setObjectName("parametricSidebarContent")
        side_content.setStyleSheet(
            f"QWidget#parametricSidebarContent{{background:{C_SURFACE};}}"
            "QWidget#parametricSidebarContent QLabel{background:transparent;}")
        side = QVBoxLayout(side_content)
        side.setContentsMargins(10, 10, 10, 10)
        side.setSpacing(8)
        side_scroll.setWidget(side_content)
        sidebar_outer.addWidget(side_scroll, 1)
        title = QLabel("PARAMETERS TO VARY")
        title.setStyleSheet(
            f"color:{C_TEXT3};font-size:11px;font-weight:700;letter-spacing:1px;")
        self._quality = QPushButton("Quality report")
        self._quality.clicked.connect(self._quality_report)
        side.addWidget(self._quality)
        side.addWidget(title)
        self._axis_x = QComboBox()
        for label, value in (("Subset radius r", "radius"),
                             ("Grid spacing", "grid"),
                             ("Strain window", "window"),
                             ("Temporal span", "temporal")):
            self._axis_x.addItem(label, value)
        self._axis_x.currentIndexChanged.connect(self._axes_changed)
        self._axis_y = QComboBox()
        self._axis_y.addItem("No second variable", None)
        for label, value in (("Grid spacing", "grid"),
                             ("Subset radius r", "radius"),
                             ("Strain window", "window"),
                             ("Temporal span", "temporal")):
            self._axis_y.addItem(label, value)
        self._axis_y.currentIndexChanged.connect(self._axes_changed)
        side.addWidget(QLabel("Graph x axis"))
        side.addWidget(self._axis_x)
        self._axis_x_range, self._axis_x_min, self._axis_x_max = (
            self._make_axis_range())
        side.addWidget(self._axis_x_range)
        self._axis_y_values_label = QLabel("Graph y axis (optional)")
        side.addWidget(self._axis_y_values_label)
        side.addWidget(self._axis_y)
        self._axis_y_range, self._axis_y_min, self._axis_y_max = (
            self._make_axis_range())
        side.addWidget(self._axis_y_range)
        side.addSpacing(3)
        fixed_heading = QLabel("FIXED VARIABLES")
        fixed_heading.setStyleSheet(
            f"color:{C_TEXT3};font-size:11px;font-weight:700;"
            "letter-spacing:1px;border:none;")
        side.addWidget(fixed_heading)
        self._fixed = {}
        self._fixed_rows = {}
        self._fixed_labels = {}
        for key, label in (("radius", "Subset radius"),
                           ("grid", "Grid spacing"),
                           ("window", "Strain window"),
                           ("temporal", "Temporal span")):
            row = QWidget()
            row.setStyleSheet("background:transparent;")
            row.setSizePolicy(QSizePolicy.Policy.Preferred,
                              QSizePolicy.Policy.Fixed)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(5)
            name = QLabel(label)
            name.setStyleSheet(
                f"color:{C_TEXT2};font-size:11px;"
                "background:transparent;border:none;")
            row_layout.addWidget(name, 1)
            combo = QComboBox()
            combo.setFixedWidth(96)
            combo.currentIndexChanged.connect(self._selection_changed)
            row_layout.addWidget(combo)
            side.addWidget(row)
            self._fixed[key] = combo
            self._fixed_rows[key] = row
            self._fixed_labels[key] = name
        self._summary_mode = QComboBox()
        self._summary_mode.addItem("Hover value", "probe")
        self._summary_mode.addItem("ROI mean", "mean")
        self._summary_mode.addItem("ROI median", "median")
        self._summary_mode.addItem("ROI P95 |value|", "p95")
        self._summary_mode.currentIndexChanged.connect(
            lambda *_: self._update_plot(self._loaded, self._selected()))
        side.addStretch(1)
        self._cache_note = QLabel()
        self._cache_note.hide()
        self._cache_note.setWordWrap(True)
        self._cache_note.setSizePolicy(QSizePolicy.Policy.Preferred,
                                       QSizePolicy.Policy.Fixed)
        self._cache_note.setStyleSheet(
            f"color:{C_TEXT2};font-size:11px;"
            "background:transparent;border:none;")
        side.addWidget(self._cache_note)
        body_layout.addWidget(self._sidebar)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet(f"background:{C_BG};border:none;")
        self._grid_host = QWidget()
        grid_host_layout = QVBoxLayout(self._grid_host)
        grid_host_layout.setContentsMargins(14, 14, 14, 14)
        grid_host_layout.setSpacing(0)
        self._grid_splitter = QSplitter(Qt.Orientation.Vertical)
        self._grid_splitter.setChildrenCollapsible(False)
        self._grid_splitter.setHandleWidth(7)
        self._grid_splitter.setStyleSheet(
            f"QSplitter::handle{{background:{C_BORDER};}}"
            f"QSplitter::handle:hover{{background:{C_TEXT3};}}")
        self._grid_splitter.splitterMoved.connect(self._row_splitter_moved)
        grid_host_layout.addWidget(self._grid_splitter)
        self._empty_label = QLabel("No combinations match the selected variables.")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setStyleSheet(f"color:{C_TEXT2};font-size:13px;")
        self._scroll.setWidget(self._grid_host)
        self._splitter = QSplitter(Qt.Orientation.Vertical)
        self._splitter.addWidget(self._scroll)
        self._plot_figure = Figure(figsize=(7, 2.2), facecolor=C_CARD)
        self._plot_figure.subplots_adjust(
            left=0.11, right=0.86, bottom=0.22, top=0.88)
        self._plot_canvas = FigureCanvasQTAgg(self._plot_figure)
        self._plot_3d = ParametricPlot3D()
        self._plot_stack = QStackedWidget()
        self._plot_stack.addWidget(self._plot_canvas)
        self._plot_stack.addWidget(self._plot_3d)
        self._probe_coordinate = None
        self._plot_stack.setMinimumHeight(185)
        self._graph_area = QWidget()
        self._graph_area.setObjectName("parametricGraphArea")
        self._graph_area.setStyleSheet(
            f"QWidget#parametricGraphArea{{background:{C_CARD};}}"
            f"QLabel{{background:transparent;color:{C_TEXT};border:none;}}")
        graph_layout = QVBoxLayout(self._graph_area)
        graph_layout.setContentsMargins(8, 4, 8, 0)
        graph_layout.setSpacing(3)
        graph_controls = QHBoxLayout()
        graph_controls.addWidget(QLabel("Graph metric:"))
        graph_controls.addWidget(self._summary_mode)
        self._curve_noise_toggle = QPushButton("Hide residuals")
        self._curve_noise_toggle.setCheckable(True)
        self._curve_noise_toggle.setChecked(True)
        self._curve_noise_toggle.setFixedHeight(26)
        self._curve_noise_toggle.setToolTip(
            "Deviation from neighbour interpolation along the parameter curve. "
            "Real curvature can contribute. Use Quality report for unloaded P95.")
        self._curve_noise_toggle.toggled.connect(self._toggle_noise_graph)
        self._noise_readout = QLabel()
        self._noise_readout.setSizePolicy(QSizePolicy.Policy.Expanding,
                                          QSizePolicy.Policy.Fixed)
        self._noise_readout.setStyleSheet(
            f"color:{C_TEXT2};background:transparent;border:none;"
            "font-family:'Cascadia Mono','Consolas',monospace;font-size:10px;")
        graph_controls.addWidget(self._noise_readout, 1)
        self._graph_context = QLabel()
        self._graph_context.setStyleSheet(
            f"color:{C_TEXT3};background:transparent;border:none;font-size:10px;")
        graph_controls.addWidget(self._graph_context)
        graph_controls.addWidget(self._curve_noise_toggle)
        graph_layout.addLayout(graph_controls)
        graph_splitter = QSplitter(Qt.Orientation.Horizontal)
        graph_splitter.setChildrenCollapsible(False)
        graph_splitter.setHandleWidth(6)
        graph_splitter.setStyleSheet(
            f"QSplitter::handle{{background:{C_BORDER};}}"
            f"QSplitter::handle:hover{{background:{C_TEXT3};}}")
        graph_splitter.addWidget(self._plot_stack)
        self._noise_graph_area = QWidget()
        self._noise_graph_area.setMinimumWidth(210)
        self._noise_graph_area.setMaximumWidth(340)
        noise_layout = QVBoxLayout(self._noise_graph_area)
        noise_layout.setContentsMargins(4, 0, 0, 0)
        noise_layout.setSpacing(3)
        noise_hdr = QLabel("CURVE RESIDUAL  (%)")
        noise_hdr.setStyleSheet(
            f"color:{C_TEXT3};font-size:11px;font-weight:700;letter-spacing:0.6px;"
            "background:transparent;border:none;")
        noise_layout.addWidget(noise_hdr)
        self._noise_plot = CurveNoisePlot()
        noise_layout.addWidget(self._noise_plot, 1)
        graph_splitter.addWidget(self._noise_graph_area)
        graph_splitter.setStretchFactor(0, 3)
        graph_splitter.setStretchFactor(1, 2)
        graph_splitter.setSizes([720, 380])
        graph_layout.addWidget(graph_splitter, 1)
        self._splitter.addWidget(self._graph_area)
        self._splitter.setSizes([650, 240])
        self._plot_sizes = [650, 240]
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self._splitter, 1)
        self._colorbar_row = QWidget()
        colorbar_layout = QHBoxLayout(self._colorbar_row)
        colorbar_layout.setContentsMargins(14, 0, 14, 0)
        colorbar_layout.setSpacing(6)
        self._shared_colorbar = ResultColorBar()
        self._shared_colorbar.setToolTip(
            "Shared colour scale for the visible comparisons.")
        colorbar_layout.addWidget(self._shared_colorbar)
        self._colorbar_unit = QLabel()
        self._colorbar_unit.setMinimumWidth(38)
        colorbar_layout.addWidget(self._colorbar_unit)
        right_layout.addWidget(self._colorbar_row)
        body_layout.addWidget(right, 1)
        root.addWidget(body, 1)

        bottom = QWidget()
        bottom.setObjectName("parametricTransport")
        bottom.setStyleSheet(
            f"QWidget#parametricTransport{{background:{C_SURFACE};"
            f"border-top:1px solid {C_BORDER};}}")
        transport = QHBoxLayout(bottom)
        transport.setContentsMargins(16, 10, 16, 10)
        transport.setSpacing(8)
        previous = QPushButton("Previous")
        previous.setFixedWidth(76)
        previous.clicked.connect(lambda: self._step_frame(-1))
        transport.addWidget(previous)
        self._play = QPushButton("Play")
        self._play.setCheckable(True)
        self._play.setFixedWidth(58)
        self._play.toggled.connect(self._toggle_play)
        transport.addWidget(self._play)
        following = QPushButton("Next")
        following.setFixedWidth(58)
        following.clicked.connect(lambda: self._step_frame(1))
        transport.addWidget(following)
        self._frame_text = QLabel("Frame 1 / 1")
        transport.addWidget(self._frame_text)
        self._frame = QSlider(Qt.Orientation.Horizontal)
        self._frame.valueChanged.connect(self._data_changed)
        transport.addWidget(self._frame, 1)
        transport.addWidget(QLabel("Playback:"))
        self._playback_rate = QComboBox()
        for label, fps in (("2 fps", 2), ("5 fps", 5), ("10 fps", 10),
                           ("20 fps", 20)):
            self._playback_rate.addItem(label, fps)
        self._playback_rate.setCurrentText("5 fps")
        self._playback_rate.setFixedWidth(78)
        transport.addWidget(self._playback_rate)
        transport.addSpacing(12)
        transport.addWidget(QLabel("1 px ="))
        self._pixel_size = QDoubleSpinBox()
        self._pixel_size.setDecimals(9)
        self._pixel_size.setRange(0.0, 1e9)
        self._pixel_size.setSpecialValueText("uncalibrated")
        self._pixel_size.setKeyboardTracking(False)
        self._pixel_size.setFixedWidth(116)
        self._pixel_size.setToolTip(
            "Physical size of one pixel. Changes display values only; "
            "the cached analysis remains in pixels.")
        self._pixel_size.valueChanged.connect(self._pixel_size_changed)
        transport.addWidget(self._pixel_size)
        self._length_unit = QComboBox()
        self._length_unit.addItems(LENGTH_UNIT_ORDER)
        self._length_unit.setFixedWidth(64)
        self._length_unit.currentTextChanged.connect(self._length_unit_changed)
        transport.addWidget(self._length_unit)
        from strainx.ui.components import ControlsToggle
        self._control_bar = top
        self._controls_toggle = ControlsToggle(self._set_controls_hidden)
        transport.addSpacing(8)
        transport.addWidget(self._controls_toggle)
        root.addWidget(bottom)

    def _set_controls_hidden(self, hidden):
        self._control_bar.setVisible(not hidden)
        self._sidebar.setVisible(not hidden and not self._sidebar_toggle.isChecked())

    @property
    def current_field(self) -> str:
        return self._field_selector.field

    def on_enter(self) -> None:
        sweep = getattr(self._wizard, "parametric_sweep", None)
        if sweep is None:
            return
        self.set_sweep(sweep) if sweep is not self._sweep else self.refresh()

    def on_leave(self) -> None:
        self._play_timer.stop()
        self._probe_plot_timer.stop()
        self._play.blockSignals(True)
        self._play.setChecked(False)
        self._play.blockSignals(False)
        self._play.setText("Play")
        if self._compute_cancel is not None:
            self._compute_cancel[0] = True
        self._compute_request = None
        self._close_compute_progress()

    def shutdown(self) -> None:
        self.on_leave()

    def defer_next_sweep_load(self) -> None:
        """Keep the first disk-backed frame load off the GUI thread."""
        self._defer_next_sweep_load = True

    def set_sweep(self, sweep) -> None:
        self._controls_toggle.setChecked(False)
        if self._compute_cancel is not None:
            self._compute_cancel[0] = True
        self._close_compute_progress()
        self._sweep = sweep
        self._layout_key = None
        self._curve_noise_results = []
        self._probe_coordinate = self._latest_probe_coordinate = None
        self._probe_frozen = False
        self._probe_plot_timer.stop()
        for panel in self._panels.values():
            panel.set_probe_frozen(False)
        self._calibration = getattr(sweep, "calibration", None) or getattr(
            getattr(self._wizard, "analysis", None), "calibration", None
        ) or Calibration()
        self._pixel_size.blockSignals(True)
        self._length_unit.blockSignals(True)
        self._length_unit.setCurrentText(self._calibration.display_unit)
        self._pixel_size.setValue(
            self._calibration.pixel_size_in(self._calibration.display_unit) or 0.0)
        self._length_unit.blockSignals(False)
        self._pixel_size.blockSignals(False)
        self._compute_request = None
        self._loaded_key, self._loaded = None, []
        self._force_background_load = self._defer_next_sweep_load
        self._defer_next_sweep_load = False
        # Normalized image-space view shared by every comparison card. It is
        # preserved across parameter, field, frame and grid-layout changes.
        self._linked_state = (0.5, 0.5, 1.0)
        self._global_ranges.clear()
        self._image_cache.clear()
        self._fill_axis_range(self._axis_x_min, self._axis_x_max,
                              sweep, self._axis_x.currentData())
        self._fill_axis_range(self._axis_y_min, self._axis_y_max,
                              sweep, self._axis_y.currentData() or "grid")
        values_by_key = {
            "radius": sorted({case.subset_radius for case in sweep.cases}),
            "grid": sorted({case.grid_spacing for case in sweep.cases}),
            "window": sorted(sweep.strain_windows or
                             getattr(sweep, "requested_strain_windows", (1,))),
            "temporal": sorted(getattr(sweep, "temporal_spans", (1,))),
        }
        for key, combo in self._fixed.items():
            combo.blockSignals(True)
            combo.clear()
            for value in values_by_key[key]:
                combo.addItem(f"{value} {'frames' if key == 'temporal' else 'px'}",
                              int(value))
            combo.blockSignals(False)
        self._field_selector.set_available_fields(getattr(
            sweep, "available_fields", PARAMETRIC_FIELDS))
        self._cache_note.setVisible(not sweep.strain_windows)
        if not sweep.strain_windows:
            self._cache_note.setText(
                "Correlation-only sweep. Resume analysis to build the "
                "strain cache without rerunning correlation.")
        self._frame.setRange(0, max(0, sweep.frame_count - 1))
        self._update_fixed_visibility()
        self._data_changed()

    def _field_factor(self) -> tuple[float, str]:
        base_unit = PARAMETRIC_FIELDS[self.current_field][1]
        return self._calibration.factor_and_unit(self.current_field, base_unit)

    def _set_display_calibration(self, calibration: Calibration) -> None:
        old_factor, _ = self._field_factor()
        self._calibration = calibration
        if self._sweep is not None:
            self._sweep.calibration = calibration
            save = getattr(self._sweep, "save_display_calibration", None)
            if save is not None:
                try:
                    save()
                except OSError as exc:
                    self._pixel_size.setToolTip(
                        f"Display calibration is active but could not be saved: {exc}")
        new_factor, _ = self._field_factor()
        if self._manual_scale.isChecked() and old_factor > 0:
            ratio = new_factor / old_factor
            for box in (self._range_min, self._range_max):
                box.blockSignals(True)
                box.setValue(box.value() * ratio)
                box.blockSignals(False)
        self.refresh()

    def _pixel_size_changed(self, value: float) -> None:
        unit = self._length_unit.currentText()
        self._set_display_calibration(Calibration.from_pixel_size(value, unit))

    def _length_unit_changed(self, unit: str) -> None:
        calibration = Calibration(self._calibration.metres_per_pixel, unit)
        self._pixel_size.blockSignals(True)
        self._pixel_size.setValue(calibration.pixel_size_in(unit) or 0.0)
        self._pixel_size.blockSignals(False)
        self._set_display_calibration(calibration)

    def _make_axis_range(self) -> tuple[QWidget, QSpinBox, QSpinBox]:
        row = QWidget()
        row.setStyleSheet("background:transparent;")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        boxes = []
        for label in ("Min", "Max"):
            column = QWidget()
            column.setStyleSheet("background:transparent;")
            column_layout = QVBoxLayout(column)
            column_layout.setContentsMargins(0, 0, 0, 0)
            column_layout.setSpacing(2)
            caption = QLabel(label)
            caption.setStyleSheet(
                f"color:{C_TEXT3};font-size:11px;background:transparent;")
            column_layout.addWidget(caption)
            box = QSpinBox()
            box.setRange(0, 0)
            box.setToolTip("Inclusive range of computed parameter values.")
            column_layout.addWidget(box)
            layout.addWidget(column, 1)
            boxes.append(box)
        lower, upper = boxes
        lower.valueChanged.connect(
            lambda value: self._axis_range_changed(lower, upper, value))
        upper.valueChanged.connect(
            lambda value: self._axis_range_changed(upper, lower, value))
        return row, lower, upper

    @staticmethod
    def _fill_axis_range(lower: QSpinBox, upper: QSpinBox,
                         sweep, variable: str) -> None:
        values = {
            "radius": {case.subset_radius for case in sweep.cases},
            "grid": {case.grid_spacing for case in sweep.cases},
            "window": set(sweep.strain_windows or
                          getattr(sweep, "requested_strain_windows", (1,))),
            "temporal": set(getattr(sweep, "temporal_spans", (1,))),
        }[variable]
        first, last = min(values, default=0), max(values, default=0)
        suffix = " frames" if variable == "temporal" else " px"
        for box, value in ((lower, first), (upper, last)):
            box.blockSignals(True)
            box.setRange(int(first), int(last))
            box.setSuffix(suffix)
            box.setValue(int(value))
            box.setEnabled(bool(values))
            box.blockSignals(False)

    def _axis_range_changed(self, changed: QSpinBox,
                            other: QSpinBox, value: int) -> None:
        if ((changed is self._axis_x_min or changed is self._axis_y_min)
                and value > other.value()) or (
                (changed is self._axis_x_max or changed is self._axis_y_max)
                and value < other.value()):
            other.blockSignals(True)
            other.setValue(value)
            other.blockSignals(False)
        self._selection_changed()

    def _axes_changed(self, *_args) -> None:
        if self._sweep is None:
            return
        x_name = self._axis_x.currentData()
        y_name = self._axis_y.currentData()
        if x_name == y_name:
            self._axis_y.blockSignals(True)
            self._axis_y.setCurrentIndex(0)
            self._axis_y.blockSignals(False)
            y_name = None
        sender = self.sender()
        if x_name and sender is not self._axis_y:
            self._fill_axis_range(self._axis_x_min, self._axis_x_max,
                                  self._sweep, x_name)
        if y_name and sender is not self._axis_x:
            self._fill_axis_range(self._axis_y_min, self._axis_y_max,
                                  self._sweep, y_name)
        # A different parameter selection may need different cards and titles.
        # Start its grid evenly; manual divider sizes remain adjustable afterward.
        self._column_sizes = []
        self._row_sizes = []
        self._update_fixed_visibility()
        self._selection_changed()

    def _update_fixed_visibility(self) -> None:
        varied = {self._axis_x.currentData(), self._axis_y.currentData()}
        for key, row in self._fixed_rows.items():
            row.setVisible(key not in varied)
        show_y_values = self._axis_y.currentData() is not None
        self._axis_y_values_label.setVisible(show_y_values)
        self._axis_y_range.setVisible(show_y_values)

    def _queue_grid_shape_change(self, *_args) -> None:
        # Coalesce paired edits and avoid rebuilding for transient spin-box
        # text such as the empty value produced while Backspace is held.
        self._grid_shape_timer.start(0)

    def _apply_grid_shape(self) -> None:
        self._page_index = 0
        self._column_sizes = []
        self._row_sizes = []
        self.refresh()

    def _fit_all(self) -> None:
        if self._sweep is not None:
            self._linked_view_changed(0.5, 0.5, 1.0)

    def _set_sidebar_collapsed(self, collapsed: bool) -> None:
        self._sidebar.setVisible(not collapsed)
        self._sidebar_toggle.setText(
            "Show parameters" if collapsed else "Hide parameters")

    def _set_plot_collapsed(self, collapsed: bool) -> None:
        if collapsed:
            self._plot_sizes = self._splitter.sizes()
        self._plot_stack.setVisible(not collapsed)
        self._graph_area.setVisible(not collapsed)
        self._plot_toggle.setText("Show graph" if collapsed else "Hide graph")
        self._update_inline_probes()
        if not collapsed:
            self._splitter.setSizes(self._plot_sizes)
            self._update_plot(self._loaded, self._selected())

    def _selected(self) -> list[tuple[int, int, int]]:
        if self._sweep is None:
            return []
        x_name = self._axis_x.currentData()
        y_name = self._axis_y.currentData()
        selected = {}
        for key, lower, upper in (
                (x_name, self._axis_x_min, self._axis_x_max),
                (y_name, self._axis_y_min, self._axis_y_max)):
            if key is not None:
                selected[key] = (lower.value(), upper.value())
        fixed = {key: combo.currentData() for key, combo in self._fixed.items()}
        windows = self._sweep.strain_windows or getattr(
            self._sweep, "requested_strain_windows", (1,))
        spans = getattr(self._sweep, "temporal_spans", (1,))
        combos = []
        for case_index, case in enumerate(self._sweep.cases):
            for window in windows:
                for span in spans:
                    current = {"radius": case.subset_radius,
                               "grid": case.grid_spacing,
                               "window": int(window),
                               "temporal": int(span)}
                    allowed = True
                    for axis in (x_name, y_name):
                        if axis is not None and not (
                                selected[axis][0] <= current[axis] <=
                                selected[axis][1]):
                            allowed = False
                    for variable, value in current.items():
                        if variable not in (x_name, y_name) and fixed[variable] is not None:
                            if value != int(fixed[variable]):
                                allowed = False
                    if allowed:
                        combos.append((case_index, int(window), int(span)))
        return combos

    def _selection_changed(self, *_args) -> None:
        self._global_ranges.clear()
        self._data_changed()

    @staticmethod
    def _block_range(frame, span):
        end = ((frame + 1) // span) * span
        return end - span + 1, end

    def _quality_report(self):
        from strainx.ui.quality_report import QualityReport
        self._play.setChecked(False)
        selected = self._selected()
        if not selected or self._compute_thread is not None:
            QMessageBox.information(self, "Quality report", "Wait for a selection to load.")
            return
        field = self.current_field
        factor, unit = self._field_factor()
        cases = [f"{self._sweep.cases[c].label}   Window {w} px   Span {s}"
                 for c, w, s in selected]

        def read(index, i):
            c, w, span = selected[index]
            values, _ = self._sweep.frame_data(c, i, field, w, temporal_span=span)
            return np.asarray(values, dtype=float) * factor

        dialog = QualityReport(self, PARAMETRIC_FIELDS[field][0], unit, cases,
                               self._frame.value(), self._sweep.frame_count, read,
                               field not in ("Eeff_gl", "valid", "corr"),
                               unloaded=getattr(self._sweep, "unloaded_pairs", ()),
                               interval=lambda case, i: self._block_range(i, selected[case][2]))
        dialog.exec()
        dialog.deleteLater()

    def _field_changed(self, _field: str) -> None:
        self._data_changed()

    def _data_changed(self, *_args) -> None:
        if (self.current_field == "corr" and self._sweep is not None and
                any(span > 1 for _, _, span in self._selected())):
            self._field_selector.set_field("valid", emit=False)
        temporal = any(span > 1 for _, _, span in self._selected())
        corr = self._field_btns["corr"]
        corr.setEnabled(not temporal and "corr" in self._field_selector.available_fields)
        corr.setToolTip("ZNSSD is available for single intervals only." if temporal
                        else "ZNSSD correlation cost")
        self._loaded_key = None
        self.refresh()

    def _step_frame(self, delta: int) -> None:
        self._frame.setValue(max(
            self._frame.minimum(), min(self._frame.maximum(),
                                       self._frame.value() + delta)))

    def _toggle_play(self, playing: bool) -> None:
        self._play.setText("Pause" if playing else "Play")
        if playing:
            if self._frame.value() >= self._frame.maximum():
                self._frame.setValue(self._frame.minimum())
            if self._compute_thread is None:
                self._schedule_next_frame()
        else:
            self._play_timer.stop()
            if self._sweep is not None:
                self._update_plot(self._loaded, self._selected())

    def _advance(self) -> None:
        if not self._play.isChecked():
            return
        if self._frame.value() >= self._frame.maximum():
            self._play.setChecked(False)
            return
        self._frame.setValue(self._frame.value() + 1)
        if self._compute_thread is None:
            self._schedule_next_frame()

    def _schedule_next_frame(self) -> None:
        if self._play.isChecked() and not self._play_timer.isActive():
            self._play_timer.start(
                max(20, int(1000 / int(self._playback_rate.currentData()))))

    def _scale_changed(self, _button, checked: bool) -> None:
        if not checked:
            return
        manual = self._manual_scale.isChecked()
        for widget in (self._range_min, self._range_max, self._fit_range):
            widget.setEnabled(manual)
            widget.setVisible(manual)
        if manual and self._range_min.value() == self._range_max.value():
            self._fit_current_range()
        else:
            self.refresh()

    def _load_current(self, selected):
        key = (tuple(selected), self._frame.value(), self.current_field)
        if key != self._loaded_key:
            self._loaded = self._read_selected_frame(
                self._sweep, selected, key[1], key[2])
            self._loaded_key = key
        return self._loaded

    @staticmethod
    def _read_selected_frame(sweep, selected, frame: int, field: str,
                             cancel_flag=None, on_step=None, on_done=None):
        loaded = []
        for case, window, span in selected:
            if cancel_flag is not None and cancel_flag[0]:
                raise RuntimeError("Temporal calculation cancelled.")
            try:
                kwargs = {"temporal_span": span}
                if isinstance(sweep, ParametricSweep):
                    kwargs["cancel_flag"] = cancel_flag
                    if on_step is not None:
                        kwargs["progress_cb"] = lambda fraction, _message: on_step(fraction)
                values, path = sweep.frame_data(case, frame, field, window,
                                                **kwargs)
            except ValueError as exc:
                if "Insufficient temporal history" not in str(exc):
                    raise
                template, path = sweep.frame_data(case, 0, "u", window)
                values = CompactField.empty(template.shape)
            loaded.append(((case, window, span), values, path))
            if on_done is not None:
                on_done()
        return loaded

    @staticmethod
    def _calculate_sequence_limits(sweep, selected, field: str,
                                   coverage: float, cancel_flag=None,
                                   on_step=None, on_done=None
                                   ) -> tuple[float, float]:
        samples = []
        for case, window, span in selected:
            for frame in range(span - 1, sweep.frame_count, span):
                if cancel_flag is not None and cancel_flag[0]:
                    raise RuntimeError("Temporal calculation cancelled.")
                kwargs = {"temporal_span": span}
                if isinstance(sweep, ParametricSweep):
                    kwargs["cancel_flag"] = cancel_flag
                    if on_step is not None:
                        kwargs["progress_cb"] = lambda fraction, _message: on_step(fraction)
                values, _ = sweep.frame_data(case, frame, field, window,
                                             **kwargs)
                if on_done is not None:
                    on_done()
                finite = finite_values(values)
                if finite.size > 50_000:
                    finite = finite[::finite.size // 50_000 + 1]
                if finite.size:
                    samples.append(finite)
        limits = robust_limits(
            np.concatenate(samples), coverage) if samples else None
        return limits or (0.0, 1.0)

    def _request_compute(self, selected, *, need_global: bool) -> None:
        coverage = float(self._coverage.currentData())
        request = (self._sweep, tuple(selected), self._frame.value(),
                   self.current_field, coverage if need_global else None)
        self._compute_request = request
        if not any(span > 1 for _, _, span in selected):
            self._summary.setText("Computing selected results…")
        if self._compute_thread is None:
            self._start_compute(request)
        elif request != self._running_request and self._compute_cancel is not None:
            self._compute_cancel[0] = True

    def _start_compute(self, request) -> None:
        sweep, selected, frame, field, coverage = request
        cancel_flag = [False]
        self._compute_cancel = cancel_flag
        self._running_request = request
        self._compute_completed = 0
        self._compute_display_completed = -1
        self._compute_display_percent = -1
        self._compute_percent = 0
        self._compute_label = (
            "Evaluating temporal span" if any(
                span > 1 for _, _, span in selected) else
            "Computing sequence scale" if coverage is not None else
            "Loading plot data")
        total_jobs = len(selected) + (sum(
            sweep.frame_count // span
            for _, _, span in selected) if coverage is not None else 0)
        self._compute_total = total_jobs
        if any(span > 1 for _, _, span in selected):
            self._show_compute_progress()

        def work():
            completed = 0
            last_reported = -1.0
            last_reported_completed = -1

            def report(fraction):
                nonlocal last_reported, last_reported_completed
                overall = (completed + max(0.0, min(1.0, float(fraction)))) / max(1, total_jobs)
                if (completed != last_reported_completed or
                        overall - last_reported >= 0.005 or overall >= 1.0):
                    self._compute_progress_queue.put((request, overall, completed))
                    last_reported = overall
                    last_reported_completed = completed

            def done():
                nonlocal completed
                completed += 1
                report(0.0)

            try:
                loaded = self._read_selected_frame(
                    sweep, selected, frame, field, cancel_flag, report, done)
                limits = (self._calculate_sequence_limits(
                    sweep, selected, field, coverage, cancel_flag, report, done)
                    if coverage is not None else None)
                report(0.0)
                self._compute_queue.put((request, loaded, limits, None))
            except Exception as exc:
                self._compute_queue.put((request, None, None, str(exc)))

        self._compute_thread = threading.Thread(
            target=work, name="strainX-temporal-view", daemon=True)
        self._compute_thread.start()
        self._compute_poll.start()

    def _show_compute_progress(self) -> None:
        """Show temporal work separately from the compact top-bar summary."""
        self._close_compute_progress()
        progress = QProgressDialog(
            f"Computed frames: 0 / {self._compute_total}",
            "Cancel", 0, 100, self)
        progress.setWindowTitle("Evaluating temporal span")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumWidth(430)
        progress.setValue(0)
        progress.canceled.connect(self._cancel_compute)
        self._compute_progress = progress
        progress.show()

    def _cancel_compute(self) -> None:
        if self._compute_cancel is not None:
            self._compute_cancel[0] = True
        self._compute_request = None

    def _close_compute_progress(self) -> None:
        progress = self._compute_progress
        self._compute_progress = None
        if progress is not None:
            try:
                progress.canceled.disconnect(self._cancel_compute)
            except (TypeError, RuntimeError):
                pass
            progress.close()
            progress.deleteLater()

    def _load_failed(self, error):
        self._loaded_key, self._loaded = None, []
        self._summary.setText(f"Could not load results: {error}")
        self._play.setChecked(False)
        self._colorbar_row.hide()
        for panel in self._panels.values():
            panel.hide()
        self._update_plot([], [])

    def _poll_compute(self) -> None:
        while True:
            try:
                progress_request, fraction, completed = (
                    self._compute_progress_queue.get_nowait())
            except queue.Empty:
                break
            if progress_request == self._running_request:
                self._compute_completed = max(self._compute_completed, completed)
                self._compute_percent = max(
                    self._compute_percent, min(100, int(100 * fraction)))
        try:
            request, loaded, limits, error = self._compute_queue.get_nowait()
        except queue.Empty:
            if (self._compute_completed != self._compute_display_completed or
                    self._compute_percent != self._compute_display_percent):
                self._compute_display_completed = self._compute_completed
                self._compute_display_percent = self._compute_percent
                if self._compute_progress is not None:
                    self._compute_progress.setValue(self._compute_percent)
                    self._compute_progress.setLabelText(
                        f"Computed frames: {self._compute_completed} / "
                        f"{self._compute_total}")
                else:
                    self._summary.setText(
                        f"{self._compute_label}… "
                        f"{self._compute_completed}/{self._compute_total} "
                        f"frames    ~{self._compute_percent}%")
            return
        cancelled = self._compute_cancel is not None and self._compute_cancel[0]
        self._compute_thread = None
        self._compute_cancel = None
        self._close_compute_progress()
        if cancelled or request != self._compute_request:
            if self._compute_request is None:
                self._compute_poll.stop()
            else:
                self._start_compute(self._compute_request)
            return
        self._compute_poll.stop()
        if error is not None:
            self._load_failed(error)
            return
        sweep, selected, frame, field, coverage = request
        self._loaded = loaded
        self._loaded_key = (selected, frame, field)
        if coverage is not None:
            self._global_ranges[(selected, field, coverage)] = limits
        self.refresh()
        self._schedule_next_frame()

    def _frame_limits(self, loaded) -> tuple[float, float]:
        samples = [finite_values(values) for _, values, _ in loaded]
        samples = [values for values in samples if values.size]
        limits = robust_limits(
            np.concatenate(samples), float(self._coverage.currentData())) if samples else None
        return limits or (0.0, 1.0)

    def _sequence_limits(self, selected) -> tuple[float, float]:
        key = (tuple(selected), self.current_field,
               float(self._coverage.currentData()))
        if key in self._global_ranges:
            return self._global_ranges[key]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._global_ranges[key] = self._calculate_sequence_limits(
                self._sweep, selected, self.current_field,
                float(self._coverage.currentData()))
            return self._global_ranges[key]
        finally:
            QApplication.restoreOverrideCursor()

    def _resolved_limits(self, loaded, selected) -> tuple[float, float]:
        frame_limits = self._frame_limits(loaded)
        factor, _ = self._field_factor()
        limits = ((self._range_min.value(), self._range_max.value())
                  if self._manual_scale.isChecked() else
                  self._sequence_limits(selected)
                  if self._global_scale.isChecked() else frame_limits)
        if not self._manual_scale.isChecked():
            limits = limits[0] * factor, limits[1] * factor
            if self.current_field in ("Eeff_rate", "Eeff_gl"):
                # These measures are nonnegative. Percentile-based lower
                # limits can otherwise mark valid near-zero strain as cyan.
                limits = 0.0, limits[1]
        if limits[0] > limits[1]:
            limits = limits[1], limits[0]
        if self._symmetric.isChecked():
            bound = max(abs(limits[0]), abs(limits[1]))
            limits = -bound, bound
        if limits[0] == limits[1]:
            pad = max(abs(limits[0]) * 1e-6, 1e-12)
            limits = limits[0] - pad, limits[1] + pad
        if not self._manual_scale.isChecked():
            for box, value in ((self._range_min, limits[0]),
                               (self._range_max, limits[1])):
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        return limits

    def _fit_current_range(self) -> None:
        if self._sweep is None:
            return
        selected = self._selected()
        key = (tuple(selected), self._frame.value(), self.current_field)
        if any(span > 1 for _, _, span in selected) and key != self._loaded_key:
            self._request_compute(selected, need_global=False)
            return
        factor, _ = self._field_factor()
        native = self._frame_limits(self._load_current(selected))
        limits = native[0] * factor, native[1] * factor
        for box, value in ((self._range_min, limits[0]),
                           (self._range_max, limits[1])):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
        self.refresh()

    def _background(self, path: str, shape: tuple[int, int]) -> np.ndarray:
        cached = self._image_cache.get(path)
        if cached is not None:
            self._image_cache.move_to_end(path)
            return cached
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None
        if image is None or image.shape != shape:
            image = np.zeros(shape, np.uint8)
        self._image_cache[path] = image
        if len(self._image_cache) > 12:
            self._image_cache.popitem(last=False)
        return image

    def _reflow(self, *_args) -> None:
        if self._sweep is None:
            return
        # Keep keyboard focus and active drags during frame-only updates.
        layout_key = (tuple(sorted(self._visible_keys())), self._columns.value(),
                      self._rows.value(), self._page_index, len(self._selected()))
        if (getattr(self, "_layout_key", None) == layout_key and
                all(k in self._panels and not self._panels[k].isHidden()
                    for k in layout_key[0])):
            return
        self._layout_key = layout_key
        while self._grid_splitter.count():
            child = self._grid_splitter.widget(0)
            child.setParent(None)
            if isinstance(child, QSplitter):
                live_panels = set(self._panels.values())
                while child.count():
                    widget = child.widget(0)
                    widget.setParent(None)
                    if widget not in live_panels:
                        widget.deleteLater()
                child.deleteLater()
            elif child is not self._empty_label:
                child.deleteLater()
        self._row_splitters = []
        columns = self._columns.value()
        row_count = self._rows.value()
        selected = self._selected()
        limit = max(1, columns * row_count)
        pages = max(1, (len(selected) + limit - 1) // limit)
        self._page_index = max(0, min(self._page_index, pages - 1))
        self._page_text.setText(f"Page {self._page_index + 1} / {pages}")
        self._page_back.setEnabled(self._page_index > 0)
        self._page_forward.setEnabled(self._page_index + 1 < pages)
        visible_keys = selected[self._page_index * limit:
                                (self._page_index + 1) * limit]
        self._empty_label.setVisible(not selected)
        if not selected:
            self._grid_splitter.addWidget(self._empty_label)
        else:
            for row_start in range(0, len(visible_keys), columns):
                row_splitter = QSplitter(Qt.Orientation.Horizontal)
                row_splitter.setChildrenCollapsible(False)
                row_splitter.setHandleWidth(7)
                row_splitter.setStyleSheet(
                    f"QSplitter::handle{{background:{C_BORDER};}}"
                    f"QSplitter::handle:hover{{background:{C_TEXT3};}}")
                row_splitter.splitterMoved.connect(
                    lambda _pos, _index, splitter=row_splitter:
                    self._column_splitter_moved(splitter))
                for key in visible_keys[row_start:row_start + columns]:
                    panel = self._panels.get(key)
                    if panel is not None:
                        row_splitter.addWidget(panel)
                        panel.show()
                while row_splitter.count() < columns:
                    placeholder = QWidget()
                    placeholder.setObjectName("comparisonGridPlaceholder")
                    placeholder.setStyleSheet(
                        "QWidget#comparisonGridPlaceholder{"
                        "background:transparent;border:none;}")
                    row_splitter.addWidget(placeholder)
                self._row_splitters.append(row_splitter)
                self._grid_splitter.addWidget(row_splitter)

            for splitter in self._row_splitters:
                if (self._column_sizes and
                        len(self._column_sizes) >= splitter.count()):
                    splitter.setSizes(self._column_sizes[:splitter.count()])
                else:
                    splitter.setSizes([1] * splitter.count())
            if (self._row_sizes and
                    len(self._row_sizes) == self._grid_splitter.count()):
                self._grid_splitter.setSizes(self._row_sizes)
            else:
                self._grid_splitter.setSizes(
                    [1] * self._grid_splitter.count())
        visible = set(visible_keys)
        for index, panel in self._panels.items():
            panel.setVisible(index in visible)

    def _column_splitter_moved(self, source: QSplitter) -> None:
        sizes = source.sizes()
        if not sizes:
            return
        self._column_sizes = sizes
        for splitter in self._row_splitters:
            if splitter is source or splitter.count() > len(sizes):
                continue
            splitter.setSizes(sizes[:splitter.count()])

    def _row_splitter_moved(self, *_args) -> None:
        self._row_sizes = self._grid_splitter.sizes()

    def refresh(self, *_args) -> None:
        if self._sweep is None:
            return
        selected = self._selected()
        if selected:
            # Every visible temporal comparison needs enough preceding frames.
            # Use the longest selected span so the shared frame is valid for all.
            minimum_frame = min(
                self._sweep.frame_count - 1,
                max(key[2] for key in selected) - 1)
            if self._frame.minimum() != minimum_frame:
                self._frame.blockSignals(True)
                self._frame.setRange(minimum_frame, self._sweep.frame_count - 1)
                self._frame.blockSignals(False)
        frame = self._frame.value()
        self._frame_text.setText(f"Frame {frame + 1} / {self._sweep.frame_count}")
        self._summary.setText(f"{len(selected)} parameter combinations")
        if not selected:
            self._compute_request = None
            if self._compute_cancel is not None:
                self._compute_cancel[0] = True
            self._loaded_key, self._loaded = None, []
            self._colorbar_row.hide()
            self._update_plot([], [])
            self._reflow()
            return

        loaded_key = (tuple(selected), frame, self.current_field)
        global_key = (tuple(selected), self.current_field,
                      float(self._coverage.currentData()))
        need_global = (self._global_scale.isChecked() and
                       global_key not in self._global_ranges)
        need_temporal = (any(span > 1 for _, _, span in selected) and
                         loaded_key != self._loaded_key)
        need_plot_load = ((self._force_background_load or len(selected) >= 8)
                          and loaded_key != self._loaded_key)
        if need_temporal or need_global or need_plot_load:
            self._force_background_load = False
            self._request_compute(selected, need_global=need_global)
            return
        if self._compute_thread is not None:
            self._compute_request = None
            if self._compute_cancel is not None:
                self._compute_cancel[0] = True

        try:
            loaded = self._load_current(selected)
            limits = self._resolved_limits(loaded, selected)
        except (ValueError, OSError, KeyError, IndexError, RuntimeError) as exc:
            self._load_failed(exc)
            return
        factor, unit = self._field_factor()
        mode = ("sequence" if self._global_scale.isChecked() else
                "fixed" if self._manual_scale.isChecked() else "frame")
        self._summary.setText(
            f"{len(selected)} parameter combinations    shared {mode} "
            f"scale {limits[0]:.5g} to {limits[1]:.5g} {unit}")
        field = self.current_field
        cmap = self._cmap.currentText()
        is_strain = field in getattr(
            self._sweep, "DERIVED_FIELDS", self._sweep.STRAIN_FIELDS)
        visible_keys = self._visible_keys(selected)
        below = above = total = 0
        for key, values, image_path in loaded:
            if key not in visible_keys:
                continue
            values = values if factor == 1.0 else values * factor
            finite = finite_values(values)
            below += int(np.count_nonzero(finite < limits[0]))
            above += int(np.count_nonzero(finite > limits[1]))
            total += finite.size
            case_index, strain_window, temporal_span = key
            case = self._sweep.cases[case_index]
            background = self._background(image_path, values.shape)
            overlay = render.field_to_rgba(
                values, *limits, cmap, spacing=case.grid_spacing, alpha=205,
                mark_out_of_range=self._flag_clipped.isChecked())
            rgb = render.alpha_over(render.gray_to_rgb(background), overlay)
            title = case.label
            if (temporal_span > 1 or "temporal" in (
                    self._axis_x.currentData(), self._axis_y.currentData())):
                first, last = self._block_range(frame, temporal_span)
                span_unit = "frame" if temporal_span == 1 else "frames"
                title += (f"    temporal span {temporal_span} {span_unit} "
                          + ("· Insufficient temporal history"
                             if frame + 1 < temporal_span else
                             f"· frames {first}–{last}"))
            if is_strain:
                effective = max(strain_window, case.grid_spacing)
                title += (f"    strain window {strain_window} px"
                          f" (effective {effective})")
            panel = self._panels.get(key)
            if panel is None:
                panel = _ComparisonPanel(key)
                panel.canvas.view_changed.connect(self._linked_view_changed)
                panel.canvas.cursor_moved.connect(
                    lambda x, y, _v, source=key:
                    self._linked_probe(source, x, y))
                self._panels[key] = panel
            panel.update_content(
                title=title, values=values, background=background,
                overlay=overlay, rgb=rgb, limits=limits, cmap_name=cmap,
                unit=unit, coverage=case.mean_valid_fraction,
                corr=case.median_corr, spacing=case.grid_spacing,
                origin=case.subset_radius)
            panel.set_probe_frozen(self._probe_frozen, self._probe_coordinate)
            if self._linked_state is not None:
                panel.canvas.set_view_state(self._linked_state)
        self._shared_colorbar.update_bar(
            *limits, unit, _bar_colors(cmap), below, above, total)
        self._colorbar_unit.setText(unit)
        self._colorbar_row.show()
        self._update_plot(loaded, selected)
        self._reflow()
        self._update_inline_probes()

    def _visible_keys(self, selected=None):
        selected = self._selected() if selected is None else selected
        limit = max(1, self._columns.value() * self._rows.value())
        start = self._page_index * limit
        return set(selected[start:start + limit])

    def _change_page(self, delta: int) -> None:
        self._page_index = max(0, self._page_index + int(delta))
        self.refresh()

    def _linked_view_changed(self, x: float, y: float, zoom: float) -> None:
        self._linked_state = (x, y, zoom)
        source = self.sender()
        for panel in self._panels.values():
            if panel.canvas is source:
                continue
            panel.canvas.set_view_state(self._linked_state)

    def _linked_probe(self, _source: int, x: int, y: int) -> None:
        self._latest_probe_coordinate = (int(x), int(y))
        if self._probe_frozen:
            return
        self._probe_coordinate = self._latest_probe_coordinate
        if self._plot_toggle.isChecked():
            self._update_inline_probes()
            return
        if self._summary_mode.currentData() == "probe":
            if not self._probe_plot_timer.isActive():
                self._probe_plot_timer.start()

    def _set_probe_frozen(self, frozen):
        if self._sweep is None or (frozen and self._probe_coordinate is None):
            return
        self._probe_frozen = frozen
        if not frozen and self._latest_probe_coordinate is not None:
            self._probe_coordinate = self._latest_probe_coordinate
        self._probe_plot_timer.stop()
        for panel in self._panels.values():
            panel.set_probe_frozen(frozen, self._probe_coordinate)
        self._update_inline_probes()
        self._update_plot(self._loaded, self._selected())

    def _update_inline_probes(self) -> None:
        coordinate = self._probe_coordinate if self._plot_toggle.isChecked() else None
        visible = self._visible_keys()
        for key, panel in self._panels.items():
            panel.show_probe(coordinate if key in visible else None)

    def _update_plot(self, loaded, selected) -> None:
        if self._sweep is None or self._plot_toggle.isChecked():
            return
        use_3d = self._axis_y.currentData() is not None
        factor, unit = self._field_factor()
        cases = {key: self._sweep.cases[key[0]] for key in selected}
        points = []
        preview = self._summary_mode.currentData() == "probe" and self._probe_coordinate is None
        for key, values, _path in loaded:
            if key not in cases:
                continue
            case = cases[key]
            mode = "median" if preview else self._summary_mode.currentData()
            if mode == "probe":
                if self._probe_coordinate is None:
                    continue
                px, py = self._probe_coordinate
                if py < 0 or px < 0 or py >= values.shape[0] or px >= values.shape[1]:
                    continue
                scalar = _interpolate_between_subset_centres(
                    values, px, py, case.grid_spacing,
                    case.subset_radius)
                if scalar is None:
                    continue
            else:
                finite = finite_values(values)
                if not finite.size:
                    continue
                if self.current_field == "valid":
                    scalar = float(finite.size)
                elif mode == "p95":
                    scalar = float(np.percentile(np.abs(finite), 95))
                else:
                    scalar = float(np.mean(finite) if mode == "mean" else np.median(finite))
            variables = {"radius": case.subset_radius,
                         "grid": case.grid_spacing,
                         "window": key[1], "temporal": key[2]}
            x = variables[self._axis_x.currentData()]
            y_key = self._axis_y.currentData()
            y = variables[y_key] if y_key is not None else None
            points.append((x, y, scalar * factor))
        self._update_curve_noise([] if preview else points, selected, unit)
        field_label = PARAMETRIC_FIELDS[self.current_field][0]
        summary = "ROI median (hover to probe)" if preview else self._summary_mode.currentText()
        if self.current_field == "valid" and (preview or self._summary_mode.currentData() != "probe"):
            field_label, summary = "Valid centres", "count"
        title = (f"{field_label}    "
                 f"{summary}    frame "
                 f"{self._frame.value() + 1}")
        value_label = field_label
        if unit:
            value_label += f" [{unit}]"
        colors = self._shared_colorbar._colors
        limits = self._shared_colorbar._vmin, self._shared_colorbar._vmax
        if points and (field_label == "Valid centres" or self._summary_mode.currentData() == "p95"):
            limits = 0.0, max(1e-12, max(item[2] for item in points))
        if use_3d:
            self._plot_stack.setCurrentWidget(self._plot_3d)
            self._plot_3d.set_data(
                points, title, self._axis_x.currentText(),
                self._axis_y.currentText(), value_label,
                colors=colors, limits=limits,
                mark_out_of_range=self._flag_clipped.isChecked())
            return

        self._plot_stack.setCurrentWidget(self._plot_canvas)
        axes = self._prepare_plot_axes(1)[0]
        if points:
            points.sort(key=lambda item: (item[0], item[1] or 0))
            grouped = {}
            for px, _py, value in points:
                grouped.setdefault(px, []).append(value)
            curve = [(px, float(np.mean(values)))
                     for px, values in sorted(grouped.items())]
            colors = [render.sample_colorbar(
                value, *limits, colors,
                self._flag_clipped.isChecked()) for _px, value in curve]
            plot_colors = [tuple(channel / 255 for channel in color)
                           for color in colors]
            axes.plot([p[0] for p in curve], [p[1] for p in curve],
                      color=plot_colors[len(plot_colors) // 2])
            axes.scatter([p[0] for p in curve], [p[1] for p in curve],
                         c=plot_colors, edgecolors="#e6e8ea",
                         linewidths=0.7, zorder=3)
            axes.set_ylabel(value_label.replace(" [", "\n[") if len(value_label) > 21 else value_label)
            axes.set_xlabel(self._axis_x.currentText())
            axes.set_title(f"{summary}   /   Frame {self._frame.value()+1}")
        else:
            message = ("No matching cases. Adjust the parameter ranges." if not selected else
                       "Move over a valid centre or select ROI median." if
                       self._summary_mode.currentData() == "probe" else
                       "No finite values for this selection")
            axes.text(0.5, 0.5, message, color=C_TEXT2,
                      ha="center", va="center", transform=axes.transAxes)
        self._plot_canvas.draw_idle()

    def _prepare_plot_axes(self, count):
        if len(self._plot_figure.axes) != count:
            self._plot_figure.clear()
            self._plot_figure.subplots(1, count, squeeze=False)
        self._plot_figure.set_facecolor(C_CARD)
        self._plot_figure.subplots_adjust(
            left=0.14, right=0.96, bottom=0.27, top=0.82, wspace=0.28)
        if self._plot_figure._suptitle is not None:
            self._plot_figure._suptitle.set_text("")
        axes = self._plot_figure.axes
        self._plot_axes = axes[0]
        for axis in axes:
            axis.clear()
            axis.set_facecolor(C_CARD)
            axis.grid(axis="y", color=C_BORDER, linewidth=.6)
            axis.set_axisbelow(True)
            axis.title.set_fontsize(10)
            axis.yaxis.label.set_fontsize(9)
            axis.xaxis.label.set_fontsize(9)
            axis.tick_params(colors=C_TEXT2, labelsize=8)
            axis.xaxis.label.set_color(C_TEXT2)
            axis.xaxis.label.set_fontsize(9)
            axis.yaxis.label.set_color(C_TEXT2)
            axis.yaxis.label.set_fontsize(9)
            axis.title.set_color(C_TEXT)
            axis.title.set_fontsize(9.5)
            axis.title.set_fontweight("bold")
            for spine in ("top", "right"):
                axis.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                axis.spines[spine].set_color(C_BORDER)
        return axes

    def _toggle_noise_graph(self, visible):
        self._curve_noise_toggle.setText(
            "Hide residuals" if visible else "Show residuals")
        self._update_plot(self._loaded, self._selected())

    def _update_curve_noise(self, points, selected, unit):
        self._curve_noise_results = []
        self._noise_readout.clear()
        self._graph_context.clear()
        self._noise_graph_area.setVisible(self._curve_noise_toggle.isChecked())
        self._noise_plot.set_series([])
        if not self._curve_noise_toggle.isChecked():
            return
        if not points:
            self._noise_readout.setText(
                "Curve residual: hover a valid point" if
                self._summary_mode.currentData() == "probe" else
                "Curve residual: no readings")
            self._noise_plot.set_series([], self._noise_readout.text())
            return
        x_key, y_key = self._axis_x.currentData(), self._axis_y.currentData()
        coordinates = set()
        for case_index, window, span in selected:
            case = self._sweep.cases[case_index]
            variables = {"radius": case.subset_radius, "grid": case.grid_spacing,
                         "window": window, "temporal": span}
            coordinates.add((variables[x_key], variables[y_key] if y_key else None))
        grouped = {}
        for x, y, value in points:
            grouped.setdefault((x, y), []).append(value)
        readings = {coordinate: float(np.mean(values))
                    for coordinate, values in grouped.items()}
        directions = (0, 1) if y_key else (0,)
        for direction in directions:
            fixed_values = sorted({coordinate[1 - direction]
                                   for coordinate in coordinates},
                                  key=lambda value: value or 0)
            for fixed in fixed_values:
                curve_coordinates = sorted(
                    (coordinate for coordinate in coordinates
                     if coordinate[1 - direction] == fixed),
                    key=lambda coordinate: coordinate[direction])
                summary = curve_noise_summary(
                    [coordinate[direction] for coordinate in curve_coordinates],
                    [readings.get(coordinate, np.nan)
                     for coordinate in curve_coordinates])
                self._curve_noise_results.append((direction, fixed, summary))
        available = [summary for _, _, summary in self._curve_noise_results
                     if summary is not None]
        self._noise_readout.setToolTip(self._curve_noise_toggle.toolTip())
        self._render_noise_graph(unit, bool(y_key))
        if not y_key:
            summary = available[0] if available else None
            if summary is None:
                self._noise_readout.setText("Curve residual: requires 3 consecutive readings")
            else:
                score = (f"{summary['percent']:.3g}%" if summary['percent'] is not None
                         else "— (zero or near-zero mean)")
                self._noise_readout.setText(
                    f"Curve residual: {score}    RMS {summary['rms']:.3g} {unit}    "
                    f"mean {summary['mean']:.3g} {unit}")
            return
        percentages = [s['percent'] for s in available if s['percent'] is not None]
        self._noise_readout.setText(
            f"Curve residual: {min(percentages):.3g}%–{max(percentages):.3g}%"
            if percentages else
            "Curve residual: — (zero or near-zero means)" if available else
            "Curve residual: requires 3 consecutive readings per line")

    def _render_noise_graph(self, unit, has_y_axis):
        series = []
        for direction, fixed, summary in self._curve_noise_results:
            fixed_axis = self._axis_y if direction == 0 else self._axis_x
            varying_axis = self._axis_x if direction == 0 else self._axis_y
            fixed_unit = "frames" if fixed_axis.currentData() == "temporal" else "px"
            tooltip = f"Across {varying_axis.currentText()}. "
            if has_y_axis:
                tooltip += f"Fixed {fixed_axis.currentText()}={fixed:g} {fixed_unit}. "
            if summary:
                tooltip += (f"{summary['count']} readings, {summary['neighbourhoods']} "
                            f"valid neighbourhoods. RMS deviation={summary['rms']:.6g} "
                            f"{unit}; mean reading={summary['mean']:.6g} {unit}. ")
                tooltip += (f"Noise=100 × RMS / |mean| = {summary['percent']:.6g}%."
                            if summary['percent'] is not None else
                            "Percentage unavailable: mean is zero or near zero.")
            else:
                tooltip += "Requires at least 3 consecutive finite readings."
            if len(series) <= direction:
                series.append({
                    'xlabel': (f"{fixed_axis.currentText()} [{fixed_unit}]"
                               if has_y_axis else ""),
                    'points': []})
            series[direction]['points'].append({
                'x': fixed if has_y_axis else 0,
                'percent': summary['percent'] if summary else None,
                'tooltip': tooltip,
                'single_curve': not has_y_axis})
        self._noise_plot.set_series(series)

    def _export_rgb(self, case_index: int) -> np.ndarray | None:
        panel = self._panels.get(case_index)
        if panel is None or panel.rendered_rgb is None:
            return None
        return render.draw_label(panel.rendered_rgb.copy(), panel.title_text)

    def _export_grid(self) -> None:
        images = [self._export_rgb(key) for key in self._visible_keys()]
        images = [image for image in images if image is not None]
        if not images:
            QMessageBox.information(self, "Nothing to export",
                                    "Select at least one parameter case.")
            return
        columns = min(self._columns.value(), len(images))
        rows = (len(images) + columns - 1) // columns
        aspect = images[0].shape[0] / max(images[0].shape[1], 1)
        mosaic = render.compose_grid(
            images, rows, columns, 640, max(360, int(640 * aspect)))
        first_panel = next(
            (self._panels[key] for key in self._visible_keys()
             if key in self._panels and self._panels[key].rendered_rgb is not None),
            None)
        if first_panel is not None:
            mosaic = np.pad(mosaic, ((0, 44), (0, 0), (0, 0)),
                            mode="constant", constant_values=28)
            finite = [finite_values(self._panels[key].values)
                      for key in self._visible_keys()
                      if key in self._panels and self._panels[key].values is not None]
            mosaic = render.draw_colorbar(
                mosaic, first_panel.cmap_name, *first_panel.limits,
                first_panel.unit,
                clipped_low=any(np.any(values < first_panel.limits[0])
                                for values in finite),
                clipped_high=any(np.any(values > first_panel.limits[1])
                                 for values in finite))
        default = self._sweep.cases[0].path.parent / (
            f"comparison_{self.current_field}_frame_{self._frame.value() + 1}.png")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export comparison", str(default), "PNG image (*.png)")
        if path and not cv2.imwrite(path, cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR)):
            QMessageBox.warning(self, "Export failed", f"Could not write {path}")

    def _add_hdf5(self) -> None:
        start = (str(self._sweep.cases[0].path.parent)
                 if self._sweep is not None else str(Path.home()))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add parametric HDF5 caches", start,
            "HDF5 files (*.h5 *.hdf5)")
        if not paths or self._sweep is None:
            return
        for path in paths:
            self._sweep.add_hdf5(path)
        self.set_sweep(self._sweep)
