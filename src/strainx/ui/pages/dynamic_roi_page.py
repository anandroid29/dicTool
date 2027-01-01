"""Preview frame texture masks and edit global, inherited and exact-frame overrides."""
from __future__ import annotations
from strainx.ui.theme import WARNING_STYLE
from typing import TYPE_CHECKING, Optional

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import uuid
import base64
import time
import numpy as np
from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QListWidget, QListWidgetItem, QInputDialog, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QScrollArea, QSlider, QCheckBox, QFrame, QSizePolicy, QButtonGroup, QSpinBox, QToolButton, QStyle,
)

from strainx.ui.components import FooterButton
from strainx.ui.image_canvas import ImageCanvas, ROITool, OUTSIDE_ROI_COLOR

from strainx.ui.theme import C_ACCENT, C_ACCENT_G, C_BORDER, C_CARD, C_SURFACE, C_TEXT, C_TEXT2, C_TEXT3


from strainx.ui.components import drawing_icon

if TYPE_CHECKING:
    from strainx.ui.wizard import Wizard

_C_INCLUDE = (16, 185, 129)
_C_EXCLUDE = (239, 68, 68)

# Painted classes, keyed by the label stored in the strokes.
_PAINT = {1: ("Material", (34, 197, 94)), 2: ("Air", (56, 189, 248)), 3: ("Tool", (251, 146, 60))}
_PAINT_BRUSH = 6

_PANEL_W = 368

_CHOICE_STYLE = f"""
QPushButton {{
    background: {C_CARD}; color: {C_TEXT2}; border: 1px solid {C_BORDER};
    border-radius: 3px; padding: 0 6px; font-size: 11px; font-weight: 500;
}}
QPushButton:hover {{ border-color: {C_ACCENT}; color: {C_TEXT}; background: #31353a; }}
QPushButton:checked {{
    background: {C_ACCENT}; color: #ffffff; border-color: {C_ACCENT};
    font-weight: 700;
}}
QPushButton:disabled {{
    background: {C_SURFACE}; color: {C_TEXT3}; border-color: #2f3439;
}}
"""


def _layer_uid(layer: dict) -> str:
    """Return a stable string identifier for a layer dict across undo/redo."""
    cfg = layer.get("config")
    if isinstance(cfg, dict) and cfg.get("id"):
        return str(cfg["id"])
    uid = layer.get("_uid")
    if not uid:
        uid = uuid.uuid4().hex
        layer["_uid"] = uid
    return str(uid)


def _labeled_spin_row(parent_layout, label_text: str, spin: QSpinBox,
                      unit: str = "", tooltip: str = "") -> QWidget:
    """Place a spinbox beside an explicit label so prefixes never clip digits."""
    row_w = QWidget()
    row_w.setStyleSheet("background:transparent;border:none;")
    row = QHBoxLayout(row_w)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(8)
    lbl = QLabel(label_text)
    lbl.setStyleSheet(f"color:{C_TEXT2};font-size:11px;background:transparent;")
    if tooltip:
        lbl.setToolTip(tooltip)
        spin.setToolTip(tooltip)
    row.addWidget(lbl, 1)
    spin.setPrefix("")
    spin.setFixedWidth(96)
    row.addWidget(spin)
    if unit:
        u = QLabel(unit)
        u.setStyleSheet(f"color:{C_TEXT3};font-size:10px;background:transparent;")
        u.setFixedWidth(28)
        row.addWidget(u)
    parent_layout.addWidget(row_w)
    return row_w


def _section(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color:{C_TEXT3}; font-size:11px; font-weight:700; letter-spacing:0.3px;")
    return lbl


class DynamicROIPage(QWidget):
    """Step 3 — dynamic ROI method, threshold and manual overrides."""

    def __init__(self, wizard: "Wizard") -> None:
        super().__init__()
        self._wizard = wizard
        # Reference-frame boolean overrides, edited one channel at a time.
        self._include: Optional[np.ndarray] = None
        self._exclude: Optional[np.ndarray] = None
        self._frame_overrides: dict[int, dict[str, object]] = {}
        self._future_overrides: dict[int, dict[str, object]] = {}
        self._layers = []
        self._active_layer = 0
        self._editing_boundaries = set()
        self._paint_class = 1
        self._paint_brush = _PAINT_BRUSH
        self._shape_brush = None           # brush size to restore after painting
        self._edit_scope = "global"
        # Global and exact-frame editing are independent workspaces.  Keeping
        # their selections separately prevents (for example) choosing Circle
        # for one frame from changing a previously selected global Rect tool.
        self._scope_channels = {"global": "include", "frame": "include"}
        self._scope_tools = {
            "global": ROITool.RECTANGLE,
            "frame": ROITool.RECTANGLE,
        }
        self._channel = self._scope_channels["global"]
        self._tool = self._scope_tools["global"]
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="roi-preview")
        self._layer_job = None
        self._job_gen = 0
        self._layer_job_gen = -1
        self._layer_timer = QTimer(self)
        self._layer_timer.setInterval(12)
        self._layer_timer.timeout.connect(self._finish_layers)
        self._preview_frame = 0
        self._updating = False             # guard against feedback loops
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(60)
        self._refresh_timer.timeout.connect(self._refresh)
        self._play_timer = QTimer(self)
        # Self-rescheduling rather than repeating. Each preview frame rebuilds
        # a texture mask, which can outlast the interval on a large image; a
        # repeating timer would queue those overruns until the event loop
        # stopped draining and the transport no longer responded.
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._play_next_frame)
        self._build_ui()
        self._install_shortcuts()
        self._sync_scope_controls()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        top = QWidget()
        top.setObjectName("dynamicRoiTopBar")
        top.setFixedHeight(50)
        top.setStyleSheet(
            f"QWidget#dynamicRoiTopBar{{background:{C_SURFACE};"
            f"border-bottom:1px solid {C_BORDER};}}")
        top_lay = QHBoxLayout(top)
        top_lay.setContentsMargins(16, 0, 16, 0)
        top_lay.setSpacing(10)
        back = QPushButton("Back")
        back.setFixedSize(84, 30)
        back.clicked.connect(self._wizard.go_roi)
        top_lay.addWidget(back)

        top_lay.addStretch(1)

        # Include/exclude overrides are drawn the same way the ROI is, so an
        # accidental region needs the same way back.
        self._undo_btn = QPushButton("Undo")
        self._undo_btn.setFixedHeight(30)
        self._undo_btn.setMinimumWidth(78)
        self._undo_btn.setEnabled(False)
        self._undo_btn.setToolTip("Undo the last drawn override region  (Ctrl+Z)")
        top_lay.addWidget(self._undo_btn)
        self._redo_btn = QPushButton("Redo")
        self._redo_btn.setFixedSize(78, 30)
        self._redo_btn.setEnabled(False)
        self._redo_btn.clicked.connect(lambda: self._undo(True))
        top_lay.addWidget(self._redo_btn)

        self._reset_view_btn = QPushButton("Reset zoom")
        self._reset_view_btn.setFixedHeight(30)
        self._reset_view_btn.setToolTip("Fit the image back into the viewport.")
        self._reset_view_btn.clicked.connect(self._canvas_fit_image)
        top_lay.addWidget(self._reset_view_btn)
        root.addWidget(top)

        # Dedicated left-side workspace column: contextual tool strip + canvas.
        # Keeping contextual bars inside the canvas column prevents crowding
        # the top bar and keeps the right sidebar stable and full-height.
        canvas_col = QWidget()
        canvas_col_lay = QVBoxLayout(canvas_col)
        canvas_col_lay.setContentsMargins(0, 0, 0, 0)
        canvas_col_lay.setSpacing(0)

        self._boundary_bar = QWidget()
        self._boundary_bar.setObjectName("dynamicRoiBoundaryBar")
        self._boundary_bar.setFixedHeight(44)
        self._boundary_bar.setStyleSheet(
            f"QWidget#dynamicRoiBoundaryBar{{background:{C_CARD};"
            f"border-bottom:1px solid {C_BORDER};}}")
        header = QHBoxLayout(self._boundary_bar)
        header.setContentsMargins(12, 6, 12, 6)
        header.setSpacing(8)
        canvas_col_lay.addWidget(self._boundary_bar)

        # Frame-specific controls stay above the image, like a video editor's
        # active-clip toolbar. They always operate on exactly the displayed frame.
        self._frame_bar = frame_bar = QWidget()
        frame_bar.setObjectName("dynamicRoiFrameBar")
        frame_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        frame_bar.setStyleSheet(
            f"QWidget#dynamicRoiFrameBar{{background:{C_CARD};"
            f"border-bottom:1px solid {C_BORDER};}}")
        frame_rows = QVBoxLayout(frame_bar)
        frame_rows.setContentsMargins(12, 6, 12, 6)
        frame_rows.setSpacing(5)
        fbar = QHBoxLayout()
        fbar.setSpacing(8)
        frame_rows.addWidget(_section("EDIT THIS FRAME"))
        frame_rows.addLayout(fbar)
        frame_tools = QHBoxLayout()
        frame_tools.setSpacing(8)
        frame_rows.addLayout(frame_tools)
        details = QPushButton("More…")
        details.setCheckable(True)
        details.setFixedHeight(28)
        advanced_frame = QWidget()
        details.toggled.connect(advanced_frame.setVisible)
        advanced_frame.hide()
        advanced_layout = QVBoxLayout(advanced_frame)
        advanced_layout.setContentsMargins(0, 2, 0, 0)
        defaults = QHBoxLayout()
        defaults.setSpacing(6)
        advanced_layout.addLayout(defaults)
        self._frame_override_lbl = QPushButton("Edit frame", self)
        self._frame_override_lbl.setCheckable(True)
        self._frame_override_lbl.setStyleSheet(
            _CHOICE_STYLE +
            "QPushButton { padding: 0 9px; font-size:10px; font-weight:700; }")
        self._frame_override_lbl.setToolTip(
            "Switch the canvas and toolbar to edits that apply only to this frame.")
        self._frame_override_lbl.clicked.connect(
            lambda: self._activate_scope("frame"))
        self._frame_override_lbl.hide()
        channels = (("Include", "include"), ("Exclude", "exclude"))
        tools = (("Edit", ROITool.EDIT_MASK), ("Rectangle", ROITool.RECTANGLE), ("Polygon", ROITool.POLYGON),
                 ("Circle", ROITool.CIRCLE), ("Brush", ROITool.BRUSH), ("Erase", ROITool.ERASE))
        self._frame_channel_group, buttons = self._choice_buttons(
            fbar, channels, lambda channel: self._set_channel(channel, "frame"), height=28)
        self._frame_btn_inc, self._frame_btn_exc = buttons.values()
        self._frame_tool_group, self._frame_tool_buttons = self._choice_buttons(
            frame_tools, tools, lambda tool: self._set_tool(tool, "frame"), height=28)
        frame_tools.addStretch()
        self._frame_tool_buttons[ROITool.RECTANGLE].setChecked(True)

        fbar.addWidget(details)
        frame_rows.addWidget(advanced_frame)
        self._copy_prev_btn = QPushButton("Copy prev")
        self._copy_prev_btn.setFixedHeight(28)
        self._copy_prev_btn.clicked.connect(self._copy_previous_override)
        defaults.addWidget(self._copy_prev_btn)
        self._set_future_btn = QPushButton("Set → future")
        self._set_future_btn.setFixedHeight(28)
        self._set_future_btn.setToolTip(
            "Apply this frame's override as the default from the next frame\n"
            "onward. Exact-frame edits still take priority.")
        self._set_future_btn.clicked.connect(self._set_current_as_future_default)
        defaults.addWidget(self._set_future_btn)
        self._clear_future_btn = QPushButton("Clear future")
        self._clear_future_btn.setFixedHeight(28)
        self._clear_future_btn.setToolTip(
            "Keep defaults through this frame, then stop inheriting from the\n"
            "next frame onward. Exact-frame edits remain.")
        self._clear_future_btn.clicked.connect(self._clear_future_defaults)
        defaults.addWidget(self._clear_future_btn)
        self._clear_frame_btn = QPushButton("Clear frame")
        self._clear_frame_btn.setFixedHeight(28)
        self._clear_frame_btn.clicked.connect(self._clear_frame_override)
        fbar.addWidget(self._clear_frame_btn)
        canvas_col_lay.addWidget(frame_bar)

        body = QWidget()
        body_lay = QHBoxLayout(body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)

        self._canvas = ImageCanvas()
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._canvas.seed_enabled = False
        self._canvas.roi_changed.connect(self._on_canvas_roi)
        self._undo_stack = []
        self._redo_stack = []
        self._restoring = False
        self._undo_btn.clicked.connect(self._undo)
        self._redo_shortcut = QShortcut(QKeySequence.StandardKey.Redo, self)
        self._redo_shortcut.activated.connect(lambda: self._undo(True))
        canvas_col_lay.addWidget(self._canvas, 1)
        body_lay.addWidget(canvas_col, 1)

        self._undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        self._undo_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._undo_shortcut.activated.connect(self._undo)

        right = QWidget()
        right.setObjectName("dynamicRoiSidePanel")
        right.setFixedWidth(_PANEL_W)
        right.setStyleSheet(
            f"QWidget#dynamicRoiSidePanel{{background:{C_SURFACE};"
            f"border-left:1px solid {C_BORDER};}}")
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        editor = QWidget()
        editor.setObjectName("dynamicRoiEditor")
        editor.setStyleSheet(
            f"QWidget#dynamicRoiEditor{{background:{C_SURFACE};}}"
            "QWidget#dynamicRoiEditor QLabel{background:transparent;}")
        scroll.setWidget(editor)
        side.addWidget(scroll, 1)
        lay = QVBoxLayout(editor)
        lay.setContentsMargins(16, 16, 16, 12)
        lay.setSpacing(10)
        self._view = QComboBox()
        self._view.addItems(["Combined", "This mask"])
        self._view.setFixedHeight(30)
        self._view.currentIndexChanged.connect(lambda: self._render_preview() if self._layers else None)
        view_row = QHBoxLayout()
        view_row.setSpacing(8)
        self._view.setAccessibleName("Mask preview")
        self._view.setMinimumWidth(128)
        top_lay.insertWidget(2, QLabel("Preview"))
        top_lay.insertWidget(3, self._view)
        self._remove_area = QPushButton("Remove area")
        self._remove_area.setFixedHeight(30)
        self._remove_area.setToolTip("Paint or draw exclusions on all frames. Select the frame row for a single-frame cut.")
        self._remove_area.clicked.connect(self._start_cut)
        view_row.addWidget(self._remove_area)
        self._paint_btn = QPushButton("Paint material")
        self._paint_btn.setFixedHeight(30)
        self._paint_btn.setToolTip(
            "Brush a few strokes over material, air and tool on one frame.\n"
            "The mask is learned from them and applied to every frame.")
        self._paint_btn.clicked.connect(self._start_paint)
        view_row.addWidget(self._paint_btn)
        lay.addLayout(view_row)
        lay.addWidget(self._sep())
        lay.addWidget(_section("Mask layers"))
        self._stack = QListWidget()
        self._stack.setUniformItemSizes(True)
        self._stack.setMinimumHeight(76)
        self._stack.setStyleSheet(
            f"QListWidget{{background:{C_CARD};color:{C_TEXT};"
            f"border:1px solid {C_BORDER};border-radius:3px;padding:2px;}}"
            "QListWidget::item{padding:6px 8px;border-radius:2px;}"
            f"QListWidget::item:hover{{background:#31353a;}}"
            f"QListWidget::item:selected{{background:{C_ACCENT};color:#ffffff;font-weight:600;}}")
        self._stack.setToolTip("Apply checked masks from bottom to top. Frame edits apply last.")
        self._stack.currentRowChanged.connect(self._select_row)
        self._stack.itemChanged.connect(self._toggle_layer)
        lay.addWidget(self._stack)
        buttons = QHBoxLayout()
        lay.addLayout(buttons)
        buttons.setSpacing(5)
        for title, action in [("+ Mask", self._add_layer), ("Rename", self._rename_layer),
                              ("Move mask up", lambda: self._move_layer(1)),
                              ("Move mask down", lambda: self._move_layer(-1)),
                              ("Remove", self._remove_layer)]:
            if title.startswith("Move"):
                btn = QToolButton()
                up = title.endswith("up")
                btn.setText("↑" if up else "↓")
                btn.setAccessibleName(title)
                btn.setToolTip(title + ("    apply later" if up else "    apply earlier"))
                btn.setFixedSize(30, 30)
                btn.setStyleSheet(
                    f"QToolButton{{padding:0;font-size:16px;color:{C_TEXT};background:{C_CARD};"
                    f"border:1px solid {C_BORDER};border-radius:3px;}}"
                    f"QToolButton:hover{{border-color:{C_ACCENT};background:#31353a;}}"
                    f"QToolButton:disabled{{color:{C_TEXT3};background:{C_SURFACE};border-color:#2f3439;}}")
            else:
                btn = QPushButton(title)
                btn.setStyleSheet("padding: 0 8px; font-size:11px;")
                btn.setFixedHeight(30)
            btn.clicked.connect(action)
            buttons.addWidget(btn)
        self._layer_buttons = buttons
        self._edit_boundary_btn = QPushButton("Edit boundary")
        self._edit_boundary_btn.clicked.connect(self._edit_boundary)
        header.addWidget(self._edit_boundary_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self._full_roi_btn = QPushButton("Copy ROI…")
        self._full_roi_btn.clicked.connect(self._confirm_whole)
        self._done_btn = QPushButton("Done")
        self._done_btn.setStyleSheet(
            f"QPushButton{{background:{C_ACCENT};color:#ffffff;border:none;"
            "border-radius:3px;font-weight:700;padding:0 16px;}"
            f"QPushButton:hover{{background:{C_ACCENT_G};}}")
        self._done_btn.clicked.connect(self._finish_boundary)
        for button in (self._edit_boundary_btn, self._full_roi_btn, self._done_btn):
            button.setFixedHeight(28)
        self._canvas.pixel_picked.connect(self._pick_pixel)
        lay.addWidget(self._sep())
        self._global_title = _section("Mask settings")
        lay.addWidget(self._global_title)
        self._properties = QWidget()
        form = QVBoxLayout(self._properties)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        self._method = QComboBox()
        self._method.addItems(["Manual", "Contrast", "Hybrid", "Edge Detection", "Intensity", "Colour", "Motion", "GrabCut", "Paint"])
        self._operation = QComboBox()
        self._operation.addItems(["Include", "Exclude", "Intersect"])
        self._operation.setAccessibleName("Mask operation")
        self._operation.setToolTip("Include adds this mask, Exclude removes it, "
                                   "and Intersect keeps only the overlap.")
        labels_row = QHBoxLayout()
        labels_row.setSpacing(8)
        ml = QLabel("Method")
        ml.setStyleSheet(f"color:{C_TEXT3};font-size:11px;font-weight:700;letter-spacing:0.6px;")
        ol = QLabel("Operation")
        ol.setStyleSheet(f"color:{C_TEXT3};font-size:11px;font-weight:700;letter-spacing:0.6px;")
        labels_row.addWidget(ml, 3)
        labels_row.addWidget(ol, 2)
        form.addLayout(labels_row)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self._method, 3)
        row.addWidget(self._operation, 2)
        form.addLayout(row)
        self._level = QSlider(Qt.Orientation.Horizontal)
        self._level.setRange(0, 100)
        self._level_label = QLabel()
        self._level_label.setMinimumWidth(58)
        self._level_label.setStyleSheet(
            f"color:{C_TEXT};font-size:11px;font-family:'Fira Code','Consolas',monospace;")
        self._automatic = QCheckBox("Auto")
        self._lower = QSpinBox()
        self._lower.setRange(0, 100)
        self._lower.setSuffix("%")
        self._lower.setAccessibleName("Lower intensity")
        self._lower.setKeyboardTracking(False)
        self._lower.valueChanged.connect(self._level.setValue)
        self._level.valueChanged.connect(self._lower.setValue)
        self._upper = QSpinBox()
        self._upper.setRange(0, 100)
        self._pick_layer = QPushButton("Sample colour")
        self._pick_layer.setCheckable(True)
        self._pick_layer.setFixedHeight(30)
        self._pick_layer.toggled.connect(lambda checked: setattr(self._canvas, "picking_pixel", checked))
        row = QHBoxLayout()
        row.setSpacing(8)
        for widget in (self._level_label, self._level, self._lower, self._automatic):
            row.addWidget(widget)
        form.addLayout(row)
        self._upper_row = QWidget()
        upper_row = QHBoxLayout(self._upper_row)
        upper_row.setContentsMargins(0, 0, 0, 0)
        upper_row.setSpacing(8)
        upper_label = QLabel("Upper")
        upper_label.setMinimumWidth(58)
        upper_label.setStyleSheet(self._level_label.styleSheet())
        self._upper_level = QSlider(Qt.Orientation.Horizontal)
        self._upper_level.setRange(0, 100)
        self._upper.setSuffix("%")
        self._upper.setKeyboardTracking(False)
        self._upper.valueChanged.connect(self._upper_level.setValue)
        self._upper_level.valueChanged.connect(self._set_upper_level)
        for slider, spin, name in ((self._level, self._lower, "Lower intensity"),
                                   (self._upper_level, self._upper, "Upper intensity")):
            spin.setFixedWidth(76)
            spin.setMinimumHeight(30)
            spin.setAccessibleName(name)
            slider.setAccessibleName(name)
        upper_row.addWidget(upper_label)
        upper_row.addWidget(self._upper_level, 1)
        upper_row.addWidget(self._upper)
        form.addWidget(self._upper_row)
        form.addWidget(self._pick_layer)
        form.addWidget(self._build_paint_panel())
        row = QHBoxLayout()
        duplicate = QPushButton("Duplicate mask")
        duplicate.setFixedHeight(28)
        duplicate.clicked.connect(self._duplicate)
        row.addWidget(duplicate)
        form.addLayout(row)
        self._mask_options = details = QPushButton("Advanced mask options")
        details.setCheckable(True)
        details.setFixedHeight(28)
        form.addWidget(details)
        self._mask_extra = extra = QWidget()
        extra.hide()
        details.toggled.connect(extra.setVisible)
        opts = QVBoxLayout(extra)
        opts.setContentsMargins(0, 2, 0, 0)
        opts.setSpacing(6)
        self._options = {}
        for key, title in [("invert", "Invert inside drawing"), ("fill", "Fill holes"),
                           ("hysteresis", "Stabilise threshold during review"),
                           ("track", "Follow motion in sequence review")]:
            box = QCheckBox(title)
            if key == "track":
                box.setToolTip("Use optical flow to move the drawing between frames before detection. Check the result in sequence review.")
            opts.addWidget(box)
            self._options[key] = box
            box.toggled.connect(self._save_controls)
        self._option_rows = {}
        for key, title, unit in [
            ("minimum", "Minimum area", "px²"),
            ("closing", "Closing radius", "px"),
            ("weight", "Hybrid edge weight", "%"),
        ]:
            spin = QSpinBox()
            spin.setRange(0, {"closing": 50, "weight": 100}.get(key, 10000000))
            spin.valueChanged.connect(self._save_controls)
            self._option_rows[key] = _labeled_spin_row(opts, title, spin, unit)
            self._options[key] = spin
        self._options["closing"].setToolTip("Bridge small gaps by expanding and shrinking the mask. Radius in pixels. Zero disables closing.")
        self._use_keys = QCheckBox("Use shape keys")
        self._use_keys.setToolTip("Interpolate drawings between saved frames. Works with or without motion tracking.")
        self._use_keys.toggled.connect(self._save_controls)
        opts.addWidget(self._use_keys)
        # Keep saved settings round-trippable while the controls are hidden.
        self._use_keys.hide()
        self._options["track"].hide()
        self._key_btn = QPushButton("Save shape at this frame")
        self._key_btn.setToolTip("Save the drawing at this frame. Intermediate frames blend the shapes between saved frames.")
        self._key_btn.clicked.connect(self._key_shape)
        self._clear_key_btn = clear_keys = QPushButton("Clear shape keys")
        clear_keys.setToolTip("Remove all saved shapes for this mask and restore its original drawing.")
        clear_keys.clicked.connect(self._clear_keys)
        opts.addWidget(clear_keys)
        opts.addWidget(self._key_btn)
        self._key_btn.hide()
        self._clear_key_btn.hide()
        form.addWidget(extra)
        lay.addWidget(self._properties)
        self._loading = False
        self._method.currentTextChanged.connect(self._save_controls)
        self._operation.currentTextChanged.connect(self._save_controls)
        self._automatic.toggled.connect(self._save_controls)
        self._level.valueChanged.connect(self._save_controls)
        self._upper.valueChanged.connect(self._save_controls)
        self._global_mode_btn = QPushButton("All frames", self)
        self._global_mode_btn.setCheckable(True)
        self._global_mode_btn.setStyleSheet(_CHOICE_STYLE)
        self._global_mode_btn.setFixedHeight(28)
        self._global_mode_btn.setToolTip(
            "Switch the canvas and toolbar to overrides applied to every frame.")
        self._global_mode_btn.clicked.connect(
            lambda: self._activate_scope("global"))
        self._global_mode_btn.hide()
        self._tool_group, self._tool_buttons = self._choice_buttons(
            header, tools, lambda tool: self._set_tool(tool, "global"), height=28)
        self._tool_buttons[ROITool.RECTANGLE].setChecked(True)
        self._tool_buttons[ROITool.EDIT_MASK].setToolTip(
            "Drag a region to move it or drag a handle to resize it.")
        self._tool_buttons[ROITool.BRUSH].setToolTip(
            "Paint the boundary. Use [ and ] to resize the brush.")
        header.addStretch()
        header.addWidget(self._full_roi_btn)
        header.addWidget(self._done_btn)

        lay.addStretch()
        # Keep sequence-wide controls and primary CTA pinned while the layer editor scrolls.
        footer = QWidget()
        footer.setObjectName("dynamicRoiSideFooter")
        footer.setStyleSheet(
            f"QWidget#dynamicRoiSideFooter{{background:{C_SURFACE};"
            f"border-top:1px solid {C_BORDER};}}")
        side.addWidget(footer)
        lay = QVBoxLayout(footer)
        lay.setContentsMargins(16, 10, 16, 14)
        lay.setSpacing(8)
        self._stats = QLabel("")
        self._stats.setWordWrap(True)
        self._stats.setStyleSheet(f"color:{C_TEXT2}; font-size:11px; background:transparent;")
        lay.addWidget(self._stats)

        settings = QPushButton("Sequence settings")
        settings.setCheckable(True)
        settings.setFixedHeight(28)
        lay.addWidget(settings)
        extra = QWidget()
        extra.hide()
        settings.toggled.connect(extra.setVisible)
        lay.addWidget(extra)
        extra_lay = QVBoxLayout(extra)
        extra_lay.setContentsMargins(0, 2, 0, 2)
        extra_lay.setSpacing(6)
        self._interpolate = QCheckBox("Interpolate frame drawings")
        self._interpolate.toggled.connect(lambda: self._refresh_timer.start() if not self._updating else None)
        extra_lay.addWidget(self._interpolate)
        self._tracking = QComboBox()
        self._tracking.addItem("Independent masks", "Independent")
        self._tracking.addItem("Live centre checks", "Legacy")
        extra_lay.addWidget(self._tracking)
        cont = FooterButton("Review sequence  →")
        cont.setMinimumHeight(36)
        note = QLabel()
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{C_TEXT3};font-size:10px;background:transparent;")
        extra_lay.addWidget(note)

        def describe():
            legacy = self._tracking.currentData() == "Legacy"
            cont.setText("Continue  →" if legacy else "Review sequence  →")
            note.hide()
            self._tracking.setToolTip("Live centre checks. CUDA available if installed." if legacy else
                         "Review masks before analysis. Both frames are checked.")
        self._tracking.currentIndexChanged.connect(describe)
        describe()
        cont.clicked.connect(self._on_continue)
        lay.addWidget(cont)

        body_lay.addWidget(right)
        root.addWidget(body, 1)

        # Familiar video-player transport along the bottom.
        transport = QWidget()
        transport.setObjectName("dynamicRoiTransport")
        transport.setFixedHeight(60)
        transport.setStyleSheet(
            f"QWidget#dynamicRoiTransport{{background:{C_SURFACE};"
            f"border-top:1px solid {C_BORDER};}}")
        transport_lay = QHBoxLayout(transport)
        transport_lay.setContentsMargins(18, 8, 18, 8)
        transport_lay.setSpacing(8)
        def media_button(name, icon):
            button = QPushButton()
            button.setAccessibleName(name)
            button.setStyleSheet("padding: 0px;")
            button.setIconSize(QSize(18, 18))
            button.setIcon(self._media_icons[icon])
            button.setFixedSize(42, 32)
            transport_lay.addWidget(button)
            return button

        # Native media glyphs can be black on dark macOS and Windows palettes.
        from PyQt6.QtGui import QIcon, QPainter
        self._media_icons = {}
        for glyph in (QStyle.StandardPixmap.SP_MediaPlay, QStyle.StandardPixmap.SP_MediaPause,
                      QStyle.StandardPixmap.SP_MediaSkipBackward, QStyle.StandardPixmap.SP_MediaSkipForward):
            pixmap = self.style().standardIcon(glyph).pixmap(36, 36)
            if not pixmap.isNull():
                painter = QPainter(pixmap)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
                painter.fillRect(pixmap.rect(), QColor(C_TEXT))
                painter.end()
                pixmap.setDevicePixelRatio(2)
            self._media_icons[glyph] = QIcon(pixmap)
        self._prev_btn = media_button("Previous frame", QStyle.StandardPixmap.SP_MediaSkipBackward)
        self._play_btn = media_button("Play", QStyle.StandardPixmap.SP_MediaPlay)
        self._next_btn = media_button("Next frame", QStyle.StandardPixmap.SP_MediaSkipForward)
        self._prev_btn.clicked.connect(lambda: self._step_frame(-1))
        self._play_btn.clicked.connect(self._toggle_playback)
        self._next_btn.clicked.connect(lambda: self._step_frame(1))
        self._frame_slider = QSlider(Qt.Orientation.Horizontal)
        self._frame_slider.setRange(0, 0)
        self._frame_slider.setTracking(False)
        self._frame_slider.sliderPressed.connect(self._pause_playback)
        self._frame_slider.sliderMoved.connect(
            lambda i: self._frame_lbl.setText(f"Frame {i} / {self._frame_slider.maximum()}"))
        self._frame_slider.valueChanged.connect(self._on_frame_changed)
        transport_lay.addWidget(self._frame_slider, 1)
        self._frame_lbl = QLabel("Frame 0 / 0")
        self._frame_lbl.setMinimumWidth(105)
        self._frame_lbl.setStyleSheet(f"color:{C_TEXT}; font-size:11px;")
        transport_lay.addWidget(self._frame_lbl)
        root.addWidget(transport)

    def _build_paint_panel(self):
        self._paint_panel = panel = QWidget()
        box = QVBoxLayout(panel)
        box.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        box.addLayout(row)
        self._paint_group, self._paint_buttons = self._choice_buttons(
            row, [(name, kind) for kind, (name, _) in _PAINT.items()], self._set_paint_class)
        for kind, button in self._paint_buttons.items():
            rgb = "rgb({},{},{})".format(*_PAINT[kind][1])
            button.setStyleSheet(_CHOICE_STYLE + f"QPushButton {{border-bottom: 3px solid {rgb};}}"
                                 f"QPushButton:checked {{background:{rgb}; color:#0b1620; border-color:{rgb};}}")
            button.setToolTip(f"Paint {_PAINT[kind][0].lower()} strokes.  Shortcut: {kind}")
        self._paint_buttons[1].setChecked(True)
        row = QHBoxLayout()
        box.addLayout(row)
        row.addWidget(QLabel("Brush"))
        self._paint_size = QSlider(Qt.Orientation.Horizontal)
        self._paint_size.setRange(2, 60)
        self._paint_size.setValue(self._paint_brush)
        self._paint_size.setToolTip("Brush size on screen. Shortcut: [ and ]. Zoom in for a finer stroke.")
        self._paint_size.valueChanged.connect(self._canvas.set_brush_radius)
        self._canvas.brush_resized.connect(self._brush_resized)
        row.addWidget(self._paint_size, 1)
        row = QHBoxLayout()
        box.addLayout(row)
        self._paint_clear = QPushButton("Clear strokes here")
        self._paint_clear.setToolTip("Remove every stroke painted on this frame.")
        self._paint_clear.clicked.connect(self._clear_strokes)
        row.addWidget(self._paint_clear)
        tool_shape = QPushButton("Draw tool shape")
        tool_shape.setToolTip("Outline the tool once. That area is excluded on every frame,\n"
                              "which removes leftovers along the tool edge.")
        tool_shape.clicked.connect(lambda: self._start_cut(name="Tool", tool=ROITool.POLYGON))
        row.addWidget(tool_shape)
        self._paint_hint = QLabel()
        self._paint_hint.setWordWrap(True)
        self._paint_hint.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        box.addWidget(self._paint_hint)
        return panel

    def _painting(self):
        return bool(self._edit_scope == "global" and self._layers
                    and self._layers[self._active_layer].get("config", {}).get("method") == "Paint")

    def _start_paint(self):
        """Select the paint layer, adding it below other masks so their edits still apply."""
        if self._canvas._image_arr is None:
            return
        self._flush_active_channel()
        self._pause_playback()
        index = next((i for i, layer in enumerate(self._layers)
                      if layer.get("config", {}).get("method") == "Paint"), None)
        if index is None:
            self._append_mask("Material")
            self._layers.insert(0, self._layers.pop())
            self._layers[0]["config"] = dict(id=uuid.uuid4().hex, method="Paint", strokes={},
                                             operation=self._paint_operation())
            index = 0
        self._show_layer(index)
        self._rebuild_stack()
        self._view.setCurrentIndex(1)
        self._refresh()

    def _paint_operation(self):
        from strainx.core.roi_layers import starts_with_static_roi
        # Adding to a stack that already starts full would keep everything.
        return "Intersect" if starts_with_static_roi(self._wizard.analysis) else "Include"

    def _strokes(self):
        return self._layers[self._active_layer]["config"].setdefault("strokes", {})

    def _stroke_labels(self):
        from strainx.core.roi_paint import decode_labels
        return decode_labels(self._strokes().get(str(self._preview_frame)), self._canvas._image_arr.shape)

    def _store_strokes(self, labels):
        from strainx.core.roi_paint import encode_labels
        key = str(self._preview_frame)
        if labels.any():
            self._strokes()[key] = encode_labels(labels)
        else:
            self._strokes().pop(key, None)

    def _clear_strokes(self):
        if self._painting() and self._strokes().pop(str(self._preview_frame), None):
            self._load_active_channel()
            self._refresh()

    def _set_paint_class(self, kind):
        if not self._painting():
            return
        self._paint_class = kind
        self._paint_buttons[kind].setChecked(True)
        self._load_active_channel()
        self._set_drawing_colors()
        if self._tool == ROITool.ERASE:
            self._set_tool(ROITool.BRUSH)
        self._render_preview()

    def _brush_resized(self, radius):
        if self._shape_brush is None:
            return
        self._paint_brush = radius
        self._paint_size.blockSignals(True)
        self._paint_size.setValue(radius)
        self._paint_size.blockSignals(False)

    def _sync_brush(self):
        """Painting needs a much finer brush than editing a boundary does."""
        if self._painting() and self._shape_brush is None:
            self._shape_brush = self._canvas._erase_radius
            self._canvas.set_brush_radius(self._paint_brush)
        elif not self._painting() and self._shape_brush is not None:
            size, self._shape_brush = self._shape_brush, None
            self._canvas.set_brush_radius(size)

    def _paint_status(self):
        from strainx.core.roi_paint import painted_classes
        strokes = self._strokes()
        found = painted_classes(strokes, self._canvas._image_arr.shape)
        if 1 not in found or len(found) < 2:
            missing = "Material" if 1 not in found else "Air, and Tool if it is visible"
            return f"Paint a few strokes on {missing} to start."
        frames = ", ".join(sorted(strokes, key=int))
        return (f"Strokes on frame {frames}. Scrub to another frame and add a stroke "
                "wherever the mask is wrong.")

    def _editing_boundary(self):
        return bool(
            self._layers
            and 0 <= self._active_layer < len(self._layers)
            and not self._painting()
            and _layer_uid(self._layers[self._active_layer]) in self._editing_boundaries
        )

    def _edit_boundary(self):
        if not self._layers or not (0 <= self._active_layer < len(self._layers)):
            return
        self._pause_playback()
        self._pick_layer.setChecked(False)
        self._editing_boundaries.add(_layer_uid(self._layers[self._active_layer]))
        self._view.setCurrentIndex(1)
        self._set_tool(ROITool.EDIT_MASK)

    def _finish_boundary(self):
        self._canvas.finish_active_shape()
        self._flush_active_channel()
        if not (self._include.any() or self._exclude.any() or self._keyed()):
            self._stats.setStyleSheet(WARNING_STYLE)
            self._stats.setText("Draw a boundary or copy the analysis ROI.")
            return
        self._editing_boundaries.discard(_layer_uid(self._layers[self._active_layer]))
        self._canvas.set_tool(ROITool.NONE)
        self._load_active_channel()
        self._sync_scope_controls()
        self._refresh()

    def _confirm_whole(self):
        self._pause_playback()
        roi = self._wizard.analysis.roi_mask
        if roi is None or not self._layers:
            return
        from strainx.ui.components import confirm_region
        confirm_region(self, self._canvas._image_arr, roi,
                       "Analysis ROI    " + self._layers[self._active_layer]["name"],
                       "Replace boundary", self._whole)

    def _whole(self):
        roi = self._wizard.analysis.roi_mask
        if roi is None:
            self._stats.setText("Choose a static ROI first.")
            return
        keys = self._keyed()
        if keys:
            keys[str(self._preview_frame)] = base64.b64encode(np.packbits(roi)).decode()
        else:
            # Copy into the drawing. The Step 2 mask stays independent.
            target, other = self._include, self._exclude
            if self._channel == "exclude":
                target, other = other, target
            target[:] = roi
            other.fill(False)
        self._show_layer(self._active_layer)
        self._refresh()

    def _duplicate(self):
        if not self._layers or not (0 <= self._active_layer < len(self._layers)):
            return
        self._flush_active_channel()
        layer = deepcopy(self._layers[self._active_layer])
        layer["name"] += " copy"
        layer["_uid"] = uuid.uuid4().hex
        if layer.get("config"):
            layer["config"]["id"] = uuid.uuid4().hex
        self._layers.insert(self._active_layer + 1, layer)
        self._show_layer(self._active_layer + 1)
        self._view.setCurrentIndex(1)
        self._rebuild_stack()
        self._refresh()

    def _clear_keys(self):
        layer = self._layers[self._active_layer]
        layer.get("config", {}).pop("keys", None)
        self._load_controls()
        self._load_active_channel()
        self._refresh()

    def _key_shape(self):
        if not (self._include.any() or self._exclude.any()):
            return
        self._save_controls()
        cfg = self._layers[self._active_layer]["config"]
        keys = cfg.setdefault("keys", {})
        index = str(self._preview_frame)
        bits = np.packbits(self._canvas.roi_mask if keys and self._canvas.roi_mask is not None else self._include | self._exclude)
        keys[index] = base64.b64encode(bits).decode()
        self._key_btn.setText(f"Save shape here ({len(keys)} keys)")
        self._refresh()

    def _load_controls(self):
        cfg = self._layers[self._active_layer].get("config", {})
        self._loading = True
        self._pick_layer.setChecked(False)
        self._method.setCurrentText(cfg.get("method","Manual"))
        operation = cfg.get("operation", "Exclude" if self._channel == "exclude" else "Include")
        self._operation.setPlaceholderText("Legacy replace")
        self._operation.setCurrentIndex(self._operation.findText(operation))
        self._level.setValue(round(cfg.get("threshold", 30)))
        self._upper.setMinimum(0)
        self._upper.setValue(cfg.get("upper",100))
        self._automatic.setChecked(cfg.get("auto",False))
        for key, widget in self._options.items():
            if isinstance(widget,QSpinBox):
                widget.setValue(cfg.get(key,50 if key == "weight" else 0))
            else:
                widget.setChecked(cfg.get(key,False))
        self._use_keys.setChecked(bool(cfg.get("use_keys", cfg.get("keys"))))
        self._loading = False
        self._context_controls()

    def _set_upper_level(self, value):
        # Both tracks use the same 0–100 scale even when the lower bound moves.
        self._upper.setValue(value)
        if self._upper.value() != value:
            self._upper_level.setValue(self._upper.value())

    def _context_controls(self):
        method = self._method.currentText()
        optional = method not in ("Manual", "Paint")
        self._mask_options.setVisible(optional)
        self._mask_extra.setVisible(optional and self._mask_options.isChecked())
        self._sync_key_controls()
        auto = method in ("Contrast","Hybrid","Edge Detection")
        self._options["weight"].setVisible(method == "Hybrid")
        if hasattr(self, "_option_rows") and "weight" in self._option_rows:
            self._option_rows["weight"].setVisible(method == "Hybrid")
        self._options["hysteresis"].setVisible(auto)
        self._level.setAccessibleName("Lower intensity" if method == "Intensity" else method + " threshold")
        self._level.setToolTip({
            "Motion": "Minimum brightness change between adjacent frames as a percentage of the image range. Try 2–5% for subtle motion.",
            "Intensity": "Lower brightness cutoff as a percentage of the original bit-depth range.",
            "GrabCut": "Inset of the foreground seed relative to half the shorter side of the drawing.",
            "Colour": "Maximum colour distance from the sampled patch."
        }.get(method, "Minimum texture score relative to calibration inside this drawing."))
        self._automatic.setVisible(auto)
        self._level.setEnabled(not (auto and self._automatic.isChecked()))
        if method == "Intensity":
            self._upper.setMinimum(self._level.value())
        else:
            self._upper.setMinimum(0)
        levelled = method not in ("Manual", "Paint")
        self._level.setVisible(levelled)
        self._level_label.setVisible(levelled)
        self._paint_panel.setVisible(method == "Paint")
        prefix = {"Colour":"ΔE ", "Motion":"Change ", "GrabCut":"Inset ", "Intensity":"Lower "}.get(method,"")
        auto_selected = auto and self._automatic.isChecked()
        self._level_label.setText("Otsu" if auto_selected else prefix+str(self._level.value())+("" if method=="Colour" else "%"))
        self._lower.setVisible(method == "Intensity")
        if method == "Intensity":
            self._level_label.setText("Lower")
            self._lower.setValue(self._level.value())
        self._upper.setVisible(method == "Intensity")
        if hasattr(self, "_upper_row"):
            self._upper_row.setVisible(method == "Intensity")
        self._pick_layer.setVisible(method == "Colour")
        if method != "Colour":
            self._pick_layer.setChecked(False)

    def _sync_key_controls(self):
        if not self._layers:
            return
        cfg = self._layers[self._active_layer].get("config", {})
        count = len(cfg.get("keys", {}))
        enabled = self._use_keys.isChecked() and self._method.currentText() != "Manual"
        self._clear_key_btn.setEnabled(enabled and count > 0)
        self._key_btn.setEnabled(enabled and bool(self._include.any() or self._exclude.any()))
        self._key_btn.setText(f"Save shape here ({count} keys)")

    def _save_controls(self, *_):
        if self._loading or self._updating or not self._layers:
            return
        layer = self._layers[self._active_layer]
        from strainx.core.roi_layers import starts_with_static_roi
        if ("config" not in layer and self._active_layer == 0 and self._channel == "include"
                and self._method.currentText() != "Manual" and starts_with_static_roi(self._wizard.analysis)):
            self._operation.blockSignals(True)
            self._operation.setCurrentText("Intersect")
            self._operation.blockSignals(False)
        cfg = layer.setdefault("config", {"id":uuid.uuid4().hex})
        paint_changed = (cfg.get("method") == "Paint") != (self._method.currentText() == "Paint")
        if paint_changed and self._method.currentText() == "Paint":
            self._operation.blockSignals(True)
            self._operation.setCurrentText(self._paint_operation())
            self._operation.blockSignals(False)
        if cfg.get("method") != self._method.currentText():
            # Do not carry imported detector-specific filters into a different method.
            for key in ("frame_thresholds", "use_samples", "low_contrast", "side_seed",
                        "colour_mode", "tolerance"):
                cfg.pop(key, None)
        had_keys = bool(cfg.get("keys"))
        manual = self._method.currentText() == "Manual"
        cfg["use_keys"] = not manual and self._use_keys.isChecked()
        if not cfg["use_keys"] and had_keys:
            cfg["inactive_keys"] = cfg.pop("keys")
        elif cfg["use_keys"] and cfg.get("inactive_keys"):
            cfg["keys"] = cfg.pop("inactive_keys")
        if had_keys != bool(cfg.get("keys")):
            self._load_active_channel()
        cfg.update(method=self._method.currentText(), operation=self._operation.currentText() or cfg["operation"],
                   threshold=self._level.value(), upper=self._upper.value(), auto=self._automatic.isChecked())
        for key, widget in self._options.items():
            cfg[key] = widget.value() if isinstance(widget,QSpinBox) else widget.isChecked()
        if manual:
            cfg.update(invert=False, fill=False, minimum=0, closing=0, fraction=0, track=False)
        if cfg["method"] not in ("Contrast", "Hybrid", "Edge Detection"):
            cfg["hysteresis"] = False
        if paint_changed:
            # The canvas switches between a boundary and per-frame strokes.
            self._show_layer(self._active_layer)
            self._view.setCurrentIndex(1)
        self._context_controls()
        self._sync_scope_controls()
        if not self._refresh_timer.isActive():
            self._set_drawing_colors()
        self._refresh_timer.start()

    def _update_stack_height(self):
        """Guarantee readable layer list height even before Qt computes row hints."""
        count = max(1, self._stack.count())
        hinted = self._stack.sizeHintForRow(0)
        row_h = max(30, hinted if hinted > 0 else 30)
        self._stack.setFixedHeight(min(5, max(2, count)) * row_h + 10)

    def _rebuild_stack(self):
        self._stack.blockSignals(True)
        self._stack.clear()
        self._stack.addItem(f"Frame {self._preview_frame} only")
        for layer in reversed(self._layers):
            cfg = layer.get("config", {})
            item = QListWidgetItem(f"{layer['name']}  ({cfg.get('method', 'Manual')})")
            item.setCheckState(Qt.CheckState.Checked if layer["enabled"] else Qt.CheckState.Unchecked)
            self._stack.addItem(item)
        self._update_stack_height()
        self._stack.blockSignals(False)
        self._sync_stack()

    def _sync_stack(self):
        fixed = self._edit_scope == "global" and bool(self._layers)
        self._view.setEnabled(fixed or self._edit_scope == "frame")
        editing = self._editing_boundary()
        self._properties.setVisible(fixed)
        self._global_title.setVisible(fixed)
        self._boundary_bar.setVisible(fixed)
        self._edit_boundary_btn.setVisible(not editing and not self._painting())
        self._full_roi_btn.setVisible(editing)
        self._done_btn.setVisible(editing)
        self._stack.blockSignals(True)
        row = len(self._layers)-self._active_layer if fixed else 0
        self._stack.setCurrentRow(row if fixed or self._edit_scope == "frame" else -1)
        self._stack.blockSignals(False)
        # Disable secondary layer actions instead of hiding them so "+ Mask"
        # never jumps horizontally across the toolbar.
        for i in range(1, 5):
            self._layer_buttons.itemAt(i).widget().setVisible(True)
        self._layer_buttons.itemAt(1).widget().setEnabled(fixed)
        self._layer_buttons.itemAt(2).widget().setEnabled(fixed and self._active_layer + 1 < len(self._layers))
        self._layer_buttons.itemAt(3).widget().setEnabled(fixed and self._active_layer > 0)
        self._layer_buttons.itemAt(4).widget().setEnabled(fixed and bool(self._layers))

    def _choose_existing(self, scope, layer):
        active = self._scope_channels[scope]
        other = "exclude" if active == "include" else "include"
        for channel in (active, other):
            mask = layer.get(channel)
            if mask is not None and mask.any():
                self._scope_channels[scope] = channel
                self._scope_tools[scope] = ROITool.EDIT_MASK
                return
        if self._scope_tools[scope] == ROITool.EDIT_MASK:
            self._scope_tools[scope] = ROITool.RECTANGLE

    def _set_drawing_colors(self):
        self._sync_brush()
        if self._painting():
            colour = QColor(*_PAINT[self._paint_class][1], 190)
            self._canvas.set_roi_colors(colour, colour, clip=False)
        elif self._edit_scope == "global" and self._layers:
            # The search outline stays visible even where the result is shaded blue.
            self._canvas.set_roi_colors(QColor(0, 0, 0, 0), QColor("#fdd874"), clip=False)
        else:
            rgb = _C_INCLUDE if self._channel == "include" else _C_EXCLUDE
            self._canvas.set_roi_colors(QColor(*rgb, 70), QColor(*rgb, 210))

    def _show_layer(self, index):
        if not self._layers:
            self._active_layer = -1
            self._edit_scope = "global"
            self._include = self._exclude = None
            self._scope_channels["global"] = "include"
            self._scope_tools["global"] = ROITool.RECTANGLE
            self._pick_layer.setChecked(False)
            self._canvas.clear_roi()
            self._canvas.set_tool(ROITool.NONE)
            self._view.setCurrentIndex(0)
            self._sync_scope_controls()
            return
        layer = self._layers[index]
        self._active_layer = index
        self._include, self._exclude = layer["include"], layer["exclude"]
        self._edit_scope = "global"
        if not (self._painting() or self._include.any() or self._exclude.any() or self._keyed()):
            self._editing_boundaries.add(_layer_uid(layer))
        self._choose_existing("global", layer)
        self._channel = self._scope_channels["global"]
        if self._painting():
            self._scope_tools["global"] = ROITool.BRUSH
        self._tool = self._scope_tools["global"]
        self._load_controls()
        self._load_active_channel()
        self._set_drawing_colors()
        self._canvas.set_tool(self._tool if self._drawing() else ROITool.NONE)
        self._sync_scope_controls()

    def _select_row(self, row):
        if self._updating or row < 0 or row > len(self._layers):
            return
        self._pause_playback()
        self._flush_active_channel()
        self._pick_layer.setChecked(False)
        if row == 0:
            self._choose_existing("frame", self._frame_entry() or {})
            self._activate_scope("frame")
        else:
            self._show_layer(len(self._layers)-row)
        if self._view.currentIndex() or self._refresh_timer.isActive():
            self._refresh()

    def _toggle_layer(self, item):
        i = len(self._layers)-self._stack.row(item)
        if 0 <= i < len(self._layers):
            self._flush_active_channel()
            self._layers[i]["enabled"] = item.checkState() == Qt.CheckState.Checked
            self._load_active_channel()
            self._refresh()

    def _start_cut(self, _checked=False, *, name="Manual cuts", tool=ROITool.BRUSH):
        """Cut through lower masks without destroying the underlying drawings."""
        self._flush_active_channel()
        self._pause_playback()
        self._pick_layer.setChecked(False)
        if self._edit_scope == "frame":
            self._set_channel("exclude", "frame")
        else:
            layer = self._layers[-1] if self._layers else None
            if (layer is None or layer["name"] != name or layer.get("config")
                    or not layer["enabled"] or layer["include"].any()):
                self._append_mask(name)
            self._scope_channels["global"] = "exclude"
            self._show_layer(len(self._layers)-1)
            self._rebuild_stack()
        self._set_tool(tool)
        self._view.setCurrentIndex(1)
        self._refresh()

    def _append_mask(self, name):
        shape = self._canvas._image_arr.shape
        self._layers.append(dict(_uid=uuid.uuid4().hex, name=name, enabled=True,
                                 include=np.zeros(shape, bool), exclude=np.zeros(shape, bool)))

    def _add_layer(self):
        if self._canvas._image_arr is None:
            return
        name, ok = QInputDialog.getText(self, "New mask", "Mask name", text=f"Dynamic mask {len(self._layers)+1}")
        if ok and name.strip():
            self._flush_active_channel()
            self._pause_playback()
            self._scope_channels["global"] = "include"
            self._scope_tools["global"] = ROITool.RECTANGLE
            self._append_mask(name.strip())
            self._show_layer(len(self._layers)-1)
            self._rebuild_stack()
            self._view.setCurrentIndex(1)
            self._refresh()

    def _rename_layer(self):
        layer = self._layers[self._active_layer]
        name, ok = QInputDialog.getText(self, "Rename mask", "Mask name", text=layer["name"])
        if ok and name.strip():
            layer["name"] = name.strip()
            self._rebuild_stack()
            self._commit_to_analysis()

    def _move_layer(self, delta):
        index = self._active_layer + delta
        if 0 <= index < len(self._layers):
            self._flush_active_channel()
            self._layers.insert(index, self._layers.pop(self._active_layer))
            self._active_layer = index
            self._rebuild_stack()
            self._refresh()

    def _remove_layer(self):
        if self._layers:
            removed = self._layers.pop(self._active_layer)
            self._editing_boundaries.discard(_layer_uid(removed))
            self._show_layer(min(self._active_layer, len(self._layers)-1))
            self._rebuild_stack()
            self._refresh()

    def _choice_buttons(self, layout, choices, callback, height: int = 30):
        """Build one exclusive row of ROI channel or drawing-tool buttons."""
        group = QButtonGroup(self)
        group.setExclusive(True)
        buttons = {}
        for label, value in choices:
            button = QPushButton(label)
            if isinstance(value, ROITool):
                button.setAccessibleName(label)
                button.setToolTip(label)
                button.setIcon(drawing_icon(value))
                button.setIconSize(QSize(16, 16))
            button.setCheckable(True)
            button.setFixedHeight(height)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.setStyleSheet(_CHOICE_STYLE)
            if isinstance(value, ROITool):
                button.setFixedWidth(button.fontMetrics().horizontalAdvance(label) + 42)
            else:
                button.setMinimumWidth(button.sizeHint().width() + 6)
            button.clicked.connect(lambda _checked, value=value: callback(value))
            group.addButton(button)
            layout.addWidget(button)
            buttons[value] = button
        return group, buttons

    def _install_shortcuts(self) -> None:
        """Install page-scoped editor shortcuts and expose them in tooltips."""
        self._shortcuts: dict[str, QShortcut] = {}

        def add(name: str, keys: str, callback, widgets=()) -> None:
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
            self._shortcuts[name] = shortcut
            readable = QKeySequence(keys).toString(
                QKeySequence.SequenceFormat.NativeText)
            for widget in widgets:
                existing = widget.toolTip().strip()
                portable = QKeySequence(keys).toString(QKeySequence.SequenceFormat.PortableText)
                suffix = f"Shortcut: {portable}"
                if readable != portable:
                    suffix += f" ({readable})"
                widget.setToolTip(
                    f"{existing}\n\n{suffix}" if existing else suffix)

        def frame_action(callback) -> None:
            self._activate_scope("frame")
            callback()

        add("previous_frame", "Left", lambda: self._step_frame(-1),
            (self._prev_btn,))
        add("next_frame", "Right", lambda: self._step_frame(1),
            (self._next_btn,))
        add("play_pause", "Space", self._toggle_playback,
            (self._play_btn,))
        add("copy_previous", "C",
            lambda: frame_action(self._copy_previous_override),
            (self._copy_prev_btn,))
        add("set_future", "Ctrl+F",
            lambda: frame_action(self._set_current_as_future_default),
            (self._set_future_btn,))
        add("clear_future", "Ctrl+Shift+F",
            lambda: frame_action(self._clear_future_defaults),
            (self._clear_future_btn,))
        add("clear_frame", "Ctrl+Shift+Delete",
            lambda: frame_action(self._clear_frame_override),
            (self._clear_frame_btn,))

        add("global_mode", "G", lambda: self._activate_scope("global"),
            (self._global_mode_btn,))
        add("frame_mode", "F", lambda: self._activate_scope("frame"),
            (self._frame_override_lbl,))
        add("include", "I", lambda: self._set_channel("include"),
            (self._operation, self._frame_btn_inc))
        add("exclude", "X", lambda: self._set_channel("exclude"),
            (self._operation, self._frame_btn_exc))
        for name, keys, tool in (
                ("edit_mask", "M", ROITool.EDIT_MASK),
                ("rectangle", "R", ROITool.RECTANGLE),
                ("polygon", "P", ROITool.POLYGON),
                ("circle", "O", ROITool.CIRCLE),
                ("erase", "E", ROITool.ERASE)):
            add(name, keys, lambda t=tool: self._set_tool(t),
                (self._tool_buttons[tool], self._frame_tool_buttons[tool]))
        for kind, (name, _) in _PAINT.items():
            add(f"paint_{name.lower()}", str(kind), lambda k=kind: self._set_paint_class(k))
        add("reset_zoom", "Ctrl+0", self._canvas_fit_image,
            (self._reset_view_btn,))

    def _canvas_fit_image(self) -> None:
        if self._canvas._image_arr is not None:
            self._canvas.fit_image()

    def _sep(self) -> QFrame:
        f = QFrame()
        f.setFrameShape(QFrame.Shape.HLine)
        f.setStyleSheet(f"color:{C_BORDER};")
        return f

    # ------------------------------------------------------------- lifecycle
    def _pick_pixel(self, x, y):
        if self._pick_layer.isChecked():
            lab = self._wizard.analysis.frame_lab(self._preview_frame)
            self._save_controls()
            patch = lab[max(0,y-2):y+3, max(0,x-2):x+3]
            self._layers[self._active_layer]["config"]["lab"] = np.median(patch.reshape(-1,3), axis=0).tolist()
            self._pick_layer.setChecked(False)
        self._canvas.picking_pixel = False
        self._refresh()

    def on_before_show(self) -> None:
        self._canvas.clear_result_overlay()

    def on_enter(self) -> None:
        a = self._wizard.analysis
        self._editing_boundaries.clear()
        resume = (getattr(self, "_resume_layers", None) is getattr(a, "fixed_layers", None)
                  and getattr(self, "_resume_roi", None) is a.roi_mask and a.roi_mask is not None
                  and hasattr(self, "_resume_frame"))
        self._resume_layers = self._resume_roi = None
        if not resume:
            self._undo_stack.clear()
            self._redo_stack.clear()
        self._undo_btn.setEnabled(bool(self._undo_stack))
        self._redo_btn.setEnabled(bool(self._redo_stack))
        saved = getattr(a, "approved_masks", None)
        # Only offer the old optical-flow mode when reopening such a sequence.
        smart = self._tracking.findData("Smart")
        if getattr(saved, "mode", None) == "Smart":
            if smart < 0:
                self._tracking.addItem("Saved tracking", "Smart")
        elif smart >= 0:
            self._tracking.removeItem(smart)
        self._tracking.setCurrentIndex(max(0, self._tracking.findData(getattr(saved, "mode", "Independent"))))
        calibration = a.strain_reference_image()
        if calibration is None:
            return
        self._updating = True
        last_frame = len(getattr(a, "def_paths", []))
        self._discard_layers()
        self._pause_playback()
        self._play_btn.setEnabled(last_frame > 0)
        self._frame_slider.setRange(0, last_frame)
        self._preview_frame = min(
            max(0, int(getattr(a, "strain_start_frame", 0))), last_frame)
        self._frame_slider.setValue(self._preview_frame)
        self._frame_lbl.setText(f"Frame {self._preview_frame} / {last_frame}")
        self._canvas.clear_roi()
        from strainx.core.roi_layers import LayerEngine
        self._engine = LayerEngine(calibration)
        self._canvas.set_image(calibration)
        if resume:
            self._preview_frame = min(self._resume_frame, last_frame)
            self._frame_slider.setValue(self._preview_frame)
            preview = a.frame_image(self._preview_frame)
            if preview is not None:
                self._canvas.set_image(preview, keep_view=True)
        self._canvas.set_drawing_clip(a.roi_mask)
        self._show_outside_roi()

        self._frame_overrides = {}
        self._future_overrides = {}
        for source, target, future in (
                (getattr(a, "dynamic_frame_overrides", {}), self._frame_overrides, False),
                (getattr(a, "dynamic_future_overrides", {}), self._future_overrides, True)):
            for index, entry in source.items():
                copied = self._clone_override(entry, shape=calibration.shape, future=future)
                if copied:
                    target[int(index)] = copied

        from strainx.core.roi_layers import migrate_layers, resolved_layers
        if a.params.dynamic_roi not in ("Layers", "None", None):
            migrate_layers(a, calibration.shape)
        self._layers = resolved_layers(a, calibration.shape)
        # Establish the starting state before recording edits or invalidating approvals.
        a.fixed_layers = deepcopy(self._layers)
        a.params.dynamic_roi = "Layers"
        selection = getattr(a, "dynamic_selection", {})
        base = "empty selection" if selection.get("empty_base") else "static ROI"
        self._stack.setToolTip(f"Start with the {base}. Apply checked masks from bottom to top. Frame edits apply last.")
        self._interpolate.setChecked(bool(selection.get("interpolate")))
        self._updating = False
        self._active_layer = len(self._layers)-1
        if resume and self._layers:
            self._active_layer = min(max(self._resume_layer, 0), len(self._layers)-1)
        self._load_frame_controls()
        self._show_layer(self._active_layer)
        self._rebuild_stack()
        if resume and self._resume_scope == "frame":
            self._activate_scope("frame")
        self._refresh()

    def on_leave(self) -> None:
        """Commit controls, then release full-resolution editor work masks."""
        self._refresh_timer.stop()
        self._pause_playback()
        self._canvas.finish_active_shape()
        self._flush_active_channel()
        self._commit_to_analysis()
        self._resume_layers = self._wizard.analysis.fixed_layers
        self._resume_roi = self._wizard.analysis.roi_mask
        self._resume_frame = self._preview_frame
        self._resume_layer = self._active_layer
        self._resume_scope = self._edit_scope
        self._layers = []
        self._editing_boundaries.clear()
        self._discard_layers()
        self._engine = None
        self._decision_overlay = None
        self._canvas.picking_pixel = False
        self._include = None
        self._exclude = None
        self._frame_overrides = {}
        self._future_overrides = {}

    # ---------------------------------------------------------------- events
    def _on_frame_changed(self, frame_index: int) -> None:
        """Preview the configured dynamic mask on any imported frame."""
        if not self._updating:
            self._flush_active_channel()
        self._preview_frame = int(frame_index)
        a = self._wizard.analysis
        last_frame = len(getattr(a, "def_paths", []))
        self._frame_lbl.setText(
            f"Frame {self._preview_frame} / {last_frame}")
        if self._updating:
            return
        image = a.frame_image(self._preview_frame)
        if image is None:
            image = a.strain_reference_image()
        if image is not None:
            self._canvas.clear_result_overlay()
            self._decision_overlay = None
            self._canvas.set_image(image, keep_view=True)
        self._load_frame_controls()
        if self._edit_scope == "frame" or self._keyed() or self._painting():
            self._load_active_channel()
        if self._refresh_timer.isActive():
            self._refresh()
        else:
            self._render_preview()

    def _frame_entry(self, create: bool = False) -> Optional[dict[str, object]]:
        entry = self._frame_overrides.get(self._preview_frame)
        if entry is None and create:
            entry = {}
            self._frame_overrides[self._preview_frame] = entry
        return entry

    def _effective_local_override(self, frame_index: Optional[int] = None
                                  ) -> dict[str, object]:
        index = self._preview_frame if frame_index is None else int(frame_index)
        starts = [start for start in self._future_overrides if start <= index]
        merged = dict(self._future_overrides[max(starts)]) if starts else {}
        merged.update(self._frame_overrides.get(index, {}))
        return merged

    @staticmethod
    def _clone_override(entry: dict[str, object], *, shape=None,
                        future: bool = False) -> dict[str, object]:
        copied: dict[str, object] = {}
        if future and entry.get("reset", False):
            copied["reset"] = True
        if entry.get("threshold") is not None:
            copied["threshold"] = float(entry["threshold"])
        if "replace" in entry:
            copied["replace"] = bool(entry["replace"])
        for channel in ("include", "exclude"):
            mask = entry.get(channel)
            if mask is not None and (shape is None or np.shape(mask) == shape):
                copied[channel] = np.asarray(mask, dtype=bool).copy()
        return copied

    def _target_mask(self, create: bool = False) -> Optional[np.ndarray]:
        if self._edit_scope == "global":
            return self._include if self._channel == "include" else self._exclude
        entry = self._frame_entry(create)
        if entry is None:
            return None
        mask = entry.get(self._channel)
        if mask is None and create and self._canvas._image_arr is not None:
            mask = np.zeros(self._canvas._image_arr.shape, dtype=bool)
            entry[self._channel] = mask
        return mask

    def _keyed(self):
        return (self._edit_scope == "global" and self._layers and not self._painting()
                and self._layers[self._active_layer].get("config", {}).get("keys"))

    def _drawing(self):
        return self._editing_boundary() or self._painting()

    def _flush_active_channel(self) -> None:
        if self._keyed() or self._painting():
            return
        current = self._canvas.roi_mask
        target = self._target_mask(create=current is not None)
        if target is None:
            return
        # Missing canvas data may mean a disabled layer or frame change.
        # An explicit erase emits an all-false array via roi_changed.
        if current is not None and target.shape == current.shape:
            target[:] = current

    def _load_active_channel(self) -> None:
        self._updating = True
        self._canvas.clear_roi()
        self._canvas.clear_undo_history()
        target = self._target_mask(create=False)
        if self._keyed():
            from strainx.core.roi_layers import geometry
            target = geometry(self._layers[self._active_layer], self._preview_frame)
        elif self._painting():
            target = self._stroke_labels() == self._paint_class
        if (target is not None and target.any()
                and (self._edit_scope == "frame" or not self._layers or self._layers[self._active_layer]["enabled"])):
            self._canvas.set_roi_mask(target)
        self._updating = False

    def _activate_scope(self, scope: str, force: bool = False) -> None:
        """Activate one editor and restore that editor's channel and tool."""
        if scope not in self._scope_channels:
            return
        self._pause_playback()
        if not force and scope == self._edit_scope:
            self._sync_scope_controls()
            return
        self._flush_active_channel()
        self._edit_scope = scope
        if scope == "global" and not self._layers and self._canvas._image_arr is not None:
            self._show_layer(-1)
            self._refresh()
            return
        if scope == "global" and self._layers:
            self._load_controls()
        self._channel = self._scope_channels[scope]
        self._tool = self._scope_tools[scope]
        self._load_active_channel()
        self._set_drawing_colors()
        self._canvas.set_tool(self._tool if scope == "frame" or not self._layers or self._drawing() else ROITool.NONE)
        self._sync_scope_controls()
        if force:
            self._refresh()

    def _sync_scope_controls(self) -> None:
        """Grey the inactive editor while preserving both selections."""
        self._sync_stack()
        global_active = self._edit_scope == "global" and (bool(self._layers) or self._canvas._image_arr is None)
        frame_active = self._edit_scope == "frame"
        self._frame_bar.setVisible(frame_active)
        self._remove_area.setText("Frame cut" if frame_active else "Remove area")
        self._remove_area.setToolTip("Remove material on this frame only." if frame_active else
                                     "Paint or draw exclusions on all frames. Select the frame row for a single-frame cut.")
        self._global_mode_btn.setChecked(global_active)
        self._frame_override_lbl.setChecked(frame_active)

        self._frame_btn_inc.setChecked(
            self._scope_channels["frame"] == "include")
        self._frame_btn_exc.setChecked(
            self._scope_channels["frame"] == "exclude")
        for candidate, button in self._tool_buttons.items():
            button.setChecked(self._scope_tools["global"] == candidate)
        for candidate, button in self._frame_tool_buttons.items():
            button.setChecked(self._scope_tools["frame"] == candidate)

        drawing = global_active and self._drawing()
        for button in self._tool_buttons.values():
            button.setVisible(drawing)
            button.setEnabled(drawing)
        if self._painting():
            # Strokes are repainted, not dragged.
            self._tool_buttons[ROITool.EDIT_MASK].hide()

        frame_widgets = (
            self._frame_btn_inc, self._frame_btn_exc,
            *self._frame_tool_buttons.values(),
            self._clear_frame_btn,
        )
        for widget in frame_widgets:
            widget.setEnabled(frame_active)
        self._copy_prev_btn.setEnabled(frame_active and self._preview_frame > 0)
        self._set_future_btn.setEnabled(
            frame_active and
            self._preview_frame < self._frame_slider.maximum())
        self._clear_future_btn.setEnabled(
            frame_active and self._can_clear_future_defaults())

    def _can_clear_future_defaults(self) -> bool:
        """Whether a future value is scheduled or currently being inherited."""
        if self._preview_frame >= self._frame_slider.maximum():
            return False
        if any(start > self._preview_frame for start in self._future_overrides):
            return True
        starts = [
            start for start in self._future_overrides
            if start <= self._preview_frame]
        if not starts:
            return False
        return not bool(self._future_overrides[max(starts)].get("reset", False))

    def _set_channel(self, chan: str, scope: Optional[str] = None) -> None:
        """Set the finished mask operation or switch frame drawing channels."""
        target_scope = scope or self._edit_scope
        if target_scope != self._edit_scope:
            self._activate_scope(target_scope)
        if self._edit_scope == "global":
            if self._layers and not self._editing_boundary():
                self._operation.setCurrentText(chan.capitalize())
            return
        self._pause_playback()
        self._flush_active_channel()
        self._channel = chan
        self._scope_channels["frame"] = chan
        self._load_active_channel()
        self._set_drawing_colors()
        self._canvas.set_tool(self._tool)
        self._sync_scope_controls()

    def _set_tool(self, tool: ROITool, scope: Optional[str] = None) -> None:
        """Select a drawing geometry and keep its button visibly active."""
        if (scope is not None and scope != self._edit_scope):
            self._activate_scope(scope or "global")
        if self._edit_scope == "global" and not self._layers and self._canvas._image_arr is not None:
            return
        if self._painting():
            if tool == ROITool.EDIT_MASK:
                return
        elif self._edit_scope == "global" and self._layers:
            self._editing_boundaries.add(_layer_uid(self._layers[self._active_layer]))
        self._tool = tool
        self._scope_tools[self._edit_scope] = tool
        self._canvas.set_tool(tool)
        self._sync_scope_controls()

    def _on_canvas_roi(self, mask) -> None:
        if self._updating or mask is None:
            return
        if self._edit_scope == "global" and self._layers and not self._layers[self._active_layer]["enabled"]:
            self._layers[self._active_layer]["enabled"] = True
            self._rebuild_stack()
        if self._painting():
            labels = self._stroke_labels()
            labels[labels == self._paint_class] = 0
            labels[mask] = self._paint_class
            self._store_strokes(labels)
            self._refresh()
            return
        if self._keyed():
            self._keyed()[str(self._preview_frame)] = base64.b64encode(np.packbits(mask)).decode()
            self._refresh()
            return
        target = self._target_mask(create=True)
        if target is not None and mask.shape == target.shape:
            # A deliberate new stroke takes precedence over opposite marks
            # within this layer. Leave untouched legacy overlaps unchanged.
            if self._edit_scope == "frame" or not self._layers[self._active_layer].get("config"):
                opposite = "exclude" if self._channel == "include" else "include"
                entry = self._frame_entry(True) if self._edit_scope == "frame" else self._layers[self._active_layer]
                other = entry.get(opposite)
                if other is not None:
                    other[mask & ~target] = False
            target[:] = mask
        self._refresh()

    def _load_frame_controls(self) -> None:
        inherited_starts = [
            start for start in self._future_overrides
            if start <= self._preview_frame]
        inherited_from = max(inherited_starts) if inherited_starts else None
        inherited_reset = bool(
            inherited_from is not None and
            self._future_overrides[inherited_from].get("reset", False))
        self._updating = True
        if self._stack.count():
            self._stack.item(0).setText(f"Frame {self._preview_frame} only")
        self._frame_override_lbl.setText(
            f"Edit frame {self._preview_frame}" +
            (f"    {'CLEARED' if inherited_reset else 'DEFAULT'} FROM "
             f"{inherited_from}"
             if inherited_from is not None else ""))
        self._updating = False
        self._sync_scope_controls()

    def _drop_empty_frame_entry(self) -> None:
        entry = self._frame_entry(False)
        if entry is None:
            return
        for channel in ("include", "exclude"):
            mask = entry.get(channel)
            if mask is not None and not np.asarray(mask, dtype=bool).any():
                entry.pop(channel, None)
        if not entry:
            self._frame_overrides.pop(self._preview_frame, None)

    def _clear_frame_override(self) -> None:
        self._pause_playback()
        self._frame_overrides.pop(self._preview_frame, None)
        if self._edit_scope == "frame":
            self._canvas.clear_roi()
        self._load_frame_controls()
        self._refresh()

    def _copy_previous_override(self) -> None:
        if self._preview_frame <= 0:
            return
        self._flush_active_channel()
        previous = self._effective_local_override(self._preview_frame - 1)
        if not previous:
            return
        self._frame_overrides[self._preview_frame] = self._clone_override(previous)
        self._load_frame_controls()
        if self._edit_scope == "frame":
            self._load_active_channel()
        self._refresh()

    def _set_current_as_future_default(self) -> None:
        """Store one compact inherited keyframe beginning at the next frame."""
        self._flush_active_channel()
        start = self._preview_frame + 1
        if start > self._frame_slider.maximum():
            return
        effective = self._effective_local_override(self._preview_frame)
        if not effective:
            return
        self._future_overrides[start] = self._clone_override(effective, future=True)
        self._load_frame_controls()
        self._refresh()

    def _clear_future_defaults(self) -> None:
        """Stop future inheritance without rewriting already-previewed frames."""
        current = self._preview_frame
        active_starts = [
            start for start in self._future_overrides if start <= current]
        had_active_default = bool(
            active_starts and not self._future_overrides[
                max(active_starts)].get("reset", False))

        # Past keyframes are history: they must continue to describe all frames
        # up to and including the displayed one. Only scheduled future changes
        # are removed.
        self._future_overrides = {
            start: entry for start, entry in self._future_overrides.items()
            if start <= current
        }
        next_frame = current + 1
        if (had_active_default and
                next_frame <= self._frame_slider.maximum()):
            # A reset keyframe terminates the last inherited default while
            # preserving its effect on every preceding frame.
            self._future_overrides[next_frame] = {"reset": True}
        self._load_frame_controls()
        self._refresh()

    def _step_frame(self, delta: int) -> None:
        self._pause_playback()
        self._frame_slider.setValue(int(np.clip(
            self._preview_frame + int(delta),
            self._frame_slider.minimum(), self._frame_slider.maximum())))

    def _playback_interval_ms(self) -> float:
        fps = max(0.1, float(getattr(self._wizard.analysis, "fps", 10.0)))
        return float(np.clip(1000.0 / fps, 35, 400))

    def _pause_playback(self):
        self._play_timer.stop()
        self._play_btn.setIcon(self._media_icons[QStyle.StandardPixmap.SP_MediaPlay])
        self._play_btn.setAccessibleName("Play")

    def _toggle_playback(self) -> None:
        if self._play_timer.isActive():
            self._pause_playback()
            return
        if self._frame_slider.maximum() == self._frame_slider.minimum():
            return
        if self._frame_slider.value() >= self._frame_slider.maximum():
            self._frame_slider.setValue(self._frame_slider.minimum())
        self._play_timer.start(int(self._playback_interval_ms()))
        self._play_btn.setIcon(self._media_icons[QStyle.StandardPixmap.SP_MediaPause])
        self._play_btn.setAccessibleName("Pause")

    def _play_next_frame(self) -> None:
        if self._preview_frame >= self._frame_slider.maximum():
            self._pause_playback()
            return
        if self._layer_job is not None:
            self._play_timer.start(15)
            return
        started = time.perf_counter()
        self._frame_slider.setValue(self._preview_frame + 1)
        if self._preview_frame == self._frame_slider.maximum():
            self._pause_playback()
            return
        # Deduct the render from the next delay, so a slow frame costs time
        # rather than accumulating a backlog behind it.
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._play_timer.start(
            int(max(1.0, self._playback_interval_ms() - elapsed_ms)))

    # --------------------------------------------------------------- preview
    def _commit_to_analysis(self) -> None:
        a = self._wizard.analysis
        if getattr(self, "_engine", None) is None:
            return
        old_selection = getattr(a, "dynamic_selection", {})
        a.dynamic_selection = dict(old_selection)
        if self._interpolate.isChecked():
            a.dynamic_selection["interpolate"] = True
        else:
            a.dynamic_selection.pop("interpolate", None)
        old_inc = a.dynamic_include_mask
        old_exc = a.dynamic_exclude_mask
        old_frame_overrides = getattr(a, "dynamic_frame_overrides", {})
        old_future_overrides = getattr(a, "dynamic_future_overrides", {})
        # Global exclusions also apply to displaced destinations outside the source ROI.
        from strainx.core.roi_timeline import compose_layers
        old_layers = getattr(a, "fixed_layers", [])
        def same_layers():
            return len(old_layers) == len(self._layers) and all(
                x["name"] == y["name"] and x["enabled"] == y["enabled"]
                and x.get("config") == y.get("config")
                and all(np.array_equal(x[k], y[k]) for k in ("include", "exclude"))
                for x, y in zip(old_layers, self._layers))
        layer_change = not same_layers()
        if layer_change:
            a.fixed_layers = deepcopy(self._layers)
            a.dynamic_include_mask, a.dynamic_exclude_mask = compose_layers(self._layers)

        def stored_overrides(entries, *, future=False):
            stored = {}
            for index, entry in entries.items():
                cleaned = self._clone_override(entry, future=future)
                if not future and "threshold" in cleaned:
                    cleaned["threshold"] = float(np.clip(cleaned["threshold"], 0.0, 1.0))
                for channel in ("include", "exclude"):
                    if channel in cleaned and not cleaned[channel].any():
                        del cleaned[channel]
                if cleaned:
                    stored[int(index)] = cleaned
            return stored

        a.dynamic_frame_overrides = stored_overrides(self._frame_overrides)
        a.dynamic_future_overrides = stored_overrides(self._future_overrides, future=True)

        def overrides_equal(left, right) -> bool:
            if left.keys() != right.keys():
                return False
            for frame_index in left:
                a_entry, b_entry = left[frame_index], right[frame_index]
                if bool(a_entry.get("reset", False)) != bool(
                        b_entry.get("reset", False)):
                    return False
                if a_entry.get("threshold") != b_entry.get("threshold"):
                    return False
                if (("replace" in a_entry) != ("replace" in b_entry) or
                        bool(a_entry.get("replace", False)) != bool(
                            b_entry.get("replace", False))):
                    return False
                if any(not np.array_equal(a_entry.get(ch), b_entry.get(ch))
                       for ch in ("include", "exclude")):
                    return False
            return True

        changed = (not np.array_equal(old_inc, a.dynamic_include_mask)
                   or not np.array_equal(old_exc, a.dynamic_exclude_mask)
                   or not overrides_equal(old_frame_overrides, a.dynamic_frame_overrides)
                   or not overrides_equal(old_future_overrides, a.dynamic_future_overrides))
        if (changed or layer_change) and not self._restoring:
            self._undo_stack.append(self._snapshot(old_inc, old_exc, old_frame_overrides,
                                                   old_future_overrides, old_layers))
            del self._undo_stack[:-12]
            self._redo_stack.clear()
            self._redo_btn.setEnabled(False)
            self._undo_btn.setEnabled(True)
        if changed or layer_change or old_selection != a.dynamic_selection:
            a.approved_masks = None
            a.results.clear()

    def _snapshot(self, inc, exc, frames, future, layers):
        def pack(value):
            if isinstance(value, np.ndarray) and value.dtype == bool:
                return np.packbits(value)
            if isinstance(value, np.ndarray):
                return value.copy()
            if isinstance(value, dict):
                return {key: pack(v) for key, v in value.items()}
            if isinstance(value, list):
                return [pack(v) for v in value]
            return deepcopy(value)
        return (
            self._preview_frame,
            pack(inc),
            pack(exc),
            pack(frames),
            pack(future),
            [pack(x) for x in layers],
        )

    def _undo(self, redo=False):
        source, target = self._undo_stack, self._redo_stack
        if redo:
            source, target = target, source
        if not source or self._canvas._image_arr is None:
            return
        self._pause_playback()
        a = self._wizard.analysis
        target.append(self._snapshot(a.dynamic_include_mask, a.dynamic_exclude_mask,
                                     a.dynamic_frame_overrides, a.dynamic_future_overrides, a.fixed_layers))
        shape = self._canvas._image_arr.shape
        expected_bits = int(np.prod(shape))

        def restore(value):
            if isinstance(value, np.ndarray) and value.dtype == np.uint8:
                return np.unpackbits(value, count=expected_bits).reshape(shape).view(bool).copy()
            if isinstance(value, np.ndarray):
                return value.copy()
            if isinstance(value, dict):
                return {key: restore(v) for key, v in value.items()}
            if isinstance(value, list):
                return [restore(v) for v in value]
            return deepcopy(value)

        index, _inc, _exc, frames, future, layers = source.pop()
        self._restoring = True
        try:
            editing = self._editing_boundary()
            self._editing_boundaries.clear()
            self._layers = [restore(x) for x in layers]
            self._frame_overrides = restore(frames)
            self._future_overrides = restore(future)
            last_frame = self._frame_slider.maximum()
            index = int(min(max(0, index), last_frame))
            self._preview_frame = index
            self._frame_slider.blockSignals(True)
            self._frame_slider.setValue(index)
            self._frame_slider.blockSignals(False)
            self._frame_lbl.setText(f"Frame {index} / {last_frame}")
            image = a.frame_image(index)
            if image is None:
                image = a.strain_reference_image()
            if image is not None:
                self._canvas.set_image(image, keep_view=True)
            clamped = min(max(self._active_layer, 0), len(self._layers) - 1) if self._layers else -1
            if editing and clamped >= 0:
                self._editing_boundaries.add(_layer_uid(self._layers[clamped]))
            self._show_layer(clamped)
            self._rebuild_stack()
            self._load_frame_controls()
            self._load_active_channel()
            self._refresh()
        finally:
            self._restoring = False
            self._undo_btn.setEnabled(bool(self._undo_stack))
            self._redo_btn.setEnabled(bool(self._redo_stack))

    def _refresh(self) -> None:
        self._refresh_timer.stop()
        self._sync_key_controls()
        if self._stack.count():
            self._stack.blockSignals(True)
            for i, layer in enumerate(self._layers):
                cfg = layer.get("config", {})
                self._stack.item(len(self._layers)-i).setText(layer["name"]+"  ("+cfg.get("method","Manual")+")")
            self._stack.blockSignals(False)
        self._commit_to_analysis()
        self._render_preview()

    def _discard_layers(self):
        self._job_gen += 1
        self._layer_timer.stop()
        if self._layer_job is not None:
            self._layer_job.cancel()
            self._layer_job = None

    def _finish_layers(self):
        if self._layer_job is None or not self._layer_job.done():
            return
        self._layer_timer.stop()
        future, job_gen = self._layer_job, self._layer_job_gen
        self._layer_job = None
        if job_gen != self._job_gen or getattr(self, "_engine", None) is None:
            return
        try:
            self._display_layers(*future.result())
        except Exception as exc:
            self._preview_error(exc)

    def _show_outside_roi(self):
        static = self._wizard.analysis.roi_mask
        if static is not None:
            self._canvas.set_result_overlay_indexed(~static, [QColor(0, 0, 0, 0), OUTSIDE_ROI_COLOR])

    def _preview_error(self, exc):
        self._decision_overlay = None
        self._canvas.clear_result_overlay()
        self._show_outside_roi()
        self._stats.setStyleSheet(WARNING_STYLE)
        self._stats.setText(str(exc))

    def _render_preview(self) -> None:
        self._discard_layers()
        a = self._wizard.analysis
        image = self._canvas._image_arr
        if image is None or getattr(self, "_engine", None) is None:
            return
        solo = self._view.currentIndex() == 1
        layers = [] if solo and self._edit_scope == "frame" else deepcopy(a.fixed_layers)
        selected = self._active_layer if solo else None
        args = (layers, image.copy(), self._preview_frame, a, selected, False)
        if image.size >= 65536 and any(layer.get("config") for layer in layers):
            self._layer_job_gen = self._job_gen
            self._layer_job = self._executor.submit(self._engine.compose, *args)
            self._layer_timer.start()
        else:
            try:
                self._display_layers(*self._engine.compose(*args))
            except Exception as exc:
                self._preview_error(exc)

    def _display_layers(self, m, inc, exc):
        a = self._wizard.analysis
        index = self._preview_frame
        apply_frame = not self._view.currentIndex() or self._edit_scope == "frame"
        if apply_frame and hasattr(a, "apply_dynamic_frame_override"):
            m = a.apply_dynamic_frame_override(m, index)
        static = a.roi_mask

        # This is a categorical mask, so a byte of palette indices is enough.
        # Building a four-channel RGBA frame made every slider tick allocate and
        # copy four times more data than necessary.
        overlay = np.zeros(m.shape, np.uint8)
        overlay[m] = 2
        if exc is not None:
            overlay[exc] = 3
        if inc is not None:
            overlay[inc] = 4
        frame_entry = self._effective_local_override(index) if apply_frame else {}
        if frame_entry.get("replace"):
            overlay.fill(0)
        frame_exc = frame_entry.get("exclude")
        frame_inc = frame_entry.get("include")
        if frame_exc is not None:
            overlay[np.asarray(frame_exc, dtype=bool)] = 5
        if frame_inc is not None:
            overlay[np.asarray(frame_inc, dtype=bool)] = 6
        if static is not None:
            overlay[~static] = 1
        painting = self._painting()
        if painting:
            # The canvas draws the active class. Show the others beneath it.
            labels = self._stroke_labels()
            others = (labels > 0) & (labels != self._paint_class)
            overlay[others] = 6 + labels[others]
            self._paint_hint.setText(self._paint_status())
        self._decision_overlay = overlay
        self._canvas.set_result_overlay_indexed(overlay, [
            QColor(0, 0, 0, 0),
            OUTSIDE_ROI_COLOR,
            QColor(*_C_INCLUDE, 70),
            QColor(*_C_EXCLUDE, 90),
            QColor(*_C_INCLUDE, 130),
            QColor(*_C_EXCLUDE, 110),
            QColor(*_C_INCLUDE, 130),
            *(QColor(*rgb, 190) for _, rgb in _PAINT.values()),
        ])
        denom = np.count_nonzero(static) if static is not None else m.size
        kept = np.count_nonzero(m & static if static is not None else m)
        pct = 100.0 * kept / max(1, denom)
        self._stats.setStyleSheet(f"color:{C_TEXT2}; font-size:11px; background:transparent;")
        self._stats.setText(f"ROI coverage   {pct:.1f}%")
        if not self._layers and self._edit_scope == "global":
            self._stats.setText(f"ROI coverage   {pct:.1f}%")
        elif not kept and not painting and not any(layer["include"].any() or layer["exclude"].any()
                                for layer in self._layers):
            self._stats.setText("Draw a mask or copy the analysis ROI.")
        if self._layers and self._view.currentIndex() and self._edit_scope == "global":
            cfg = self._layers[self._active_layer].get("config", {})
            if cfg.get("method") == "Motion" and not kept:
                self._stats.setText("No motion detected. Try a lower brightness change threshold, such as 2%.")

    def _on_continue(self) -> None:
        if self._wizard.analysis.roi_mask is None:
            self._stats.setText("Return to ROI and draw the analysis region.")
            return
        if self._canvas._poly_pts and not self._canvas.finish_active_shape():
            self._stats.setText("Finish the active shape or press Escape to cancel it.")
            return
        self._refresh_timer.stop()
        self._pause_playback()
        self._flush_active_channel()
        self._commit_to_analysis()
        a = self._wizard.analysis
        for layer in self._layers:
            cfg = layer.get("config", {})
            if layer["enabled"] and cfg.get("method") == "Colour" and "lab" not in cfg:
                self._stats.setStyleSheet(WARNING_STYLE)
                self._stats.setText(f"Sample a colour for {layer['name']} before review.")
                return
            if layer["enabled"] and cfg.get("method") == "Paint":
                if a.roi_mask is None:
                    self._stats.setStyleSheet(WARNING_STYLE)
                    self._stats.setText("Define a static ROI before reviewing Paint masks.")
                    return
                from strainx.core.roi_paint import ready
                if not ready(cfg.get("strokes", {}), a.roi_mask.shape):
                    self._stats.setStyleSheet(WARNING_STYLE)
                    self._stats.setText(f"Paint Material and Air strokes for {layer['name']} before review.")
                    return
                if self._tracking.currentData() == "Legacy":
                    # No review builds the masks first, so report a problem here.
                    try:
                        a.reference_analysis_mask()
                    except ValueError as exc:
                        self._stats.setStyleSheet(WARNING_STYLE)
                        self._stats.setText(str(exc))
                        return
        mode = self._tracking.currentData()
        masks = getattr(a, "approved_masks", None)
        support = masks.support if masks is not None else a.params.minimum_support
        if mode != "Legacy" and a.params.dynamic_roi != "None":
            from .roi_review import Review, build_masks
            try:
                if masks is None or masks.mode != mode:
                    masks = build_masks(self, a, mode, support)
                if masks is None:
                    return
                review = Review(self, a, masks, self._preview_frame)
                accepted = review.exec()
                review.timer.stop()
                index = review.slider.value()
                review.deleteLater()
                if not accepted:
                    self._frame_slider.setValue(index)
                    self._stack.setCurrentRow(0)
                    self._refresh()
                    return
            except Exception as exc:
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.warning(self, "Mask review failed", str(exc))
                return
        else:
            masks = None
        if masks is not getattr(a, "approved_masks", None):
            a.results.clear()
        a.approved_masks = masks
        try:
            self._wizard.analysis.save_settings()
        except Exception:
            pass
        self._wizard.go_params()

    def reset_page(self) -> None:
        self._resume_layers = self._resume_roi = None
        self._redo_btn.setEnabled(False)
        self._discard_layers()
        self._engine = None
        self._layers = []
        self._active_layer = -1
        self._editing_boundaries.clear()
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._undo_btn.setEnabled(False)
        self._shape_brush = None
        self._refresh_timer.stop()
        self._decision_overlay = None
        self._canvas.picking_pixel = False
        self._include = None
        self._exclude = None
        self._frame_overrides = {}
        self._future_overrides = {}
        self._pause_playback()
        self._stack.blockSignals(True)
        self._stack.clear()
        self._stack.blockSignals(False)
        self._update_stack_height()
        self._stats.setStyleSheet(f"color:{C_TEXT2}; font-size:11px; background:transparent;")
        self._stats.setText("")
        self._paint_hint.setText("")
        self._frame_slider.blockSignals(True)
        self._frame_slider.setRange(0, 0)
        self._frame_slider.setValue(0)
        self._frame_slider.blockSignals(False)
        self._frame_lbl.setText("Frame 0 / 0")
        self._canvas.clear_roi(record_undo=False)
        self._canvas.clear_result_overlay()

    def shutdown(self) -> None:
        self._discard_layers()
        self._executor.shutdown(wait=False, cancel_futures=True)
