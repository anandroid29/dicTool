"""Preview frame texture masks and edit global, inherited and exact-frame overrides."""
from __future__ import annotations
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
    QListWidget, QListWidgetItem, QInputDialog, QWidget, QVBoxLayout, QGridLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QScrollArea, QSlider, QCheckBox, QFrame, QSizePolicy, QButtonGroup, QSpinBox, QToolButton, QStyle,
)

from strainx.ui.components import FooterButton
from strainx.ui.image_canvas import ImageCanvas, ROITool, OUTSIDE_ROI_COLOR

from strainx.ui.theme import C_ACCENT, C_BORDER, C_CARD, C_SURFACE, C_TEXT, C_TEXT2, C_TEXT3


if TYPE_CHECKING:
    from strainx.ui.wizard import Wizard

_C_INCLUDE = (16, 185, 129)    # green
_C_EXCLUDE = (239, 68, 68)     # red

_PANEL_W = 400

_CHOICE_STYLE = f"""
QPushButton {{
    background: {C_CARD}; color: {C_TEXT2}; border: 1px solid {C_BORDER};
    border-radius:3px; padding: 0 3px; font-size: 12px;
}}
QPushButton:hover {{ border-color: {C_ACCENT}; color: {C_TEXT}; }}
QPushButton:checked {{
    background: {C_ACCENT}; color: #ffffff; border-color: {C_ACCENT};
    font-weight: 700;
}}
"""


def _section(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color:{C_TEXT3}; font-size:9px; font-weight:700; letter-spacing:0.8px;")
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
        top.setFixedHeight(52)
        top.setStyleSheet(
            f"QWidget#dynamicRoiTopBar{{background:{C_SURFACE};"
            f"border-bottom:1px solid {C_BORDER};}}")
        top_lay = QHBoxLayout(top)
        top_lay.setContentsMargins(20, 0, 20, 0)
        back = QPushButton("← Back")
        back.setFixedWidth(90)
        back.clicked.connect(self._wizard.go_roi)
        top_lay.addWidget(back)
        title = QLabel("Step 3  ·  Dynamic ROI")
        title.setStyleSheet(f"color:{C_TEXT}; font-size:13px; font-weight:600;")
        top_lay.addWidget(title)
        top_lay.addStretch()
        self._reset_view_btn = QPushButton("Reset zoom")
        self._reset_view_btn.setFixedHeight(30)
        self._reset_view_btn.setToolTip("Fit the reference image back into the viewport.")
        self._reset_view_btn.clicked.connect(self._canvas_fit_image)
        top_lay.addWidget(self._reset_view_btn)
        root.addWidget(top)

        # Frame-specific controls stay above the image, like a video editor's
        # active-clip toolbar. They always operate on exactly the displayed frame.
        self._frame_bar = frame_bar = QWidget()
        frame_bar.setObjectName("dynamicRoiFrameBar")
        frame_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        frame_bar.setStyleSheet(
            f"QWidget#dynamicRoiFrameBar{{background:{C_CARD};"
            f"border-bottom:1px solid {C_BORDER};}}")
        frame_rows = QVBoxLayout(frame_bar)
        frame_rows.setContentsMargins(14, 5, 14, 5)
        frame_rows.setSpacing(3)
        fbar = QHBoxLayout()
        fbar.setSpacing(7)
        frame_rows.addWidget(_section("EDIT THIS FRAME"))
        frame_rows.addLayout(fbar)
        frame_tools = QGridLayout()
        frame_rows.addLayout(frame_tools)
        details = QPushButton("More frame options")
        details.setCheckable(True)
        advanced_frame = QWidget()
        details.toggled.connect(advanced_frame.setVisible)
        advanced_frame.hide()
        advanced_layout = QVBoxLayout(advanced_frame)
        advanced_layout.setContentsMargins(0,0,0,0)
        defaults = QVBoxLayout()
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
            fbar, channels, lambda channel: self._set_channel(channel, "frame"))
        self._frame_btn_inc, self._frame_btn_exc = buttons.values()
        self._frame_tool_group, self._frame_tool_buttons = self._choice_buttons(
            frame_tools, tools, lambda tool: self._set_tool(tool, "frame"))
        self._frame_tool_buttons[ROITool.RECTANGLE].setChecked(True)

        frame_rows.addWidget(details)
        frame_rows.addWidget(advanced_frame)
        self._copy_prev_btn = QPushButton("Copy prev")
        self._copy_prev_btn.setFixedHeight(30)
        self._copy_prev_btn.clicked.connect(self._copy_previous_override)
        defaults.addWidget(self._copy_prev_btn)
        self._set_future_btn = QPushButton("Set → future")
        self._set_future_btn.setFixedHeight(30)
        self._set_future_btn.setToolTip(
            "Apply this frame's override as the default from the next frame\n"
            "onward. Exact-frame edits still take priority.")
        self._set_future_btn.clicked.connect(self._set_current_as_future_default)
        defaults.addWidget(self._set_future_btn)
        self._clear_future_btn = QPushButton("Clear future")
        self._clear_future_btn.setFixedHeight(30)
        self._clear_future_btn.setToolTip(
            "Keep defaults through this frame, then stop inheriting from the\n"
            "next frame onward. Exact-frame edits remain.")
        self._clear_future_btn.clicked.connect(self._clear_future_defaults)
        defaults.addWidget(self._clear_future_btn)
        self._clear_frame_btn = QPushButton("Clear frame")
        self._clear_frame_btn.setFixedHeight(30)
        self._clear_frame_btn.clicked.connect(self._clear_frame_override)
        frame_rows.insertWidget(3, self._clear_frame_btn)

        # Include/exclude overrides are drawn the same way the ROI is, so an
        # accidental region needs the same way back.
        self._undo_btn = QPushButton("↶ Undo")
        self._undo_btn.setFixedHeight(30)
        self._undo_btn.setEnabled(False)
        self._undo_btn.setToolTip("Undo the last drawn override region  (Ctrl+Z)")
        top_lay.addWidget(self._undo_btn)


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
        body_lay.addWidget(self._canvas, 1)

        self._undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        self._undo_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._undo_shortcut.activated.connect(self._undo)

        right = QWidget()
        right.setObjectName("dynamicRoiSidePanel")
        right.setMinimumWidth(_PANEL_W - 24)
        right.setStyleSheet(
            f"QWidget#dynamicRoiSidePanel{{background:{C_SURFACE};"
            f"border-left:1px solid {C_BORDER};}}")
        lay = QVBoxLayout(right)
        lay.setContentsMargins(22, 24, 22, 24)
        lay.setSpacing(10)
        self._view = QComboBox()
        self._view.addItems(["Combined", "Selected mask"])
        self._view.currentIndexChanged.connect(lambda: self._render_preview() if self._layers else None)
        view_row = QHBoxLayout()
        view_row.addWidget(self._view, 1)
        self._remove_area = QPushButton("Remove area")
        self._remove_area.setToolTip("Paint or draw exclusions on all frames. Select the frame row for a single-frame cut.")
        self._remove_area.clicked.connect(self._start_cut)
        view_row.addWidget(self._remove_area)
        lay.addLayout(view_row)
        lay.addWidget(_section("LAYERS   ·   APPLIED BOTTOM TO TOP"))
        self._stack = QListWidget()
        self._stack.setStyleSheet(f"QListWidget {{background:{C_CARD};color:{C_TEXT};border:1px solid {C_BORDER};}}"
                                  "QListWidget::item {padding: 6px;} QListWidget::item:selected {background:#256493;color:white;}")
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
                btn.setArrowType(Qt.ArrowType.UpArrow if up else Qt.ArrowType.DownArrow)
                btn.setAccessibleName(title)
                btn.setToolTip(title + (" · apply later" if up else " · apply earlier"))
                btn.setFixedSize(32, 32)
                btn.setStyleSheet(
                    f"QToolButton {{padding:0; color:{C_TEXT}; background:{C_CARD}; "
                    f"border:1px solid {C_BORDER}; border-radius:3px;}}"
                    f"QToolButton:hover {{border-color:{C_ACCENT};}}"
                    f"QToolButton:disabled {{color:{C_TEXT3};}}")
            else:
                btn = QPushButton(title)
                btn.setStyleSheet("padding: 0 4px; font-size:12px;")
                btn.setFixedHeight(32)
            btn.clicked.connect(action)
            buttons.addWidget(btn)
        self._layer_buttons = buttons
        lay.addWidget(frame_bar)
        self._canvas.pixel_picked.connect(self._pick_pixel)
        self._global_title = _section("MASK PROPERTIES")
        lay.addWidget(self._global_title)
        self._properties = QWidget()
        form = QVBoxLayout(self._properties)
        form.setContentsMargins(0,0,0,0)
        self._method = QComboBox()
        self._method.addItems(["Manual", "Contrast", "Hybrid", "Edge Detection", "Intensity", "Colour", "Motion", "GrabCut"])
        self._operation = QComboBox()
        self._operation.addItems(["Include", "Exclude", "Intersect"])
        row = QHBoxLayout()
        row.addWidget(self._method)
        row.addWidget(self._operation)
        form.addLayout(row)
        self._level = QSlider(Qt.Orientation.Horizontal)
        self._level.setRange(0, 100)
        self._level_label = QLabel()
        self._automatic = QCheckBox("Auto")
        self._upper = QSpinBox()
        self._upper.setRange(0, 100)
        self._upper.setPrefix("Upper %  ")
        self._pick_layer = QPushButton("Sample colour")
        self._pick_layer.setCheckable(True)
        self._pick_layer.toggled.connect(lambda checked: setattr(self._canvas, "picking_pixel", checked))
        row = QHBoxLayout()
        for widget in (self._level_label, self._level, self._automatic):
            row.addWidget(widget)
        form.addLayout(row)
        form.addWidget(self._upper)
        form.addWidget(self._pick_layer)
        row = QHBoxLayout()
        for text, action in [("Full ROI", self._whole), ("Duplicate", self._duplicate)]:
            button = QPushButton(text)
            button.clicked.connect(action)
            row.addWidget(button)
        form.addLayout(row)
        self._mask_options = details = QPushButton("Mask options")
        details.setCheckable(True)
        form.addWidget(details)
        self._mask_extra = extra = QWidget()
        extra.hide()
        details.toggled.connect(extra.setVisible)
        opts = QVBoxLayout(extra)
        opts.setContentsMargins(0,0,0,0)
        self._options = {}
        for key, title in [("invert","Invert inside drawing"), ("fill","Fill holes"),
                           ("hysteresis","Stabilise threshold during review"),
                           ("track","Follow motion in sequence review")]:
            box = QCheckBox(title)
            if key == "track":
                box.setToolTip("Use optical flow to move the drawing between frames before detection. Check the result in sequence review.")
            opts.addWidget(box)
            self._options[key] = box
            box.toggled.connect(self._save_controls)
        for key, title in [("minimum","Minimum area (px²)  "), ("closing","Closing radius  "), ("weight","Hybrid edge weight %  ")]:
            spin = QSpinBox()
            spin.setRange(0, {"closing":50,"weight":100}.get(key, 10000000))
            spin.setPrefix(title)
            spin.valueChanged.connect(self._save_controls)
            opts.addWidget(spin)
            self._options[key] = spin
        self._options["closing"].setToolTip("Bridge small gaps by expanding and shrinking the mask. Radius in pixels. Zero disables closing.")
        self._use_keys = QCheckBox("Use shape keys")
        self._use_keys.setToolTip("Interpolate drawings between saved frames. Works with or without motion tracking.")
        self._use_keys.toggled.connect(self._save_controls)
        opts.addWidget(self._use_keys)
        self._key_btn = QPushButton("Save shape at this frame")
        self._key_btn.setToolTip("Save the drawing at this frame. Intermediate frames blend the shapes between saved frames.")
        self._key_btn.clicked.connect(self._key_shape)
        self._clear_key_btn = clear_keys = QPushButton("Clear shape keys")
        clear_keys.setToolTip("Remove all saved shapes for this mask and restore its original drawing.")
        clear_keys.clicked.connect(self._clear_keys)
        opts.addWidget(clear_keys)
        opts.addWidget(self._key_btn)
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
        self._global_mode_btn.setFixedHeight(30)
        self._global_mode_btn.setToolTip(
            "Switch the canvas and toolbar to overrides applied to every frame.")
        self._global_mode_btn.clicked.connect(
            lambda: self._activate_scope("global"))
        self._global_mode_btn.hide()
        self._global_hint = ov_hint = QLabel("Include material or exclude tools. Higher layers win where shapes overlap.")
        ov_hint.setWordWrap(True)
        ov_hint.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        lay.addWidget(ov_hint)

        crow = QHBoxLayout()
        self._channel_group, buttons = self._choice_buttons(
            crow, channels, lambda channel: self._set_channel(channel, "global"))
        self._btn_inc, self._btn_exc = buttons.values()
        self._btn_exc.setText("Exclude")
        self._btn_inc.setChecked(True)
        lay.addLayout(crow)

        trow2 = QGridLayout()
        self._tool_group, self._tool_buttons = self._choice_buttons(
            trow2, tools, lambda tool: self._set_tool(tool, "global"), height=28)
        self._tool_buttons[ROITool.RECTANGLE].setChecked(True)
        lay.addLayout(trow2)

        crow2 = QHBoxLayout()
        self._clear_channel_btn = QPushButton("Clear selected")
        self._clear_channel_btn.setFixedHeight(28)
        self._clear_channel_btn.clicked.connect(self._clear_channel)
        crow2.addWidget(self._clear_channel_btn)
        self._clear_all_btn = QPushButton("Clear both")
        self._clear_all_btn.setFixedHeight(28)
        self._clear_all_btn.clicked.connect(self._clear_all)
        crow2.addWidget(self._clear_all_btn)
        lay.addLayout(crow2)

        lay.addWidget(self._sep())
        self._stats = QLabel("")
        self._stats.setWordWrap(True)
        self._stats.setStyleSheet(f"color:{C_TEXT2}; font-size:11px;")
        lay.addWidget(self._stats)

        settings = QPushButton("Sequence settings")
        settings.setCheckable(True)
        lay.addWidget(settings)
        extra = QWidget()
        extra.hide()
        settings.toggled.connect(extra.setVisible)
        lay.addWidget(extra)
        lay.addStretch()
        lay = QVBoxLayout(extra)
        lay.setContentsMargins(0, 0, 0, 0)
        self._interpolate = QCheckBox("Interpolate frame drawings")
        self._interpolate.toggled.connect(lambda: self._refresh_timer.start() if not self._updating else None)
        lay.addWidget(self._interpolate)
        self._tracking = QComboBox()
        self._tracking.addItem("Independent masks", "Independent")
        self._tracking.addItem("Smart · optical flow", "Smart")
        self._tracking.addItem("Live centre checks", "Legacy")
        lay.addWidget(self._tracking)
        self._boundary = QComboBox()
        for label, fraction in [("Truncated · 30% minimum", .30),
                                ("Truncated · 50% minimum", .50),
                                ("Strict · full subset", 1.)]:
            self._boundary.addItem(label, fraction)
        lay.addWidget(self._boundary)
        cont = FooterButton("Review sequence  →")
        note = QLabel()
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch()

        def describe():
            legacy = self._tracking.currentData() == "Legacy"
            self._boundary.setVisible(not legacy)
            cont.setText("Continue  →" if legacy else "Review sequence  →")
            note.setText("Live centre checks. CUDA available if installed." if legacy else
                         "Check both frames on CPU. Review masks before analysis.")
            self._options["track"].setVisible(self._tracking.currentData() != "Smart")
        self._tracking.currentIndexChanged.connect(describe)
        describe()
        cont.clicked.connect(self._on_continue)
        top_lay.addWidget(cont)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(_PANEL_W)
        scroll.setWidget(right)
        body_lay.addWidget(scroll)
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
        transport_lay.setSpacing(9)
        def media_button(name, icon):
            button = QPushButton()
            button.setAccessibleName(name)
            button.setStyleSheet("padding: 0px;")
            button.setIconSize(QSize(18, 18))
            button.setIcon(self.style().standardIcon(icon))
            button.setFixedSize(42, 32)
            transport_lay.addWidget(button)
            return button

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

    def _whole(self):
        roi = self._wizard.analysis.roi_mask
        if roi is None:
            self._stats.setText("Choose a static ROI in Step 2 first.")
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
        layer = deepcopy(self._layers[self._active_layer])
        layer["name"] += " copy"
        if layer.get("config"):
            layer["config"]["id"] = uuid.uuid4().hex
        self._layers.insert(self._active_layer+1, layer)
        self._show_layer(self._active_layer+1)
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

    def _context_controls(self):
        method = self._method.currentText()
        manual = method == "Manual"
        self._mask_options.setVisible(not manual)
        self._mask_extra.setVisible(not manual and self._mask_options.isChecked())
        self._sync_key_controls()
        auto = method in ("Contrast","Hybrid","Edge Detection")
        self._options["weight"].setVisible(method == "Hybrid")
        self._options["hysteresis"].setVisible(auto)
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
        self._level.setVisible(method!="Manual")
        self._level_label.setVisible(method!="Manual")
        prefix = {"Colour":"ΔE ", "Motion":"Change ", "GrabCut":"Inset ", "Intensity":"Lower "}.get(method,"")
        auto_selected = auto and self._automatic.isChecked()
        self._level_label.setText("Otsu" if auto_selected else prefix+str(self._level.value())+("" if method=="Colour" else "%"))
        self._upper.setVisible(method=="Intensity")
        self._pick_layer.setVisible(method=="Colour")
        if method != "Colour":
            self._pick_layer.setChecked(False)

    def _sync_key_controls(self):
        if not self._layers:
            return
        cfg = self._layers[self._active_layer].get("config", {})
        count = len(cfg.get("keys", {}))
        enabled = self._use_keys.isChecked() and self._method.currentText() != "Manual"
        self._key_btn.setVisible(enabled)
        self._clear_key_btn.setVisible(enabled)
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
        self._context_controls()
        self._sync_scope_controls()
        self._operation.show()
        self._btn_inc.hide()
        self._btn_exc.hide()
        if not self._refresh_timer.isActive():
            self._set_drawing_colors()
        self._refresh_timer.start()

    def _rebuild_stack(self):
        self._stack.blockSignals(True)
        self._stack.clear()
        self._stack.addItem(f"Frame {self._preview_frame} only")
        for layer in reversed(self._layers):
            item = QListWidgetItem(layer["name"])
            item.setCheckState(Qt.CheckState.Checked if layer["enabled"] else Qt.CheckState.Unchecked)
            self._stack.addItem(item)
        self._stack.setFixedHeight(min(6, self._stack.count()) * self._stack.sizeHintForRow(0) + 6)
        self._stack.blockSignals(False)
        self._sync_stack()

    def _sync_stack(self):
        fixed = self._edit_scope == "global" and bool(self._layers)
        self._view.setEnabled(fixed or self._edit_scope == "frame")
        self._properties.setVisible(fixed)
        self._stack.blockSignals(True)
        row = len(self._layers)-self._active_layer if fixed else 0
        self._stack.setCurrentRow(row if fixed or self._edit_scope == "frame" else -1)
        self._stack.blockSignals(False)
        for i in range(1, 5):
            self._layer_buttons.itemAt(i).widget().setVisible(fixed)
        self._layer_buttons.itemAt(2).widget().setEnabled(self._active_layer+1 < len(self._layers))
        self._layer_buttons.itemAt(3).widget().setEnabled(self._active_layer > 0)
        self._layer_buttons.itemAt(4).widget().setEnabled(bool(self._layers))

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
        if self._edit_scope == "global" and self._layers and self._layers[self._active_layer].get("config"):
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
        self._choose_existing("global", layer)
        self._channel = self._scope_channels["global"]
        self._tool = self._scope_tools["global"]
        self._load_controls()
        self._load_active_channel()
        self._set_drawing_colors()
        self._canvas.set_tool(self._tool)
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
            self._layers[i]["enabled"] = item.checkState() == Qt.CheckState.Checked
            self._load_active_channel()
            self._refresh()

    def _start_cut(self):
        """Cut through lower masks without destroying the underlying drawings."""
        self._flush_active_channel()
        self._pause_playback()
        self._pick_layer.setChecked(False)
        if self._edit_scope == "frame":
            self._set_channel("exclude", "frame")
        else:
            layer = self._layers[-1] if self._layers else None
            if (layer is None or layer["name"] != "Manual cuts" or layer.get("config")
                    or not layer["enabled"] or layer["include"].any()):
                self._append_mask("Manual cuts")
            self._scope_channels["global"] = "exclude"
            self._show_layer(len(self._layers)-1)
            self._rebuild_stack()
        self._set_tool(ROITool.BRUSH)
        self._view.setCurrentIndex(0)
        self._refresh()

    def _append_mask(self, name):
        shape = self._canvas._image_arr.shape
        self._layers.append(dict(name=name, enabled=True,
                                 include=np.zeros(shape, bool), exclude=np.zeros(shape, bool)))

    def _add_layer(self):
        if self._canvas._image_arr is None:
            return
        name, ok = QInputDialog.getText(self, "New mask", "Mask name", text=f"Dynamic mask {len(self._layers)+1}")
        if ok and name.strip():
            self._flush_active_channel()
            self._append_mask(name.strip())
            self._show_layer(len(self._layers)-1)
            self._rebuild_stack()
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
            self._layers.insert(index, self._layers.pop(self._active_layer))
            self._active_layer = index
            self._rebuild_stack()
            self._refresh()

    def _remove_layer(self):
        if self._layers:
            self._layers.pop(self._active_layer)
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
            button.setCheckable(True)
            button.setFixedHeight(height)
            button.setMinimumWidth(0)
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            button.setStyleSheet(_CHOICE_STYLE)
            button.clicked.connect(lambda _checked, value=value: callback(value))
            group.addButton(button)
            if isinstance(layout, QGridLayout):
                row, col = divmod(len(buttons), 2)
                layout.addWidget(button, row, col)
                layout.setColumnStretch(col, 1)
            else:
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
                suffix = f"Shortcut: {readable}"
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
        add("clear_frame", "Delete",
            lambda: frame_action(self._clear_frame_override),
            (self._clear_frame_btn,))

        add("global_mode", "G", lambda: self._activate_scope("global"),
            (self._global_mode_btn,))
        add("frame_mode", "F", lambda: self._activate_scope("frame"),
            (self._frame_override_lbl,))
        add("include", "I", lambda: self._set_channel("include"),
            (self._btn_inc, self._frame_btn_inc))
        add("exclude", "X", lambda: self._set_channel("exclude"),
            (self._btn_exc, self._frame_btn_exc))
        for name, keys, tool in (
                ("edit_mask", "M", ROITool.EDIT_MASK),
                ("rectangle", "R", ROITool.RECTANGLE),
                ("polygon", "P", ROITool.POLYGON),
                ("circle", "O", ROITool.CIRCLE),
                ("erase", "E", ROITool.ERASE)):
            add(name, keys, lambda t=tool: self._set_tool(t),
                (self._tool_buttons[tool], self._frame_tool_buttons[tool]))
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
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._undo_btn.setEnabled(False)
        saved = getattr(a, "approved_masks", None)
        self._tracking.setCurrentIndex(max(0, self._tracking.findData(getattr(saved, "mode", "Independent"))))
        self._boundary.setCurrentIndex(max(0, self._boundary.findData(getattr(saved, "support", .30))))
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
        self._load_frame_controls()
        self._show_layer(self._active_layer)
        self._rebuild_stack()
        self._refresh()

    def on_leave(self) -> None:
        """Commit controls, then release full-resolution editor work masks."""
        self._refresh_timer.stop()
        self._pause_playback()
        self._flush_active_channel()
        self._commit_to_analysis()
        self._layers = []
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
            self._canvas.set_image(image, keep_view=True)
        self._load_frame_controls()
        if self._edit_scope == "frame" or self._keyed():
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
        return (self._edit_scope == "global" and self._layers
                and self._layers[self._active_layer].get("config", {}).get("keys"))

    def _flush_active_channel(self) -> None:
        if self._keyed():
            return
        current = self._canvas.roi_mask
        if current is None:
            return
        target = self._target_mask(create=True)
        if target is not None and target.shape == current.shape:
            target[:] = current

    def _load_active_channel(self) -> None:
        self._updating = True
        self._canvas.clear_roi()
        self._canvas.clear_undo_history()
        target = self._target_mask(create=False)
        if self._keyed():
            from strainx.core.roi_layers import geometry
            target = geometry(self._layers[self._active_layer], self._preview_frame)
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
        self._canvas.set_tool(self._tool)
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

        self._btn_inc.setChecked(self._scope_channels["global"] == "include")
        self._btn_exc.setChecked(self._scope_channels["global"] == "exclude")
        self._frame_btn_inc.setChecked(
            self._scope_channels["frame"] == "include")
        self._frame_btn_exc.setChecked(
            self._scope_channels["frame"] == "exclude")
        for candidate, button in self._tool_buttons.items():
            button.setChecked(self._scope_tools["global"] == candidate)
        for candidate, button in self._frame_tool_buttons.items():
            button.setChecked(self._scope_tools["frame"] == candidate)

        global_widgets = (
            self._btn_inc, self._btn_exc, *self._tool_buttons.values(),
            self._clear_channel_btn, self._clear_all_btn,
        )
        for widget in global_widgets:
            widget.setEnabled(global_active)
            widget.setVisible(global_active)
        self._global_hint.setText(
            "Drag a region to move it. Drag a handle to resize. Ctrl+Z undoes the edit."
            if self._tool == ROITool.EDIT_MASK else
            "Draw to add to this mask. Choose Edit to move or resize a region.")
        if global_active and self._layers and self._layers[self._active_layer].get("config"):
            self._btn_inc.hide()
            self._btn_exc.hide()
        if global_active and self._layers:
            self._operation.setVisible(bool(self._layers[self._active_layer].get("config")))
        configured = bool(self._layers and self._layers[self._active_layer].get("config"))
        self._clear_channel_btn.setVisible(global_active and not configured)
        self._clear_all_btn.setText("Clear drawing" if configured else "Clear both")
        self._global_title.setVisible(global_active)
        self._global_hint.setVisible(global_active)
        if self._channel == "exclude" and self._tool == ROITool.BRUSH:
            self._global_hint.setText("Paint to remove. Erase restores the area. Use [ and ] to resize the brush.")
        if global_active and self._layers and self._layers[self._active_layer].get("config"):
            if self._method.currentText() != "Manual":
                self._global_hint.setText("Draw the search area. Yellow outlines the drawing. Use Selected mask to check detection.")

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
        """Swap the active editor's include/exclude channel."""
        target_scope = scope or self._edit_scope
        if target_scope != self._edit_scope:
            self._activate_scope(target_scope)
        self._pause_playback()
        self._flush_active_channel()
        if (self._edit_scope == "global" and self._layers and
                self._layers[self._active_layer].get("config")):
            self._operation.setCurrentText(chan.capitalize())
            return
        self._channel = chan
        self._scope_channels[self._edit_scope] = chan
        if self._edit_scope == "global" and self._layers:
            self._loading = True
            self._operation.setCurrentText(chan.capitalize())
            self._loading = False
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

    def _clear_channel(self) -> None:
        self._activate_scope("global")
        target = self._target_mask(create=True)
        if target is not None:
            target[:] = False
        self._canvas.clear_roi()
        self._refresh()

    def _clear_all(self) -> None:
        self._activate_scope("global")
        if self._keyed():
            self._canvas.clear_roi()
            self._on_canvas_roi(np.zeros_like(self._include))
            return
        for m in (self._include, self._exclude):
            if m is not None:
                m[:] = False
        self._canvas.clear_roi()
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
            (f"  ·  {'CLEARED' if inherited_reset else 'DEFAULT'} FROM "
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
        self._play_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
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
        self._play_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause))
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
            self._undo_btn.setEnabled(True)
        if changed or layer_change or old_selection != a.dynamic_selection:
            a.approved_masks = None
            a.results.clear()

    def _snapshot(self, inc, exc, frames, future, layers):
        def pack(value):
            if isinstance(value, np.ndarray):
                return np.packbits(value)
            if isinstance(value, dict):
                return {key: pack(v) for key, v in value.items()}
            return value
        return self._preview_frame, pack(inc), pack(exc), pack(frames), pack(future), [pack(x) for x in layers]

    def _undo(self, redo=False):
        source, target = self._undo_stack, self._redo_stack
        if redo:
            source, target = target, source
        if not source:
            return
        self._pause_playback()
        a = self._wizard.analysis
        target.append(self._snapshot(a.dynamic_include_mask, a.dynamic_exclude_mask,
                                     a.dynamic_frame_overrides, a.dynamic_future_overrides, a.fixed_layers))
        shape = self._canvas._image_arr.shape
        def restore(value):
            if isinstance(value, np.ndarray):
                return np.unpackbits(value, count=int(np.prod(shape))).reshape(shape).view(bool)
            if isinstance(value, dict):
                return {key: restore(v) for key, v in value.items()}
            return value
        index, inc, exc, frames, future, layers = source.pop()
        self._restoring = True
        try:
            self._frame_slider.setValue(index)
            self._layers = [restore(x) for x in layers]
            self._show_layer(min(max(self._active_layer, 0), len(self._layers)-1))
            self._rebuild_stack()
            self._frame_overrides = restore(frames)
            self._future_overrides = restore(future)
            self._load_frame_controls()
            self._load_active_channel()
            self._refresh()
        finally:
            self._restoring = False
            self._undo_btn.setEnabled(bool(self._undo_stack))

    def _refresh(self) -> None:
        self._refresh_timer.stop()
        self._sync_key_controls()
        if self._stack.count():
            self._stack.blockSignals(True)
            for i, layer in enumerate(self._layers):
                cfg = layer.get("config", {})
                self._stack.item(len(self._layers)-i).setText(layer["name"]+"  ·  "+cfg.get("method","Manual"))
            self._stack.blockSignals(False)
        self._commit_to_analysis()
        self._render_preview()

    def _discard_layers(self):
        self._layer_timer.stop()
        if self._layer_job is not None:
            self._layer_job.cancel()
            self._layer_job = None

    def _finish_layers(self):
        if self._layer_job is None or not self._layer_job.done():
            return
        self._layer_timer.stop()
        future, self._layer_job = self._layer_job, None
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
        self._stats.setText(str(exc))

    def _render_preview(self) -> None:
        self._discard_layers()
        a = self._wizard.analysis
        image = self._canvas._image_arr
        if image is None or getattr(self, "_engine", None) is None:
            return
        solo = self._view.currentIndex() == 1
        layers = [] if solo and self._edit_scope == "frame" else a.fixed_layers
        selected = self._active_layer if solo else None
        args = (layers, image, self._preview_frame, a, selected, False)
        if image.size >= 65536 and any(layer.get("config") for layer in layers):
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
        self._decision_overlay = overlay
        self._canvas.set_result_overlay_indexed(overlay, [
            QColor(0, 0, 0, 0),
            OUTSIDE_ROI_COLOR,
            QColor(16, 185, 129, 70),
            QColor(239, 68, 68, 90),
            QColor(16, 185, 129, 130),
            QColor(239, 68, 68, 110),
            QColor(16, 185, 129, 130),
        ])
        denom = np.count_nonzero(static) if static is not None else m.size
        kept = np.count_nonzero(m & static if static is not None else m)
        pct = 100.0 * kept / max(1, denom)
        self._stats.setText(f"{pct:.1f}% selected inside the analysis ROI")
        if not self._layers and self._edit_scope == "global":
            self._stats.setText(f"{pct:.1f}% selected. Click + Mask to add a layer.")
        elif not kept and not any(layer["include"].any() or layer["exclude"].any()
                                for layer in self._layers):
            self._stats.setText("Draw a mask or choose Full ROI to get started.")
        if self._layers and self._view.currentIndex() and self._edit_scope == "global":
            cfg = self._layers[self._active_layer].get("config", {})
            if cfg.get("method") == "Motion" and not kept:
                self._stats.setText("No motion detected. Try a lower brightness change threshold, such as 2%.")

    def _on_continue(self) -> None:
        self._refresh_timer.stop()
        self._pause_playback()
        self._flush_active_channel()
        self._commit_to_analysis()
        a = self._wizard.analysis
        for layer in self._layers:
            cfg = layer.get("config", {})
            if layer["enabled"] and cfg.get("method") == "Colour" and "lab" not in cfg:
                self._stats.setText(f"Sample a colour for {layer['name']} before review.")
                return
        mode = self._tracking.currentData()
        support = self._boundary.currentData()
        masks = getattr(a, "approved_masks", None)
        if mode != "Legacy" and a.params.dynamic_roi != "None":
            from .roi_review import Review, build_masks
            try:
                if masks is None or masks.mode != mode or masks.support != support:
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
        self._discard_layers()
        self._engine = None
        self._layers = []
        self._refresh_timer.stop()
        self._decision_overlay = None
        self._canvas.picking_pixel = False
        self._include = None
        self._exclude = None
        self._frame_overrides = {}
        self._future_overrides = {}
        self._pause_playback()
        self._canvas.clear_roi()
        self._canvas.clear_result_overlay()
