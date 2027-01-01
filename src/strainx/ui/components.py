"""
components.py
-------------
Reusable UI components styled with strainX's global theme tokens.
"""

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCursor, QColor, QFont, QLinearGradient, QPainter
from PyQt6.QtWidgets import (
    QPushButton, QWidget, QHBoxLayout, QLabel,
    QFrame, QSizePolicy,
)

from strainx.ui import render

# Import your raw color tokens
from strainx.ui.theme import (
    C_ACCENT, C_ACCENT_G, C_ACCENT_D,
    C_SURFACE, C_BORDER, C_TEXT, C_TEXT2, C_TEXT3, C_WARNING,
)


class FooterButton(QPushButton):
    """A highly visible, modern Call-To-Action button."""

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)

        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setMinimumHeight(36)

        self.setStyleSheet(f"""
            FooterButton {{
                background-color: {C_ACCENT};
                color: #ffffff;
                font-weight: 700;
                font-size: 13px;
                padding: 4px 16px;
                border-radius: 3px;
                border: 1px solid {C_ACCENT_D};
            }}
            FooterButton:hover {{
                background-color: {C_ACCENT_G};
                border: 1px solid #aab2ba;
                color: #ffffff;
            }}
            FooterButton:pressed {{
                background-color: {C_ACCENT_D};
                border: 1px solid {C_ACCENT_D};
            }}
            FooterButton:disabled {{
                background-color: {C_SURFACE};
                color: {C_TEXT3};
                border: 1px solid {C_BORDER};
            }}
        """)


class ResultColorBar(QWidget):
    """Scientific colour scale with explicit out-of-range indicators."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(46)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)
        self._colors = [(8, 17, 29)] * 2
        self._vmin = self._vmax = 0.0
        self._unit = ""
        self._below = self._above = self._total = 0

    def update_bar(self, vmin, vmax, unit, colors,
                   below: int = 0, above: int = 0, total: int = 0):
        self._vmin, self._vmax, self._unit = vmin, vmax, unit
        self._colors = colors
        self._below, self._above, self._total = below, above, total
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right, thickness = 6, 6, 12
        cap = 7
        has_low_cap = self._below > 0
        has_high_cap = self._above > 0
        width = (self.width() - left - right -
                 (cap if has_low_cap else 0) -
                 (cap if has_high_cap else 0))
        x0 = left + (cap if has_low_cap else 0)

        gradient = QLinearGradient(x0, 0, x0 + width, 0)
        for index, (red, green, blue) in enumerate(self._colors):
            gradient.setColorAt(
                index / max(len(self._colors) - 1, 1),
                QColor(red, green, blue))
        painter.setBrush(gradient)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(x0, 4, width, thickness, 3, 3)

        if has_low_cap:
            painter.setBrush(QColor(*render.UNDER_RANGE_RGB))
            painter.drawRect(left, 4, cap, thickness)
        if has_high_cap:
            painter.setBrush(QColor(*render.OVER_RANGE_RGB))
            painter.drawRect(x0 + width, 4, cap, thickness)

        painter.setPen(QColor(C_TEXT2))
        painter.setFont(QFont("Fira Code, Consolas, monospace", 9))
        minimum, maximum = f"{self._vmin:.4g}", f"{self._vmax:.4g}"
        baseline = 4 + thickness + 13
        metrics = painter.fontMetrics()
        painter.drawText(left, baseline, minimum)
        painter.drawText(
            self.width() - right - metrics.horizontalAdvance(maximum),
            baseline, maximum)

        if (has_low_cap or has_high_cap) and self._total:
            percentage = 100.0 * (self._below + self._above) / self._total
            note = f"{percentage:.2g}% outside range"
            painter.setFont(QFont("Fira Code, Consolas, monospace", 8))
            painter.setPen(QColor(C_WARNING))
            note_metrics = painter.fontMetrics()
            painter.drawText(
                (self.width() - note_metrics.horizontalAdvance(note)) // 2,
                baseline + 12, note)
        painter.end()


class WizardStepper(QWidget):
    """A modern, clickable breadcrumb-style step indicator for the wizard."""

    step_clicked = pyqtSignal(int)

    def __init__(self, steps: list[str], current_index: int = 0, parent=None):
        super().__init__(parent)
        self.setObjectName("wizardStepper")
        self.setFixedHeight(40)
        self.setStyleSheet(
            f"QWidget#wizardStepper{{background:{C_SURFACE};"
            f"border-bottom:1px solid {C_BORDER};}}")
        self.steps = list(steps)
        self._current_index = current_index
        self._max_visited = current_index
        self._skipped_steps: set[int] = set()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._buttons: list[QPushButton] = []
        self._labels: list[QLabel] = self._buttons  # compatibility alias
        layout.setSpacing(4)

        for i, step_name in enumerate(self.steps):
            btn = QPushButton(f"{i + 1}  {step_name}")
            btn.setFlat(True)
            btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            btn.setFixedHeight(36)
            btn.clicked.connect(lambda _checked=False, idx=i: self._on_click(idx))
            self._buttons.append(btn)
            layout.addWidget(btn)

        self.set_step(current_index)

    def _on_click(self, index: int) -> None:
        if index != self._current_index and index not in self._skipped_steps:
            self.step_clicked.emit(index)

    def reset_progress(self) -> None:
        self._max_visited = 0
        self._skipped_steps.clear()
        self.set_step(0)

    def set_step(self, current_index: int,
                 *, skipped: set[int] | None = None,
                 navigation_enabled: bool = True) -> None:
        self._current_index = current_index
        if current_index > self._max_visited:
            self._max_visited = current_index
        if skipped is not None:
            self._skipped_steps = set(skipped)

        for i, btn in enumerate(self._buttons):
            base_name = f"{i + 1}  {self.steps[i]}"
            is_skipped = i in self._skipped_steps
            is_current = i == current_index
            is_done = i < current_index and not is_skipped
            clickable = (
                navigation_enabled
                and not is_current
                and not is_skipped
                and i < current_index
                and i != 4  # never jump straight into running Analysis
            )
            btn.setEnabled(clickable or is_current)
            btn.setCursor(Qt.CursorShape.PointingHandCursor if clickable
                          else Qt.CursorShape.ArrowCursor)
            if is_skipped:
                btn.setText(f"{base_name} (off)")
                btn.setToolTip("Skipped because Dynamic ROI is disabled.")
                btn.setStyleSheet(
                    f"QPushButton{{background:transparent;border:none;"
                    f"color:{C_TEXT3};font-weight:500;font-size:11px;"
                    f"padding:5px 14px;}}")
            elif is_current:
                btn.setText(base_name)
                btn.setToolTip(f"Current step: {self.steps[i]}")
                btn.setStyleSheet(
                    f"QPushButton{{background:transparent;color:{C_TEXT};"
                    f"font-weight:700;font-size:12px;border:none;"
                    f"border-bottom:2px solid {C_ACCENT_G};border-radius:0;padding:7px 14px;}}")
            elif is_done:
                btn.setText(base_name)
                btn.setToolTip(f"Go back to {self.steps[i]}" if clickable else "")
                btn.setStyleSheet(
                    f"QPushButton{{background:transparent;border:none;"
                    f"color:{C_TEXT2};font-weight:600;font-size:12px;"
                    f"border-radius:3px;padding:5px 14px;}}"
                    f"QPushButton:hover, QPushButton:focus{{background:{C_BORDER};color:{C_TEXT};}}")
            else:
                btn.setText(base_name)
                btn.setToolTip(f"Go to {self.steps[i]}" if clickable else "")
                btn.setStyleSheet(
                    f"QPushButton{{background:transparent;border:none;"
                    f"color:{C_TEXT3};font-weight:500;font-size:12px;"
                    f"border-radius:3px;padding:5px 14px;}}"
                    f"QPushButton:hover{{background:{C_BORDER};color:{C_TEXT};}}"
                    f"QPushButton:disabled{{color:{C_TEXT3};}}")


def confirm_region(parent, image, mask, title, action, apply):
    """Stage a whole-region replacement without mutating the editor."""
    import numpy as np
    from PyQt6.QtWidgets import QDialog, QVBoxLayout
    from PyQt6.QtGui import QImage, QPixmap
    dialog = QDialog(parent)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.setWindowTitle(title)
    dialog.setObjectName("regionPreview")
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(12)
    h, w = mask.shape
    gray = np.ascontiguousarray(np.clip(image * 255, 0, 255), dtype=np.uint8)
    gray[~mask] //= 5
    picture = QImage(gray.data, w, h, gray.strides[0], QImage.Format.Format_Grayscale8)
    preview = QLabel()
    preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
    preview.setPixmap(QPixmap.fromImage(picture).scaled(
        520, 320, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
    layout.addWidget(preview)
    row = QHBoxLayout()
    row.addWidget(QLabel(f"{np.count_nonzero(mask):,} px   ·   {mask.mean():.1%} of image"))
    row.addStretch()
    cancel = QPushButton("Cancel")
    cancel.setDefault(True)
    cancel.clicked.connect(dialog.reject)
    row.addWidget(cancel)
    commit = QPushButton(action)
    commit.setObjectName("applyRegion")
    commit.clicked.connect(dialog.accept)
    row.addWidget(commit)
    layout.addLayout(row)
    dialog.accepted.connect(apply)
    dialog.open()


class ControlsToggle(QPushButton):
    """A persistent action outside the panels it controls."""

    def __init__(self, change):
        super().__init__("Hide controls")
        self.setObjectName("controlsToggle")
        self.setCheckable(True)
        self.setAutoDefault(False)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedSize(max(128, self.fontMetrics().horizontalAdvance("Show controls") + 32), 32)
        self.toggled.connect(self._update_label)
        self.toggled.connect(change)

    def _update_label(self, hidden):
        self.setText("Show controls" if hidden else "Hide controls")


def drawing_icon(tool):
    from strainx.ui.image_canvas import ROITool
    from PyQt6.QtGui import QIcon, QPainter, QPen, QPixmap, QPolygon
    from PyQt6.QtCore import QPoint
    icon = QPixmap(40, 40)
    icon.fill(Qt.GlobalColor.transparent)
    p = QPainter(icon)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#f0f4fa"), 3))
    if tool == ROITool.RECTANGLE:
        p.drawRect(5, 8, 30, 24)
    elif tool == ROITool.CIRCLE:
        p.drawEllipse(5, 5, 30, 30)
    elif tool == ROITool.POLYGON:
        p.drawPolygon(QPolygon([QPoint(5, 15), QPoint(21, 4), QPoint(35, 16),
                                QPoint(29, 35), QPoint(8, 30)]))
    elif tool == ROITool.POLYLINE:
        p.drawPolyline(QPolygon([QPoint(5, 32), QPoint(13, 13), QPoint(25, 24), QPoint(35, 5)]))
    elif tool == ROITool.BRUSH:
        p.drawLine(16, 24, 34, 5)
        p.drawEllipse(5, 22, 13, 13)
    elif tool == ROITool.ERASE:
        p.drawPolygon(QPolygon([QPoint(4, 24), QPoint(22, 5), QPoint(36, 18),
                                QPoint(21, 34), QPoint(14, 34)]))
        p.drawLine(10, 18, 24, 31)
    else:
        p.drawLine(6, 6, 34, 34)
        p.drawLine(6, 6, 6, 23)
        p.drawLine(6, 6, 23, 6)
        p.drawLine(34, 34, 17, 34)
        p.drawLine(34, 34, 34, 17)
    p.end()
    icon.setDevicePixelRatio(2)
    return QIcon(icon)
