"""Review the exact material pixels that will be used in each frame."""
import numpy as np
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel,
    QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget)

from strainx.core.roi_timeline import generate
from strainx.ui.image_canvas import ImageCanvas, OUTSIDE_ROI_COLOR


class ReviewTask(QThread):
    progress = pyqtSignal(int)

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.cancel = [False]
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.task(self.progress.emit, self.cancel)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def build_masks(parent, analysis, mode, support):
    def build(progress, cancel):
        return generate(analysis, mode, support, progress, lambda: cancel[0])
    return run_task(parent, build, "Preparing full-resolution masks…", len(analysis.def_paths)+1)


def run_task(parent, task, title, maximum):
    worker = ReviewTask(task)
    dialog = QDialog(parent)
    dialog.setWindowTitle("Dynamic ROI")
    dialog.setMinimumWidth(390)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(20, 18, 20, 16)
    layout.setSpacing(14)
    layout.addWidget(QLabel(title))
    progress = QProgressBar()
    progress.setRange(0, maximum)
    progress.setValue(0)
    progress.setFormat("%v / %m")
    progress.setMinimumHeight(22)
    layout.addWidget(progress)
    button = QPushButton("Cancel")
    button.setAutoDefault(False)
    layout.addWidget(button, 0, Qt.AlignmentFlag.AlignRight)
    worker.progress.connect(progress.setValue)
    def cancel():
        worker.cancel[0] = True
    button.clicked.connect(dialog.reject)
    dialog.rejected.connect(cancel)
    worker.finished.connect(dialog.accept)
    worker.start()
    dialog.exec()
    if worker.isRunning():
        cancel()
    worker.wait()
    dialog.deleteLater()
    if worker.error:
        raise ValueError(worker.error)
    return None if worker.cancel[0] else worker.result


class AreaPlot(QWidget):
    def __init__(self, slider, values, warnings, edits):
        super().__init__()
        self.slider, self.values = slider, values
        self.warnings, self.edits = warnings, edits
        self.setFixedHeight(52)
        self.setToolTip("Material area inside static ROI. Orange marks jumps or empty frames. Blue marks edits.")

    def mousePressEvent(self, event):
        self.slider.setValue(round(self.slider.maximum()*event.position().x()/self.width()))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#162131"))
        def x(i):
            return round(i * (self.width()-1) / max(1, self.slider.maximum()))
        painter.setPen(QColor("#52cca1"))
        for i in range(1, len(self.values)):
            painter.drawLine(x(i-1), round(46-42*self.values[i-1]),
                             x(i), round(46-42*self.values[i]))
        for indices, color in [(self.edits, "#69acff"), (self.warnings, "#ffac4d")]:
            painter.setPen(QColor(color))
            for i in indices:
                painter.drawLine(x(i), 0, x(i), 12)
        painter.setPen(QColor("white"))
        painter.drawLine(x(self.slider.value()), 0, x(self.slider.value()), self.height())


class Review(QDialog):
    def __init__(self, parent, analysis, masks, index):
        super().__init__(parent)
        self.setWindowTitle("Review material masks")
        self.resize(980, 700)
        self.analysis, self.masks = analysis, masks
        self.canvas = ImageCanvas()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setTracking(False)
        self.slider.setRange(0, len(masks.areas)-1)
        self.slider.setValue(index)
        self.warnings = [i for i, value in enumerate(masks.areas)
                         if not value or (i and abs(value-masks.areas[i-1]) > .08)]
        self.plot = AreaPlot(self.slider, masks.areas, self.warnings,
                             set(analysis.dynamic_frame_overrides) | set(analysis.dynamic_future_overrides))
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.info = QLabel()
        row.addWidget(self.info, 1)
        self.view = QComboBox()
        self.view.addItems(["Material", "Boundary", "Subset support", "Texture quality", "Original"])
        row.addWidget(self.view)
        layout.addWidget(self.canvas, 1)
        self.legend = QLabel()
        layout.addWidget(self.legend)
        layout.addWidget(self.plot)
        layout.addWidget(self.slider)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step)
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self.toggle)
        row.addWidget(self.play)
        warning = QPushButton(f"Next warning ({len(self.warnings)})")
        warning.setEnabled(bool(self.warnings))
        warning.clicked.connect(self.jump)
        row.addWidget(warning)
        pair = QPushButton("Test pair")
        pair.setToolTip("Run the selected frame and its successor using the current DIC parameters.")
        pair.setEnabled(self.slider.maximum() > 0)
        pair.clicked.connect(self.test_pair)
        row.addWidget(pair)
        row.addStretch()
        self.edit = edit = QPushButton("Edit this frame")
        edit.clicked.connect(self.reject)
        row.addWidget(edit)
        self.approve = approve = QPushButton("Approve masks and continue")
        approve.clicked.connect(self.accept)
        row.addWidget(approve)
        self.slider.valueChanged.connect(self.render)
        self.view.currentIndexChanged.connect(self.render)
        self.render()

    def test_pair(self):
        from PyQt6.QtWidgets import QMessageBox
        from strainx.core.rg_dic import run_rg_dic
        from strainx.core.analysis import _dynamic_measurement_mask
        self.play.setChecked(False)
        i = min(self.slider.value(), self.slider.maximum()-1)
        self.slider.setValue(i)
        self.view.setCurrentText("Original")
        self.render()
        src = self.masks.mask(i) & self.analysis.roi_mask
        dst = self.masks.mask(i+1)
        def solve(progress, cancel):
            return run_rg_dic(self.analysis.frame_image(i), self.analysis.frame_image(i+1),
                              src, self.analysis.params, destination_mask=dst,
                              minimum_support=self.masks.support, cancel_flag=cancel,
                              progress_cb=lambda f, msg: progress(int(f*100)))
        try:
            result = run_task(self, solve, f"Testing pair {i} → {i+1}…", 100)
        except ValueError as exc:
            QMessageBox.warning(self, "Pair test failed", str(exc))
            return
        if result is None:
            return
        valid = _dynamic_measurement_mask(result.analyzed, dst, result.u, result.v)
        overlay = np.zeros(src.shape, np.uint8)
        overlay[result.grid_y, result.grid_x] = 2
        overlay[valid] = 1
        overlay[~self.analysis.roi_mask] = 3
        self.canvas.set_result_overlay_indexed(overlay, [
            QColor(0,0,0,0), QColor("#24ef90"), QColor("#fa5c65"), OUTSIDE_ROI_COLOR])
        self.legend.setText(f"Pair {i} → {i+1}   •   {valid.sum():,} / {len(result.grid_x):,} accepted "
                            "(green), red rejected. Independent test without prior displacement guesses.")

    def toggle(self, playing):
        self.play.setText("Pause" if playing else "Play")
        if playing:
            if self.slider.value() >= self.slider.maximum():
                self.slider.setValue(self.slider.minimum())
            self.timer.start(80)
        else:
            self.timer.stop()

    def step(self):
        self.slider.setValue((self.slider.value()+1) % len(self.masks.areas))

    def jump(self):
        self.play.setChecked(False)
        self.slider.setValue(next((i for i in self.warnings if i > self.slider.value()), self.warnings[0]))

    def render(self):
        import cv2
        from strainx.core.rg_dic import _build_grid
        from strainx.core.roi_timeline import subset_scores

        i = self.slider.value()
        self.plot.update()
        self.info.setText(f"Frame {i} / {self.slider.maximum()}    •    "
                          f"{self.masks.areas[i]:.1%} inside analysis ROI    •    {self.masks.mode}")
        image = self.analysis.frame_image(i)
        self.canvas.set_image(image, keep_view=self.canvas._image_arr is not None)
        mask = self.masks.mask(i)
        view = self.view.currentText()
        overlay = mask.astype(np.uint8)
        self.legend.setText("Green shows selected material. Blue is outside the static ROI.")
        if view == "Original":
            overlay.fill(0)
        elif view == "Boundary":
            overlay -= cv2.erode(overlay, np.ones((3, 3), np.uint8))
        elif view in ("Subset support", "Texture quality"):
            p = self.analysis.params
            source = mask & self.analysis.roi_mask
            radius, step = p.subset_radius, p.subset_spacing
            x, y = _build_grid(self.analysis.roi_mask, radius, step)
            key = (i, radius)
            if key != getattr(self, "_score_key", None):
                self._scores = subset_scores(image, source, radius)
                self._score_key = key
            coverage, texture = self._scores
            overlay.fill(0)
            good = coverage[y, x] >= self.masks.support - 1e-6
            if view == "Texture quality":
                values = texture[y, x]
                median = np.median(values[good]) if good.any() else 0
                strong = values > max(0, median * .25)
                key = "Green above ¼ median directional strength, amber weak"
            else:
                strong = coverage[y, x] >= .999999
                key = "Green full, amber truncated"
            overlay[y, x] = np.where(good & source[y, x], np.where(strong, 1, 2), 3)
            if step >= 5:
                overlay = cv2.dilate(overlay, np.ones((3, 3), np.uint8))
            self.legend.setText(f"{key}, red excluded. Source estimate only • radius {radius} px • spacing {step} px")
        if view != "Original":
            overlay[~self.analysis.roi_mask] = 4
        self.canvas.set_result_overlay_indexed(overlay, [
            QColor(0,0,0,0), QColor(25,218,145,115 if view == "Material" else 255),
            QColor("#ffb747"), QColor("#fa5c65"), OUTSIDE_ROI_COLOR])
