"""Select inclusive blocks of consecutive analysed frames."""
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QListWidget, QPushButton,
    QSpinBox, QVBoxLayout,
)
from strainx.ui.theme import C_TEXT2, C_SURFACE, WARNING_STYLE


class FramePairDialog(QDialog):
    def __init__(self, n_frames, fps=1.0, existing=None, strain_window=5,
                 grid_spacing=1, existing_mode="frame_mean", parent=None, tensor_first=False):
        super().__init__(parent)
        self.setWindowTitle("Temporal averaging")
        self.setStyleSheet(f"QDialog {{background:{C_SURFACE};}}")
        self.resize(520, 440)
        self._fps = fps
        self._window = max(strain_window, grid_spacing)
        lo, hi, span = 1, n_frames, min(5, n_frames)
        if existing and existing_mode == "frame_mean":
            lo, hi = existing[0][0] + 1, existing[-1][1] + 1
            span = existing[0][1] - existing[0][0] + 1

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)
        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)
        root.addLayout(form)
        for col, (name, title, value) in enumerate((
                ("_bulk_from", "First frame", lo), ("_bulk_to", "Last frame", hi),
                ("_bulk_span", "Frames per block", span))):
            box = QSpinBox()
            box.setRange(2 if col == 2 else 1, max(2, n_frames))
            box.setValue(value)
            box.setMinimumHeight(34)
            box.setKeyboardTracking(False)
            box.setAccessibleName(title)
            box.valueChanged.connect(self._rebuild_pairs)
            setattr(self, name, box)
            form.addWidget(QLabel(title), 0, col)
            form.addWidget(box, 1, col)
            form.setColumnStretch(col, 1)

        self.rate_method = QComboBox()
        self.rate_method.setAccessibleName("Equivalent strain rate")
        self.rate_method.addItems(["Mean of equivalent rates", "Equivalent of mean tensor"])
        self.rate_method.setCurrentIndex(int(tensor_first))
        self.rate_method.setToolTip(
            "Mean of equivalent rates preserves reversing motion. "
            "The mean tensor cancels opposite signed rates before computing the magnitude.")
        root.addWidget(self.rate_method)
        note = QLabel()
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{C_TEXT2};")
        root.addWidget(note)

        def explain(index):
            method = ("Opposite rates cancel before the magnitude is calculated."
                      if index else "Each frame contributes its rate magnitude.")
            note.setText(method + " Rates require a majority of frames. "
                         "Accumulated strain uses the last frame.")
        self.rate_method.currentIndexChanged.connect(explain)
        explain(self.rate_method.currentIndex())
        self._count_lbl = QLabel()
        root.addWidget(self._count_lbl)
        self._list = QListWidget()
        self._list.setUniformItemSizes(True)
        self._list.setMinimumHeight(94)
        self._list.setStyleSheet("QListWidget::item {padding:6px 10px;}")
        root.addWidget(self._list, 1)
        self._range_note = QLabel()
        self._range_note.setWordWrap(True)
        self._range_note.setStyleSheet(WARNING_STYLE)
        root.addWidget(self._range_note)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self._ok_btn = QPushButton("Apply average")
        self._ok_btn.setProperty("class", "accent")
        self._ok_btn.clicked.connect(self.accept)
        for button in (cancel, self._ok_btn):
            button.setMinimumHeight(34)
            actions.addWidget(button)
        root.addLayout(actions)
        self._rebuild_pairs()

    def _rebuild_pairs(self):
        lo, end = self._bulk_from.value() - 1, self._bulk_to.value()
        span = self._bulk_span.value()
        self._pairs = [(a, a + span - 1) for a in range(lo, end - span + 1, span)]
        self._list.clear()
        for i, (a, b) in enumerate(self._pairs[:100], 1):
            self._list.addItem(f"{i:03d}       Frames {a+1}–{b+1}")
        if len(self._pairs) > 100:
            self._list.addItem(f"{len(self._pairs)-100:,} more blocks")
        duration = f"     {1000 * span / self._fps:.4g} ms per block" if self._fps > 0 else ""
        self._count_lbl.setText(f"{len(self._pairs)} blocks{duration}     Strain radius {self._window} px")
        warning = ""
        if not self._pairs:
            warning = "Select enough frames for at least one complete block."
        elif self._pairs[-1][1] + 1 < end:
            first = self._pairs[-1][1] + 2
            warning = (f"Frame {end} excluded" if first == end else
                       f"Frames {first}–{end} excluded") + " from the incomplete final block."
        self._range_note.setText(warning)
        self._range_note.setVisible(bool(warning))
        self._ok_btn.setEnabled(bool(self._pairs))

    def pairs(self):
        return list(self._pairs)

    def strain_window(self):
        return self._window

    def sequence_mode(self):
        return "frame_mean"
