"""Pair diagnostics shared by single and sweep viewers."""
import numpy as np
from PyQt6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel,
                             QPushButton, QSpinBox, QVBoxLayout)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from strainx.core.noise_floor import compare_floor, pair_label
from strainx.ui.theme import C_CARD, C_TEXT


class QualityReport(QDialog):
    def __init__(self, parent, field, unit, cases, frame, count, read, allow=True, *,
                 unloaded=(), interval=None):
        super().__init__(parent)
        self.setWindowTitle("Quality report")
        self.setSizeGripEnabled(True)
        self.resize(720, 550)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        layout.addWidget(QLabel(f"{field}  {unit}"))
        self.case = QComboBox()
        self.case.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.case.addItems(cases)
        layout.addWidget(self.case)
        row = QHBoxLayout()
        self.pair, self.first, self.last = boxes = [QSpinBox() for _ in range(3)]
        for name, box in zip(("Pair", "Unloaded from", "Through"), boxes):
            box.setRange(1, count)
            box.setMinimumHeight(32)
            row.addWidget(QLabel(name))
            row.addWidget(box)
        self.pair.setValue(frame + 1)
        self.run = QPushButton("Compare")
        row.addWidget(self.run)
        layout.addLayout(row)
        self.interval = interval or (lambda case, i: (i + 1, i + 1))
        self.unloaded = set(unloaded)
        if allow and self.unloaded:
            self.saved = QPushButton("Compare with saved unloaded pairs")
            self.saved.setToolTip(pair_label(sorted(self.unloaded)))
            self.saved.clicked.connect(lambda: self.render_report(True, saved=True))
            layout.addWidget(self.saved)
        hint = QLabel("Choose stationary pairs from the same setup. Compare uses the 95th "
                      "percentile of all finite absolute baseline readings. Orange exceeds it. Only centres shared by all pairs are compared.")
        if not allow:
            hint.setText("This field shows diagnostics only. For a zero-motion benchmark "
                         "choose displacement, velocity or strain rate.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        for control in (self.run, self.first, self.last):
            control.setEnabled(allow)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.figure = Figure(facecolor=C_CARD, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas)
        self.read = read
        self.field = field
        self.run.clicked.connect(lambda: self.render_report(True))
        for box in boxes:
            box.setKeyboardTracking(False)
            box.valueChanged.connect(lambda _: self.render_report())
        self.case.currentIndexChanged.connect(lambda _: self.render_report())
        self.render_report()

    def render_report(self, compare=False, saved=False):
        self.figure.clear()
        case, pair = self.case.currentIndex(), self.pair.value()
        try:
            data = np.asarray(self.read(case, pair - 1), dtype=float)
            values = data[np.isfinite(data)]
            if data.ndim != 2 or not values.size:
                raise ValueError("No finite samples. Check the temporal span and ROI.")
            text = (f"{values.size:,} finite centres    Median {np.median(values):.5g}"
                    f"    P95 |value| {np.percentile(abs(values), 95):.5g}")
            if compare:
                a, b = self.first.value(), self.last.value()
                start, end = self.interval(case, pair - 1)
                if start < 1:
                    raise ValueError("Select a later pair with a full temporal span.")
                if saved:
                    if self.unloaded.intersection(range(start, end + 1)):
                        raise ValueError("Measurement overlaps the saved baseline. Choose a later or earlier pair.")
                    indices = []
                    for i in range(self.pair.maximum()):
                        left, right = self.interval(case, i)
                        if (left >= 1 and right - left == end - start and
                                self.unloaded.issuperset(range(left, right + 1))):
                            indices.append(i)
                else:
                    indices = list(range(a - 1, b))
                if not indices:
                    raise ValueError("Choose a baseline containing a complete block of this span.")
                for i in indices:
                    lo, hi = self.interval(case, i)
                    if lo < 1 or hi - lo != end - start:
                        raise ValueError("Use complete baseline blocks of the same duration.")
                    if lo <= end and hi >= start:
                        raise ValueError("Choose a baseline excluding every interval in the measured pair.")
                # A sweep may hold the last completed block across several ticks.
                indices = list({self.interval(case, i): i for i in indices}.values())
                floor, data = compare_floor(data, (self.read(case, i) for i in indices))
                shared = data[np.isfinite(data)]
                text += (f"\nP95 noise floor {floor:.5g} · {len(indices)} baseline blocks    {shared.size:,} shared centres"
                         f"    {np.mean(shared > 0):.1%} above floor")
            if self.field == "Valid coverage":
                text = f"{values.size:,} valid centres. Empty areas have no measurement."
            self.status.setText(text)
            axes = self.figure.subplots()
            axes.set_facecolor(C_CARD)
            y, x = np.where(np.isfinite(data))
            z = data[y, x]
            colors = np.where(z > 0, "#ff9955", "#5899bf") if compare else z
            artist = axes.scatter(x, y, c=colors, marker="s", s=5, linewidths=0)
            if not compare:
                self.figure.colorbar(artist, ax=axes).ax.tick_params(colors=C_TEXT)
            axes.set(xlim=(0, data.shape[1]), ylim=(data.shape[0], 0), aspect="equal")
            axes.tick_params(colors=C_TEXT)
        except (ValueError, KeyError, IndexError, OSError, RuntimeError, TypeError) as exc:
            self.figure.clear()
            self.status.setText(str(exc))
        self.canvas.draw_idle()
