"""Compact Qt plot of the curve residual for each parameter-curve slice."""
from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from strainx.ui.theme import C_ACCENT_G, C_BORDER, C_CARD, C_TEXT, C_TEXT2, C_TEXT3, C_WARNING


class CurveNoisePlot(QWidget):
    """One chart per slice direction with clean axis layout and hover highlight."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(260, 150)
        self.setMouseTracking(True)
        self._series = []
        self._message = "Hover a valid point to evaluate curve variation."
        self._hit_points: list[tuple[QPointF, str]] = []
        self._hovered_idx: int = -1

    def set_series(self, series, message=""):
        self._series = series
        self._message = message
        self._hit_points = []
        self._hovered_idx = -1
        self.setToolTip("")
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        best_idx = -1
        best_dist = 18.0
        for idx, (pt, _tip) in enumerate(self._hit_points):
            dist = (pt - pos).manhattanLength()
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx != self._hovered_idx:
            self._hovered_idx = best_idx
            self.setToolTip(self._hit_points[best_idx][1] if best_idx >= 0 else "")
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        if self._hovered_idx != -1:
            self._hovered_idx = -1
            self.update()
        self.setToolTip("")
        super().leaveEvent(event)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(C_CARD))
        painter.setPen(QPen(QColor(C_BORDER), 1))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 3, 3)

        self._hit_points = []
        if not self._series:
            painter.setFont(QFont("Segoe UI", 9))
            painter.setPen(QColor(C_TEXT2))
            painter.drawText(
                self.rect().adjusted(16, 10, -16, -10),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._message,
            )
            painter.end()
            return

        scores = [
            point["percent"] for series in self._series
            for point in series["points"] if point["percent"] is not None
        ]
        maximum = max(scores, default=0.0) * 1.18
        if maximum <= 0.0:
            maximum = 1.0

        slot_h = self.height() / len(self._series)
        left_pad = 54.0
        right_pad = 14.0
        hit_counter = 0

        for index, series in enumerate(self._series):
            top = index * slot_h
            title = series.get("title", "")
            title_h = 16.0 if title else 6.0
            bottom_pad = 30.0 if series.get("xlabel") else 18.0
            chart = QRectF(
                left_pad, top + title_h + 4.0,
                max(20.0, self.width() - left_pad - right_pad),
                max(12.0, slot_h - title_h - bottom_pad - 6.0),
            )

            if title:
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
                painter.setPen(QColor(C_TEXT2))
                painter.drawText(
                    QRectF(left_pad, top + 2.0, chart.width(), 14.0),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    title,
                )

            # Horizontal grid lines & readable percentage labels
            painter.setFont(QFont("Consolas", 8))
            for fraction in (0.0, 0.5, 1.0):
                y = chart.bottom() - fraction * chart.height()
                painter.setPen(QPen(QColor(C_BORDER), 1 if fraction == 0.0 else 0.7,
                                    Qt.PenStyle.SolidLine if fraction == 0.0 else Qt.PenStyle.DotLine))
                painter.drawLine(QPointF(chart.left(), y), QPointF(chart.right(), y))
                painter.setPen(QColor(C_TEXT3 if fraction == 0.5 else C_TEXT2))
                val = maximum * fraction
                label = "0%" if val == 0 else f"{val:.3g}%"
                painter.drawText(
                    QRectF(2.0, y - 8.0, left_pad - 8.0, 16.0),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    label,
                )

            points = series["points"]
            xs = [point["x"] for point in points]
            low, high = min(xs), max(xs)
            tick_positions = [
                chart.left() + (value - low) / (high - low) * chart.width()
                if high > low else chart.center().x()
                for value in xs
            ]

            # Decimate tick labels cleanly so digits never collide.
            tick_font = QFont("Consolas", 8)
            painter.setFont(tick_font)
            fm = painter.fontMetrics()
            max_label_w = max(
                (fm.horizontalAdvance(f"{v:g}") for v in xs), default=24
            ) + 10
            min_stride = 1
            if len(points) > 1 and chart.width() > 0:
                avg_gap = chart.width() / max(1, len(points) - 1)
                if avg_gap > 0:
                    min_stride = max(1, int(max_label_w / avg_gap + 0.99))

            previous = None
            for pt_idx, point in enumerate(points):
                x = tick_positions[pt_idx]
                score = point["percent"]
                y = chart.bottom() - (score or 0.0) / maximum * chart.height()
                pos = QPointF(x, y)

                show_tick = (
                    len(points) == 1
                    or pt_idx == 0
                    or pt_idx == len(points) - 1
                    or pt_idx % min_stride == 0
                )
                if show_tick:
                    lbl = ("curve" if (high <= low and point.get("single_curve"))
                           else f"{point['x']:g}")
                    painter.setPen(QColor(C_TEXT2))
                    painter.drawText(
                        QRectF(x - 26.0, chart.bottom() + 2.0, 52.0, 14.0),
                        Qt.AlignmentFlag.AlignCenter,
                        lbl,
                    )

                is_hovered = (hit_counter == self._hovered_idx)
                if score is None:
                    painter.setPen(QPen(QColor(C_WARNING), 1.5))
                    painter.drawLine(pos + QPointF(-3.5, -3.5), pos + QPointF(3.5, 3.5))
                    painter.drawLine(pos + QPointF(-3.5, 3.5), pos + QPointF(3.5, -3.5))
                    previous = None
                else:
                    painter.setPen(QPen(QColor(C_ACCENT_G), 1.8))
                    if previous is not None:
                        painter.drawLine(previous, pos)
                    painter.setBrush(QColor("#ffffff" if is_hovered else C_ACCENT_G))
                    painter.setPen(QPen(QColor(C_ACCENT_G), 1.5 if is_hovered else 0.8))
                    r = 4.6 if is_hovered else 3.2
                    painter.drawEllipse(pos, r, r)
                    previous = pos
                    if len(points) == 1 or is_hovered:
                        badge = f"{score:.3g}%"
                        painter.setFont(QFont("Consolas", 8, QFont.Weight.DemiBold))
                        painter.setPen(QColor(C_TEXT))
                        painter.drawText(
                            QRectF(max(chart.left(), x - 44.0), max(top + 2.0, y - 20.0), 88.0, 15.0),
                            Qt.AlignmentFlag.AlignCenter,
                            badge,
                        )
                        painter.setFont(tick_font)

                self._hit_points.append((pos, point["tooltip"]))
                hit_counter += 1

            xlabel = series.get("xlabel", "")
            if xlabel:
                painter.setFont(QFont("Segoe UI", 8))
                painter.setPen(QColor(C_TEXT3))
                painter.drawText(
                    QRectF(chart.left(), top + slot_h - 16.0, chart.width(), 14.0),
                    Qt.AlignmentFlag.AlignCenter,
                    xlabel,
                )

        painter.end()
