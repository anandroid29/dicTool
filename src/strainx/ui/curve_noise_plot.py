"""Compact Qt plot of the noise score for each parameter-curve slice."""
from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from strainx.ui.theme import C_ACCENT_G, C_BORDER, C_CARD, C_TEXT, C_TEXT2


class CurveNoisePlot(QWidget):
    """One chart per slice direction, with a common percentage scale."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(280, 170)
        self.setMouseTracking(True)
        self._series = []
        self._message = "Hover a valid point to evaluate curve noise."
        self._hit_points = []

    def set_series(self, series, message=""):
        self._series = series
        self._message = message
        self._hit_points = []
        self.setToolTip("")
        self.update()

    def mouseMoveEvent(self, event):
        nearest = min(self._hit_points,
                      key=lambda item: (item[0] - event.position()).manhattanLength(),
                      default=None)
        tooltip = (nearest[1] if nearest and
                   (nearest[0] - event.position()).manhattanLength() < 16 else "")
        self.setToolTip(tooltip)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.setToolTip("")
        super().leaveEvent(event)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(C_CARD))
        painter.setFont(QFont("Segoe UI", 8))
        self._hit_points = []
        if not self._series:
            painter.setPen(QColor(C_TEXT2))
            painter.drawText(self.rect().adjusted(12, 8, -12, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             self._message)
            return
        scores = [point['percent'] for series in self._series
                  for point in series['points'] if point['percent'] is not None]
        maximum = max(scores, default=0.0) * 1.15 or 1.0
        height = self.height() / len(self._series)
        for index, series in enumerate(self._series):
            top = index * height
            chart = QRectF(48, top + 6, self.width() - 62, height - 38)
            if chart.height() < 8:
                continue
            for fraction in (0.0, 0.5, 1.0):
                y = chart.bottom() - fraction * chart.height()
                painter.setPen(QPen(QColor(C_BORDER), 1))
                painter.drawLine(QPointF(chart.left(), y), QPointF(chart.right(), y))
                painter.setPen(QColor(C_TEXT2))
                painter.drawText(QRectF(0, y - 8, chart.left() - 5, 16),
                                 Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                                 f"{maximum * fraction:.2g}%")
            points = series['points']
            xs = [point['x'] for point in points]
            low, high = min(xs), max(xs)
            tick_positions = [
                (chart.left() + (value - low) / (high - low) * chart.width()
                 if high > low else chart.center().x()) for value in xs]
            tick_labels = [f"{value:g}" if high > low else
                           ("curve" if point.get('single_curve') else f"{value:g}")
                           for value, point in zip(xs, points)]
            spacing = min((right - left for left, right in zip(
                tick_positions, tick_positions[1:])), default=chart.width())
            tick_font = QFont("Segoe UI", 8)
            for point_size in (8, 7, 6):
                tick_font.setPointSize(point_size)
                painter.setFont(tick_font)
                if max(painter.fontMetrics().horizontalAdvance(label)
                       for label in tick_labels) + 3 <= spacing:
                    break
            previous = None
            for point_index, point in enumerate(points):
                x = tick_positions[point_index]
                score = point['percent']
                y = chart.bottom() - (score or 0.0) / maximum * chart.height()
                position = QPointF(x, y)
                painter.setPen(QColor(C_TEXT2))
                painter.drawText(QRectF(x - 20, chart.bottom() + 1, 40, 15),
                                 Qt.AlignmentFlag.AlignCenter, tick_labels[point_index])
                if score is None:
                    painter.setPen(QPen(QColor(C_TEXT2), 1.5))
                    painter.drawLine(position + QPointF(-3, -3), position + QPointF(3, 3))
                    painter.drawLine(position + QPointF(-3, 3), position + QPointF(3, -3))
                    previous = None  # Missing scores must not bridge valid readings.
                else:
                    painter.setPen(QPen(QColor(C_ACCENT_G), 1.5))
                    if previous is not None:
                        painter.drawLine(previous, position)
                    painter.setBrush(QColor(C_ACCENT_G))
                    painter.drawEllipse(position, 3, 3)
                    previous = position
                    if len(points) == 1:
                        painter.setPen(QColor(C_TEXT))
                        painter.drawText(QRectF(x - 45, y - 20, 90, 16),
                                         Qt.AlignmentFlag.AlignCenter, f"{score:.3g}%")
                self._hit_points.append((position, point['tooltip']))
            if series.get('xlabel'):
                painter.setFont(QFont("Segoe UI", 8))
                painter.setPen(QColor(C_TEXT2))
                painter.drawText(QRectF(chart.left(), top + height - 16,
                                        chart.width(), 16),
                                 Qt.AlignmentFlag.AlignCenter, series['xlabel'])
        painter.end()
