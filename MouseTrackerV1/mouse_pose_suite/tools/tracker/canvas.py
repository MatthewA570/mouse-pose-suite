"""Tracker-only preview interactions. Keep pins and zoom out of the source pixels."""

from math import hypot

from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QPainter, QPen

from .legacy import LABELS, RoiVideoCanvas


class TrackerCanvas(RoiVideoCanvas):
    def __init__(self, detail, zone_picked):
        super().__init__()
        self.zone_picked = zone_picked
        self.detail = detail
        self.detail.selectionChanged.connect(self.update)
        self.zoom = 1.0
        self.pan = QPoint()
        self._pan_origin = None

    def set_zoom(self, factor):
        self.zoom = max(1.0, min(4.0, factor))
        if self.zoom == 1:
            self.pan = QPoint()
        self.update()

    def calc_display(self, sw, sh):
        super().calc_display(sw, sh)
        if self.zoom == 1:
            return
        self.disp_w = round(self.disp_w * self.zoom)
        self.disp_h = round(self.disp_h * self.zoom)
        dx = (self.width() - self.disp_w) // 2
        dy = (self.height() - self.disp_h) // 2
        self.pan = QPoint(
            min(max(0, -dx), max(min(0, dx), self.pan.x())),
            min(max(0, -dy), max(min(0, dy), self.pan.y())),
        )
        self.off_x, self.off_y = dx + self.pan.x(), dy + self.pan.y()

    def hit_inside(self, pos):
        if self.crop == [0, 0, self.frame_w, self.frame_h]:
            return False
        return super().hit_inside(pos)

    def zone_select_or_move_mouse_press(self, event):
        if self.edit_enabled:
            return False
        handled = super().zone_select_or_move_mouse_press(event)
        if handled:
            self.zone_picked()
        return handled

    def mousePressEvent(self, event):
        if self.zoom > 1 and (
            event.button() == Qt.MouseButton.MiddleButton
            or (
                event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() & Qt.KeyboardModifier.AltModifier
            )
        ):
            self._pan_origin = event.pos() - self.pan
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if (
            event.button() == Qt.MouseButton.LeftButton
            and not self.zone_draw_enabled
            and not self.edit_enabled
            and self.frame_bgr is not None
        ):
            hits = []
            for index, point in self.detail.points.items():
                x, y = self.img_to_view(*point)
                hits.append((hypot(x - event.x(), y - event.y()), index))
            if hits and min(hits)[0] <= 9:
                self.detail.select_point(min(hits)[1])
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan_origin is not None:
            self.pan = event.pos() - self._pan_origin
            self.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pan_origin is not None:
            self._pan_origin = None
            self.unsetCursor()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        if self.frame_bgr is None:
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#111a1c"))
            painter.setPen(QColor("#bcbcc1"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Open a video or choose a webcam to begin",
            )
            return
        super().paintEvent(event)
        index = self.detail.selected_index
        if index is None or index not in self.detail.points:
            return
        x, y = self.img_to_view(*self.detail.points[index])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        for color, width in (("#090909", 4), ("#76e2db", 2)):
            painter.setPen(QPen(QColor(color), width))
            painter.drawEllipse(QPointF(x, y), 9, 9)
        text = LABELS[index].capitalize()
        width = painter.fontMetrics().horizontalAdvance(text) + 14
        left = x + 16 if x + width + 16 < self.width() else x - width - 16
        label = QRectF(left, y - 28 if y >= 28 else y + 6, width, 22)
        painter.fillRect(label, QColor("#101011"))
        painter.drawText(label, Qt.AlignmentFlag.AlignCenter, text)
