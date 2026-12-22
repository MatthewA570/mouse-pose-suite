"""Tracker's inclusive video range, filmstrip and observed speed history."""

from __future__ import annotations

import math

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QWidget

from ...common import styles


def _timestamp(seconds: float) -> str:
    minutes, centiseconds = divmod(round(seconds * 100), 6000)
    hours, minutes = divmod(minutes, 60)
    prefix = f"{hours:02d}:" if hours else ""
    return f"{prefix}{minutes:02d}:{centiseconds / 100:05.2f}"


class RangeTimeline(QWidget):
    ROW_STEP = 36
    RULER_HEIGHT = 32

    rangeChanged = pyqtSignal(int, int)
    scrubChanged = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.minimum = self.maximum = 0
        self.left_value = self.right_value = self.playhead_value = 0
        self.drag_target = None
        self.thumbs: list[QPixmap] = []
        self.fps = 0.0
        self._speeds: dict[int, float] = {}
        self._peaks: dict[int, float] = {}
        self.timeline_font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        if "Menlo" in QFontDatabase().families():
            self.timeline_font = QFont("Menlo")
        self.timeline_font.setPixelSize(11)
        self.setFixedHeight(self.RULER_HEIGHT + 3 * self.ROW_STEP)
        self.setMouseTracking(True)
        self.setAccessibleName("Video selection and playback position")
        self.setToolTip(
            "Drag either end of the filmstrip to trim. Click the ruler to seek.\n"
            "Speed in px/s shows analyzed frames only, scaled to the highest observed speed."
        )

    def set_fps(self, fps):
        self.fps = float(fps) if math.isfinite(fps) and fps > 0 else 0.0
        self.update()

    def setRange(self, a, b):
        self.minimum = int(a)
        self.maximum = max(self.minimum, int(b))
        self.clear_speeds()
        self.setSelection(self.left_value, self.right_value)

    def setSelection(self, a, b):
        self.left_value = max(self.minimum, min(int(a), self.maximum))
        self.right_value = min(self.maximum, max(int(b), self.left_value))
        self.setPlayhead(self.playhead_value)

    def setPlayhead(self, v):
        self.playhead_value = max(self.left_value, min(int(v), self.right_value))
        self.update()

    def setThumbnails(self, thumbnails):
        self.thumbs = [
            pix.scaled(
                240,
                120,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            if pix and not pix.isNull()
            else QPixmap()
            for pix in thumbnails or []
        ]
        self.update()

    def strip_rect(self):
        return QRectF(112, self.RULER_HEIGHT, max(1, self.width() - 128), 40)

    def slider_rect(self):
        strip = self.strip_rect()
        return QRectF(strip.left(), strip.center().y() + self.ROW_STEP - 14, strip.width(), 28)

    def value_to_x(self, v):
        rect = self.strip_rect()
        span = max(1, self.maximum - self.minimum)
        return rect.left() + (v - self.minimum) * rect.width() / span

    def x_to_value(self, x):
        rect = self.strip_rect()
        ratio = max(0, min(1, (x - rect.left()) / rect.width()))
        return self.minimum + round(ratio * (self.maximum - self.minimum))

    def clear_speeds(self):
        self._speeds.clear()
        self._peaks.clear()
        self.update()

    def record_speed(self, frame_idx: int, speed: float | None):
        if not self.minimum <= frame_idx <= self.maximum:
            return
        if speed is None or not math.isfinite(speed) or speed < 0:
            speed = None
        old = self._speeds.get(frame_idx)
        if old == speed:
            return
        x = round(self.value_to_x(frame_idx))
        if speed is None:
            del self._speeds[frame_idx]
        else:
            self._speeds[frame_idx] = speed
        if old is not None and old == self._peaks.get(x) and (speed is None or speed < old):
            self._peaks.clear()
        elif self._peaks and speed is not None:
            self._peaks[x] = max(speed, self._peaks.get(x, 0))
        self.update()

    def resizeEvent(self, event):
        self._peaks.clear()
        super().resizeEvent(event)

    def _handle_at(self, x, y):
        strip = self.strip_rect()
        if not strip.top() <= y <= strip.bottom() or self.minimum == self.maximum:
            return None
        left = abs(x - self.value_to_x(self.left_value))
        right = abs(x - self.value_to_x(self.right_value))
        if min(left, right) > 10:
            return None
        return "left" if left <= right else "right"

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.minimum == self.maximum:
            return
        x = event.x()
        if x < self.strip_rect().left() - 10 or event.y() > self.slider_rect().bottom():
            return
        self.drag_target = self._handle_at(x, event.y()) or "playhead"
        if self.drag_target == "playhead":
            self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event):
        if not self.drag_target:
            handle = self._handle_at(event.x(), event.y())
            self.setCursor(Qt.CursorShape.SizeHorCursor if handle else Qt.CursorShape.ArrowCursor)
            return
        v = self.x_to_value(event.x())
        if self.drag_target == "playhead":
            self.setPlayhead(v)
            self.scrubChanged.emit(self.playhead_value)
            return
        if self.drag_target == "left":
            self.setSelection(min(v, self.right_value - 1), self.right_value)
        else:
            self.setSelection(self.left_value, max(v, self.left_value + 1))
        self.rangeChanged.emit(self.left_value, self.right_value)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_target = None

    def _paint_speeds(self, p, left, right):
        rect = self.slider_rect()
        p.fillRect(rect, QColor(styles.colors.selected))
        if not self._speeds:
            return
        if not self._peaks:
            for frame, speed in self._speeds.items():
                x = round(self.value_to_x(frame))
                self._peaks[x] = max(speed, self._peaks.get(x, 0))
        peak = max(self._peaks.values()) or 1
        for x, speed in self._peaks.items():
            height = max(2, round(speed / peak * rect.height()))
            color = (
                QColor(styles.colors.link) if left <= x <= right else QColor(styles.colors.muted)
            )
            p.fillRect(x, int(rect.bottom()) - height, 1, height, color)

    def _paint_ruler(self, p, strip):
        p.setPen(QColor(styles.colors.muted))
        ticks = max(1, min(self.maximum - self.minimum, int(strip.width() // 110)))
        for i in range(ticks + 1 if self.minimum != self.maximum else 1):
            frame = self.minimum + round((self.maximum - self.minimum) * i / ticks)
            label = _timestamp(frame / self.fps) if self.fps else str(frame)
            width = p.fontMetrics().horizontalAdvance(label)
            x = self.value_to_x(frame)
            start = max(strip.left(), min(x - width / 2, strip.right() - width))
            p.drawText(
                QRectF(start, 0, width + 1, strip.top()), Qt.AlignmentFlag.AlignVCenter, label
            )
        p.setPen(QColor(styles.colors.ticks))
        for i in range(ticks * 10 + 1):
            x = strip.left() + i * strip.width() / (ticks * 10)
            tick = 7 if i % 10 == 0 else 4
            p.drawLine(QPointF(x, strip.top() - tick), QPointF(x, strip.top()))

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(styles.colors.toolbar))
        p.setFont(self.timeline_font)
        p.setPen(QColor(styles.colors.border))
        strip = self.strip_rect()
        speed = self.slider_rect()
        divider = int(strip.left()) - 16
        p.drawLine(divider, 0, divider, int(speed.bottom()))
        p.setPen(QColor(styles.colors.text))
        fps = f"{self.fps:.2f} fps" if self.fps else "Video"
        align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        ruler = QRectF(strip.left(), 0, strip.width(), strip.top())
        for label, row in ((fps, ruler), ("Filmstrip", strip), ("Speed", speed)):
            p.drawText(QRectF(16, row.top(), divider - 16, row.height()), align, label)
        p.fillRect(strip, QColor(styles.colors.track))
        if not self.fps and not self.thumbs and self.maximum == self.minimum:
            p.fillRect(speed, QColor(styles.colors.track))
            p.setPen(QColor(styles.colors.muted))
            p.drawText(strip, Qt.AlignmentFlag.AlignCenter, "Open a video to inspect frames")
            return
        self._paint_ruler(p, strip)
        for i, pix in enumerate(self.thumbs):
            if pix.isNull():
                continue
            width = strip.width() / len(self.thumbs)
            scale = min(max(1, width - 1) / pix.width(), strip.height() / pix.height())
            target = QRectF(0, 0, pix.width() * scale, pix.height() * scale)
            target.moveCenter(QPointF(strip.left() + (i + 0.5) * width, strip.center().y()))
            p.drawPixmap(target, pix, QRectF(pix.rect()))

        left, right = (round(self.value_to_x(v)) for v in (self.left_value, self.right_value))
        shade = QColor(0, 0, 0, 155)
        p.fillRect(QRectF(strip.left(), strip.top(), left - strip.left(), strip.height()), shade)
        p.fillRect(QRectF(right, strip.top(), strip.right() - right, strip.height()), shade)
        self._paint_speeds(p, left, right)
        accent = QColor(styles.colors.accent)
        p.setPen(QPen(accent, 2))
        p.drawRect(QRectF(left, strip.top(), right - left, strip.height()))
        for x in (left, right):
            p.fillRect(QRectF(x - 3, strip.top() - 1, 6, strip.height() + 2), accent)
        x = round(self.value_to_x(self.playhead_value))
        p.drawLine(x, int(strip.top()) - 6, x, int(speed.bottom()))
        p.fillRect(x - 4, int(strip.top()) - 8, 8, 6, accent)

        p.setPen(QColor(styles.colors.text))
        start, end = self.left_value, self.right_value
        if self.fps:
            start, end = _timestamp(start / self.fps), _timestamp(end / self.fps)
        footer = QRectF(16, 3 * self.ROW_STEP, self.width() - 32, self.RULER_HEIGHT)
        p.drawText(footer, align, f"In  {start}    Out  {end}")
        count = self.right_value - self.left_value + 1
        p.drawText(
            footer,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{count:,} frame{'s' if count != 1 else ''} selected",
        )
