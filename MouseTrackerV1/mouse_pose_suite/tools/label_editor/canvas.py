from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QWidget

from ...common import styles
from ...common.labels import detect_schema_from_kpt_count


class PoseCanvas(QWidget):
    imageClicked = pyqtSignal(int, float, float)  # button, image x, image y

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 180)
        self.setMouseTracking(True)
        self.image = QImage()
        self.pixmap = QPixmap()
        self.points: Dict[str, List[Optional[Tuple[float, float]]]] = {}
        self.ghost_points: Dict[str, List[Optional[Tuple[float, float]]]] = {}
        self.selected_mouse = ""
        self.selected_kpt = -1
        self.show_hud = True
        self.ghost_enabled = False
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self._panning = False
        self._pan_start = QPointF()
        self.boxes = {}

    def set_image(self, image: QImage) -> None:
        self.image = image.copy() if not image.isNull() else QImage()
        self.pixmap = QPixmap.fromImage(self.image) if not self.image.isNull() else QPixmap()
        self.update()

    def set_annotation(self, points, selected_mouse="", selected_kpt=-1, ghost_points=None):
        self.points = points or {}
        self.selected_mouse = selected_mouse or ""
        self.selected_kpt = int(selected_kpt)
        self.ghost_points = ghost_points or {}
        self.update()

    def fit(self):
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self.update()

    def _transform(self):
        if self.image.isNull():
            return 1.0, 0.0, 0.0
        iw, ih = self.image.width(), self.image.height()
        base = min(max(1, self.width()) / max(1, iw), max(1, self.height()) / max(1, ih))
        scale = base * self.zoom
        dw, dh = iw * scale, ih * scale
        ox = (self.width() - dw) / 2 + self.pan.x()
        oy = (self.height() - dh) / 2 + self.pan.y()
        return scale, ox, oy

    def image_to_view(self, x, y):
        s, ox, oy = self._transform()
        return ox + x * s, oy + y * s

    def view_to_image(self, x, y):
        s, ox, oy = self._transform()
        if s <= 0:
            return None
        ix, iy = (x - ox) / s, (y - oy) / s
        if self.image.isNull() or not (0 <= ix < self.image.width() and 0 <= iy < self.image.height()):
            return None
        return float(ix), float(iy)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(styles.colors.window))
        if self.image.isNull():
            p.setPen(QColor(styles.colors.secondary))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a project to begin")
            return
        s, ox, oy = self._transform()
        target = QRectF(ox, oy, self.image.width()*s, self.image.height()*s)
        p.drawPixmap(target, self.pixmap, QRectF(self.pixmap.rect()))
        if self.ghost_enabled:
            self._draw_points(p, self.ghost_points, ghost=True)
        self._draw_points(p, self.points, ghost=False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 200, 70), 2))
        for box in self.boxes.values():
            if box:
                x1, y1 = self.image_to_view(box[0], box[1])
                x2, y2 = self.image_to_view(box[2], box[3])
                p.drawRect(QRectF(x1, y1, x2-x1, y2-y1))

    def _draw_points(self, p: QPainter, data, ghost=False):
        alpha = 90 if ghost else 255
        for mi, (mouse, pts) in enumerate(sorted(data.items())):
            schema = detect_schema_from_kpt_count(len(pts))
            pen = QPen(QColor(120, 180, 255, alpha), 2 if not ghost else 1)
            p.setPen(pen)
            for a, b in schema.skeleton:
                if a < len(pts) and b < len(pts) and pts[a] is not None and pts[b] is not None:
                    ax, ay = self.image_to_view(*pts[a]); bx, by = self.image_to_view(*pts[b]); p.drawLine(QPointF(ax,ay),QPointF(bx,by))
            for i, pt in enumerate(pts):
                if pt is None: continue
                x, y = self.image_to_view(*pt)
                selected = (not ghost and mouse == self.selected_mouse and i == self.selected_kpt)
                col = QColor(255, 210, 70, alpha) if selected else QColor(80, 230, 150, alpha)
                p.setPen(QPen(QColor(0,0,0,alpha), 1)); p.setBrush(col); r = 7 if selected else 5
                p.drawEllipse(QPointF(x,y),r,r)
                if self.show_hud and not ghost:
                    p.setPen(QColor(245,245,245,alpha)); p.drawText(QPointF(x+7,y-7), str(i+1))

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        self.zoom = max(0.25, min(8.0, self.zoom * (1.15 ** steps)))
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._panning = True; self._pan_start = QPointF(event.pos()); return
        pt = self.view_to_image(event.x(), event.y())
        if pt is not None and event.button() in (Qt.LeftButton, Qt.RightButton):
            self.imageClicked.emit(int(event.button()), pt[0], pt[1])

    def mouseMoveEvent(self, event):
        if self._panning:
            cur = QPointF(event.pos()); self.pan += cur - self._pan_start; self._pan_start = cur; self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._panning = False
