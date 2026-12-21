"""Read coordinates in image pixels while viewing a stabilized close-up of the mouse."""

import math
from functools import partial

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...common.fields import Dropdown
from .legacy import LABELS, NAME_TO_IDX, POINT_COLORS, SKELETON, qpixmap_from_bgr

_COLORS = [QColor(*bgr[::-1]) for bgr in POINT_COLORS]
_EDGES = [(NAME_TO_IDX[a], NAME_TO_IDX[b]) for a, b in SKELETON]
_TRACK_ACCENT = "#76e2db"


class _CloseUp(QWidget):
    def __init__(self, parent, select_point):
        super().__init__(parent)
        self.select_point = select_point
        self.setFixedHeight(126)
        self.setToolTip("Click a landmark to pin it. Rotation only affects the preview.")
        self.image = QPixmap()
        self.markers: dict[int, QPointF] = {}
        self.selected: int | None = None

    def show_frame(self, frame, points):
        self.markers.clear()
        self.image = QPixmap()
        if points:
            nose, tail = points.get(NAME_TO_IDX["nose tip"]), points.get(NAME_TO_IDX["tail base"])
            angle = math.atan2(nose[1] - tail[1], nose[0] - tail[0]) if nose and tail else 0
            transform = cv2.getRotationMatrix2D((0, 0), math.degrees(angle), 1)
            rotated = np.array(list(points.values())) @ transform[:, :2].T
            low, high = rotated.min(axis=0), rotated.max(axis=0)
            size = (540, 252)
            scale = min(12, *((np.array(size) - 58) / np.maximum(high - low, 1)))
            transform[:, :2] *= scale
            transform[:, 2] = (size - (low + high) * scale) / 2
            self.image = qpixmap_from_bgr(cv2.warpAffine(frame, transform, size))
            for index, (x, y) in points.items():
                self.markers[index] = QPointF(*(transform @ [x, y, 1]))
        self.update()

    def _positions(self):
        scale = min(self.width() / 540, self.height() / 252)
        origin = QPointF((self.width() - 540 * scale) / 2, (self.height() - 252 * scale) / 2)
        return {index: origin + pt * scale for index, pt in self.markers.items()}

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111a1c"))
        if not self.markers:
            painter.setPen(QColor("#b9c6c1"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No pose available")
            return
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRectF(0, 0, size.width(), size.height())
        target.moveCenter(QPointF(self.width() / 2, self.height() / 2))
        painter.drawPixmap(target, self.image, QRectF(self.image.rect()))
        pos = self._positions()
        painter.setPen(QPen(QColor("#a7e5ec"), 1.2))
        for a, b in _EDGES:
            if a in pos and b in pos:
                painter.drawLine(pos[a], pos[b])
        painter.setPen(QPen(QColor("#101011"), 1))
        for index, pt in pos.items():
            painter.setBrush(_COLORS[index])
            painter.drawEllipse(pt, 3, 3)
        if self.selected in pos:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#101011"), 4))
            painter.drawEllipse(pos[self.selected], 7, 7)
            painter.setPen(QPen(QColor(_TRACK_ACCENT), 2))
            painter.drawEllipse(pos[self.selected], 7, 7)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.markers:
            distance, index = min(
                (math.dist((pt.x(), pt.y()), (event.x(), event.y())), i)
                for i, pt in self._positions().items()
            )
            if distance <= 10:
                self.select_point(index)


class PoseDetail(QWidget):
    selectionChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected_index: int | None = 0
        self.points: dict[int, tuple[float, float]] = {}
        self.offset = (0, 0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        title = QHBoxLayout()
        heading = QLabel("Pose detail")
        heading.setStyleSheet("font-weight:600;font-size:15px")
        self.frame = QLabel()
        title.addWidget(heading)
        title.addStretch()
        title.addWidget(self.frame)
        layout.addLayout(title)
        layout.addSpacing(8)
        self.preview = _CloseUp(self, self.select_point)
        layout.addWidget(self.preview)
        layout.addSpacing(8)
        basis = QHBoxLayout()
        basis.addWidget(QLabel("Coordinates"))
        basis.addStretch()
        self.units = Dropdown()
        self.units.addItems(["Source pixels", "ROI pixels"])
        self.units.setAccessibleName("Coordinate system")
        self.units.setToolTip("Coordinates relative to the top left of the source or applied ROI.")
        basis.addWidget(self.units)
        layout.addLayout(basis)
        self.rows = []
        self.values = []
        for i, label in enumerate(["Landmark", *LABELS], -1):
            row = QPushButton()
            row.setObjectName("poseRow")
            row.setFixedHeight(28)
            row.setStyleSheet("""
                QPushButton#poseRow {min-height:27px; background:#faf9f1; border:none; border-bottom:1px solid #b9c6c1; border-radius:0; margin:0; padding:0;}
                QPushButton#poseRow:hover:enabled, QPushButton#poseRow:checked {background:#d9ece8;}
                QPushButton#poseRow:focus {border:1px solid #006e72;}
                QPushButton#poseRow QLabel {background:transparent; border:none; font-size:12px;}
                QPushButton#poseRow QLabel:disabled {color:#5f6e6c;}
            """)
            line = QHBoxLayout(row)
            line.setContentsMargins(4, 0, 4, 0)
            if i >= 0:
                dot = QLabel()
                dot.setFixedSize(8, 8)
                dot.setStyleSheet(f"background:{_COLORS[i].name()};border-radius:4px")
                line.addWidget(dot)
                row.setCheckable(True)
                row.setAccessibleName(f"Pin {label}")
                row.clicked.connect(partial(self.select_point, i))
                self.rows.append(row)
            else:
                row.setEnabled(False)
            line.addWidget(QLabel(label.capitalize()), 1)
            x, y = QLabel("X"), QLabel("Y")
            for cell in (x, y):
                cell.setAlignment(
                    Qt.Alignment(Qt.AlignmentFlag.AlignRight) | Qt.AlignmentFlag.AlignVCenter
                )
                cell.setFixedWidth(58)
                line.addWidget(cell)
            for cell in row.findChildren(QLabel):
                cell.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            if i >= 0:
                self.values.append((x, y))
            layout.addWidget(row)
        layout.addStretch()
        self.pin_bar = QWidget()
        bar = QHBoxLayout(self.pin_bar)
        bar.setContentsMargins(16, 8, 16, 8)
        self.pin_text = QLabel()
        self.pin_text.setStyleSheet("font-size:12px;color:#006e72")
        bar.addWidget(self.pin_text, 1)
        self.unpin = QPushButton("Unpin")
        self.unpin.setObjectName("compact")
        self.unpin.clicked.connect(lambda: self.select_point(None))
        bar.addWidget(self.unpin)
        self.units.currentIndexChanged.connect(self._refresh)
        self.clear()

    def clear(self):
        self.set_pose(None, None, None, None, 0, (0, 0))

    def set_pose(self, frame_bgr, frame_idx, kxy, kcf, threshold, offset):
        self.frame.setText("" if frame_idx is None else f"Frame {frame_idx + 1:,}")
        self.offset = offset
        self.points.clear()
        if frame_bgr is not None and kxy is not None:
            height, width = frame_bgr.shape[:2]
            for i, point in enumerate(kxy[: len(LABELS)]):
                if kcf is not None and (
                    i >= len(kcf) or not math.isfinite(kcf[i]) or kcf[i] < threshold
                ):
                    continue
                x, y = map(float, point[:2])
                if 0 <= x < width and 0 <= y < height:
                    self.points[i] = (x, y)
        self.preview.show_frame(frame_bgr, self.points)
        self._refresh()

    def select_point(self, index):
        self.selected_index = None if self.selected_index == index else index
        self._refresh()
        self.selectionChanged.emit()

    def _refresh(self):
        self.preview.selected = self.selected_index
        self.preview.update()
        source = self.units.currentIndex() == 0
        dx, dy = self.offset if source else (0, 0)
        pin = "Select a landmark to pin it."
        for i, (cell_x, cell_y) in enumerate(self.values):
            if i in self.points:
                x, y = self.points[i]
                text_x, text_y = f"{x + dx:.1f}", f"{y + dy:.1f}"
            else:
                text_x = text_y = "—"
            cell_x.setText(text_x)
            cell_y.setText(text_y)
            self.rows[i].setChecked(i == self.selected_index)
            if i == self.selected_index:
                units = "Source" if source else "ROI"
                pin = f"{LABELS[i].capitalize()}    ·    {units} px\nX  {text_x}     Y  {text_y}"
        self.pin_text.setText(pin)
        self.unpin.setVisible(self.selected_index is not None)
