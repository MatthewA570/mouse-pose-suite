#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single Mouse Pose Tracking Tool - Zone V10 Group-Aware Export.

This is the complete single-file tracker. The tracker, ROI, live YOLO inference,
standing/rearing heuristic, timeline, webcam recording, annotated/raw video and
CSV export are retained. This revision preserves the existing tracker and updates the requested Zone UI; Image Adjustments and custom Output Size are removed:
- choose Draw Method before New Zone
- Rectangle/Square/Circle/Ellipse/Triangle/Polygon/Free-hand
- Polygon: left-click vertices, double-click to close
- Free-hand: hold left mouse button, draw, release to close
- stable unique zone IDs and unique display names
- Photoshop/Figma-like Layers tree with Zone groups
- right-click Group/Ungroup/Rename and drag-to-reorder/group
- dragging one grouped zone moves the entire group
"""

import os
import sys
import csv
import json
import math
import traceback
import queue
import uuid
import colorsys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple

for k in [
    "QT_QPA_PLATFORM_PLUGIN_PATH",
    "QT_PLUGIN_PATH",
    "QT_QPA_FONTDIR",
    "QT_QPA_PLATFORMTHEME",
]:
    os.environ.pop(k, None)

import cv2
import numpy as np
from mouse_pose_suite.common.torch_compat import load_model as YOLO

from ...common.pose_csv import KPT_CSV_HEADER, keypoint_csv_values, spreadsheet_cell

PYQT_VER = 5
try:
    from PyQt5.QtCore import Qt, QTimer, QRectF, QPointF, pyqtSignal, QThread
    from PyQt5.QtGui import (
        QImage, QPixmap, QPainter, QColor, QPen, QFont, QBrush,
        QKeySequence, QPolygonF
    )
    from PyQt5.QtWidgets import (
        QApplication, QWidget, QLabel, QPushButton, QFileDialog, QMessageBox,
        QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QGroupBox,
        QSizePolicy, QCheckBox, QLineEdit, QTextEdit, QProgressBar,
        QSplitter, QSlider, QSpinBox, QComboBox, QShortcut, QScrollArea,
        QColorDialog, QListWidget, QListWidgetItem, QTreeWidget, QTreeWidgetItem, QMenu, QHeaderView, QDialog,
        QDialogButtonBox, QInputDialog, QAbstractItemView, QStyle
    )
except ImportError:
    PYQT_VER = 6
    from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF, pyqtSignal, QThread
    from PyQt6.QtGui import (
        QImage, QPixmap, QPainter, QColor, QPen, QFont, QBrush,
        QKeySequence, QPolygonF
    )
    from PyQt6.QtWidgets import (
        QApplication, QWidget, QLabel, QPushButton, QFileDialog, QMessageBox,
        QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QGroupBox,
        QSizePolicy, QCheckBox, QLineEdit, QTextEdit, QProgressBar,
        QSplitter, QSlider, QSpinBox, QComboBox, QShortcut, QScrollArea,
        QColorDialog, QListWidget, QListWidgetItem, QTreeWidget, QTreeWidgetItem, QMenu, QHeaderView, QDialog,
        QDialogButtonBox, QInputDialog, QAbstractItemView, QStyle
    )


def is_qt6():
    return PYQT_VER == 6


def align_center():
    return Qt.AlignmentFlag.AlignCenter if is_qt6() else Qt.AlignCenter


def align_left_vcenter():
    return (
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        if is_qt6() else (Qt.AlignLeft | Qt.AlignVCenter)
    )


def orient_horizontal():
    return Qt.Orientation.Horizontal if is_qt6() else Qt.Horizontal


def left_button():
    return Qt.MouseButton.LeftButton if is_qt6() else Qt.LeftButton


def keep_aspect():
    return Qt.AspectRatioMode.KeepAspectRatio if is_qt6() else Qt.KeepAspectRatio


def smooth_transform():
    return Qt.TransformationMode.SmoothTransformation if is_qt6() else Qt.SmoothTransformation


def no_pen():
    return Qt.PenStyle.NoPen if is_qt6() else Qt.NoPen


def qt_user_role(offset=0):
    base = int(Qt.ItemDataRole.UserRole) if is_qt6() else int(Qt.UserRole)
    return base + int(offset)


def qt_checked():
    return Qt.CheckState.Checked if is_qt6() else Qt.Checked


def qt_unchecked():
    return Qt.CheckState.Unchecked if is_qt6() else Qt.Unchecked


def qt_custom_context_menu():
    return Qt.ContextMenuPolicy.CustomContextMenu if is_qt6() else Qt.CustomContextMenu


def clamp(v, lo, hi):
    return max(lo, min(v, hi))


def safe_release(cap):
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}" if h > 0 else f"{m:02d}:{s:05.2f}"


def qpixmap_from_bgr(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(
        rgb.data, w, h, ch * w,
        QImage.Format.Format_RGB888 if is_qt6() else QImage.Format_RGB888,
    )
    return QPixmap.fromImage(qimg.copy())


def fit_ratio(dx, dy, ratio):
    dx = max(2, int(round(dx)))
    dy = max(2, int(round(dy)))
    dy_from_dx = int(round(dx / ratio))
    dx_from_dy = int(round(dy * ratio))
    if abs(dy_from_dx - dy) <= abs(dx_from_dy - dx):
        dy = max(2, dy_from_dx)
    else:
        dx = max(2, dx_from_dy)
    return dx, dy


LABELS = [
    "nose tip", "right ear", "left ear", "neck", "right side body",
    "left side body", "tail base", "middle tail", "end tail",
]
SKELETON = [
    ("nose tip", "right ear"), ("nose tip", "left ear"),
    ("right ear", "neck"), ("left ear", "neck"),
    ("neck", "right side body"), ("neck", "left side body"),
    ("right side body", "left side body"),
    ("right side body", "tail base"), ("left side body", "tail base"),
    ("tail base", "middle tail"), ("middle tail", "end tail"),
]
NAME_TO_IDX = {n: i for i, n in enumerate(LABELS)}
POINT_COLORS = [
    (0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0),
    (0, 128, 255), (255, 0, 0), (0, 0, 255), (255, 255, 255),
    (180, 180, 180),
]

DEFAULT_ZONE_OUTSIDE = "Outside"
DEFAULT_ZONE_MISSING = "Missing"


@dataclass
class AnalysisZone:
    label: str
    shape: str
    bbox: Tuple[int, int, int, int]
    color: Tuple[int, int, int] = (255, 82, 82)
    alpha: int = 85
    enabled: bool = True
    points: Optional[List[Tuple[float, float]]] = None
    zone_id: str = ""
    group_id: str = ""
    group_name: str = ""

    def __post_init__(self):
        if not self.zone_id:
            self.zone_id = f"zone_{uuid.uuid4().hex[:12]}"
        self.shape = normalize_zone_shape_name(self.shape)
        if self.points is not None:
            cleaned = []
            for p in self.points:
                try:
                    x, y = float(p[0]), float(p[1])
                    if np.isfinite(x) and np.isfinite(y):
                        cleaned.append((x, y))
                except Exception:
                    pass
            self.points = cleaned or None

    def normalized_bbox(self):
        if self.points:
            xs = [p[0] for p in self.points]
            ys = [p[1] for p in self.points]
            if xs and ys:
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                if x2 <= x1:
                    x2 = x1 + 1
                if y2 <= y1:
                    y2 = y1 + 1
                return (
                    int(math.floor(x1)), int(math.floor(y1)),
                    int(math.ceil(x2)), int(math.ceil(y2)),
                )
        x1, y1, x2, y2 = self.bbox
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return int(x1), int(y1), int(x2), int(y2)

    def clone(self):
        return AnalysisZone(
            label=str(self.label), shape=str(self.shape),
            bbox=tuple(int(v) for v in self.bbox),
            color=tuple(int(v) for v in self.color), alpha=int(self.alpha),
            enabled=bool(self.enabled),
            points=None if self.points is None else [(float(x), float(y)) for x, y in self.points],
            zone_id=str(self.zone_id), group_id=str(self.group_id),
            group_name=str(self.group_name),
        )


def normalize_zone_shape_name(shape: str) -> str:
    text = (shape or "rectangle").strip().lower()
    mapping = {
        "rectangle": "rectangle", "rect": "rectangle", "矩形": "rectangle", "長方形": "rectangle",
        "square": "square", "正方形": "square",
        "circle": "circle", "圓形": "circle",
        "ellipse": "ellipse", "oval": "ellipse", "橢圓形": "ellipse", "椭圆形": "ellipse",
        "triangle": "triangle", "三角形": "triangle",
        "polygon": "polygon", "多邊形": "polygon", "多边形": "polygon",
        "free-hand": "freehand", "freehand": "freehand", "free hand": "freehand",
        "自由手繪": "freehand", "自由手绘": "freehand",
    }
    return mapping.get(text, "rectangle")


def zone_shape_display_name(shape: str) -> str:
    return {
        "rectangle": "Rectangle", "square": "Square", "circle": "Circle",
        "ellipse": "Ellipse", "triangle": "Triangle", "polygon": "Polygon",
        "freehand": "Free-hand",
    }.get(normalize_zone_shape_name(shape), "Rectangle")


def normalize_zone_bbox(x1, y1, x2, y2, frame_w, frame_h, shape="rectangle"):
    shape = normalize_zone_shape_name(shape)
    if shape in ("square", "circle"):
        dx, dy = x2 - x1, y2 - y1
        side = max(2, int(round(max(abs(dx), abs(dy)))))
        x2 = x1 + (side if dx >= 0 else -side)
        y2 = y1 + (side if dy >= 0 else -side)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = clamp(int(round(x1)), 0, max(0, int(frame_w) - 2))
    y1 = clamp(int(round(y1)), 0, max(0, int(frame_h) - 2))
    x2 = clamp(int(round(x2)), x1 + 2, int(frame_w))
    y2 = clamp(int(round(y2)), y1 + 2, int(frame_h))
    return x1, y1, x2, y2


def triangle_points_from_bbox(bbox):
    x1, y1, x2, y2 = bbox
    return np.array([
        [(x1 + x2) / 2.0, y1], [x2, y2], [x1, y2]
    ], dtype=np.float32)


def rectangle_points_from_bbox(bbox):
    x1, y1, x2, y2 = bbox
    return [(float(x1), float(y1)), (float(x2), float(y1)),
            (float(x2), float(y2)), (float(x1), float(y2))]


def zone_polygon_points(zone: AnalysisZone):
    shape = normalize_zone_shape_name(zone.shape)
    if shape in ("polygon", "freehand"):
        return np.asarray(zone.points, dtype=np.float32) if zone.points and len(zone.points) >= 3 else None
    if shape == "triangle":
        return triangle_points_from_bbox(zone.normalized_bbox())
    if shape in ("rectangle", "square"):
        return np.asarray(rectangle_points_from_bbox(zone.normalized_bbox()), dtype=np.float32)
    return None


def simplify_freehand_points(points, frame_w: int, frame_h: int):
    if not points or len(points) < 3:
        return []
    arr = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    arr[:, 0, 0] = np.clip(arr[:, 0, 0], 0, max(0, frame_w - 1))
    arr[:, 0, 1] = np.clip(arr[:, 0, 1], 0, max(0, frame_h - 1))
    perimeter = float(cv2.arcLength(arr, True))
    epsilon = max(0.75, perimeter * 0.0025)
    approx = cv2.approxPolyDP(arr, epsilon, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = arr.reshape(-1, 2)
    out = []
    for x, y in approx:
        p = (float(x), float(y))
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= 1.0:
            out.append(p)
    return out if len(out) >= 3 else []


def point_in_zone(zone: AnalysisZone, x: float, y: float) -> bool:
    if zone is None or not getattr(zone, "enabled", True):
        return False
    try:
        x, y = float(x), float(y)
        if not np.isfinite(x) or not np.isfinite(y):
            return False
    except Exception:
        return False
    shape = normalize_zone_shape_name(zone.shape)
    x1, y1, x2, y2 = zone.normalized_bbox()
    if shape in ("rectangle", "square"):
        return x1 <= x <= x2 and y1 <= y <= y2
    if shape in ("ellipse", "circle"):
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rx, ry = max(1.0, (x2 - x1) / 2.0), max(1.0, (y2 - y1) / 2.0)
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
    pts = zone_polygon_points(zone)
    return bool(pts is not None and len(pts) >= 3 and cv2.pointPolygonTest(pts, (x, y), False) >= 0)


def effective_zone_label(zone: AnalysisZone) -> str:
    """Return the CSV/analysis label for a Zone.

    Grouped Zones intentionally collapse to the Group name. This keeps CSV
    output at the behavioral Group level instead of leaking child Zone names.
    Ungrouped Zones keep their own label.
    """
    if zone is None:
        return DEFAULT_ZONE_OUTSIDE
    group_name = (getattr(zone, "group_name", "") or "").strip()
    if group_name:
        return group_name
    return (getattr(zone, "label", "") or "Zone").strip() or "Zone"


def classify_point_zone(point, zones: List[AnalysisZone]) -> str:
    if point is None:
        return DEFAULT_ZONE_MISSING
    try:
        x, y = float(point[0]), float(point[1])
    except Exception:
        return DEFAULT_ZONE_MISSING
    if not np.isfinite(x) or not np.isfinite(y):
        return DEFAULT_ZONE_MISSING
    for z in zones or []:
        if point_in_zone(z, x, y):
            return effective_zone_label(z)
    return DEFAULT_ZONE_OUTSIDE


def rgb_to_bgr(rgb):
    r, g, b = rgb
    return int(b), int(g), int(r)


def draw_zones_cv2(frame: np.ndarray, zones: List[AnalysisZone], show_label: bool = True):
    """Draw Zones efficiently using bbox-local alpha blending.

    The old implementation copied and blended the entire frame once per Zone.
    This version limits temporary allocations and addWeighted() to the Zone's
    own bounding rectangle, which scales much better with large video frames
    and many Zones while preserving the same visual result.
    """
    if frame is None or not zones:
        return frame
    h, w = frame.shape[:2]
    for zone in reversed(zones):
        if not zone.enabled:
            continue
        x1, y1, x2, y2 = zone.normalized_bbox()
        x1 = int(clamp(x1, 0, max(0, w - 1)))
        y1 = int(clamp(y1, 0, max(0, h - 1)))
        x2 = int(clamp(x2, x1 + 1, w))
        y2 = int(clamp(y2, y1 + 1, h))
        if x2 <= x1 or y2 <= y1:
            continue

        color = rgb_to_bgr(zone.color)
        alpha = float(clamp(float(zone.alpha) / 255.0, 0.0, 1.0))
        shape = normalize_zone_shape_name(zone.shape)

        # Work only inside the Zone's local bounding rectangle.
        rx1, ry1 = x1, y1
        rx2, ry2 = min(w, x2 + 1), min(h, y2 + 1)
        roi = frame[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            continue
        overlay = roi.copy()
        local_w = roi.shape[1]
        local_h = roi.shape[0]

        if shape in ("rectangle", "square"):
            cv2.rectangle(overlay, (0, 0), (local_w - 1, local_h - 1), color, -1, lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        elif shape in ("ellipse", "circle"):
            center_local = (
                int(round((x1 + x2) / 2.0)) - rx1,
                int(round((y1 + y2) / 2.0)) - ry1,
            )
            axes = (
                max(1, int(round((x2 - x1) / 2.0))),
                max(1, int(round((y2 - y1) / 2.0))),
            )
            cv2.ellipse(overlay, center_local, axes, 0, 0, 360, color, -1, lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
            cv2.ellipse(
                frame,
                (center_local[0] + rx1, center_local[1] + ry1),
                axes, 0, 0, 360, color, 2, lineType=cv2.LINE_AA,
            )

        else:
            pts = zone_polygon_points(zone)
            if pts is not None and len(pts) >= 3:
                pts_i = np.rint(pts).astype(np.int32)
                pts_local = pts_i - np.array([[rx1, ry1]], dtype=np.int32)
                cv2.fillPoly(overlay, [pts_local], color, lineType=cv2.LINE_AA)
                cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
                cv2.polylines(frame, [pts_i], True, color, 2, lineType=cv2.LINE_AA)

        if show_label:
            label = (zone.label or "Zone").strip() or "Zone"
            tx, ty = x1 + 6, max(20, y1 + 22)
            cv2.putText(frame, label, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def save_zone_reference_image(
    path,
    frame: Optional[np.ndarray],
    zones: List[AnalysisZone],
) -> bool:
    """Save a clean PNG showing Zone names, Groups and relative positions.

    This is deliberately independent of the annotated tracking video. It uses
    the clean frame supplied by the caller and draws only Zones, so the file is
    useful later as a visual map of what Zone 01 / Zone 02 / Group 01 meant.

    Grouped Zones remain individually named in the image:
        Zone 01 [Group 01]
    while CSV classification still uses the effective Group label.
    """
    if frame is None or not zones:
        return False

    image = np.asarray(frame).copy()
    preview_zones = []
    for zone in zones:
        z = zone.clone()
        group = (getattr(z, "group_name", "") or "").strip()
        base = (getattr(z, "label", "") or "Zone").strip() or "Zone"
        if group:
            z.label = f"{base} [{group}]"
        else:
            z.label = base
        preview_zones.append(z)

    draw_zones_cv2(image, preview_zones, show_label=True)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # imencode().tofile() is Unicode-path safe on Windows, unlike some OpenCV
    # imwrite builds.
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        return False
    encoded.tofile(str(target))
    return target.exists() and target.stat().st_size > 0


def dialog_exec(dialog: QDialog) -> int:
    return dialog.exec() if is_qt6() else dialog.exec_()


class RegionEditDialog(QDialog):
    def __init__(self, zone: AnalysisZone, parent=None, title: str = "Edit Zone"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(430)
        self.color_rgb = tuple(int(c) for c in zone.color)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        hint = QLabel("Set the name, shape, color and transparency for this Zone.")
        hint.setWordWrap(True)
        root.addWidget(hint)
        form = QGridLayout()
        self.name_edit = QLineEdit(zone.label or "Zone")
        self.name_edit.selectAll()
        self.shape_combo = QComboBox()
        self.shape_combo.addItems(["Rectangle", "Square", "Circle", "Ellipse", "Triangle", "Polygon", "Free-hand"])
        j = self.shape_combo.findText(zone_shape_display_name(zone.shape))
        if j >= 0:
            self.shape_combo.setCurrentIndex(j)
        self.color_btn = QPushButton("Choose Color")
        self.color_btn.clicked.connect(self.choose_color)
        self.color_preview = QLabel(" ")
        self.color_preview.setFixedSize(42, 24)
        self.alpha_slider = QSlider(orient_horizontal())
        self.alpha_slider.setRange(20, 180)
        self.alpha_slider.setValue(int(clamp(zone.alpha, 20, 180)))
        self.alpha_label = QLabel(str(self.alpha_slider.value()))
        self.alpha_slider.valueChanged.connect(lambda v: self.alpha_label.setText(str(v)))
        self.enabled_check = QCheckBox("Enabled")
        self.enabled_check.setChecked(bool(zone.enabled))
        form.addWidget(QLabel("Name"), 0, 0); form.addWidget(self.name_edit, 0, 1, 1, 2)
        form.addWidget(QLabel("Shape"), 1, 0); form.addWidget(self.shape_combo, 1, 1, 1, 2)
        form.addWidget(QLabel("Color"), 2, 0); form.addWidget(self.color_btn, 2, 1); form.addWidget(self.color_preview, 2, 2)
        form.addWidget(QLabel("Transparency"), 3, 0); form.addWidget(self.alpha_slider, 3, 1); form.addWidget(self.alpha_label, 3, 2)
        form.addWidget(self.enabled_check, 4, 1, 1, 2)
        root.addLayout(form)
        if is_qt6():
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        else:
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.update_color_preview()

    def choose_color(self):
        r, g, b = self.color_rgb
        color = QColorDialog.getColor(QColor(r, g, b), self, "Choose Region Color")
        if color.isValid():
            self.color_rgb = (color.red(), color.green(), color.blue())
            self.update_color_preview()

    def update_color_preview(self):
        r, g, b = self.color_rgb
        self.color_preview.setStyleSheet(
            f"background: rgb({r}, {g}, {b}); border: 1px solid #e8edf5; border-radius: 6px;"
        )

    def values(self):
        return {
            "label": self.name_edit.text().strip() or "Zone",
            "shape": self.shape_combo.currentText(), "color_rgb": self.color_rgb,
            "alpha": int(self.alpha_slider.value()), "enabled": self.enabled_check.isChecked(),
        }


class ZoneLayerTree(QTreeWidget):
    """Dark-mode Layers tree for Zone objects.

    Interaction rules:
    - Groups are FLAT: a Group contains Zones, never another Group.
    - Checkboxes and Ctrl-click both participate in multi-selection.
    - Dragging a Zone changes its layer order / group membership.
    - Dragging a Group row moves the whole group as one layer block.
    - The disclosure arrow expands/collapses the Group.
    """

    structureChanged = pyqtSignal()
    dragFinished = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(4)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(True)
        self.setItemsExpandable(True)
        self.setExpandsOnDoubleClick(False)
        self.setIndentation(18)
        self.setAnimated(True)
        self.setUniformRowHeights(False)
        self.setMinimumHeight(210)
        self.setMaximumHeight(390)

        mode = (
            QAbstractItemView.SelectionMode.ExtendedSelection
            if is_qt6() else QAbstractItemView.ExtendedSelection
        )
        self.setSelectionMode(mode)
        behavior = (
            QAbstractItemView.SelectionBehavior.SelectRows
            if is_qt6() else QAbstractItemView.SelectRows
        )
        self.setSelectionBehavior(behavior)

        edit_mode = (
            QAbstractItemView.EditTrigger.NoEditTriggers
            if is_qt6() else QAbstractItemView.NoEditTriggers
        )
        self.setEditTriggers(edit_mode)
        drag_mode = (
            QAbstractItemView.DragDropMode.InternalMove
            if is_qt6() else QAbstractItemView.InternalMove
        )
        self.setDragDropMode(drag_mode)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropOverwriteMode(False)
        move_action = Qt.DropAction.MoveAction if is_qt6() else Qt.MoveAction
        self.setDefaultDropAction(move_action)

        header = self.header()
        fixed = QHeaderView.ResizeMode.Fixed if is_qt6() else QHeaderView.Fixed
        stretch = QHeaderView.ResizeMode.Stretch if is_qt6() else QHeaderView.Stretch
        header.setSectionResizeMode(0, fixed)
        header.setSectionResizeMode(1, stretch)
        header.setSectionResizeMode(2, fixed)
        header.setSectionResizeMode(3, fixed)

        # V16 layout kept, but spacing corrected. Column 0 must accommodate a
        # child row's indentation + checkbox without colliding with the name.
        self.setColumnWidth(0, 62)
        self.setColumnWidth(2, 46)
        self.setColumnWidth(3, 98)
        self.setMouseTracking(True)

        # Hover/selection are translucent overlays, so the Zone/Group color tint
        # below is still visible. This gives the requested "glow" feedback.
        self.setStyleSheet("""
            QTreeWidget {
                background: #12171e;
                color: #eef3f8;
                border: 1px solid #334052;
                border-radius: 8px;
                outline: none;
                font-size: 13px;
            }
            QTreeWidget::item {
                color: #eef3f8;
                min-height: 38px;
                padding-top: 2px;
                padding-bottom: 2px;
            }
            QTreeWidget::item:selected {
                color: #ffffff;
                background: rgba(79, 156, 255, 92);
                border-top: 1px solid rgba(151, 200, 255, 190);
                border-bottom: 1px solid rgba(151, 200, 255, 190);
            }
            QTreeWidget::item:hover {
                color: #ffffff;
                background: rgba(79, 156, 255, 42);
                border-top: 1px solid rgba(126, 181, 244, 95);
                border-bottom: 1px solid rgba(126, 181, 244, 95);
            }
            QTreeWidget::indicator {
                width: 16px;
                height: 16px;
                background: #0b1016;
                border: 2px solid #dbe8f5;
                border-radius: 3px;
            }
            QTreeWidget::indicator:hover {
                background: #1d2c3d;
                border: 2px solid #ffffff;
            }
            QTreeWidget::indicator:checked {
                background: #4f9cff;
                border: 2px solid #eef7ff;
            }
            QTreeWidget::indicator:checked:hover {
                background: #6bafff;
                border: 2px solid #ffffff;
            }
        """)

    def startDrag(self, supportedActions):
        """Drag the row actually grabbed, not every logically selected Group member.

        A normal click on a grouped child selects the whole Group, which is useful
        for editing/moving on canvas. In the Layers panel, however, users still
        need to reorder Zone 1 above/below Zone 2. Temporarily limiting Qt's native
        drag selection to the current row provides that behavior without changing
        the logical checkbox/Group selection.
        """
        current = self.currentItem()
        if current is None:
            return
        for item in list(self.selectedItems()):
            item.setSelected(item is current)
        current.setSelected(True)
        try:
            super().startDrag(supportedActions)
        finally:
            self.dragFinished.emit()

    def dropEvent(self, event):
        # Let Qt perform native layer movement first, then synchronize the tree
        # order/group membership back to the flat AnalysisZone model.
        super().dropEvent(event)
        self.structureChanged.emit()

def extract_single_mouse_from_result(result, det_conf: float, kpt_conf: float):
    if result is None or result.keypoints is None or result.keypoints.xy is None or len(result.keypoints.xy) == 0:
        return None, None, 0.0
    xy = result.keypoints.xy.cpu().numpy()
    conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else None
    if result.boxes is not None and result.boxes.conf is not None and len(result.boxes.conf) == len(xy):
        box_conf = result.boxes.conf.cpu().numpy()
    else:
        box_conf = np.ones((len(xy),), dtype=np.float32)
    best_idx, best_score = -1, -1e18
    for i in range(len(xy)):
        bc = float(box_conf[i])
        if bc < det_conf: continue
        if conf is not None:
            visible = int(np.sum(conf[i] >= kpt_conf))
            mean_kconf = float(np.mean(conf[i][conf[i] >= kpt_conf])) if visible else 0.0
        else:
            visible, mean_kconf = xy.shape[1], 1.0
        score = bc * 100.0 + visible * 10.0 + mean_kconf
        if score > best_score:
            best_score, best_idx = score, i
    if best_idx < 0: return None, None, 0.0
    return xy[best_idx].astype(np.float32), (None if conf is None else conf[best_idx].astype(np.float32)), float(box_conf[best_idx])


def visible_mask(kcf, th, n):
    return np.ones((n,), dtype=bool) if kcf is None else kcf >= th


def safe_center(kxy, kcf, kpt_conf):
    pts = []
    for name in ["neck", "right side body", "left side body", "tail base"]:
        j = NAME_TO_IDX[name]
        if kcf is None or float(kcf[j]) >= kpt_conf: pts.append(kxy[j])
    if not pts:
        if kcf is None: return np.mean(kxy, axis=0).astype(np.float32)
        mask = kcf >= kpt_conf
        if np.sum(mask) == 0: return None
        return np.mean(kxy[mask], axis=0).astype(np.float32)
    return np.mean(np.asarray(pts, dtype=np.float32), axis=0)


def angle_from_points(p1, p2):
    if p1 is None or p2 is None: return None
    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6: return None
    return math.degrees(math.atan2(dy, dx))


def get_heading(kxy, kcf, kpt_conf):
    ni, ki, ti = NAME_TO_IDX["nose tip"], NAME_TO_IDX["neck"], NAME_TO_IDX["tail base"]
    ok_n = kcf is None or float(kcf[ni]) >= kpt_conf
    ok_k = kcf is None or float(kcf[ki]) >= kpt_conf
    ok_t = kcf is None or float(kcf[ti]) >= kpt_conf
    if ok_n and ok_k: return angle_from_points(kxy[ki], kxy[ni])
    if ok_k and ok_t: return angle_from_points(kxy[ti], kxy[ki])
    return None


def smooth_point(prev, cur, alpha=0.75):
    if cur is None: return prev
    if prev is None: return cur.astype(np.float32)
    return (alpha * prev + (1.0 - alpha) * cur).astype(np.float32)


def draw_pose(frame, kxy, kcf, kpt_conf, show_points, show_skeleton, show_labels):
    ok = visible_mask(kcf, kpt_conf, len(LABELS))
    if show_skeleton:
        for a, b in SKELETON:
            ia, ib = NAME_TO_IDX[a], NAME_TO_IDX[b]
            if not ok[ia] or not ok[ib]: continue
            xa, ya = kxy[ia]; xb, yb = kxy[ib]
            cv2.line(frame, (int(round(xa)), int(round(ya))), (int(round(xb)), int(round(yb))), (0, 90, 255), 2, cv2.LINE_AA)
    if show_points:
        for i, label in enumerate(LABELS):
            if not ok[i]: continue
            x, y = kxy[i]; c = POINT_COLORS[i]
            cv2.circle(frame, (int(round(x)), int(round(y))), 4, c, -1, cv2.LINE_AA)
            if show_labels:
                cv2.putText(frame, label, (int(round(x)) + 6, int(round(y)) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)


def draw_heading_arrow(frame, center, angle_deg, length=50):
    if center is None or angle_deg is None: return
    x0, y0 = float(center[0]), float(center[1]); rad = math.radians(angle_deg)
    x1, y1 = x0 + math.cos(rad) * length, y0 + math.sin(rad) * length
    cv2.arrowedLine(frame, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), (80, 255, 80), 3, cv2.LINE_AA, tipLength=0.25)


def draw_trajectory(frame, traj, max_len=200):
    if len(traj) < 2: return
    pts = traj[-max_len:]
    for i in range(1, len(pts)):
        p0, p1 = pts[i - 1], pts[i]
        if p0 is None or p1 is None: continue
        cv2.line(frame, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), (255, 200, 0), 2, cv2.LINE_AA)


DEFAULT_POSTURE_MISSING = "Missing"
DEFAULT_POSTURE_NORMAL = "Normal"
DEFAULT_POSTURE_STANDING = "Standing"


@dataclass
class StandingMetrics:
    nose_neck_dist_px: float = float("nan")
    neck_pelvis_dist_px: float = float("nan")
    pelvis_tail_dist_px: float = float("nan")
    max_bend_angle_deg: float = float("nan")
    nose_neck_short: int = 0
    neck_pelvis_short: int = 0
    pelvis_tail_short: int = 0
    bend_ok: int = 1
    standing_score: float = float("nan")
    standing_probability_percent: float = float("nan")
    standing: int = 0
    posture: str = DEFAULT_POSTURE_MISSING
    pelvis_point: Optional[np.ndarray] = None
    tail_point: Optional[np.ndarray] = None
    neck_point: Optional[np.ndarray] = None
    nose_point: Optional[np.ndarray] = None


def _get_visible_keypoint(kxy, kcf, name, kpt_conf):
    if kxy is None: return None
    idx = NAME_TO_IDX[name]
    if idx >= len(kxy) or (kcf is not None and float(kcf[idx]) < kpt_conf): return None
    pt = np.asarray(kxy[idx], dtype=np.float32)
    return pt[:2] if pt.shape[0] >= 2 and np.all(np.isfinite(pt[:2])) else None


def _dist_or_nan(a, b):
    return float("nan") if a is None or b is None else float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _angle_between_vectors(v1, v2):
    if v1 is None or v2 is None: return float("nan")
    v1, v2 = np.asarray(v1, dtype=np.float32), np.asarray(v2, dtype=np.float32)
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6: return float("nan")
    return float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0))))


def _short_score(distance, threshold, soft_ratio=0.40):
    if not np.isfinite(distance): return 0.0
    threshold = max(float(threshold), 1e-6)
    return float(np.clip((threshold - float(distance)) / (threshold * max(float(soft_ratio), 1e-6)), 0.0, 1.0))


def compute_standing_metrics(kxy, kcf, kpt_conf, settings):
    settings = settings or {}
    if not settings.get("enabled", False): return StandingMetrics(posture="")
    if kxy is None: return StandingMetrics(posture=DEFAULT_POSTURE_MISSING)
    rb = _get_visible_keypoint(kxy, kcf, "right side body", kpt_conf)
    lb = _get_visible_keypoint(kxy, kcf, "left side body", kpt_conf)
    neck = _get_visible_keypoint(kxy, kcf, "neck", kpt_conf)
    nose = _get_visible_keypoint(kxy, kcf, "nose tip", kpt_conf)
    tail = _get_visible_keypoint(kxy, kcf, "tail base", kpt_conf)
    pelvis = ((rb + lb) / 2.0).astype(np.float32) if rb is not None and lb is not None else None
    dh, db, dt = _dist_or_nan(nose, neck), _dist_or_nan(neck, pelvis), _dist_or_nan(pelvis, tail)
    thh, thb, tht = float(settings.get("nose_neck_threshold", 35)), float(settings.get("neck_pelvis_threshold", 45)), float(settings.get("pelvis_tail_threshold", 55))
    sr = float(settings.get("soft_threshold_ratio", .40))
    hs, bs, ts = _short_score(dh, thh, sr), _short_score(db, thb, sr), _short_score(dt, tht, sr)
    wh, wb, wt = max(0., float(settings.get("nose_neck_weight", 10))), max(0., float(settings.get("neck_pelvis_weight", 75))), max(0., float(settings.get("pelvis_tail_weight", 15)))
    score = (wh * hs + wb * bs + wt * ts) / max(1e-6, wh + wb + wt)
    bends = []
    if nose is not None and neck is not None and pelvis is not None: bends.append(_angle_between_vectors(neck - nose, pelvis - neck))
    if neck is not None and pelvis is not None and tail is not None: bends.append(_angle_between_vectors(pelvis - neck, tail - pelvis))
    bends = [b for b in bends if np.isfinite(b)]
    max_bend = max(bends) if bends else float("nan")
    bend_ok = int(not np.isfinite(max_bend) or max_bend <= float(settings.get("max_bend_angle", 80)))
    if not bend_ok: score = 0.0
    body_short = int(np.isfinite(db) and db <= thb)
    standing = int(score >= float(settings.get("score_threshold", 70)) / 100.0 and (not settings.get("require_neck_pelvis_short", True) or body_short) and bend_ok)
    posture = DEFAULT_POSTURE_STANDING if standing else DEFAULT_POSTURE_NORMAL
    if not np.isfinite(db):
        standing, score, posture = 0, float("nan"), DEFAULT_POSTURE_MISSING
    elif not bend_ok:
        posture = "Bending/Turning"
    return StandingMetrics(
        dh, db, dt, max_bend,
        int(np.isfinite(dh) and dh <= thh), body_short, int(np.isfinite(dt) and dt <= tht),
        bend_ok, score, score * 100 if np.isfinite(score) else float("nan"), standing, posture,
        pelvis, tail, neck, nose
    )


def _draw_measure_line(frame, a, b, color, label):
    if a is None or b is None: return
    pa, pb = (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1])))
    cv2.line(frame, pa, pb, color, 2, cv2.LINE_AA)
    cv2.circle(frame, pa, 3, color, -1, cv2.LINE_AA); cv2.circle(frame, pb, 3, color, -1, cv2.LINE_AA)
    tx, ty = int((pa[0] + pb[0]) / 2), int((pa[1] + pb[1]) / 2)
    cv2.putText(frame, label, (tx + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, label, (tx + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)


def draw_standing_overlay(frame, m, show_lines=True):
    if frame is None or m is None or not m.posture: return frame
    if show_lines:
        if np.isfinite(m.nose_neck_dist_px): _draw_measure_line(frame, m.nose_point, m.neck_point, (255, 0, 255), f"{m.nose_neck_dist_px:.1f}")
        if np.isfinite(m.neck_pelvis_dist_px): _draw_measure_line(frame, m.neck_point, m.pelvis_point, (0, 255, 255), f"{m.neck_pelvis_dist_px:.1f}")
        if np.isfinite(m.pelvis_tail_dist_px): _draw_measure_line(frame, m.pelvis_point, m.tail_point, (0, 165, 255), f"{m.pelvis_tail_dist_px:.1f}")
    return frame


def draw_status_badge(frame, detected, box_conf=0.0, metrics=None, standing_enabled=False, frame_idx=None):
    if frame is None: return frame
    parts = []
    if frame_idx is not None: parts.append(f"F {int(frame_idx)}")
    parts.append(f"Det {float(box_conf):.2f}" if detected else "Missing")
    if standing_enabled:
        pct = float(metrics.standing_probability_percent) if metrics is not None else float("nan")
        parts.append(f"Standing {pct:.0f}%" if np.isfinite(pct) else "Standing --%")
    text = "  |  ".join(parts)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, .52, 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
    x, y, px, py = 10, 10, 8, 6
    bw, bh = min(frame.shape[1] - x - 2, tw + px * 2), th + baseline + py * 2
    # Blend only the small HUD ROI instead of copying/blending the whole frame.
    x2, y2 = min(frame.shape[1], x + bw + 1), min(frame.shape[0], y + bh + 1)
    roi = frame[y:y2, x:x2]
    if roi.size:
        overlay = np.zeros_like(roi)
        cv2.addWeighted(overlay, .58, roi, .42, 0, roi)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (210, 210, 210), 1)
    cv2.putText(frame, text, (x + px, y + py + th), font, scale, (245, 245, 245), thick, cv2.LINE_AA)
    return frame


@dataclass
class FrameRecord:
    frame_idx: int; time_sec: float; detected: int; center_x: float; center_y: float
    heading_deg: float; speed_px_s: float; box_conf: float
    nose_neck_dist_px: float = float("nan"); neck_pelvis_dist_px: float = float("nan")
    pelvis_tail_dist_px: float = float("nan"); max_bend_angle_deg: float = float("nan")
    standing_score: float = float("nan"); standing_probability_percent: float = float("nan")
    standing: int = 0; posture: str = DEFAULT_POSTURE_MISSING


class SingleMouseTrackerState:
    def __init__(self): self.reset()
    def reset(self):
        self.center_raw = None; self.center_smooth = None; self.heading_deg = None
        self.last_time_sec = None; self.speed_px_s = 0.0
        self.standing_metrics = StandingMetrics(posture="")
        self.trajectory = []; self.records = []
    def update(self, frame_idx, time_sec, kxy, kcf, kpt_conf, box_conf, smoothing=True, standing_settings=None):
        detected = int(kxy is not None)
        center = safe_center(kxy, kcf, kpt_conf) if kxy is not None else None
        heading = get_heading(kxy, kcf, kpt_conf) if kxy is not None else None
        new_center = smooth_point(self.center_smooth, center, .75) if smoothing else center
        if new_center is not None and self.center_smooth is not None and self.last_time_sec is not None:
            self.speed_px_s = float(np.linalg.norm(new_center - self.center_smooth)) / max(1e-6, time_sec - self.last_time_sec)
        else: self.speed_px_s = 0.0
        self.center_raw, self.center_smooth, self.heading_deg, self.last_time_sec = center, new_center, heading, time_sec
        if new_center is not None:
            self.trajectory.append((float(new_center[0]), float(new_center[1])))
            if len(self.trajectory) > 200:
                del self.trajectory[:-200]
        self.standing_metrics = compute_standing_metrics(kxy, kcf, kpt_conf, standing_settings)
        m = self.standing_metrics
        self.records.append(FrameRecord(
            int(frame_idx), float(time_sec), detected,
            float(new_center[0]) if new_center is not None else float("nan"),
            float(new_center[1]) if new_center is not None else float("nan"),
            float(heading) if heading is not None else float("nan"), float(self.speed_px_s), float(box_conf),
            float(m.nose_neck_dist_px), float(m.neck_pelvis_dist_px), float(m.pelvis_tail_dist_px),
            float(m.max_bend_angle_deg), float(m.standing_score), float(m.standing_probability_percent),
            int(m.standing), str(m.posture or DEFAULT_POSTURE_MISSING)
        ))
        if len(self.records) > 1:
            del self.records[:-1]

class RoiVideoCanvas(QLabel):
    cropChanged = pyqtSignal(tuple)
    zonesChanged = pyqtSignal(object)
    zoneSelectionChanged = pyqtSignal(int)
    zoneCreateFinished = pyqtSignal()
    HANDLE_R = 7
    HIT_PAD = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(960, 540)
        self.setAlignment(align_center())
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding if is_qt6() else QSizePolicy.Expanding,
            QSizePolicy.Policy.Expanding if is_qt6() else QSizePolicy.Expanding,
        )
        self.setMouseTracking(True)
        self.frame_bgr = None; self.frame_w = self.frame_h = 0
        self.disp_w = self.disp_h = self.off_x = self.off_y = 0
        self.crop = [0, 0, 0, 0]; self.has_crop = False
        self.ratio_mode = "free"; self.aspect_ratio = None; self.edit_enabled = True
        self.recording_active = False; self.recording_seconds = 0.0
        self.arena_grid_segments = []
        self.arena_center_preview = None
        self.arena_grid_offset = (0, 0)
        self.arena_grid_label = ''

        self.zones: List[AnalysisZone] = []
        self.show_zones = True; self.zone_draw_enabled = False
        self.zone_shape = "rectangle"; self.zone_label = "Zone 01"
        self.zone_color = (255, 82, 82); self.zone_alpha = 85
        self.zone_dragging = False; self.zone_start_pos = None
        self.draft_zone: Optional[AnalysisZone] = None
        self.zone_selected_index = -1
        self.zone_selected_ids = set()
        self.zone_polygon_points: List[Tuple[float, float]] = []
        self.zone_freehand_points: List[Tuple[float, float]] = []
        self.zone_hover_img: Optional[Tuple[float, float]] = None
        self.zone_move_start_pos = None; self.zone_move_start_bbox = None
        self.zone_move_group_indices: List[int] = []
        self.zone_move_start_geometries = {}
        self.zone_vertex_edit_zone_index = -1
        self.zone_vertex_edit_point_index = -1
        self.zone_resize_zone_index = -1
        self.zone_resize_handle = None
        self.zone_resize_start_bbox = None

        self.mode = None; self.active_handle = None
        self.start_pos = None; self.start_crop = None

    # ---------------- Zone model/edit ----------------
    def get_zones(self):
        return [z.clone() for z in self.zones]

    def _valid_zone_index(self, index):
        return 0 <= int(index) < len(self.zones)

    def _emit_zones_changed(self):
        valid_ids = {z.zone_id for z in self.zones}
        self.zone_selected_ids.intersection_update(valid_ids)
        self.zonesChanged.emit(self.get_zones())

    def selected_zone_index(self):
        return self.zone_selected_index if self._valid_zone_index(self.zone_selected_index) else -1

    def selected_zone_indices(self):
        if not self.zone_selected_ids:
            return []
        return [i for i, z in enumerate(self.zones) if z.zone_id in self.zone_selected_ids]

    def set_zone_selection_ids(self, zone_ids, primary_index=None, emit=False):
        valid = {z.zone_id for z in self.zones}
        self.zone_selected_ids = {str(zid) for zid in (zone_ids or []) if str(zid) in valid}
        if primary_index is not None:
            self.zone_selected_index = int(primary_index) if self._valid_zone_index(primary_index) else -1
        elif self.zone_selected_index not in self.selected_zone_indices():
            inds = self.selected_zone_indices()
            self.zone_selected_index = inds[0] if inds else -1
        if emit:
            self.zoneSelectionChanged.emit(self.zone_selected_index)
        self.update()

    def select_zone(self, index, emit=True):
        index = int(index)
        if not self._valid_zone_index(index):
            self.zone_selected_index = -1
            self.zone_selected_ids = set()
        else:
            self.zone_selected_index = index
            indices = self._group_indices_for_zone(index)
            self.zone_selected_ids = {self.zones[i].zone_id for i in indices}
        if emit:
            self.zoneSelectionChanged.emit(self.zone_selected_index)
        self.update()

    def set_show_zones(self, show):
        self.show_zones = bool(show)
        self.update()

    def set_zone_drawing_enabled(self, enabled):
        self.zone_draw_enabled = bool(enabled)
        self.zone_dragging = False
        self.draft_zone = None
        self.zone_start_pos = None
        self.zone_polygon_points = []
        self.zone_freehand_points = []
        self.zone_hover_img = None
        self.zone_vertex_edit_zone_index = -1
        self.zone_vertex_edit_point_index = -1
        self.mode = None
        self.setCursor(
            (Qt.CursorShape.CrossCursor if is_qt6() else Qt.CrossCursor)
            if enabled else
            (Qt.CursorShape.ArrowCursor if is_qt6() else Qt.ArrowCursor)
        )
        self.update()

    def set_zone_params(self, shape, label, color_rgb, alpha):
        self.zone_shape = normalize_zone_shape_name(shape)
        self.zone_label = (label or "").strip()
        self.zone_color = tuple(int(clamp(c, 0, 255)) for c in color_rgb)
        self.zone_alpha = int(clamp(alpha, 15, 220))

    def _unique_zone_label(self, requested, exclude_index=-1):
        requested = (requested or "").strip() or "Zone"
        existing = {
            (z.label or "").strip().casefold()
            for i, z in enumerate(self.zones) if i != exclude_index
        }
        if requested.casefold() not in existing:
            return requested
        base = requested
        n = 2
        while True:
            candidate = f"{base} {n:02d}"
            if candidate.casefold() not in existing:
                return candidate
            n += 1

    def next_unique_zone_name(self):
        used = {(z.label or "").strip().casefold() for z in self.zones}
        n = 1
        while True:
            name = f"Zone {n:02d}"
            if name.casefold() not in used:
                return name
            n += 1

    def clear_zones(self):
        self.zones = []
        self.draft_zone = None
        self.zone_dragging = False
        self.zone_polygon_points = []
        self.zone_freehand_points = []
        self.zone_hover_img = None
        self.zone_selected_ids = set()
        self.select_zone(-1, True)
        self._emit_zones_changed()
        self.update()

    def delete_last_zone(self):
        if self.zones:
            self.zones.pop()
            self.select_zone(min(self.zone_selected_index, len(self.zones) - 1), True)
            self._emit_zones_changed()
            self.update()

    def delete_selected_zone(self):
        idx = self.selected_zone_index()
        if idx < 0:
            return
        self.zones.pop(idx)
        self.select_zone(min(idx, len(self.zones) - 1), True)
        self._emit_zones_changed()
        self.update()

    def update_zone(self, index, label=None, shape=None, color_rgb=None, alpha=None,
                    enabled=None, group_id=None, group_name=None):
        if not self._valid_zone_index(index):
            return
        z = self.zones[index]
        if label is not None:
            z.label = self._unique_zone_label(label, index)
        if shape is not None:
            new_shape = normalize_zone_shape_name(shape)
            old_bbox = z.normalized_bbox()
            if new_shape != z.shape:
                z.shape = new_shape
                if new_shape in ("polygon", "freehand"):
                    if not z.points or len(z.points) < 3:
                        z.points = rectangle_points_from_bbox(old_bbox)
                    z.bbox = z.normalized_bbox()
                else:
                    z.points = None
                    z.bbox = normalize_zone_bbox(
                        *old_bbox, self.frame_w, self.frame_h, new_shape
                    )
        if color_rgb is not None:
            z.color = tuple(int(clamp(c, 0, 255)) for c in color_rgb)
        if alpha is not None:
            z.alpha = int(clamp(alpha, 15, 220))
        if enabled is not None:
            z.enabled = bool(enabled)
        if group_id is not None:
            z.group_id = str(group_id)
        if group_name is not None:
            z.group_name = str(group_name)
        self._emit_zones_changed()
        self.update()

    def reorder_zone(self, old_index, new_index):
        if not self._valid_zone_index(old_index):
            return
        new_index = int(clamp(new_index, 0, len(self.zones) - 1))
        if old_index == new_index:
            return
        primary_id = self.zones[self.zone_selected_index].zone_id if self._valid_zone_index(self.zone_selected_index) else ""
        z = self.zones.pop(old_index)
        self.zones.insert(new_index, z)
        if primary_id:
            self.zone_selected_index = next(
                (i for i, q in enumerate(self.zones) if q.zone_id == primary_id), -1
            )
        self._emit_zones_changed()
        self.update()

    # ---------------- Zone creation ----------------
    def _zone_label_for_new_zone(self):
        return self._unique_zone_label(self.zone_label or self.next_unique_zone_name())

    def _create_zone_from_view_points(self, p0, p1):
        x1, y1 = self.view_to_img(p0.x(), p0.y())
        x2, y2 = self.view_to_img(p1.x(), p1.y())
        bbox = normalize_zone_bbox(
            x1, y1, x2, y2, self.frame_w, self.frame_h, self.zone_shape
        )
        return AnalysisZone(
            self._zone_label_for_new_zone(), self.zone_shape, bbox,
            self.zone_color, self.zone_alpha, True
        )

    def _zone_from_points(self, points, shape):
        if not points or len(points) < 3:
            return None
        pts = []
        for x, y in points:
            x = float(clamp(x, 0, max(0, self.frame_w - 1)))
            y = float(clamp(y, 0, max(0, self.frame_h - 1)))
            if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) >= 0.5:
                pts.append((x, y))
        if len(pts) < 3:
            return None
        arr = np.asarray(pts, dtype=np.float32)
        if abs(float(cv2.contourArea(arr))) < 4.0:
            return None
        x1, y1 = int(math.floor(arr[:, 0].min())), int(math.floor(arr[:, 1].min()))
        x2, y2 = int(math.ceil(arr[:, 0].max())), int(math.ceil(arr[:, 1].max()))
        bbox = normalize_zone_bbox(
            x1, y1, max(x1 + 2, x2), max(y1 + 2, y2),
            self.frame_w, self.frame_h
        )
        return AnalysisZone(
            self._zone_label_for_new_zone(), shape, bbox,
            self.zone_color, self.zone_alpha, True, pts
        )

    def _view_event_to_image_point(self, event):
        pos = event.position().toPoint() if is_qt6() else event.pos()
        px = clamp(pos.x(), self.off_x, self.off_x + self.disp_w)
        py = clamp(pos.y(), self.off_y, self.off_y + self.disp_h)
        x, y = self.view_to_img(px, py)
        return pos, (
            float(clamp(x, 0, max(0, self.frame_w - 1))),
            float(clamp(y, 0, max(0, self.frame_h - 1))),
        )

    def _finish_created_zone(self, zone):
        if zone is not None:
            self.zones.insert(0, zone)
            self.select_zone(0, True)
            self._emit_zones_changed()
        self.draft_zone = None
        self.zone_dragging = False
        self.zone_start_pos = None
        self.zone_polygon_points = []
        self.zone_freehand_points = []
        self.zone_hover_img = None
        self.update()
        self.zoneCreateFinished.emit()

    def zone_mouse_press(self, event):
        if self.frame_bgr is None or event.button() != left_button():
            return False
        pos, img_pt = self._view_event_to_image_point(event)
        if not self.in_image(pos.x(), pos.y()):
            return True
        shape = normalize_zone_shape_name(self.zone_shape)

        if shape == "polygon":
            # Keep a true OPEN polyline while drawing.  Never create/fill a
            # temporary polygon after point 3; it closes only on double-click.
            if (
                not self.zone_polygon_points
                or math.hypot(
                    img_pt[0] - self.zone_polygon_points[-1][0],
                    img_pt[1] - self.zone_polygon_points[-1][1],
                ) >= 2.0
            ):
                self.zone_polygon_points.append(img_pt)
            self.zone_hover_img = img_pt
            self.draft_zone = None
            self.update()
            return True

        if shape == "freehand":
            self.zone_dragging = True
            self.zone_freehand_points = [img_pt]
            self.draft_zone = None
            self.update()
            return True

        self.zone_dragging = True
        self.zone_start_pos = pos
        self.draft_zone = self._create_zone_from_view_points(pos, pos)
        self.update()
        return True

    def zone_mouse_move(self, event):
        if self.frame_bgr is None:
            return False
        pos, img_pt = self._view_event_to_image_point(event)
        self.setCursor(Qt.CursorShape.CrossCursor if is_qt6() else Qt.CrossCursor)
        shape = normalize_zone_shape_name(self.zone_shape)

        if shape == "polygon":
            self.zone_hover_img = img_pt
            self.update()
            return True

        if shape == "freehand":
            if self.zone_dragging:
                if (
                    not self.zone_freehand_points
                    or math.hypot(
                        img_pt[0] - self.zone_freehand_points[-1][0],
                        img_pt[1] - self.zone_freehand_points[-1][1],
                    ) >= 2.5
                ):
                    self.zone_freehand_points.append(img_pt)
                self.update()
            return True

        if not self.zone_dragging or self.zone_start_pos is None:
            return True
        px = clamp(pos.x(), self.off_x, self.off_x + self.disp_w)
        py = clamp(pos.y(), self.off_y, self.off_y + self.disp_h)
        self.draft_zone = self._create_zone_from_view_points(
            self.zone_start_pos, QPointF(px, py).toPoint()
        )
        self.update()
        return True

    def zone_mouse_release(self, event):
        shape = normalize_zone_shape_name(self.zone_shape)
        if shape == "polygon":
            return True
        if shape == "freehand":
            if not self.zone_dragging:
                return True
            pts = simplify_freehand_points(
                self.zone_freehand_points, self.frame_w, self.frame_h
            )
            self._finish_created_zone(
                self._zone_from_points(pts, "freehand") if len(pts) >= 3 else None
            )
            return True
        if not self.zone_dragging:
            self.zoneCreateFinished.emit()
            return True
        zone = None
        if self.draft_zone is not None:
            x1, y1, x2, y2 = self.draft_zone.normalized_bbox()
            if x2 - x1 >= 6 and y2 - y1 >= 6:
                zone = self.draft_zone
        self._finish_created_zone(zone)
        return True

    def zone_mouse_double_click(self, event):
        if (
            not self.zone_draw_enabled
            or normalize_zone_shape_name(self.zone_shape) != "polygon"
            or event.button() != left_button()
        ):
            return False
        _, img_pt = self._view_event_to_image_point(event)
        # Qt sends a press before the double-click event.  Add the point only
        # when that press did not already register the same vertex.
        if (
            not self.zone_polygon_points
            or math.hypot(
                img_pt[0] - self.zone_polygon_points[-1][0],
                img_pt[1] - self.zone_polygon_points[-1][1],
            ) >= 2.0
        ):
            self.zone_polygon_points.append(img_pt)
        zone = (
            self._zone_from_points(self.zone_polygon_points, "polygon")
            if len(self.zone_polygon_points) >= 3 else None
        )
        self._finish_created_zone(zone)
        return True

    # ---------------- Zone selection / group movement / polygon vertex edit ----------------
    def hit_zone_at_view_pos(self, pos):
        if (
            self.frame_bgr is None or not self.show_zones or not self.zones
            or not self.in_image(pos.x(), pos.y())
        ):
            return -1
        ix, iy = self.view_to_img(pos.x(), pos.y())
        for idx, zone in enumerate(self.zones):
            if point_in_zone(zone, ix, iy):
                return idx
        return -1

    def _capture_zone_geometry(self, index):
        z = self.zones[index]
        return {
            "bbox": tuple(z.bbox),
            "points": None if z.points is None else [
                (float(x), float(y)) for x, y in z.points
            ],
        }

    def _group_indices_for_zone(self, index):
        if not self._valid_zone_index(index):
            return []
        gid = (self.zones[index].group_id or "").strip()
        return [index] if not gid else [
            i for i, z in enumerate(self.zones) if z.group_id == gid
        ]

    def _group_union_bbox(self, indices, snaps):
        boxes = []
        for i in indices:
            snap = snaps.get(i)
            if not snap:
                continue
            if snap["points"]:
                xs = [p[0] for p in snap["points"]]
                ys = [p[1] for p in snap["points"]]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
            else:
                x1, y1, x2, y2 = snap["bbox"]
                boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        if not boxes:
            return 0, 0, self.frame_w - 1, self.frame_h - 1
        return (
            min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes),
        )

    def _hit_polygon_vertex(self, pos):
        """Hit-test editable vertices for Polygon and simplified Free-hand Zones."""
        if self.frame_bgr is None or not self.in_image(pos.x(), pos.y()):
            return None
        hit_radius = 11.0
        best = None
        best_d = hit_radius + 1.0

        # Primary selected Zone first, then any additional group-selected members.
        order = []
        if self._valid_zone_index(self.zone_selected_index):
            order.append(self.zone_selected_index)
        order.extend(i for i in self.selected_zone_indices() if i not in order)

        for zi in order:
            z = self.zones[zi]
            if normalize_zone_shape_name(z.shape) not in ("polygon", "freehand") or not z.points:
                continue
            for pi, (x, y) in enumerate(z.points):
                vx, vy = self.img_to_view(float(x), float(y))
                d = math.hypot(pos.x() - vx, pos.y() - vy)
                if d <= hit_radius and d < best_d:
                    best = (zi, pi)
                    best_d = d
        return best

    def _zone_bbox_handles(self, zone):
        """Return editable bbox handles in view coordinates.

        Handle layout:
          corners 0..3 = TL, TR, BR, BL
          edges   0..3 = top, right, bottom, left
        Square/Circle use corners only so aspect ratio remains 1:1.
        """
        if zone is None:
            return []
        shape = normalize_zone_shape_name(zone.shape)
        if shape in ("polygon", "freehand"):
            return []
        x1, y1, x2, y2 = zone.normalized_bbox()
        vx1, vy1 = self.img_to_view(x1, y1)
        vx2, vy2 = self.img_to_view(x2, y2)
        left, top = min(vx1, vx2), min(vy1, vy2)
        right, bottom = max(vx1, vx2), max(vy1, vy2)
        corners = [
            ("corner", 0, left, top),
            ("corner", 1, right, top),
            ("corner", 2, right, bottom),
            ("corner", 3, left, bottom),
        ]
        if shape in ("square", "circle"):
            return corners
        edges = [
            ("edge", 0, (left + right) / 2.0, top),
            ("edge", 1, right, (top + bottom) / 2.0),
            ("edge", 2, (left + right) / 2.0, bottom),
            ("edge", 3, left, (top + bottom) / 2.0),
        ]
        return corners + edges

    def _hit_zone_resize_handle(self, pos):
        if self.frame_bgr is None or not self.in_image(pos.x(), pos.y()):
            return None
        radius = 12.0
        order = []
        if self._valid_zone_index(self.zone_selected_index):
            order.append(self.zone_selected_index)
        order.extend(i for i in self.selected_zone_indices() if i not in order)
        best = None
        best_d = radius + 1.0
        for zi in order:
            for kind, hi, hx, hy in self._zone_bbox_handles(self.zones[zi]):
                d = math.hypot(pos.x() - hx, pos.y() - hy)
                if d <= radius and d < best_d:
                    best = (zi, kind, hi)
                    best_d = d
        return best

    def _resize_zone_to_point(self, zone, start_bbox, handle, image_x, image_y):
        if zone is None or start_bbox is None or handle is None:
            return
        x1, y1, x2, y2 = [float(v) for v in start_bbox]
        kind, idx = handle
        ix = float(clamp(image_x, 0, max(0, self.frame_w - 1)))
        iy = float(clamp(image_y, 0, max(0, self.frame_h - 1)))
        shape = normalize_zone_shape_name(zone.shape)

        if kind == "corner":
            if idx == 0:      # TL, anchor BR
                ax, ay = x2, y2
                nx, ny = ix, iy
                if shape in ("square", "circle"):
                    dx, dy = ax - nx, ay - ny
                    side = max(2.0, abs(dx), abs(dy))
                    nx = ax - side * (1.0 if dx >= 0 else -1.0)
                    ny = ay - side * (1.0 if dy >= 0 else -1.0)
                vals = (nx, ny, ax, ay)
            elif idx == 1:    # TR, anchor BL
                ax, ay = x1, y2
                nx, ny = ix, iy
                if shape in ("square", "circle"):
                    dx, dy = nx - ax, ay - ny
                    side = max(2.0, abs(dx), abs(dy))
                    nx = ax + side * (1.0 if dx >= 0 else -1.0)
                    ny = ay - side * (1.0 if dy >= 0 else -1.0)
                vals = (ax, ny, nx, ay)
            elif idx == 2:    # BR, anchor TL
                ax, ay = x1, y1
                nx, ny = ix, iy
                if shape in ("square", "circle"):
                    dx, dy = nx - ax, ny - ay
                    side = max(2.0, abs(dx), abs(dy))
                    nx = ax + side * (1.0 if dx >= 0 else -1.0)
                    ny = ay + side * (1.0 if dy >= 0 else -1.0)
                vals = (ax, ay, nx, ny)
            else:             # BL, anchor TR
                ax, ay = x2, y1
                nx, ny = ix, iy
                if shape in ("square", "circle"):
                    dx, dy = ax - nx, ny - ay
                    side = max(2.0, abs(dx), abs(dy))
                    nx = ax - side * (1.0 if dx >= 0 else -1.0)
                    ny = ay + side * (1.0 if dy >= 0 else -1.0)
                vals = (nx, ay, ax, ny)
        else:
            vals = [x1, y1, x2, y2]
            if idx == 0:
                vals[1] = iy
            elif idx == 1:
                vals[2] = ix
            elif idx == 2:
                vals[3] = iy
            else:
                vals[0] = ix

        zone.bbox = normalize_zone_bbox(
            *vals,
            self.frame_w,
            self.frame_h,
            shape,
        )

    def zone_select_or_move_mouse_press(self, event):
        if self.frame_bgr is None or event.button() != left_button():
            return False
        pos = event.position().toPoint() if is_qt6() else event.pos()

        vertex_hit = self._hit_polygon_vertex(pos)
        if vertex_hit is not None:
            self.zone_vertex_edit_zone_index, self.zone_vertex_edit_point_index = vertex_hit
            self.mode = "zone_vertex"
            self.setCursor(Qt.CursorShape.SizeAllCursor if is_qt6() else Qt.SizeAllCursor)
            return True

        resize_hit = self._hit_zone_resize_handle(pos)
        if resize_hit is not None:
            zi, kind, hi = resize_hit
            self.zone_resize_zone_index = zi
            self.zone_resize_handle = (kind, hi)
            self.zone_resize_start_bbox = self.zones[zi].normalized_bbox()
            self.mode = "zone_resize"
            return True

        idx = self.hit_zone_at_view_pos(pos)
        if idx < 0:
            return False
        self.select_zone(idx, True)

        # The click may have selected a Zone whose edit handle is under the cursor.
        vertex_hit = self._hit_polygon_vertex(pos)
        if vertex_hit is not None:
            self.zone_vertex_edit_zone_index, self.zone_vertex_edit_point_index = vertex_hit
            self.mode = "zone_vertex"
            self.setCursor(Qt.CursorShape.SizeAllCursor if is_qt6() else Qt.SizeAllCursor)
            return True

        resize_hit = self._hit_zone_resize_handle(pos)
        if resize_hit is not None:
            zi, kind, hi = resize_hit
            self.zone_resize_zone_index = zi
            self.zone_resize_handle = (kind, hi)
            self.zone_resize_start_bbox = self.zones[zi].normalized_bbox()
            self.mode = "zone_resize"
            return True

        self.mode = "zone_move"
        self.zone_move_start_pos = pos
        self.zone_move_group_indices = self._group_indices_for_zone(idx)
        self.zone_move_start_geometries = {
            i: self._capture_zone_geometry(i) for i in self.zone_move_group_indices
        }
        self.setCursor(Qt.CursorShape.SizeAllCursor if is_qt6() else Qt.SizeAllCursor)
        self.update()
        return True

    def zone_move_mouse_move(self, event):
        if self.mode == "zone_vertex":
            zi = self.zone_vertex_edit_zone_index
            pi = self.zone_vertex_edit_point_index
            if not self._valid_zone_index(zi):
                return False
            z = self.zones[zi]
            if not z.points or not (0 <= pi < len(z.points)):
                return False
            pos = event.position().toPoint() if is_qt6() else event.pos()
            px = clamp(pos.x(), self.off_x, self.off_x + self.disp_w)
            py = clamp(pos.y(), self.off_y, self.off_y + self.disp_h)
            x, y = self.view_to_img(px, py)
            pts = list(z.points)
            pts[pi] = (
                float(clamp(x, 0, max(0, self.frame_w - 1))),
                float(clamp(y, 0, max(0, self.frame_h - 1))),
            )
            z.points = pts
            z.bbox = z.normalized_bbox()
            self.update()
            return True

        if self.mode == "zone_resize":
            zi = self.zone_resize_zone_index
            if not self._valid_zone_index(zi):
                return False
            pos = event.position().toPoint() if is_qt6() else event.pos()
            px = clamp(pos.x(), self.off_x, self.off_x + self.disp_w)
            py = clamp(pos.y(), self.off_y, self.off_y + self.disp_h)
            x, y = self.view_to_img(px, py)
            self._resize_zone_to_point(
                self.zones[zi],
                self.zone_resize_start_bbox,
                self.zone_resize_handle,
                x,
                y,
            )
            self.update()
            return True

        if self.mode != "zone_move" or not self._valid_zone_index(self.zone_selected_index):
            return False
        pos = event.position().toPoint() if is_qt6() else event.pos()
        cx, cy = self.view_to_img(pos.x(), pos.y())
        sx, sy = self.view_to_img(self.zone_move_start_pos.x(), self.zone_move_start_pos.y())
        dx, dy = float(cx - sx), float(cy - sy)
        indices = self.zone_move_group_indices or [self.zone_selected_index]
        snaps = self.zone_move_start_geometries
        gx1, gy1, gx2, gy2 = self._group_union_bbox(indices, snaps)
        dx = clamp(dx, -gx1, max(-gx1, self.frame_w - 1 - gx2))
        dy = clamp(dy, -gy1, max(-gy1, self.frame_h - 1 - gy2))
        for i in indices:
            snap = snaps.get(i)
            if snap is None:
                continue
            z = self.zones[i]
            if snap["points"]:
                z.points = [
                    (
                        float(clamp(x + dx, 0, self.frame_w - 1)),
                        float(clamp(y + dy, 0, self.frame_h - 1)),
                    )
                    for x, y in snap["points"]
                ]
                z.bbox = z.normalized_bbox()
            else:
                x1, y1, x2, y2 = snap["bbox"]
                z.bbox = (
                    int(round(x1 + dx)), int(round(y1 + dy)),
                    int(round(x2 + dx)), int(round(y2 + dy)),
                )
        self.update()
        return True

    def zone_move_mouse_release(self, event):
        if self.mode not in ("zone_move", "zone_vertex", "zone_resize"):
            return False
        self.mode = None
        self.zone_move_start_pos = None
        self.zone_move_group_indices = []
        self.zone_move_start_geometries = {}
        self.zone_vertex_edit_zone_index = -1
        self.zone_vertex_edit_point_index = -1
        self.zone_resize_zone_index = -1
        self.zone_resize_handle = None
        self.zone_resize_start_bbox = None
        self.setCursor(Qt.CursorShape.ArrowCursor if is_qt6() else Qt.ArrowCursor)
        self._emit_zones_changed()
        self.update()
        return True

    # ---------------- Canvas / ROI ----------------
    def set_frame(self, bgr):
        self.frame_bgr = bgr.copy() if bgr is not None else None
        if self.frame_bgr is not None:
            self.frame_h, self.frame_w = self.frame_bgr.shape[:2]
            if not self.has_crop:
                self.crop = [0, 0, self.frame_w, self.frame_h]; self.has_crop = True
                self.aspect_ratio = self.frame_w / self.frame_h if self.frame_h else None
                self.cropChanged.emit(tuple(self.crop))
        self.update()

    def clear_crop(self): self.has_crop=False; self.crop=[0,0,0,0]; self.cropChanged.emit(tuple(self.crop)); self.update()
    def reset_full_crop(self):
        if self.frame_w > 0 and self.frame_h > 0:
            self.crop=[0,0,self.frame_w,self.frame_h]; self.has_crop=True; self.aspect_ratio=self.frame_w/self.frame_h
            self.cropChanged.emit(tuple(self.crop)); self.update()
    def set_ratio_mode(self, mode):
        self.ratio_mode=mode
        if self.has_crop:
            x1,y1,x2,y2=self.crop; w=max(1,x2-x1); h=max(1,y2-y1)
            if mode=="locked": self.aspect_ratio=w/h
            elif mode=="square": self.aspect_ratio=1.0; self.make_crop_square()
        self.update()
    def set_edit_enabled(self, enabled): self.edit_enabled=bool(enabled); self.mode=None if not enabled else self.mode; self.update()
    def set_recording(self, active, seconds=0.0): self.recording_active=bool(active); self.recording_seconds=max(0.,float(seconds)); self.update()

    def make_crop_square(self):
        if not self.has_crop: return
        x1,y1,x2,y2=self.crop; side=max(2,min(x2-x1,y2-y1)); cx=(x1+x2)/2; cy=(y1+y2)/2
        nx1=int(round(cx-side/2)); ny1=int(round(cy-side/2)); nx2=nx1+side; ny2=ny1+side
        if nx1<0: nx2-=nx1; nx1=0
        if ny1<0: ny2-=ny1; ny1=0
        if nx2>self.frame_w: s=nx2-self.frame_w; nx1-=s; nx2=self.frame_w
        if ny2>self.frame_h: s=ny2-self.frame_h; ny1-=s; ny2=self.frame_h
        self.crop=self.normalize_crop(nx1,ny1,nx2,ny2); self.cropChanged.emit(tuple(self.crop))

    def calc_display(self, sw, sh):
        if sw<=0 or sh<=0: self.disp_w=self.disp_h=self.off_x=self.off_y=0; return
        cw,ch=max(1,self.width()),max(1,self.height()); scale=min(cw/sw,ch/sh)
        self.disp_w=max(1,int(sw*scale)); self.disp_h=max(1,int(sh*scale)); self.off_x=(cw-self.disp_w)//2; self.off_y=(ch-self.disp_h)//2
    def img_to_view(self,x,y): return self.off_x+x*self.disp_w/self.frame_w, self.off_y+y*self.disp_h/self.frame_h
    def view_to_img(self,x,y): return (x-self.off_x)*self.frame_w/self.disp_w, (y-self.off_y)*self.frame_h/self.disp_h
    def in_image(self,x,y): return self.off_x<=x<=self.off_x+self.disp_w and self.off_y<=y<=self.off_y+self.disp_h
    def normalize_crop(self,x1,y1,x2,y2):
        if x2<x1:x1,x2=x2,x1
        if y2<y1:y1,y2=y2,y1
        x1=clamp(int(round(x1)),0,max(0,self.frame_w-2)); y1=clamp(int(round(y1)),0,max(0,self.frame_h-2))
        x2=clamp(int(round(x2)),x1+2,self.frame_w); y2=clamp(int(round(y2)),y1+2,self.frame_h)
        return [x1,y1,x2,y2]
    def corners(self):
        x1,y1,x2,y2=self.crop; return [self.img_to_view(x1,y1),self.img_to_view(x2,y1),self.img_to_view(x2,y2),self.img_to_view(x1,y2)]
    def edge_midpoints(self):
        x1,y1,x2,y2=self.crop; return [self.img_to_view((x1+x2)/2,y1),self.img_to_view(x2,(y1+y2)/2),self.img_to_view((x1+x2)/2,y2),self.img_to_view(x1,(y1+y2)/2)]
    def hit_handle(self,pos):
        if not self.has_crop:return None
        for i,(hx,hy) in enumerate(self.corners()):
            if abs(pos.x()-hx)<=self.HIT_PAD and abs(pos.y()-hy)<=self.HIT_PAD:return ("corner",i)
        for i,(hx,hy) in enumerate(self.edge_midpoints()):
            if abs(pos.x()-hx)<=self.HIT_PAD and abs(pos.y()-hy)<=self.HIT_PAD:return ("edge",i)
        return None
    def hit_inside(self,pos):
        if not self.has_crop:return False
        x1,y1,x2,y2=self.crop; vx1,vy1=self.img_to_view(x1,y1); vx2,vy2=self.img_to_view(x2,y2)
        return min(vx1,vx2)<=pos.x()<=max(vx1,vx2) and min(vy1,vy2)<=pos.y()<=max(vy1,vy2)
    def _ratio(self): return 1.0 if self.ratio_mode=="square" else (self.aspect_ratio or 1.0 if self.ratio_mode=="locked" else None)

    def _draw_zone_qt(self, painter, zone, draft=False, selected=False):
        if zone is None or not zone.enabled:
            return
        x1, y1, x2, y2 = zone.normalized_bbox()
        vx1, vy1 = self.img_to_view(x1, y1)
        vx2, vy2 = self.img_to_view(x2, y2)
        left, top = min(vx1, vx2), min(vy1, vy2)
        right, bottom = max(vx1, vx2), max(vy1, vy2)
        w, h = right - left, bottom - top
        r, g, b = zone.color
        painter.setBrush(QBrush(QColor(r, g, b, int(clamp(zone.alpha, 15, 220)))))
        painter.setPen(QPen(
            QColor(255, 255, 255, 255) if selected or draft else QColor(r, g, b, 235),
            3 if selected else 2,
        ))
        shape = normalize_zone_shape_name(zone.shape)
        if shape in ("rectangle", "square") and w >= 2 and h >= 2:
            painter.drawRect(QRectF(left, top, w, h))
        elif shape in ("ellipse", "circle") and w >= 2 and h >= 2:
            painter.drawEllipse(QRectF(left, top, w, h))
        else:
            pts = zone_polygon_points(zone)
            if pts is not None and len(pts) >= 3:
                painter.drawPolygon(QPolygonF([
                    QPointF(*self.img_to_view(float(x), float(y))) for x, y in pts
                ]))
        if w >= 2 and h >= 2:
            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont(
                "Microsoft JhengHei", 10,
                QFont.Weight.Bold if is_qt6() else QFont.Bold,
            ))
            txt = (zone.label or "Zone")
            painter.drawText(
                QRectF(left + 6, top + 5, max(40, w - 12), 22),
                int(align_left_vcenter()), txt,
            )

        # Selected Zones expose real geometry edit handles.
        if selected:
            painter.setPen(QPen(QColor(20, 24, 30, 230), 1))
            painter.setBrush(QColor(255, 255, 255, 248))
            if shape in ("polygon", "freehand") and zone.points:
                # Polygon and simplified Free-hand paths can be edited vertex-by-vertex.
                radius = 5.0 if shape == "polygon" else 3.5
                for x, y in zone.points:
                    hx, hy = self.img_to_view(float(x), float(y))
                    painter.drawEllipse(QPointF(hx, hy), radius, radius)
            else:
                # Rectangle / Ellipse / Triangle use 8 bbox handles.
                # Square / Circle keep their aspect ratio, so corner handles are
                # sufficient and less confusing than fake edge stretching.
                handles = self._zone_bbox_handles(zone)
                for kind, _idx, hx, hy in handles:
                    if kind == "corner":
                        painter.drawEllipse(QPointF(hx, hy), 5.0, 5.0)
                    else:
                        painter.drawRect(QRectF(hx - 4, hy - 4, 8, 8))

    def draw_zones_qpainter(self, painter):
        if not self.show_zones:
            return
        selected = set(self.selected_zone_indices())
        for idx in range(len(self.zones) - 1, -1, -1):
            self._draw_zone_qt(
                painter, self.zones[idx], False, idx in selected
            )

        if self.draft_zone is not None:
            self._draw_zone_qt(painter, self.draft_zone, True, False)

        # Polygon creation is an OPEN polyline until double-click.  Every fixed
        # vertex remains visible and the final rubber-band segment follows the cursor.
        if (
            self.zone_draw_enabled
            and normalize_zone_shape_name(self.zone_shape) == "polygon"
            and self.zone_polygon_points
        ):
            qpts = [
                QPointF(*self.img_to_view(float(x), float(y)))
                for x, y in self.zone_polygon_points
            ]
            painter.setBrush(QBrush(QColor(0, 0, 0, 0)))
            painter.setPen(QPen(QColor(255, 255, 255, 235), 2))
            if len(qpts) >= 2:
                painter.drawPolyline(QPolygonF(qpts))
            painter.setBrush(QColor(255, 255, 255, 245))
            painter.setPen(QPen(QColor(20, 24, 30, 220), 1))
            for qpt in qpts:
                painter.drawEllipse(qpt, 4.5, 4.5)
            if self.zone_hover_img is not None:
                a = self.img_to_view(*self.zone_polygon_points[-1])
                b = self.img_to_view(*self.zone_hover_img)
                painter.setPen(QPen(QColor(255, 255, 255, 210), 2))
                painter.drawLine(QPointF(*a), QPointF(*b))

        if (
            self.zone_draw_enabled
            and normalize_zone_shape_name(self.zone_shape) == "freehand"
            and len(self.zone_freehand_points) >= 2
        ):
            painter.setBrush(QBrush(QColor(0, 0, 0, 0)))
            painter.setPen(QPen(QColor(255, 255, 255, 225), 2))
            qpts = [
                QPointF(*self.img_to_view(float(x), float(y)))
                for x, y in self.zone_freehand_points
            ]
            painter.drawPolyline(QPolygonF(qpts))

    def draw_arena_grid(self, painter):
        if not len(self.arena_grid_segments):
            return
        painter.save()
        painter.setClipRect(QRectF(self.off_x, self.off_y, self.disp_w, self.disp_h))
        painter.setPen(QPen(QColor('#ff66ff'), 1))
        ox, oy = self.arena_grid_offset
        for a, b in self.arena_grid_segments:
            painter.drawLine(QPointF(*self.img_to_view(a[0] - ox, a[1] - oy)),
                             QPointF(*self.img_to_view(b[0] - ox, b[1] - oy)))
        if self.arena_center_preview is not None:
            painter.setPen(QPen(QColor('#60ed8a'), 2))
            painter.setBrush(QBrush(QColor(0, 0, 0, 0)))
            painter.drawPolygon(QPolygonF([QPointF(*self.img_to_view(x - ox, y - oy))
                                           for x, y in self.arena_center_preview]))
        painter.setFont(QFont('Sans Serif', 10))
        label = QRectF(self.off_x + 8, self.off_y + self.disp_h - 36,
                       painter.fontMetrics().horizontalAdvance(self.arena_grid_label) + 16, 28)
        painter.setPen(no_pen())
        painter.setBrush(QColor(10, 10, 10, 210))
        painter.drawRoundedRect(label, 4, 4)
        painter.setPen(QColor('#ff66ff'))
        painter.drawText(label, int(align_center()), self.arena_grid_label)
        painter.restore()

    def paintEvent(self,event):
        super().paintEvent(event); painter=QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing if is_qt6() else QPainter.Antialiasing)
        painter.fillRect(self.rect(),QColor("#0f1318"))
        if self.frame_bgr is None:
            painter.setPen(QColor("#7f8794")); painter.setFont(QFont("Microsoft JhengHei",12)); painter.drawText(self.rect(),align_center(),"Please load a video first"); return
        sh,sw=self.frame_bgr.shape[:2]; self.calc_display(sw,sh)
        # Draw the CURRENT frame directly.  Do not keep a cross-frame QPixmap
        # cache here: set_frame() is called for every video frame, and a stale
        # cache can both display the wrong frame and (in the previous Zone V2
        # build) crash because the cache attributes were not initialized.
        pix = qpixmap_from_bgr(self.frame_bgr).scaled(
            self.disp_w, self.disp_h, keep_aspect(), smooth_transform()
        )
        painter.drawPixmap(self.off_x, self.off_y, pix)
        self.draw_zones_qpainter(painter)
        self.draw_arena_grid(painter)
        if self.recording_active:
            bw,bh=130,34; bx=self.off_x+self.disp_w-bw-12; by=self.off_y+12
            painter.setPen(no_pen()); painter.setBrush(QColor(10,10,10,165)); painter.drawRoundedRect(QRectF(bx,by,bw,bh),10,10)
            painter.setBrush(QColor(255,65,65)); painter.drawEllipse(QPointF(bx+18,by+bh/2),6,6); painter.setPen(QColor("#f8fbff")); painter.drawText(QRectF(bx+30,by,bw-36,bh),int(align_left_vcenter()),f"REC {fmt_time(self.recording_seconds)}")
        if not self.has_crop or not self.edit_enabled:return
        x1,y1,x2,y2=self.crop; vx1,vy1=self.img_to_view(x1,y1); vx2,vy2=self.img_to_view(x2,y2); left,top,right,bottom=min(vx1,vx2),min(vy1,vy2),max(vx1,vx2),max(vy1,vy2)
        cr=QRectF(left,top,right-left,bottom-top); painter.setPen(no_pen()); painter.setBrush(QColor(0,0,0,95))
        painter.drawRect(QRectF(self.off_x,self.off_y,self.disp_w,max(0,top-self.off_y))); painter.drawRect(QRectF(self.off_x,bottom,self.disp_w,max(0,self.off_y+self.disp_h-bottom)))
        painter.drawRect(QRectF(self.off_x,top,max(0,left-self.off_x),cr.height())); painter.drawRect(QRectF(right,top,max(0,self.off_x+self.disp_w-right),cr.height()))
        painter.setPen(QPen(QColor("#66b2ff"),2)); painter.setBrush(QBrush(QColor(255,255,255,0))); painter.drawRect(cr)
        painter.setPen(no_pen()); painter.setBrush(QColor("#66b2ff"))
        for hx,hy in self.corners():painter.drawEllipse(QPointF(hx,hy),self.HANDLE_R,self.HANDLE_R)
        painter.setBrush(QColor("#b7d5ff"))
        for hx,hy in self.edge_midpoints():painter.drawRect(QRectF(hx-4,hy-4,8,8))
        painter.setPen(QColor("#eaf2ff")); painter.drawText(QRectF(left+8,top+8,260,24),int(align_left_vcenter()),f"ROI {x2-x1} × {y2-y1}")

    def mouseDoubleClickEvent(self,event):
        if self.zone_mouse_double_click(event):return
        return super().mouseDoubleClickEvent(event)
    def mousePressEvent(self,event):
        if self.zone_draw_enabled and self.zone_mouse_press(event):return
        if self.zone_select_or_move_mouse_press(event):return
        if not self.edit_enabled:return super().mousePressEvent(event)
        if self.frame_bgr is None or event.button()!=left_button():return super().mousePressEvent(event)
        pos=event.position().toPoint() if is_qt6() else event.pos()
        if not self.in_image(pos.x(),pos.y()):return
        hit=self.hit_handle(pos)
        if hit is not None:self.mode="resize"; self.active_handle=hit; self.start_pos=pos; self.start_crop=self.crop.copy(); return
        if self.hit_inside(pos):self.mode="move"; self.start_pos=pos; self.start_crop=self.crop.copy(); return
        self.mode="create"; ix,iy=self.view_to_img(pos.x(),pos.y()); ix=int(clamp(round(ix),0,self.frame_w-1)); iy=int(clamp(round(iy),0,self.frame_h-1)); self.crop=[ix,iy,ix+2,iy+2]; self.has_crop=True; self.start_pos=pos; self.start_crop=self.crop.copy(); self.cropChanged.emit(tuple(self.crop)); self.update()
    def mouseMoveEvent(self,event):
        if self.zone_draw_enabled and self.zone_mouse_move(event):return
        if self.zone_move_mouse_move(event):return
        if self.frame_bgr is None or not self.edit_enabled:return super().mouseMoveEvent(event)
        pos=event.position().toPoint() if is_qt6() else event.pos()
        if self.mode is None:
            resize_hit = self._hit_zone_resize_handle(pos)
            if self._hit_polygon_vertex(pos) is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor if is_qt6() else Qt.SizeAllCursor)
            elif resize_hit is not None:
                _zi, kind, hi = resize_hit
                if kind == "edge":
                    self.setCursor(
                        (Qt.CursorShape.SizeVerCursor if is_qt6() else Qt.SizeVerCursor)
                        if hi in (0, 2)
                        else (Qt.CursorShape.SizeHorCursor if is_qt6() else Qt.SizeHorCursor)
                    )
                else:
                    self.setCursor(
                        (Qt.CursorShape.SizeFDiagCursor if is_qt6() else Qt.SizeFDiagCursor)
                        if hi in (0, 2)
                        else (Qt.CursorShape.SizeBDiagCursor if is_qt6() else Qt.SizeBDiagCursor)
                    )
            elif self.hit_inside(pos):self.setCursor(Qt.CursorShape.SizeAllCursor if is_qt6() else Qt.SizeAllCursor)
            else:self.setCursor(Qt.CursorShape.ArrowCursor if is_qt6() else Qt.ArrowCursor)
            return
        px=clamp(pos.x(),self.off_x,self.off_x+self.disp_w); py=clamp(pos.y(),self.off_y,self.off_y+self.disp_h)
        if self.mode=="move":self.drag_move(px,py)
        elif self.mode=="resize":self.drag_resize(px,py)
        elif self.mode=="create":self.drag_create(px,py)
        self.cropChanged.emit(tuple(self.crop)); self.update()
    def mouseReleaseEvent(self,event):
        if self.zone_draw_enabled:self.zone_mouse_release(event); return
        if self.zone_move_mouse_release(event):return
        self.mode=None; self.active_handle=None; self.start_pos=None; self.start_crop=None; self.setCursor(Qt.CursorShape.ArrowCursor if is_qt6() else Qt.ArrowCursor); self.update()

    def drag_create(self,vx,vy):
        x1,y1=self.view_to_img(self.start_pos.x(),self.start_pos.y()); x2,y2=self.view_to_img(vx,vy); ratio=self._ratio()
        if ratio is not None:
            dx=x2-x1 if x2!=x1 else 2; dy=y2-y1 if y2!=y1 else 2; adx,ady=fit_ratio(abs(dx),abs(dy),ratio); x2=x1+(adx if dx>=0 else -adx); y2=y1+(ady if dy>=0 else -ady)
        self.crop=self.normalize_crop(x1,y1,x2,y2)
    def drag_move(self,vx,vy):
        dxi,dyi=self.view_to_img(vx,vy); oxi,oyi=self.view_to_img(self.start_pos.x(),self.start_pos.y()); dxi-=oxi; dyi-=oyi
        x1,y1,x2,y2=self.start_crop; w,h=x2-x1,y2-y1; nx1,ny1=x1+dxi,y1+dyi; nx2,ny2=nx1+w,ny1+h
        if nx1<0:nx2-=nx1; nx1=0
        if ny1<0:ny2-=ny1; ny1=0
        if nx2>self.frame_w:s=nx2-self.frame_w; nx1-=s; nx2=self.frame_w
        if ny2>self.frame_h:s=ny2-self.frame_h; ny1-=s; ny2=self.frame_h
        self.crop=self.normalize_crop(nx1,ny1,nx2,ny2)
    def drag_resize(self,vx,vy):
        x1,y1,x2,y2=self.start_crop; ix,iy=self.view_to_img(vx,vy); ix,iy=int(round(ix)),int(round(iy)); kind,idx=self.active_handle
        if kind=="corner":
            vals=[(ix,iy,x2,y2),(x1,iy,ix,y2),(x1,y1,ix,iy),(ix,y1,x2,iy)][idx]; nx1,ny1,nx2,ny2=vals
        else:
            nx1,ny1,nx2,ny2=x1,y1,x2,y2
            if idx==0:ny1=iy
            elif idx==1:nx2=ix
            elif idx==2:ny2=iy
            else:nx1=ix
        self.crop=self.normalize_crop(nx1,ny1,nx2,ny2)


class RangeTimeline(QWidget):
    rangeChanged=pyqtSignal(int,int); scrubChanged=pyqtSignal(int)
    def __init__(self,parent=None):
        super().__init__(parent); self.minimum=0; self.maximum=100; self.left_value=0; self.right_value=100; self.playhead_value=0; self.drag_target=None; self.handle_r=9; self.thumbs=[]; self.setMinimumHeight(138); self.setMouseTracking(True)
    def setRange(self,a,b):self.minimum=int(a);self.maximum=int(b);self.left_value=clamp(self.left_value,self.minimum,self.maximum);self.right_value=clamp(self.right_value,self.minimum,self.maximum);self.update()
    def setSelection(self,a,b):self.left_value=clamp(int(a),self.minimum,self.maximum);self.right_value=clamp(int(b),self.minimum,self.maximum);self.playhead_value=clamp(self.playhead_value,self.left_value,self.right_value);self.update()
    def setPlayhead(self,v):self.playhead_value=clamp(int(v),self.left_value,self.right_value);self.update()
    def setThumbnails(self,t):self.thumbs=t or [];self.update()
    def strip_rect(self):return QRectF(18,8,max(40,self.width()-36),68)
    def slider_rect(self):return QRectF(18,90,max(40,self.width()-36),18)
    def value_to_x(self,v):
        r=self.slider_rect(); return r.left() if self.maximum<=self.minimum else r.left()+(v-self.minimum)/(self.maximum-self.minimum)*r.width()
    def x_to_value(self,x):
        r=self.slider_rect(); t=0 if r.width()<=0 else (x-r.left())/r.width(); return int(round(self.minimum+clamp(t,0,1)*(self.maximum-self.minimum)))
    def mousePressEvent(self,e):
        p=e.position().toPoint() if is_qt6() else e.pos(); v=self.x_to_value(p.x()); lx=self.value_to_x(self.left_value); rx=self.value_to_x(self.right_value); px=self.value_to_x(self.playhead_value)
        if abs(p.x()-lx)<=12:self.drag_target="left"
        elif abs(p.x()-rx)<=12:self.drag_target="right"
        elif abs(p.x()-px)<=10:self.drag_target="playhead"
        else:self.drag_target="playhead";self.playhead_value=clamp(v,self.left_value,self.right_value);self.scrubChanged.emit(self.playhead_value);self.update()
    def mouseMoveEvent(self,e):
        if self.drag_target is None:return
        p=e.position().toPoint() if is_qt6() else e.pos();v=self.x_to_value(p.x())
        if self.drag_target=="left":self.left_value=clamp(v,self.minimum,self.right_value-1);self.rangeChanged.emit(self.left_value,self.right_value)
        elif self.drag_target=="right":self.right_value=clamp(v,self.left_value+1,self.maximum);self.rangeChanged.emit(self.left_value,self.right_value)
        else:self.playhead_value=clamp(v,self.left_value,self.right_value);self.scrubChanged.emit(self.playhead_value)
        self.update()
    def mouseReleaseEvent(self,e):self.drag_target=None;self.update()
    def paintEvent(self,e):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing if is_qt6() else QPainter.Antialiasing); tr=self.strip_rect();p.setPen(no_pen());p.setBrush(QColor("#1a2028"));p.drawRoundedRect(tr,8,8)
        if self.thumbs:
            sw=tr.width()/len(self.thumbs)
            for i,pix in enumerate(self.thumbs):
                if pix is None or pix.isNull():continue
                q=pix.scaled(max(1,int(sw-2)),int(tr.height()-2),keep_aspect(),smooth_transform());p.drawPixmap(int(tr.left()+i*sw+(sw-q.width())/2),int(tr.top()+(tr.height()-q.height())/2),q)
        r=self.slider_rect();p.setBrush(QColor("#232933"));p.drawRoundedRect(r,8,8);lx=self.value_to_x(self.left_value);rx=self.value_to_x(self.right_value);p.setBrush(QColor("#4f8cff"));p.drawRoundedRect(QRectF(lx,r.top(),max(4,rx-lx),r.height()),8,8)
        p.setBrush(QColor("#f4f7fb"));p.drawEllipse(QPointF(lx,r.center().y()),self.handle_r,self.handle_r);p.drawEllipse(QPointF(rx,r.center().y()),self.handle_r,self.handle_r);px=self.value_to_x(self.playhead_value);p.setPen(QPen(QColor("#ffb347"),2));p.drawLine(QPointF(px,6),QPointF(px,122));p.setPen(QColor("#dce2ea"));p.drawText(QRectF(0,118,self.width()/2,18),int(align_left_vcenter()),f"In  {self.left_value}");p.drawText(QRectF(self.width()/2,118,self.width()/2-4,18),int(align_left_vcenter()),f"Out  {self.right_value}")

class BatchExportWorker(QThread):
    progressChanged=pyqtSignal(int);statusChanged=pyqtSignal(str);doneSignal=pyqtSignal(str);errorSignal=pyqtSignal(str)
    def __init__(self,params):super().__init__();self.params=params;self._cancel=False
    def cancel(self):self._cancel=True
    def run(self):
        try:self._run_export()
        except Exception:self.errorSignal.emit(traceback.format_exc())
    def _run_export(self):
        p=self.params;cap=cv2.VideoCapture(p["video_path"])
        if not cap.isOpened():raise RuntimeError("Unable to open the video.")
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 30.0);fps=fps if fps>0 else 30.0;total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        start=clamp(int(p["start_frame"]),0,max(0,total_frames-1));end=clamp(int(p["end_frame"]),0,max(0,total_frames-1))
        if end<start:start,end=end,start
        roi=p.get("confirmed_roi")
        arena_crop = p.get("arena_crop")
        if roi:x1,y1,x2,y2=map(int,roi)
        else:x1,y1,x2,y2=0,0,int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cw,ch=max(2,x2-x1),max(2,y2-y1);ow,oh=cw,ch
        export_raw,export_ann,export_csv=bool(p["export_raw"]),bool(p["export_annotated"]),bool(p["export_csv"]);need_model=export_ann or export_csv
        model=YOLO(p["model_path"]) if need_model else None
        raw_writer=ann_writer=None;rows=[];state=SingleMouseTrackerState();zones=list(p.get("zones",[]) or []);standing=dict(p.get("standing_settings",{}) or {});outputs=[]
        if export_raw:
            os.makedirs(os.path.dirname(p["raw_output_path"]) or ".",exist_ok=True);raw_writer=cv2.VideoWriter(p["raw_output_path"],cv2.VideoWriter_fourcc(*"mp4v"),fps,(ow,oh));outputs.append(p["raw_output_path"])
        if export_ann:
            os.makedirs(os.path.dirname(p["annotated_output_path"]) or ".",exist_ok=True);ann_writer=cv2.VideoWriter(p["annotated_output_path"],cv2.VideoWriter_fourcc(*"mp4v"),fps,(ow,oh));outputs.append(p["annotated_output_path"])
        if export_csv:outputs.append(p["csv_output_path"])
        from ..zone_csv.view import encode_zone_layout
        zone_layout = encode_zone_layout(zones)
        zone_calibration = None
        cal = p.get("grid_calibration")
        if cal is not None:
            corners = cal.corners - [x1, y1]
            # MP4 encoding drops the final row/column of an odd-sized crop.
            size = [cw - cw % 2, ch - ch % 2] if export_raw or export_ann else [cw, ch]
            if np.all(corners >= 0) and np.all(corners < size):
                zone_calibration = json.dumps(dict(cal.data, corners=corners.tolist(), image_size=size))
        cap.set(cv2.CAP_PROP_POS_FRAMES,start);total=max(1,end-start+1);done=0;self.statusChanged.emit("Starting batch export...")
        try:
            while done<total:
                if self._cancel:self.doneSignal.emit("Export canceled.");return
                frame_idx=start+done;ok,frame=cap.read()
                if not ok:break
                crop=frame[y1:y2,x1:x2]
                if crop.size==0:raise RuntimeError("The ROI crop result is empty.")
                kxy=kcf=None;bc=0.0;t=frame_idx/fps
                if need_model:
                    infer_frame = arena_crop.apply(crop) if arena_crop is not None else crop
                    result = model(infer_frame, imgsz=int(p.get("imgsz", 1280)), verbose=False)[0]
                    kxy, kcf, bc = extract_single_mouse_from_result(result, float(p["det_conf"]), float(p["kpt_conf"]))
                    if arena_crop is not None and kxy is not None:
                        kxy = arena_crop.to_source(kxy)
                    state.update(frame_idx,t,kxy,kcf,float(p["kpt_conf"]),bc,bool(p["smoothing"]),standing)
                    if export_csv:
                        r=state.records[-1];row=[r.frame_idx,r.time_sec,fmt_time(r.time_sec),int(math.floor(r.time_sec)),r.detected,r.center_x,r.center_y,r.heading_deg,r.speed_px_s,r.box_conf]
                        if zones:row.append(classify_point_zone((r.center_x,r.center_y),zones) if r.detected else DEFAULT_ZONE_MISSING)
                        if standing.get("enabled",False):row += [r.nose_neck_dist_px,r.neck_pelvis_dist_px,r.pelvis_tail_dist_px,r.max_bend_angle_deg,r.standing_score,r.standing_probability_percent,r.standing,r.posture]
                        row.extend([done, zone_layout if done == 0 else ""])
                        if zone_calibration:
                            row.append(zone_calibration if done == 0 else "")
                        row.extend(keypoint_csv_values(kxy, kcf))
                        rows.append(row)
                raw=crop
                if raw_writer is not None:raw_writer.write(raw)
                if ann_writer is not None:
                    disp=crop.copy()
                    if p.get("show_zones",True):draw_zones_cv2(disp,zones,True)
                    if kxy is not None:draw_pose(disp,kxy,kcf,float(p["kpt_conf"]),p["show_points"],p["show_skeleton"],p["show_labels"])
                    if p["show_traj"]:draw_trajectory(disp,state.trajectory)
                    if p["show_heading"]:draw_heading_arrow(disp,state.center_smooth,state.heading_deg)
                    if standing.get("enabled",False):draw_standing_overlay(disp,state.standing_metrics,standing.get("show_lines",True))
                    if state.center_smooth is not None:cv2.circle(disp,(int(round(state.center_smooth[0])),int(round(state.center_smooth[1]))),6,(0,255,255),-1,cv2.LINE_AA)
                    draw_status_badge(disp,kxy is not None,bc,state.standing_metrics,standing.get("enabled",False),frame_idx)
                    ann_writer.write(disp)
                done+=1;self.progressChanged.emit(int(done*100/total))
                if done%10==0 or done==total:self.statusChanged.emit(f"Exporting... {done}/{total}")
        finally:
            if raw_writer is not None:raw_writer.release()
            if ann_writer is not None:ann_writer.release()
            safe_release(cap)
        if export_csv:
            with open(p["csv_output_path"],"w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f);header=["frame_idx","time_sec","time_label","second_idx","detected","center_x","center_y","heading_deg","speed_px_s","box_conf"]
                if zones:header.append("zone")
                if standing.get("enabled",False):header += ["nose_neck_dist_px","neck_pelvis_dist_px","pelvis_tail_dist_px","max_bend_angle_deg","standing_score","standing_probability_percent","standing","posture"]
                header.extend(["clip_frame_idx", "zone_layout"])
                if zone_calibration:
                    header.append("zone_calibration")
                header.extend(KPT_CSV_HEADER)
                w.writerow(header);w.writerows(map(spreadsheet_cell, row) for row in rows)
        self.progressChanged.emit(100);self.doneSignal.emit("\n".join(["Export completed:"]+outputs))


class FrameInferenceWorker(QThread):
    resultReady=pyqtSignal(int,int,float,object,object,object,float);errorSignal=pyqtSignal(int,str);statusChanged=pyqtSignal(str)
    def __init__(self,model_path,imgsz=1280,parent=None):
        super().__init__(parent);self.model_path=model_path;self.imgsz=int(imgsz);self._queue=queue.Queue(maxsize=1);self._stop=False;self._model=None;self._device=None;self._half=False
    def stop(self):
        self._stop=True;self.clear_pending()
        try:self._queue.put_nowait(None)
        except Exception:pass
    def clear_pending(self):
        try:
            while not self._queue.empty():self._queue.get_nowait()
        except Exception:pass
    def submit(self,job_id,frame_idx,time_sec,infer_frame,det_conf,kpt_conf,arena_crop=None):
        if infer_frame is None:return
        self.clear_pending();item=(int(job_id),int(frame_idx),float(time_sec),infer_frame.copy(),float(det_conf),float(kpt_conf),arena_crop)
        try:self._queue.put_nowait(item)
        except queue.Full:pass
    def _load_model_once(self):
        if self._model is not None:return
        self.statusChanged.emit("Loading inference model in background...");self._model=YOLO(self.model_path)
        try:self._model.fuse()
        except Exception:pass
        try:
            import torch
            if torch.cuda.is_available():self._device=0;self._half=True
            else:self._device="cpu";self._half=False
        except Exception:self._device=None;self._half=False
        self.statusChanged.emit("Inference model ready.")
    def _predict(self,frame):
        kwargs={"imgsz":self.imgsz,"verbose":False}
        if self._device is not None:kwargs["device"]=self._device
        if self._half:kwargs["half"]=True
        try:return self._model.predict(frame,**kwargs)[0]
        except Exception:
            kwargs.pop("half",None);return self._model.predict(frame,**kwargs)[0]
    def run(self):
        try:
            self._load_model_once()
            while not self._stop:
                try:item=self._queue.get(timeout=.1)
                except queue.Empty:continue
                if item is None:break
                jid,idx,t,frame,dc,kc,arena_crop=item
                try:
                    infer_frame = arena_crop.apply(frame) if arena_crop is not None else frame
                    result = self._predict(infer_frame)
                    kxy, kcf, bc = extract_single_mouse_from_result(result, dc, kc)
                    if arena_crop is not None and kxy is not None:
                        kxy = arena_crop.to_source(kxy)
                    self.resultReady.emit(jid,idx,t,frame,kxy,kcf,float(bc))
                except Exception:self.errorSignal.emit(jid,traceback.format_exc())
        except Exception:self.errorSignal.emit(-1,traceback.format_exc())

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Single Mouse Pose Tracking Tool (ROI Integrated)")
        self.resize(1640,980)
        self.model=None;self.model_path="";self.video_path="";self.source_mode="none";self.source_name="";self.last_live_frame=None
        self.det_conf_value=.25;self.kpt_conf_value=.20;self.cap=None;self.frame_w=self.frame_h=0;self.fps=30.;self.total_frames=0;self.duration_sec=0.;self.current_frame=0
        self.is_playing=False;self.analysis_active=False;self.export_worker=None
        self.recording_active=False;self.recording_started_dir="";self.recording_frame_count=0;self.recording_csv_rows=[];self.recording_raw_writer=None;self.recording_ann_writer=None
        self.recording_csv_path=self.recording_raw_path=self.recording_ann_path="";self.recording_zones=[];self.recording_standing_settings={};self.recording_export_raw=self.recording_export_annotated=self.recording_export_csv=False
        self.state=SingleMouseTrackerState();self.confirmed_roi=None
        self.zone_color_rgb=(255,82,82);self.zone_ui_loading=False;self.suppress_zone_list_refresh=False;self.region_count_before_create=0;self.default_zone_alpha=85;self.zone_selected_ids=set();self.zone_group_paths={};self.group_color_map={};self._zone_tree_syncing=False
        self.live_worker=None;self.analysis_job_id=0;self.analysis_job_active=False;self.analysis_waiting_for_playback=False;self._frame_cache_idx=-1;self._frame_cache=None;self._next_decode_idx=0
        self.timer=QTimer(self);self.timer.timeout.connect(self.advance_playback)
        self.build_ui();self.apply_styles();self.setup_shortcuts();self.update_analysis_button();self.update_play_button();self.update_roi_buttons();self.update_source_mode_ui()

    def build_ui(self):
        root=QVBoxLayout(self);root.setContentsMargins(10,10,10,10);root.setSpacing(8);splitter=QSplitter(orient_horizontal());splitter.setChildrenCollapsible(False);root.addWidget(splitter,1)
        left=QFrame();ll=QVBoxLayout(left);ll.setContentsMargins(0,0,0,0);ll.setSpacing(8);self.preview=RoiVideoCanvas();self.preview.cropChanged.connect(self.on_crop_changed);self.preview.zonesChanged.connect(self.on_zones_changed);self.preview.zoneSelectionChanged.connect(self.on_zone_canvas_selection_changed);self.preview.zoneCreateFinished.connect(self.on_zone_create_finished);ll.addWidget(self.preview,1)
        info=QHBoxLayout();self.video_info=QLabel("Video: Not loaded");self.state_info=QLabel("Status: Idle");self.frame_info=QLabel("Frame: -/-");info.addWidget(self.video_info,1);info.addWidget(self.state_info);info.addWidget(self.frame_info);ll.addLayout(info)
        ctr=QHBoxLayout();self.btn_toggle_analysis=QPushButton("Start Analysis");self.btn_toggle_analysis.clicked.connect(self.toggle_analysis);self.btn_play_pause=QPushButton("▶");self.btn_play_pause.clicked.connect(self.toggle_play_pause);self.btn_stop=QPushButton("■");self.btn_stop.clicked.connect(self.stop_to_beginning);self.btn_set_in=QPushButton("Set as In");self.btn_set_in.clicked.connect(self.set_in_here);self.btn_set_out=QPushButton("Set as Out");self.btn_set_out.clicked.connect(self.set_out_here);self.current_time_label=QLabel("Current: 00:00.00")
        for w in [self.btn_toggle_analysis,self.btn_play_pause,self.btn_stop,self.btn_set_in,self.btn_set_out]:ctr.addWidget(w)
        ctr.addStretch(1);ctr.addWidget(self.current_time_label);ll.addLayout(ctr)
        self.timeline=RangeTimeline();self.timeline.rangeChanged.connect(self.on_timeline_range_changed);self.timeline.scrubChanged.connect(self.on_timeline_scrub_changed);ll.addWidget(self.timeline)
        bi=QHBoxLayout();self.range_time_label=QLabel("In 00:00.00 | Out 00:00.00");self.speed_label=QLabel("Speed: -");self.heading_label=QLabel("Heading: -");self.roi_state_label=QLabel("ROI: Not applied");bi.addWidget(self.range_time_label);bi.addStretch(1);bi.addWidget(self.roi_state_label);bi.addWidget(self.speed_label);bi.addWidget(self.heading_label);ll.addLayout(bi)
        right=QWidget();rl=QVBoxLayout(right);rl.setContentsMargins(0,0,0,0);rl.setSpacing(8)
        for box in [self.build_file_box(),self.build_analysis_box(),self.build_standing_box(),self.build_roi_box(),self.build_zone_box(),self.build_display_box(),self.build_export_box()]:rl.addWidget(box)
        rl.addWidget(self.build_log_box(),1);scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QFrame.NoFrame);scroll.setWidget(right);splitter.addWidget(left);splitter.addWidget(scroll);splitter.setSizes([1180,460]);self.progress=QProgressBar();self.progress.setValue(0);root.addWidget(self.progress)

    def build_file_box(self):
        b=QGroupBox("Source");l=QGridLayout(b);self.model_edit=QLineEdit();self.video_edit=QLineEdit();bm=QPushButton("Load Model");bm.clicked.connect(self.open_model);bv=QPushButton("Open Video");bv.clicked.connect(self.open_video);bw=QPushButton("Use Webcam");bw.clicked.connect(self.open_webcam);l.addWidget(QLabel("Model"),0,0);l.addWidget(self.model_edit,0,1);l.addWidget(bm,0,2);l.addWidget(self.video_edit,1,0,1,3);l.addWidget(bv,2,0,1,2);l.addWidget(bw,2,2);l.setColumnStretch(1,1);return b
    def build_analysis_box(self):
        b=QGroupBox("Analysis Settings");l=QVBoxLayout(b)
        self.imgsz_combo=QComboBox();self.imgsz_combo.addItem("1280 (OFT recommended)",1280);self.imgsz_combo.addItem("640 (faster)",640)
        self.imgsz_combo.setToolTip("Model input size only; source and exported video resolution stay unchanged.")
        self.imgsz_combo.currentIndexChanged.connect(self.refresh_current_frame_display)
        l.addWidget(QLabel("Model Input Size"));l.addWidget(self.imgsz_combo)
        self.chk_smoothing=QCheckBox("Smooth Center Point");self.chk_smoothing.setChecked(True);l.addWidget(self.chk_smoothing);return b

    def build_standing_box(self):
        b=QGroupBox("Standing / Rearing");l=QGridLayout(b);self.chk_standing_enable=QCheckBox("Enable");self.chk_standing_lines=QCheckBox("Show distance lines");self.chk_standing_lines.setChecked(True);self.chk_standing_require_body=QCheckBox("Require neck→pelvis short");self.chk_standing_require_body.setChecked(True)
        def spin(v,suffix):q=QSpinBox();q.setRange(0,2000);q.setValue(v);q.setSuffix(suffix);return q
        self.spin_nose_neck_th=spin(35," px");self.spin_neck_pelvis_th=spin(45," px");self.spin_pelvis_tail_th=spin(55," px");self.spin_nose_neck_weight=spin(10," %");self.spin_neck_pelvis_weight=spin(75," %");self.spin_pelvis_tail_weight=spin(15," %");self.spin_standing_score_th=spin(70," %");self.spin_max_bend_angle=spin(80," deg")
        l.addWidget(self.chk_standing_enable,0,0);l.addWidget(self.chk_standing_lines,0,1);l.addWidget(self.chk_standing_require_body,0,2);l.addWidget(QLabel("Distance threshold"),1,1);l.addWidget(QLabel("Weight"),1,2)
        for row,(name,th,we) in enumerate([("Nose → Neck",self.spin_nose_neck_th,self.spin_nose_neck_weight),("Neck → Pelvis",self.spin_neck_pelvis_th,self.spin_neck_pelvis_weight),("Pelvis → Tail base",self.spin_pelvis_tail_th,self.spin_pelvis_tail_weight)],2):l.addWidget(QLabel(name),row,0);l.addWidget(th,row,1);l.addWidget(we,row,2)
        l.addWidget(QLabel("Standing score threshold"),5,0,1,2);l.addWidget(self.spin_standing_score_th,5,2);l.addWidget(QLabel("Max bend angle"),6,0,1,2);l.addWidget(self.spin_max_bend_angle,6,2);self.standing_status_label=QLabel("CSV standing columns are added only when enabled.");self.standing_status_label.setWordWrap(True);l.addWidget(self.standing_status_label,7,0,1,3)
        for w in [self.chk_standing_enable,self.chk_standing_lines,self.chk_standing_require_body]:w.toggled.connect(self.on_standing_setting_changed)
        for w in [self.spin_nose_neck_th,self.spin_neck_pelvis_th,self.spin_pelvis_tail_th,self.spin_nose_neck_weight,self.spin_neck_pelvis_weight,self.spin_pelvis_tail_weight,self.spin_standing_score_th,self.spin_max_bend_angle]:w.valueChanged.connect(self.on_standing_setting_changed)
        return b
    def get_standing_settings(self):
        return {"enabled":self.chk_standing_enable.isChecked(),"show_lines":self.chk_standing_lines.isChecked(),"require_neck_pelvis_short":self.chk_standing_require_body.isChecked(),"nose_neck_threshold":float(self.spin_nose_neck_th.value()),"neck_pelvis_threshold":float(self.spin_neck_pelvis_th.value()),"pelvis_tail_threshold":float(self.spin_pelvis_tail_th.value()),"nose_neck_weight":float(self.spin_nose_neck_weight.value()),"neck_pelvis_weight":float(self.spin_neck_pelvis_weight.value()),"pelvis_tail_weight":float(self.spin_pelvis_tail_weight.value()),"score_threshold":float(self.spin_standing_score_th.value()),"max_bend_angle":float(self.spin_max_bend_angle.value()),"soft_threshold_ratio":.40}
    def on_standing_setting_changed(self):self.refresh_current_frame_display()

    def build_roi_box(self):
        b=QGroupBox("ROI");l=QGridLayout(b);self.roi_mode_combo=QComboBox();self.roi_mode_combo.addItems(["Free","Lock Current Aspect Ratio","Square"]);self.roi_mode_combo.currentIndexChanged.connect(self.on_ratio_mode_changed);self.btn_roi_apply=QPushButton("Apply ROI");self.btn_roi_apply.clicked.connect(self.apply_roi);self.btn_roi_cancel=QPushButton("Cancel ROI");self.btn_roi_cancel.clicked.connect(self.cancel_roi);self.btn_roi_full=QPushButton("Full-frame ROI");self.btn_roi_full.clicked.connect(self.reset_full_roi);self.crop_info=QLabel("ROI: Not set");l.addWidget(QLabel("Aspect Mode"),0,0);l.addWidget(self.roi_mode_combo,0,1,1,2);l.addWidget(self.btn_roi_apply,1,0);l.addWidget(self.btn_roi_cancel,1,1);l.addWidget(self.btn_roi_full,1,2);l.addWidget(self.crop_info,2,0,1,3);return b

    # ==================== ZONE V9 DISTINCT-COLOR LAYERS PANEL ====================
    ZONE_ROLE_KIND = qt_user_role(0)
    ZONE_ROLE_ID = qt_user_role(1)
    ZONE_ROLE_GROUP_ID = qt_user_role(2)

    # Distinct automatic colors. New Zones never reuse a color that is
    # currently used by another Zone. New Groups receive a different accent
    # from every other active Group.
    ZONE_AUTO_COLORS = [
        (255, 99, 132),   # coral
        (54, 162, 235),   # blue
        (255, 206, 86),   # yellow
        (75, 192, 192),   # teal
        (153, 102, 255),  # violet
        (255, 159, 64),   # orange
        (46, 204, 113),   # green
        (231, 76, 60),    # red
        (52, 152, 219),   # azure
        (241, 196, 15),   # gold
        (26, 188, 156),   # turquoise
        (142, 68, 173),   # purple
        (230, 126, 34),   # pumpkin
        (127, 140, 141),  # slate
        (22, 160, 133),   # emerald
        (192, 57, 43),    # brick
        (41, 128, 185),   # steel blue
        (243, 156, 18),   # amber
        (39, 174, 96),    # jade
        (211, 84, 0),     # burnt orange
    ]

    GROUP_ACCENT = [
        "#6b9ee8", "#b37bd9", "#5fb895", "#d49a58",
        "#d56f83", "#64b5cd", "#b3b75c", "#8f83df",
        "#d88151", "#5fc3aa", "#c779c6", "#7fa85e",
        "#cf6679", "#6f91c8", "#c6a15b", "#67b7a5",
    ]

    def build_zone_box(self):
        box = QGroupBox("Zones")
        lay = QVBoxLayout(box)
        lay.setSpacing(7)

        top = QHBoxLayout()
        self.chk_show_zones = QCheckBox("Show Zones")
        self.chk_show_zones.setChecked(True)
        self.chk_show_zones.toggled.connect(self.on_zone_setting_changed)
        top.addWidget(self.chk_show_zones)
        top.addStretch(1)
        lay.addLayout(top)

        tools = QHBoxLayout()
        self.new_zone_shape_combo = QComboBox()
        self.new_zone_shape_combo.addItems([
            "Rectangle", "Square", "Circle", "Ellipse", "Triangle",
            "Polygon", "Free-hand",
        ])
        self.new_zone_shape_combo.setToolTip("Choose Draw Method before New Zone")
        self.btn_region_create = QPushButton("+ New Zone")
        self.btn_region_create.setCheckable(True)
        self.btn_region_create.toggled.connect(self.on_region_create_toggled)
        self.btn_zone_clear = QPushButton("Clear All")
        self.btn_zone_clear.clicked.connect(self.clear_zones)
        tools.addWidget(QLabel("Draw"))
        tools.addWidget(self.new_zone_shape_combo, 1)
        tools.addWidget(self.btn_region_create)
        tools.addWidget(self.btn_zone_clear)
        lay.addLayout(tools)

        self.zone_tree = ZoneLayerTree()
        self.zone_tree.setToolTip(
            "Layers: checkbox + name + color + Edit. Ctrl-click/check multiple items to select. "
            "Drag Zones or Groups to change layer order or nesting. "
            "Use the disclosure arrow to expand/collapse Groups. Right-click for actions."
        )
        self.zone_tree.setContextMenuPolicy(qt_custom_context_menu())
        self.zone_tree.customContextMenuRequested.connect(self.on_zone_tree_context_menu)
        self.zone_tree.itemChanged.connect(self.on_zone_tree_item_changed)
        self.zone_tree.itemClicked.connect(self.on_zone_tree_item_clicked)
        self.zone_tree.itemDoubleClicked.connect(self.on_zone_tree_item_double_clicked)
        self.zone_tree.structureChanged.connect(self.on_zone_tree_structure_changed)
        self.zone_tree.dragFinished.connect(self.apply_zone_tree_selection)
        lay.addWidget(self.zone_tree)

        hint = QLabel(
            "Ctrl+click or check multiple items, then Ctrl+G / right-click → Group Selected. "
            "Groups contain Zones only. Group + Zone merges into the same Group. Drag to reorder. "
            "Click the arrow at the left of a Group to expand/collapse it."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8f9aa9; font-size:11px;")
        lay.addWidget(hint)

        self.zone_status_label = QLabel("Zones: 0")
        self.zone_status_label.setStyleSheet("color:#aeb8c6; font-size:11px;")
        lay.addWidget(self.zone_status_label)
        return box

    # ---------- group path model ----------
    # AnalysisZone keeps the nearest group in group_id/group_name for backward
    # compatibility with canvas group-move logic and existing exports.  The
    # complete nested hierarchy lives here as:
    #   zone_id -> [(outer_gid, outer_name), ..., (nearest_gid, nearest_name)]
    def _zone_ids(self):
        return {z.zone_id for z in self.preview.zones}

    def _cleanup_zone_selection(self):
        self.zone_selected_ids.intersection_update(self._zone_ids())

    def _cleanup_group_paths(self):
        """Normalize legacy/nested paths into the flat Group model.

        V8 intentionally does not support nested Groups. If an older runtime
        produced [OuterGroup, InnerGroup], keep the outer Group and flatten all
        descendant Zones into it.
        """
        valid = self._zone_ids()
        raw = getattr(self, "zone_group_paths", {})
        cleaned_paths = {}
        for zid, path in raw.items():
            if zid not in valid:
                continue
            path = list(path or [])
            cleaned_paths[zid] = path[:1] if path else []
        self.zone_group_paths = cleaned_paths

        for z in self.preview.zones:
            if z.zone_id not in self.zone_group_paths:
                if z.group_id:
                    self.zone_group_paths[z.zone_id] = [
                        (str(z.group_id), str(z.group_name or "Group"))
                    ]
                else:
                    self.zone_group_paths[z.zone_id] = []
            elif len(self.zone_group_paths[z.zone_id]) > 1:
                self.zone_group_paths[z.zone_id] = self.zone_group_paths[z.zone_id][:1]
            self._sync_zone_nearest_group(z.zone_id)

    def _zone_group_path(self, zone_id):
        self._cleanup_group_paths()
        return list(self.zone_group_paths.get(str(zone_id), []))

    def _set_zone_group_path(self, zone_id, path):
        """Assign at most one Group to a Zone.

        This intentionally flattens any accidental nested tree path. The first
        (outer) Group wins, so dragging Group A into Group B results in one flat
        Group B after tree synchronization, never Group B > Group A.
        """
        zone_id = str(zone_id)
        cleaned = []
        for gid, name in (path or []):
            gid = str(gid or "").strip()
            if not gid:
                continue
            cleaned = [(gid, str(name or "Group").strip() or "Group")]
            break
        self.zone_group_paths[zone_id] = cleaned
        self._sync_zone_nearest_group(zone_id)

    def _sync_zone_nearest_group(self, zone_id):
        idx = self._zone_index_by_id(zone_id)
        if idx < 0:
            return
        z = self.preview.zones[idx]
        path = list(getattr(self, "zone_group_paths", {}).get(str(zone_id), []))
        if path:
            z.group_id, z.group_name = path[-1]
        else:
            z.group_id = ""
            z.group_name = ""

    def _all_group_ids(self):
        self._cleanup_group_paths()
        return {
            gid
            for path in self.zone_group_paths.values()
            for gid, _ in path
        }

    def _group_name_by_id(self, group_id):
        group_id = str(group_id or "")
        for path in self.zone_group_paths.values():
            for gid, name in path:
                if gid == group_id:
                    return name or "Group"
        return "Group"

    def _group_parent_path(self, group_id):
        group_id = str(group_id or "")
        for path in self.zone_group_paths.values():
            for i, (gid, _name) in enumerate(path):
                if gid == group_id:
                    return list(path[:i])
        return []

    def _group_member_ids(self, group_id):
        group_id = str(group_id or "")
        if not group_id:
            return set()
        self._cleanup_group_paths()
        return {
            zid
            for zid, path in self.zone_group_paths.items()
            if any(gid == group_id for gid, _ in path)
        }

    def _selected_zones(self):
        self._cleanup_zone_selection()
        return [z for z in self.preview.zones if z.zone_id in self.zone_selected_ids]

    def _expand_group_selection(self, ids):
        ids = set(ids)
        # Preserve the V6 behavior: selecting a child Zone selects its nearest
        # Group.  A parent Group is selected explicitly from its own row.
        gids = {
            z.group_id
            for z in self.preview.zones
            if z.zone_id in ids and z.group_id
        }
        for gid in gids:
            ids.update(self._group_member_ids(gid))
        return ids

    def _zone_index_by_id(self, zone_id):
        return next((i for i, z in enumerate(self.preview.zones) if z.zone_id == zone_id), -1)

    def _active_group_ids(self):
        self._cleanup_group_paths()
        return {
            gid
            for path in self.zone_group_paths.values()
            for gid, _name in path
            if gid
        }

    def _cleanup_group_color_map(self):
        active = self._active_group_ids()
        stale = [gid for gid in self.group_color_map if gid not in active]
        for gid in stale:
            self.group_color_map.pop(gid, None)

    def _group_palette_index(self, group_id):
        """Return a stable color slot unique among currently active Groups."""
        if not group_id:
            return 0
        self._cleanup_group_color_map()
        if group_id in self.group_color_map:
            return int(self.group_color_map[group_id])

        used = {
            int(slot)
            for gid, slot in self.group_color_map.items()
            if gid != group_id
        }
        slot = 0
        while slot in used:
            slot += 1
        self.group_color_map[group_id] = int(slot)
        return int(slot)

    def _generated_group_accent(self, slot):
        # After the hand-picked palette is exhausted, continue with a
        # golden-angle HSV sequence so newly created Groups still do not collide.
        extra = int(slot) - len(self.GROUP_ACCENT)
        hue = (0.11 + extra * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.50, 0.88)
        return "#{:02x}{:02x}{:02x}".format(
            int(round(r * 255)), int(round(g * 255)), int(round(b * 255))
        )

    def _group_accent(self, group_id):
        slot = self._group_palette_index(group_id)
        if slot < len(self.GROUP_ACCENT):
            return self.GROUP_ACCENT[slot]
        return self._generated_group_accent(slot)

    def _group_bg(self, group_id):
        # Derive the dark row background from the Group accent, keeping the
        # same Group easy to recognize while remaining readable in dark mode.
        accent = self._group_accent(group_id).lstrip("#")
        r, g, b = (
            int(accent[0:2], 16),
            int(accent[2:4], 16),
            int(accent[4:6], 16),
        )
        base = (18, 23, 29)
        mix = 0.24
        rr = int(round(base[0] * (1.0 - mix) + r * mix))
        gg = int(round(base[1] * (1.0 - mix) + g * mix))
        bb = int(round(base[2] * (1.0 - mix) + b * mix))
        return "#{:02x}{:02x}{:02x}".format(rr, gg, bb)

    def _next_unique_zone_color(self):
        """Choose a visually distinct RGB color not used by any current Zone."""
        used = {
            tuple(int(c) for c in z.color)
            for z in self.preview.zones
        }

        for rgb in self.ZONE_AUTO_COLORS:
            rgb = tuple(int(c) for c in rgb)
            if rgb not in used:
                return rgb

        # Palette exhausted: continue indefinitely using golden-angle HSV.
        # Exact collision is forbidden; nearby colors are also avoided when
        # practical so the layer swatches remain easy to distinguish.
        candidate_index = 0
        while True:
            hue = (0.07 + candidate_index * 0.618033988749895) % 1.0
            sat = 0.68 if candidate_index % 2 == 0 else 0.56
            val = 0.96 if (candidate_index // 2) % 2 == 0 else 0.84
            rr, gg, bb = colorsys.hsv_to_rgb(hue, sat, val)
            rgb = (
                int(round(rr * 255)),
                int(round(gg * 255)),
                int(round(bb * 255)),
            )
            if rgb not in used:
                # Prefer at least a modest RGB separation from all current
                # colors; if there are many Zones, exact uniqueness still wins.
                distances = [
                    math.sqrt(sum((rgb[i] - other[i]) ** 2 for i in range(3)))
                    for other in used
                ]
                if not distances or min(distances) >= 42 or candidate_index > 240:
                    return rgb
            candidate_index += 1

    def _zone_item_flags(self):
        if is_qt6():
            return (
                Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable |
                Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled
            )
        return (
            Qt.ItemIsEnabled | Qt.ItemIsSelectable |
            Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled
        )

    def _group_item_flags(self):
        if is_qt6():
            return (
                Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable |
                Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled |
                Qt.ItemFlag.ItemIsDropEnabled
            )
        return (
            Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable |
            Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled
        )

    def _tree_item_kind(self, item):
        return item.data(0, self.ZONE_ROLE_KIND) if item is not None else None

    def _tree_item_zone_id(self, item):
        return str(item.data(0, self.ZONE_ROLE_ID) or "") if item is not None else ""

    def _tree_item_group_id(self, item):
        if item is None:
            return ""
        gid = item.data(0, self.ZONE_ROLE_GROUP_ID)
        if gid:
            return str(gid)
        zid = self._tree_item_zone_id(item)
        idx = self._zone_index_by_id(zid)
        return self.preview.zones[idx].group_id if idx >= 0 else ""

    def _tinted_layer_background(self, rgb, mix=0.20):
        """Blend a Zone color into the dark Layers background."""
        try:
            r, g, b = [int(clamp(c, 0, 255)) for c in rgb]
        except Exception:
            r, g, b = 79, 140, 255
        base = (24, 30, 37)
        return QColor(
            int(round(base[0] * (1.0 - mix) + r * mix)),
            int(round(base[1] * (1.0 - mix) + g * mix)),
            int(round(base[2] * (1.0 - mix) + b * mix)),
        )

    def _group_shared_color(self, group_id):
        member = next(
            (z for z in self.preview.zones if z.group_id == group_id),
            None,
        )
        return tuple(member.color) if member is not None else (79, 140, 255)

    def _set_tree_row_background(self, item, group_id="", zone_color=None):
        rgb = (
            self._group_shared_color(group_id)
            if group_id
            else tuple(zone_color or (82, 96, 112))
        )
        brush = QBrush(self._tinted_layer_background(rgb))
        for col in range(4):
            item.setBackground(col, brush)

    def _make_centered_color_swatch(self, rgb, tooltip, callback):
        """Return a centered, stable color button for a Tree item cell.

        The host/button consume their own mouse events so clicking the color
        block does not also trigger Tree selection/rebuild behavior.
        """
        r, g, b = [int(c) for c in rgb]
        host = QWidget()
        host.setStyleSheet("background: transparent;")
        layout = QHBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.setAlignment(align_center())

        swatch = QPushButton("")
        swatch.setFixedSize(20, 20)
        swatch.setToolTip(tooltip)
        try:
            no_focus = Qt.FocusPolicy.NoFocus if is_qt6() else Qt.NoFocus
            swatch.setFocusPolicy(no_focus)
            attr = (
                Qt.WidgetAttribute.WA_NoMousePropagation
                if is_qt6()
                else Qt.WA_NoMousePropagation
            )
            host.setAttribute(attr, True)
            swatch.setAttribute(attr, True)
        except Exception:
            pass
        swatch.setStyleSheet(
            "QPushButton{"
            f"background:rgb({r},{g},{b});"
            "border:1px solid rgba(255,255,255,175);"
            "border-radius:5px;padding:0px;margin:0px;min-width:0px;"
            "}"
            "QPushButton:hover{border:2px solid #ffffff;}"
            "QPushButton:pressed{border:2px solid #9fd0ff;}"
        )
        swatch.clicked.connect(callback)
        layout.addWidget(swatch, 0, align_center())
        return host

    def change_zone_color_by_id(self, zone_id):
        idx = self._zone_index_by_id(zone_id)
        if idx < 0:
            return
        zone = self.preview.zones[idx]
        r, g, b = [int(c) for c in zone.color]

        # Suspend automatic Tree refresh before opening the modal color dialog.
        # The dialog runs a nested Qt event loop, so this also protects the
        # clicked swatch from being rebuilt while its click handler is active.
        self.suppress_zone_list_refresh = True
        changed = False
        try:
            color = QColorDialog.getColor(
                QColor(r, g, b), self, "Choose Zone Color"
            )
            if not color.isValid():
                return
            rgb = (color.red(), color.green(), color.blue())
            if zone.group_id:
                for member in self.preview.zones:
                    if member.group_id == zone.group_id:
                        member.color = rgb
            else:
                zone.color = rgb
            self.zone_color_rgb = rgb
            self.preview._emit_zones_changed()
            changed = True
        finally:
            self.suppress_zone_list_refresh = False

        if changed:
            self.preview.update()
            self.refresh_current_frame_display()
            QTimer.singleShot(
                0,
                lambda zid=str(zone_id): self.refresh_zone_tree(
                    self._zone_index_by_id(zid)
                ),
            )

    def change_group_color_by_id(self, group_id):
        member = next(
            (z for z in self.preview.zones if z.group_id == group_id),
            None,
        )
        if member is not None:
            self.change_zone_color_by_id(member.zone_id)

    def _make_zone_tree_item(self, zone, parent=None):
        item = QTreeWidgetItem(parent if parent is not None else self.zone_tree)
        item.setFlags(self._zone_item_flags())
        item.setData(0, self.ZONE_ROLE_KIND, "zone")
        item.setData(0, self.ZONE_ROLE_ID, zone.zone_id)
        item.setData(0, self.ZONE_ROLE_GROUP_ID, zone.group_id or "")
        item.setCheckState(
            0, qt_checked() if zone.zone_id in self.zone_selected_ids else qt_unchecked()
        )
        # Display-only padding keeps the name visually separated from checkbox.
        item.setText(1, "  " + (zone.label or "Zone"))
        item.setToolTip(1, zone.label or "Zone")
        item.setText(2, "")
        self._set_tree_row_background(item, zone.group_id, zone_color=zone.color)

        white = QBrush(QColor("#f2f5f8"))
        item.setForeground(0, white)
        item.setForeground(1, white)
        item.setForeground(3, white)

        zone_id = str(zone.zone_id)
        swatch_host = self._make_centered_color_swatch(
            zone.color,
            "Change Group color" if zone.group_id else "Change Zone color",
            lambda _=False, zid=zone_id: self.change_zone_color_by_id(zid),
        )
        self.zone_tree.setItemWidget(item, 2, swatch_host)

        btn = QPushButton("Edit")
        btn.setMinimumWidth(84)
        btn.setFixedHeight(32)
        btn.setToolTip("Edit Zone")
        btn.setStyleSheet(
            "QPushButton{"
            "background:#252f3b;color:#f4f7fb;"
            "border:1px solid #4b5a6d;border-radius:8px;"
            "padding:4px 12px;min-width:0px;font-size:13px;font-weight:600;"
            "}"
            "QPushButton:hover{background:#303d4c;border-color:#6e8cb1;}"
        )
        btn.clicked.connect(
            lambda _=False, zid=zone_id: self.open_region_editor_by_id(zid)
        )
        self.zone_tree.setItemWidget(item, 3, btn)
        return item

    def _make_group_tree_item(self, group_id, group_name, parent=None, expanded=True):
        item = QTreeWidgetItem(self.zone_tree)
        item.setFlags(self._group_item_flags())
        item.setData(0, self.ZONE_ROLE_KIND, "group")
        item.setData(0, self.ZONE_ROLE_GROUP_ID, group_id)
        members = self._group_member_ids(group_id)
        selected = bool(members) and members.issubset(self.zone_selected_ids)
        item.setCheckState(0, qt_checked() if selected else qt_unchecked())
        item.setText(1, "  " + (group_name or "Group"))
        item.setToolTip(0, "Select / deselect this Group")
        item.setToolTip(
            1,
            "Use the arrow to expand/collapse. Edit or right-click to rename.",
        )
        item.setText(2, "")

        rgb = self._group_shared_color(group_id)
        self._set_tree_row_background(item, group_id, zone_color=rgb)
        white = QBrush(QColor("#ffffff"))
        item.setForeground(0, white)
        item.setForeground(1, white)
        item.setForeground(3, white)
        font = item.font(1)
        font.setBold(True)
        item.setFont(1, font)

        swatch_host = self._make_centered_color_swatch(
            rgb,
            "Change color for every Zone in this Group",
            lambda _=False, gid=str(group_id): self.change_group_color_by_id(gid),
        )
        self.zone_tree.setItemWidget(item, 2, swatch_host)

        edit = QPushButton("Edit")
        edit.setMinimumWidth(84)
        edit.setFixedHeight(32)
        edit.setToolTip("Rename Group")
        edit.setStyleSheet(
            "QPushButton{"
            "background:#252f3b;color:#f4f7fb;"
            "border:1px solid #4b5a6d;border-radius:8px;"
            "padding:4px 12px;min-width:0px;font-size:13px;font-weight:600;"
            "}"
            "QPushButton:hover{background:#303d4c;border-color:#6e8cb1;}"
        )
        edit.clicked.connect(
            lambda _=False, gid=str(group_id): self.rename_group_by_id(gid)
        )
        self.zone_tree.setItemWidget(item, 3, edit)
        item.setExpanded(bool(expanded))
        return item

    def _collect_expanded_state(self):
        state = {}
        if not hasattr(self, "zone_tree"):
            return state
        def visit(item):
            if self._tree_item_kind(item) == "group":
                state[self._tree_item_group_id(item)] = item.isExpanded()
            for j in range(item.childCount()):
                visit(item.child(j))
        for i in range(self.zone_tree.topLevelItemCount()):
            visit(self.zone_tree.topLevelItem(i))
        return state

    def refresh_zone_tree(self, selected_index=None):
        if not hasattr(self, "zone_tree"):
            return
        self._cleanup_zone_selection()
        self._cleanup_group_paths()
        expanded_state = self._collect_expanded_state()

        self._zone_tree_syncing = True
        try:
            self.zone_tree.clear()
            group_items = {}

            for zone in self.preview.zones:
                path = self._zone_group_path(zone.zone_id)
                parent = None
                if path:
                    gid, gname = path[0]
                    if gid not in group_items:
                        group_items[gid] = self._make_group_tree_item(
                            gid,
                            gname,
                            parent=None,
                            expanded=expanded_state.get(gid, True),
                        )
                    parent = group_items[gid]
                self._make_zone_tree_item(zone, parent)
        finally:
            self._zone_tree_syncing = False

        self.apply_zone_tree_selection()
        self.update_zone_status()

    def _descendant_zone_ids(self, item):
        out = set()
        if item is None:
            return out
        if self._tree_item_kind(item) == "zone":
            zid = self._tree_item_zone_id(item)
            if zid:
                out.add(zid)
            return out
        for j in range(item.childCount()):
            out.update(self._descendant_zone_ids(item.child(j)))
        return out

    def apply_zone_tree_selection(self):
        if not hasattr(self, "zone_tree"):
            return
        self._zone_tree_syncing = True
        try:
            def visit(item):
                kind = self._tree_item_kind(item)
                if kind == "zone":
                    zid = self._tree_item_zone_id(item)
                    selected = zid in self.zone_selected_ids
                    item.setCheckState(
                        0, qt_checked() if selected else qt_unchecked()
                    )
                    item.setSelected(selected)
                elif kind == "group":
                    members = self._descendant_zone_ids(item)
                    selected = bool(members) and members.issubset(self.zone_selected_ids)
                    item.setCheckState(
                        0, qt_checked() if selected else qt_unchecked()
                    )
                    item.setSelected(selected)
                    item.setForeground(1, QBrush(QColor("#ffffff")))
                for j in range(item.childCount()):
                    visit(item.child(j))

            for i in range(self.zone_tree.topLevelItemCount()):
                visit(self.zone_tree.topLevelItem(i))
        finally:
            self._zone_tree_syncing = False

    def _apply_zone_selection(self, ids, primary_index=-1, sync_canvas=True):
        self._cleanup_zone_selection()
        self.zone_selected_ids = self._expand_group_selection(ids) & self._zone_ids()
        if primary_index < 0 and self.zone_selected_ids:
            primary_index = next(
                (
                    i for i, z in enumerate(self.preview.zones)
                    if z.zone_id in self.zone_selected_ids
                ),
                -1,
            )
        if sync_canvas:
            self.preview.set_zone_selection_ids(
                self.zone_selected_ids,
                primary_index if 0 <= primary_index < len(self.preview.zones) else None,
                emit=False,
            )
        self.apply_zone_tree_selection()

    def _ctrl_select_active(self):
        mods = QApplication.keyboardModifiers()
        ctrl = Qt.KeyboardModifier.ControlModifier if is_qt6() else Qt.ControlModifier
        return bool(mods & ctrl)

    def _selection_after_click(self, target_ids):
        target_ids = set(target_ids)
        if not self._ctrl_select_active():
            return target_ids
        current = set(self.zone_selected_ids)
        if target_ids and target_ids.issubset(current):
            current.difference_update(target_ids)
        else:
            current.update(target_ids)
        return current

    def on_zone_tree_item_clicked(self, item, column):
        if self._zone_tree_syncing or item is None:
            return
        if column == 0:
            return

        kind = self._tree_item_kind(item)
        if kind == "group":
            gid = self._tree_item_group_id(item)
            target = self._group_member_ids(gid)
            primary = next(
                (
                    i for i, z in enumerate(self.preview.zones)
                    if z.zone_id in target
                ),
                -1,
            )
            self._apply_zone_selection(
                self._selection_after_click(target), primary, True
            )
        elif kind == "zone":
            zid = self._tree_item_zone_id(item)
            idx = self._zone_index_by_id(zid)
            if idx >= 0:
                zone = self.preview.zones[idx]
                target = (
                    self._group_member_ids(zone.group_id)
                    if zone.group_id
                    else {zone.zone_id}
                )
                self._apply_zone_selection(
                    self._selection_after_click(target), idx, True
                )

    def on_zone_tree_item_changed(self, item, column):
        if getattr(self, "_zone_tree_syncing", False):
            return
        kind = self._tree_item_kind(item)
        if column != 0 or kind not in ("zone", "group"):
            return

        if kind == "group":
            target = self._group_member_ids(self._tree_item_group_id(item))
            primary = next(
                (
                    i for i, z in enumerate(self.preview.zones)
                    if z.zone_id in target
                ),
                -1,
            )
        else:
            zid = self._tree_item_zone_id(item)
            idx = self._zone_index_by_id(zid)
            if idx < 0:
                return
            zone = self.preview.zones[idx]
            target = (
                self._group_member_ids(zone.group_id)
                if zone.group_id
                else {zone.zone_id}
            )
            primary = idx

        current = set(self.zone_selected_ids)
        if item.checkState(0) == qt_checked():
            current.update(target)
        else:
            current.difference_update(target)
        self._apply_zone_selection(current, primary, True)

    def _prompt_layer_name(self, title, label, current):
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setModal(True)
        dlg.setMinimumWidth(480)
        dlg.setStyleSheet("""
            QDialog {
                background: #171c23;
                color: #f2f5f8;
            }
            QLabel {
                color: #f2f5f8;
                font-size: 13px;
            }
            QLineEdit {
                background: #222a34;
                color: #ffffff;
                border: 1px solid #536278;
                border-radius: 8px;
                padding: 8px 10px;
                font-size: 14px;
                selection-background-color: #4f8cff;
                selection-color: #ffffff;
            }
            QPushButton {
                background: #27313d;
                color: #f4f7fb;
                border: 1px solid #4b5a6d;
                border-radius: 8px;
                padding: 7px 16px;
                min-width: 76px;
            }
            QPushButton:hover {
                background: #344252;
            }
        """)

        root = QVBoxLayout(dlg)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        lab = QLabel(label)
        root.addWidget(lab)

        edit = QLineEdit(str(current or ""))
        edit.setMinimumWidth(420)
        edit.setMinimumHeight(38)
        edit.selectAll()
        root.addWidget(edit)

        if is_qt6():
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok |
                QDialogButtonBox.StandardButton.Cancel
            )
        else:
            buttons = QDialogButtonBox(
                QDialogButtonBox.Ok | QDialogButtonBox.Cancel
            )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        root.addWidget(buttons)

        edit.setFocus()
        accepted = QDialog.DialogCode.Accepted if is_qt6() else QDialog.Accepted
        if dialog_exec(dlg) != accepted:
            return None
        return edit.text().strip()

    def rename_zone_by_id(self, zone_id):
        idx = self._zone_index_by_id(zone_id)
        if idx < 0:
            return
        z = self.preview.zones[idx]
        value = self._prompt_layer_name("Rename Zone", "Zone name", z.label)
        if value is None:
            return
        z.label = self.preview._unique_zone_label(value, idx)
        self.preview._emit_zones_changed()
        self.preview.update()

    def rename_group_by_id(self, group_id):
        group_id = str(group_id or "")
        if not group_id or group_id not in self._all_group_ids():
            return
        current = self._group_name_by_id(group_id)
        value = self._prompt_layer_name("Rename Group", "Group name", current)
        if value is None:
            return
        name = self._unique_group_name(value, group_id)

        for zid, path in list(self.zone_group_paths.items()):
            changed = False
            new_path = []
            for gid, old_name in path:
                if gid == group_id:
                    new_path.append((gid, name))
                    changed = True
                else:
                    new_path.append((gid, old_name))
            if changed:
                self._set_zone_group_path(zid, new_path)

        self.preview._emit_zones_changed()
        self.preview.update()

    def on_zone_tree_item_double_clicked(self, item, column):
        if item is None or column != 1:
            return
        kind = self._tree_item_kind(item)
        if kind == "group":
            self.rename_group_by_id(self._tree_item_group_id(item))
        elif kind == "zone":
            self.rename_zone_by_id(self._tree_item_zone_id(item))

    def _context_select_item_if_needed(self, item):
        if item is None:
            return
        kind = self._tree_item_kind(item)
        if kind == "group":
            ids = self._group_member_ids(self._tree_item_group_id(item))
            if not ids.issubset(self.zone_selected_ids):
                primary = next(
                    (
                        i for i, z in enumerate(self.preview.zones)
                        if z.zone_id in ids
                    ),
                    -1,
                )
                self._apply_zone_selection(ids, primary, True)
        elif kind == "zone":
            zid = self._tree_item_zone_id(item)
            idx = self._zone_index_by_id(zid)
            if idx >= 0 and zid not in self.zone_selected_ids:
                z = self.preview.zones[idx]
                ids = (
                    self._group_member_ids(z.group_id)
                    if z.group_id
                    else {zid}
                )
                self._apply_zone_selection(ids, idx, True)

    def _selected_group_subjects(self):
        """Return fully-selected flat layer entities.

        Example:
            Group 01(selected) + Zone 03(selected)
        becomes:
            [("group", group01_id), ("zone", zone03_id)]

        V8 merges Zone 03 INTO Group 01. It never creates a Group around a Group.
        """
        out = []
        selected = set(self.zone_selected_ids)

        def visit(item):
            kind = self._tree_item_kind(item)
            if kind == "group":
                members = self._descendant_zone_ids(item)
                if members and members.issubset(selected):
                    out.append(("group", self._tree_item_group_id(item)))
                    return
                for j in range(item.childCount()):
                    visit(item.child(j))
            elif kind == "zone":
                zid = self._tree_item_zone_id(item)
                if zid in selected:
                    out.append(("zone", zid))

        for i in range(self.zone_tree.topLevelItemCount()):
            visit(self.zone_tree.topLevelItem(i))
        return out

    def _subject_parent_path(self, subject):
        kind, ident = subject
        if kind == "zone":
            return self._zone_group_path(ident)
        return self._group_parent_path(ident)

    def on_zone_tree_context_menu(self, pos):
        item = self.zone_tree.itemAt(pos)
        self._context_select_item_if_needed(item)
        menu = QMenu(self)
        kind = self._tree_item_kind(item) if item is not None else None

        subjects = self._selected_group_subjects()
        if len(subjects) >= 2:
            a_group = menu.addAction("Group Selected")
            a_group.triggered.connect(self.group_selected_zones)
            menu.addSeparator()

        if kind == "group":
            gid = self._tree_item_group_id(item)
            a_rename = menu.addAction("Rename Group")
            a_rename.triggered.connect(
                lambda _=False, g=gid: self.rename_group_by_id(g)
            )
            a_ungroup = menu.addAction("Ungroup")
            a_ungroup.triggered.connect(
                lambda _=False, g=gid: self.ungroup_group_by_id(g)
            )
        elif kind == "zone":
            zid = self._tree_item_zone_id(item)
            idx = self._zone_index_by_id(zid)
            a_edit = menu.addAction("Edit Zone")
            a_edit.triggered.connect(
                lambda _=False, z=zid: self.open_region_editor_by_id(z)
            )
            a_rename = menu.addAction("Rename Zone")
            a_rename.triggered.connect(
                lambda _=False, z=zid: self.rename_zone_by_id(z)
            )
            if idx >= 0 and self.preview.zones[idx].group_id:
                gid = self.preview.zones[idx].group_id
                menu.addSeparator()
                a_rg = menu.addAction("Rename Group")
                a_rg.triggered.connect(
                    lambda _=False, g=gid: self.rename_group_by_id(g)
                )
                a_ug = menu.addAction("Ungroup")
                a_ug.triggered.connect(
                    lambda _=False, g=gid: self.ungroup_group_by_id(g)
                )
            menu.addSeparator()
            a_del = menu.addAction("Delete Zone")
            a_del.triggered.connect(
                lambda _=False, z=zid: self.delete_zone_by_id(z)
            )

        if not menu.actions():
            return
        global_pos = self.zone_tree.viewport().mapToGlobal(pos)
        if is_qt6():
            menu.exec(global_pos)
        else:
            menu.exec_(global_pos)

    def find_group_tree_item(self, group_id):
        def visit(item):
            if (
                self._tree_item_kind(item) == "group" and
                self._tree_item_group_id(item) == group_id
            ):
                return item
            for j in range(item.childCount()):
                found = visit(item.child(j))
                if found is not None:
                    return found
            return None

        for i in range(self.zone_tree.topLevelItemCount()):
            found = visit(self.zone_tree.topLevelItem(i))
            if found is not None:
                return found
        return None

    def _walk_tree_zone_paths(self):
        out = []

        def visit(item, path):
            kind = self._tree_item_kind(item)
            if kind == "zone":
                zid = self._tree_item_zone_id(item)
                if zid:
                    out.append((zid, list(path)))
                return
            if kind == "group":
                gid = self._tree_item_group_id(item)
                gname = item.text(1).strip() or "Group"
                path = list(path) + [(gid, gname)]
            for j in range(item.childCount()):
                visit(item.child(j), path)

        for i in range(self.zone_tree.topLevelItemCount()):
            visit(self.zone_tree.topLevelItem(i), [])
        return out

    def on_zone_tree_structure_changed(self):
        if getattr(self, "_zone_tree_syncing", False):
            return

        by_id = {z.zone_id: z for z in self.preview.zones}
        new_order = []
        seen = set()

        for zid, path in self._walk_tree_zone_paths():
            z = by_id.get(zid)
            if z is None or zid in seen:
                continue
            # No nested Groups: if Qt temporarily produced Group B > Group A,
            # flatten the Zone directly into the outer Group B.
            flat_path = list(path[:1]) if path else []
            self._set_zone_group_path(zid, flat_path)
            new_order.append(z)
            seen.add(zid)

        # Safety: malformed drag/drop must never delete a Zone.
        for z in self.preview.zones:
            if z.zone_id not in seen:
                self._set_zone_group_path(z.zone_id, [])
                new_order.append(z)

        self.preview.zones = new_order
        self._synchronize_group_zone_colors()
        self.preview._emit_zones_changed()
        self.preview.update()

    def on_zone_canvas_selection_changed(self, index):
        ids = set(self.preview.zone_selected_ids)
        self._apply_zone_selection(ids, index, sync_canvas=False)

    def _all_group_names(self, skip_gid=""):
        self._cleanup_group_paths()
        names = set()
        for path in self.zone_group_paths.values():
            for gid, name in path:
                if gid != skip_gid and name:
                    names.add(name.strip().casefold())
        return names

    def _next_unique_group_name(self):
        used = self._all_group_names()
        n = 1
        while True:
            name = f"Group {n:02d}"
            if name.casefold() not in used:
                return name
            n += 1

    def _unique_group_name(self, name, current_gid=""):
        name = (name or "").strip() or self._next_unique_group_name()
        used = self._all_group_names(current_gid)
        if name.casefold() not in used:
            return name
        n = 2
        while True:
            candidate = f"{name} {n:02d}"
            if candidate.casefold() not in used:
                return candidate
            n += 1

    def _synchronize_group_zone_colors(self, group_ids=None):
        """Make every Zone inside a Group use one shared Zone color.

        The first/topmost member defines the color. When a Zone is dragged into
        an existing Group or Groups are merged, all members immediately adopt
        that Group's established color. Group row accent/background remains a
        separate UI color and is not used for the actual Zone fill.
        """
        if group_ids is None:
            group_ids = {z.group_id for z in self.preview.zones if z.group_id}
        else:
            group_ids = {str(g) for g in group_ids if g}
        for gid in group_ids:
            members = [z for z in self.preview.zones if z.group_id == gid]
            if not members:
                continue
            shared = tuple(int(c) for c in members[0].color)
            for z in members:
                z.color = shared

    def group_selected_zones(self):
        """Create or extend one FLAT Group.

        Rules:
        - Zone + Zone -> create a new Group.
        - Existing Group + Zone(s) -> add the Zone(s) into that SAME Group.
        - Group + Group -> merge into the first/topmost existing Group.
        - Nested Groups are never created.
        """
        subjects = self._selected_group_subjects()
        if len(subjects) < 2:
            return

        selected_leaf_ids = set()
        existing_group_ids = []
        for kind, ident in subjects:
            if kind == "zone":
                selected_leaf_ids.add(ident)
            else:
                existing_group_ids.append(ident)
                selected_leaf_ids.update(self._group_member_ids(ident))

        if len(selected_leaf_ids) < 2:
            return

        # Preserve the first/topmost existing Group when one is part of the
        # selection. This is the expected Group01 + Zone03 -> Group01 behavior.
        primary_gid = ""
        for z in self.preview.zones:
            for gid in existing_group_ids:
                if z.zone_id in self._group_member_ids(gid):
                    primary_gid = gid
                    break
            if primary_gid:
                break

        if primary_gid:
            gid = primary_gid
            name = self._group_name_by_id(gid)
        else:
            gid = f"group_{uuid.uuid4().hex[:12]}"
            name = self._next_unique_group_name()

        # Keep all selected layers contiguous in actual drawing/layer order.
        indices = [
            i for i, z in enumerate(self.preview.zones)
            if z.zone_id in selected_leaf_ids
        ]
        if not indices:
            return
        insert_at = min(indices)
        moving = [
            z for z in self.preview.zones
            if z.zone_id in selected_leaf_ids
        ]
        remaining = [
            z for z in self.preview.zones
            if z.zone_id not in selected_leaf_ids
        ]

        # Flatten every selected Zone directly into the chosen Group.
        # Any other selected Group is dissolved automatically.
        for zid in selected_leaf_ids:
            self._set_zone_group_path(zid, [(gid, name)])

        self.preview.zones = (
            remaining[:insert_at] + moving + remaining[insert_at:]
        )
        # Group members are one behavioral region family, so their actual Zone
        # fill colors are unified as well. Existing Group color wins when the
        # Group is being extended; otherwise the topmost selected Zone wins.
        self._synchronize_group_zone_colors({gid})
        self.zone_selected_ids = set(selected_leaf_ids)
        primary = next(
            (
                i for i, z in enumerate(self.preview.zones)
                if z.zone_id in selected_leaf_ids
            ),
            -1,
        )
        self.preview.set_zone_selection_ids(
            selected_leaf_ids, primary_index=primary, emit=False
        )
        self.preview._emit_zones_changed()
        self.preview.update()

        if existing_group_ids:
            self.log(
                f"Updated '{name}' with {len(selected_leaf_ids)} Zone(s)."
            )
        else:
            self.log(
                f"Created '{name}' with {len(selected_leaf_ids)} Zone(s)."
            )

    def ungroup_group_by_id(self, group_id):
        members = self._group_member_ids(group_id)
        if not members:
            return

        for zid in members:
            path = self._zone_group_path(zid)
            new_path = [
                (gid, name)
                for gid, name in path
                if gid != group_id
            ]
            self._set_zone_group_path(zid, new_path)

        self.zone_selected_ids = set(members)
        primary = next(
            (
                i for i, z in enumerate(self.preview.zones)
                if z.zone_id in members
            ),
            -1,
        )
        self.preview.set_zone_selection_ids(
            members, primary_index=primary, emit=False
        )
        self.preview._emit_zones_changed()
        self.preview.update()
        self.log("Ungroup completed.")

    def ungroup_selected_zones(self):
        subjects = self._selected_group_subjects()
        groups = [ident for kind, ident in subjects if kind == "group"]
        if len(groups) == 1:
            self.ungroup_group_by_id(groups[0])
        else:
            # Backward-compatible nearest-group behavior for a selected child.
            zones = self._selected_zones()
            gids = {z.group_id for z in zones if z.group_id}
            if len(gids) == 1:
                self.ungroup_group_by_id(next(iter(gids)))

    def rename_selected_group(self):
        subjects = self._selected_group_subjects()
        groups = [ident for kind, ident in subjects if kind == "group"]
        if len(groups) == 1:
            self.rename_group_by_id(groups[0])
            return
        zones = self._selected_zones()
        gids = {z.group_id for z in zones if z.group_id}
        if len(gids) == 1:
            self.rename_group_by_id(next(iter(gids)))

    def on_region_create_toggled(self, checked):
        if self.zone_ui_loading:
            return
        if checked and self.preview.frame_bgr is None:
            self.zone_ui_loading = True
            self.btn_region_create.setChecked(False)
            self.zone_ui_loading = False
            self.show_info("Please load a video first.")
            return
        if checked:
            self.region_count_before_create = len(self.preview.zones)
            self.zone_selected_ids = set()
            self.preview.select_zone(-1, True)
            shape = self.new_zone_shape_combo.currentText()
            # Every newly created Zone starts with a color different from all
            # current Zones. The user can still override it later in Edit Zone.
            self.zone_color_rgb = self._next_unique_zone_color()
            self.preview.set_zone_params(
                shape, self.preview.next_unique_zone_name(),
                self.zone_color_rgb, self.default_zone_alpha,
            )
            self.preview.set_zone_drawing_enabled(True)
            self.preview.set_show_zones(self.chk_show_zones.isChecked())
            normalized = normalize_zone_shape_name(shape)
            if normalized == "polygon":
                self.state_info.setText("Status: Polygon — click vertices; double-click to finish")
            elif normalized == "freehand":
                self.state_info.setText("Status: Free-hand — hold, draw, release")
            else:
                self.state_info.setText(f"Status: Draw {shape} Zone")
        else:
            self.preview.set_zone_drawing_enabled(False)
            self.state_info.setText("Status: Idle")

    def on_zone_create_finished(self):
        if self.btn_region_create.isChecked():
            self.zone_ui_loading = True
            self.btn_region_create.setChecked(False)
            self.zone_ui_loading = False
        self.preview.set_zone_drawing_enabled(False)
        created = len(self.preview.zones) > self.region_count_before_create
        idx = self.preview.selected_zone_index()
        if created and idx >= 0 and idx < len(self.preview.zones):
            self.zone_selected_ids = set(self.preview.zone_selected_ids)
            zone_id = str(self.preview.zones[idx].zone_id)
            # Never keep a delayed list index: tree/list refresh, reorder or
            # delete can invalidate it before the timer fires.
            QTimer.singleShot(
                0,
                lambda zid=zone_id: self.open_region_editor_by_id(zid, True),
            )

    def open_region_editor_by_id(self, zone_id, is_new=False):
        idx = self._zone_index_by_id(zone_id)
        if idx >= 0:
            self.open_region_editor(idx, bool(is_new))

    def open_region_editor(self, index, is_new=False):
        if not (0 <= index < len(self.preview.zones)):
            return
        dlg = RegionEditDialog(
            self.preview.zones[index], self,
            "New Zone" if is_new else "Edit Zone",
        )
        accepted = QDialog.DialogCode.Accepted if is_qt6() else QDialog.Accepted
        if dialog_exec(dlg) == accepted:
            vals = dlg.values()
            self.zone_color_rgb = tuple(vals["color_rgb"])
            self.default_zone_alpha = int(vals["alpha"])
            self.suppress_zone_list_refresh = True
            try:
                self.preview.update_zone(index, **vals)
                edited = self.preview.zones[index]
                if edited.group_id:
                    shared = tuple(int(c) for c in edited.color)
                    for member in self.preview.zones:
                        if member.group_id == edited.group_id:
                            member.color = shared
            finally:
                self.suppress_zone_list_refresh = False
            self.refresh_zone_tree(index)
            self.preview._emit_zones_changed()
            self.refresh_current_frame_display()

    def delete_zone_by_id(self, zone_id):
        idx = self._zone_index_by_id(zone_id)
        if idx >= 0:
            self.delete_zone_by_index(idx)

    def delete_zone_by_index(self, index):
        if not (0 <= index < len(self.preview.zones)):
            return
        deleted = self.preview.zones[index]
        self.zone_selected_ids.discard(deleted.zone_id)
        self.zone_group_paths.pop(deleted.zone_id, None)
        self.preview.zones.pop(index)
        new_idx = min(index, len(self.preview.zones) - 1)
        if new_idx >= 0:
            self.preview.select_zone(new_idx, False)
            self.zone_selected_ids = set(self.preview.zone_selected_ids)
        else:
            self.preview.select_zone(-1, False)
            self.zone_selected_ids = set()
        self.preview._emit_zones_changed()
        self.preview.update()

    def delete_selected_zones(self):
        ids = set(self.zone_selected_ids)
        if not ids:
            return
        self.preview.zones = [z for z in self.preview.zones if z.zone_id not in ids]
        for zid in ids:
            self.zone_group_paths.pop(zid, None)
        self.zone_selected_ids = set()
        self.preview.set_zone_selection_ids(set(), primary_index=-1, emit=False)
        self.preview._emit_zones_changed()
        self.preview.update()

    def update_zone_status(self):
        self._cleanup_group_paths()
        groups = self._all_group_ids()
        self.zone_status_label.setText(
            f"Zones: {len(self.preview.zones)}  |  Groups: {len(groups)}"
        )

    def on_zone_setting_changed(self):
        self.preview.set_show_zones(self.chk_show_zones.isChecked())
        self.refresh_current_frame_display()

    def on_zones_changed(self, zones):
        self._cleanup_zone_selection()
        self._cleanup_group_paths()
        self.update_zone_status()
        if not self.suppress_zone_list_refresh:
            self.refresh_zone_tree(self.preview.selected_zone_index())

    def clear_zones(self):
        self.zone_selected_ids = set()
        self.zone_group_paths = {}
        self.group_color_map = {}
        self.preview.clear_zones()

    def current_analysis_zones(self):
        return self.preview.get_zones()

    def clear_zones_for_coordinate_change(self):
        if self.preview.get_zones():
            self.zone_selected_ids = set()
            self.zone_group_paths = {}
            self.preview.clear_zones()
            self.log("Regions were cleared because the video coordinate space changed.")


    def build_display_box(self):
        b=QGroupBox("Display");l=QVBoxLayout(b);self.chk_points=QCheckBox("Show Keypoints");self.chk_skeleton=QCheckBox("Show Skeleton");self.chk_labels=QCheckBox("Show Keypoint Labels");self.chk_traj=QCheckBox("Show Trajectory");self.chk_heading=QCheckBox("Show Heading Arrow");self.chk_points.setChecked(True);self.chk_skeleton.setChecked(True);self.chk_traj.setChecked(True);self.chk_heading.setChecked(True)
        for w in [self.chk_points,self.chk_skeleton,self.chk_labels,self.chk_traj,self.chk_heading]:w.toggled.connect(self.refresh_current_frame_display);l.addWidget(w)
        return b


    def build_export_box(self):
        b=QGroupBox("Export");l=QVBoxLayout(b);self.chk_export_raw=QCheckBox("Export Raw ROI Video");self.chk_export_annotated=QCheckBox("Export Annotated ROI Video");self.chk_export_csv=QCheckBox("Export CSV");self.chk_export_raw.setChecked(True);self.chk_export_annotated.setChecked(True);self.chk_export_csv.setChecked(True);self.btn_export_all=QPushButton("Start Export");self.btn_export_all.clicked.connect(self.export_selected_outputs);self.btn_cancel_export=QPushButton("Cancel Export");self.btn_cancel_export.clicked.connect(self.cancel_export);self.btn_cancel_export.setEnabled(False)
        for w in [self.chk_export_raw,self.chk_export_annotated,self.chk_export_csv,self.btn_export_all,self.btn_cancel_export]:l.addWidget(w)
        return b
    def build_log_box(self):b=QGroupBox("Log");l=QVBoxLayout(b);self.log_box=QTextEdit();self.log_box.setReadOnly(True);l.addWidget(self.log_box);return b

    def apply_styles(self):
        self.setStyleSheet('''
        QWidget{background:#101318;color:#e7eaf0;font-size:13px;font-family:"Microsoft JhengHei","Segoe UI";}
        QGroupBox,QFrame{background:#171b22;border:1px solid #2f3742;border-radius:14px;margin-top:8px;padding-top:12px;font-weight:bold;}
        QGroupBox::title{subcontrol-origin:margin;left:12px;padding:0 4px;}
        QLineEdit,QTextEdit,QSpinBox,QComboBox{background:#20242b;border:1px solid #3a3f47;border-radius:8px;padding:6px;color:#f1f3f5;}
        QPushButton{background:#242c36;border:1px solid #3f4957;border-radius:11px;padding:9px 12px;font-weight:bold;min-width:44px;}
        QPushButton:hover{background:#2f3946;} QPushButton:disabled{background:#171b22;color:#78808c;}
        QSlider::groove:horizontal{height:8px;background:#222831;border-radius:4px;} QSlider::handle:horizontal{background:#4f8cff;width:18px;margin:-5px 0;border-radius:9px;}
        QProgressBar{border:1px solid #3a3f47;border-radius:8px;text-align:center;background:#1c2026;min-height:24px;} QProgressBar::chunk{background:#4f8cff;border-radius:8px;}
        QTreeWidget{background:#141920;border:1px solid #2d3540;border-radius:10px;padding:3px;outline:0px;}
        QTreeWidget::item{height:36px;border:0px;padding:2px 4px;}
        QTreeWidget::item:hover{background:#202833;}
        QTreeWidget::item:selected{border:1px solid #6c8fbd;}
        QTreeView::indicator{width:16px;height:16px;}
        QTreeView::indicator:unchecked{border:1px solid #6f7a89;border-radius:4px;background:#11161c;}
        QTreeView::indicator:checked{border:1px solid #8bb8ff;border-radius:4px;background:#4f8cff;}
        ''')
    def setup_shortcuts(self):
        for key,fn in [("Space",self.toggle_play_pause),("A",lambda:self.step_frame(-1)),("D",lambda:self.step_frame(1)),("Shift+A",lambda:self.step_frame(-10)),("Shift+D",lambda:self.step_frame(10)),("I",self.set_in_here),("O",self.set_out_here),("R",self.reset_full_roi),("Delete",self.delete_selected_zones),("Ctrl+G",self.group_selected_zones),("Ctrl+Shift+G",self.ungroup_selected_zones)]:
            sc=QShortcut(QKeySequence(key),self);sc.activated.connect(fn)
    def log(self,text):self.log_box.append(str(text))
    def show_error(self,text):self.log(f"[Error] {text}");QMessageBox.critical(self,"Error",str(text));self.set_export_busy(False)
    def show_info(self,text):self.log(f"[Info] {text}");QMessageBox.information(self,"Info",str(text))
    def current_ratio_mode(self):return "locked" if self.roi_mode_combo.currentIndex()==1 else "square" if self.roi_mode_combo.currentIndex()==2 else "free"
    def on_ratio_mode_changed(self):self.preview.set_ratio_mode(self.current_ratio_mode())
    def set_export_busy(self,busy):self.btn_export_all.setEnabled(not busy and not self.recording_active);self.btn_cancel_export.setEnabled(busy or self.recording_active);self.btn_cancel_export.setText("Stop Recording" if self.recording_active else "Cancel Export");self.imgsz_combo.setEnabled(not busy and not self.recording_active);self.update_source_mode_ui()
    def update_analysis_button(self):self.btn_toggle_analysis.setText("Pause Analysis" if self.analysis_active else "Start Analysis")
    def update_play_button(self):self.btn_play_pause.setText("⏸" if self.is_playing else "▶");self.state_info.setText("Status: Playing" if self.is_playing else ("Status: Paused" if self.cap is not None else "Status: Idle"))
    def update_roi_buttons(self):
        locked=self.confirmed_roi is not None;self.btn_roi_apply.setEnabled(self.cap is not None and self.preview.has_crop and not locked);self.btn_roi_cancel.setEnabled(locked);self.preview.set_edit_enabled(not locked);self.roi_state_label.setText("ROI: Applied" if locked else "ROI: Not applied")
    def update_source_mode_ui(self):
        webcam=self.source_mode=="webcam";self.timeline.setVisible(not webcam);self.btn_set_in.setVisible(not webcam);self.btn_set_out.setVisible(not webcam);self.btn_stop.setVisible(not webcam);self.btn_export_all.setText("Stop Recording" if self.recording_active else ("Start Recording" if webcam else "Start Export"))
    def update_info_labels(self):
        if self.source_mode=="webcam":self.video_info.setText(f"Source: Webcam | {self.frame_w} × {self.frame_h} | FPS {self.fps:.2f}");self.frame_info.setText(f"Frame: {self.current_frame}")
        else:self.video_info.setText(f"Video: {self.frame_w} × {self.frame_h} | FPS {self.fps:.2f} | Duration {fmt_time(self.duration_sec)}");self.frame_info.setText(f"Frame: {self.current_frame}/{max(0,self.total_frames-1)}")
        self.current_time_label.setText("Current: LIVE" if self.source_mode=="webcam" else f"Current: {fmt_time(self.current_frame/max(self.fps,1))}");self.range_time_label.setText(f"In {fmt_time(self.timeline.left_value/max(self.fps,1))} | Out {fmt_time(self.timeline.right_value/max(self.fps,1))}");self.speed_label.setText(f"Speed: {self.state.speed_px_s:.2f} px/s" if self.analysis_active and self.state.center_smooth is not None else "Speed: -");self.heading_label.setText(f"Heading: {self.state.heading_deg:.1f}°" if self.analysis_active and self.state.heading_deg is not None else "Heading: -")

    # ---------------- Sources ----------------
    def reset_source_calibration(self):
        pass

    def open_model(self):
        path,_=QFileDialog.getOpenFileName(self,"Select Model","","Model (*.pt *.onnx);;All Files (*.*)")
        if not path:return
        try:
            self.stop_live_worker();self.model=YOLO(path)
            try:self.model.fuse()
            except Exception:pass
            self.model_path=path;self.model_edit.setText(path);self.log(f"Model loaded: {path}")
        except Exception as e:self.model=None;self.model_path="";self.show_error(f"Failed to load model: {e}")
    def open_video(self):
        path,_=QFileDialog.getOpenFileName(self,"Select Video","","Videos (*.mp4 *.mov *.avi *.mkv *.webm);;All Files (*.*)")
        if not path:return
        safe_release(self.cap);self.pause_playback_only();self.invalidate_live_jobs();cap=cv2.VideoCapture(path)
        if not cap.isOpened():self.show_error("Unable to open the video.");return
        self.reset_source_calibration()
        self.cap=cap;self.source_mode="video";self.source_name=path;self.video_path=path;self.video_edit.setText(path);fps=cap.get(cv2.CAP_PROP_FPS);self.fps=float(fps) if fps and fps>0 else 30.;self.frame_w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));self.frame_h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));self.total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0);self.duration_sec=self.total_frames/self.fps if self.total_frames else 0.;self.current_frame=0;self.reset_frame_cache();self.state.reset();self.analysis_active=False;self.confirmed_roi=None;self.update_analysis_button();self.timeline.setRange(0,max(1,self.total_frames-1));self.timeline.setSelection(0,max(1,self.total_frames-1));self.timeline.setPlayhead(0);self.timeline.setThumbnails(self.generate_timeline_thumbnails(path));frame=self.read_frame_exact(0)
        if frame is None:self.show_error("Unable to read first frame.");return
        self.preview.clear_crop();self.preview.clear_zones();self.preview.set_frame(self.apply_adjust(frame));self.preview.reset_full_crop();self.update_roi_buttons();self.update_source_mode_ui();self.refresh_current_frame_display();self.log(f"Video loaded: {path}")
    def open_webcam(self):
        safe_release(self.cap);self.pause_playback_only();self.invalidate_live_jobs();cap=cv2.VideoCapture(0)
        if not cap.isOpened():self.show_error("Unable to open webcam.");return
        ok,frame=cap.read()
        if not ok:safe_release(cap);self.show_error("Unable to read webcam.");return
        self.reset_source_calibration()
        self.cap=cap;self.source_mode="webcam";self.source_name="webcam";self.video_path="";self.video_edit.setText("Webcam 0");fps=cap.get(cv2.CAP_PROP_FPS);self.fps=float(fps) if fps and fps>1 else 30.;self.frame_h,self.frame_w=frame.shape[:2];self.current_frame=0;self.last_live_frame=frame.copy();self.state.reset();self.analysis_active=False;self.confirmed_roi=None;self.preview.clear_crop();self.preview.clear_zones();self.preview.set_frame(self.apply_adjust(frame));self.preview.reset_full_crop();self.update_roi_buttons();self.update_source_mode_ui();self.is_playing=True;self.timer.start(max(1,int(round(1000/self.fps))));self.update_play_button();self.log("Webcam live preview started.")
    def generate_timeline_thumbnails(self,path,count=18):
        out=[];c=cv2.VideoCapture(path);total=int(c.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not c.isOpened() or total<=0:return out
        ids=[int(round(i*(total-1)/max(1,count-1))) for i in range(min(count,total))]
        for i in ids:
            c.set(cv2.CAP_PROP_POS_FRAMES,i);ok,f=c.read();out.append(qpixmap_from_bgr(self.apply_adjust(f)) if ok else QPixmap())
        c.release();return out
    def apply_adjust(self,frame):return frame
    def reset_frame_cache(self):self._frame_cache_idx=-1;self._frame_cache=None;self._next_decode_idx=0
    def invalidate_live_jobs(self):self.analysis_job_id+=1;self.analysis_job_active=False;self.analysis_waiting_for_playback=False;self.live_worker.clear_pending() if self.live_worker is not None else None
    def read_frame_exact(self,idx):
        if self.cap is None:return None
        if self.source_mode=="webcam":return None if self.last_live_frame is None else self.last_live_frame.copy()
        if self.total_frames<=0:return None
        idx=clamp(int(idx),0,self.total_frames-1)
        if self._frame_cache is not None and self._frame_cache_idx==idx:return self._frame_cache.copy()
        if idx==self._next_decode_idx:ok,f=self.cap.read()
        else:self.cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,f=self.cap.read()
        if not ok:return None
        self._frame_cache_idx=idx;self._frame_cache=f.copy();self._next_decode_idx=idx+1;return f
    def read_next_video_frame_for_playback(self):
        ni=self.current_frame+1
        if ni>self.timeline.right_value or ni>=self.total_frames:return None
        self.current_frame=ni;self.timeline.setPlayhead(ni);return self.read_frame_exact(ni)
    def apply_roi_to_frame(self,frame):
        if self.confirmed_roi is None:return frame.copy(),(0,0)
        x1,y1,x2,y2=self.confirmed_roi;crop=frame[y1:y2,x1:x2];return (crop.copy(),(x1,y1)) if crop.size else (frame.copy(),(0,0))
    def prepare_display_frame(self,frame):
        display, self.preview.arena_grid_offset = self.apply_roi_to_frame(self.apply_adjust(frame))
        return display

    # ---------------- Analysis ----------------
    def active_arena_crop(self):
        if self.source_mode == "video" and self.confirmed_roi is None:
            return getattr(self, "arena_crop", None)
        return None

    def draw_analysis_overlay(self,disp,idx,t,kxy,kcf,bc,state=None):
        st=state or self.state;s=self.get_standing_settings();st.update(idx,t,kxy,kcf,self.kpt_conf_value,bc,self.chk_smoothing.isChecked(),s)
        if kxy is not None:draw_pose(disp,kxy,kcf,self.kpt_conf_value,self.chk_points.isChecked(),self.chk_skeleton.isChecked(),self.chk_labels.isChecked())
        if self.chk_traj.isChecked():draw_trajectory(disp,st.trajectory)
        if self.chk_heading.isChecked():draw_heading_arrow(disp,st.center_smooth,st.heading_deg)
        if st.center_smooth is not None:cv2.circle(disp,(int(round(st.center_smooth[0])),int(round(st.center_smooth[1]))),6,(0,255,255),-1,cv2.LINE_AA)
        if s["enabled"]:draw_standing_overlay(disp,st.standing_metrics,s["show_lines"])
        draw_status_badge(disp,kxy is not None,bc,st.standing_metrics,s["enabled"]);return disp
    def render_display_frame(self,frame,idx,analyze=None):
        analyze=self.analysis_active if analyze is None else analyze;disp=self.prepare_display_frame(frame)
        if not analyze:cv2.putText(disp,"Analysis OFF",(14,28),cv2.FONT_HERSHEY_SIMPLEX,.8,(220,220,220),2,cv2.LINE_AA);return disp
        if self.model is None:return disp
        arena_crop = self.active_arena_crop()
        infer_frame = arena_crop.apply(disp) if arena_crop is not None else disp
        result = self.model.predict(infer_frame, imgsz=int(self.imgsz_combo.currentData()), verbose=False)[0]
        kxy, kcf, bc = extract_single_mouse_from_result(result, self.det_conf_value, self.kpt_conf_value)
        if arena_crop is not None and kxy is not None:
            kxy = arena_crop.to_source(kxy)
        return self.draw_analysis_overlay(disp,idx,idx/max(self.fps,1),kxy,kcf,bc)
    def ensure_live_worker(self):
        if not self.model_path:self.show_error("Please load a model first.");return False
        imgsz=int(self.imgsz_combo.currentData())
        if self.live_worker is not None and self.live_worker.isRunning() and self.live_worker.model_path==self.model_path and self.live_worker.imgsz==imgsz:return True
        self.stop_live_worker();self.live_worker=FrameInferenceWorker(self.model_path,imgsz=imgsz);self.live_worker.resultReady.connect(self.on_live_inference_result);self.live_worker.errorSignal.connect(self.on_live_inference_error);self.live_worker.statusChanged.connect(self.log);self.live_worker.start();return True
    def stop_live_worker(self):
        if self.live_worker is not None:
            try:self.live_worker.stop();self.live_worker.wait(1500)
            except Exception:pass
            self.live_worker=None
        self.analysis_job_active=False;self.analysis_waiting_for_playback=False
    def submit_analysis_frame(self,frame,idx,playback_continue):
        if frame is None or not self.ensure_live_worker():return
        self.analysis_job_id+=1;self.analysis_job_active=True;self.analysis_waiting_for_playback=bool(playback_continue);disp=self.prepare_display_frame(frame);self.live_worker.submit(self.analysis_job_id,idx,idx/max(self.fps,1),disp,self.det_conf_value,self.kpt_conf_value,self.active_arena_crop())
    def on_live_inference_result(self,jid,idx,t,disp,kxy,kcf,bc):
        if jid!=self.analysis_job_id:return
        self.analysis_job_active=False;out=self.draw_analysis_overlay(disp,idx,t,kxy,kcf,bc);self.preview.set_frame(out);self.preview.set_recording(self.recording_active,self.recording_frame_count/max(self.fps,1));self.update_info_labels()
        if self.is_playing and self.analysis_active and self.analysis_waiting_for_playback:self.request_next_analysis_playback_frame()
    def on_live_inference_error(self,jid,text):
        if jid not in (-1,self.analysis_job_id):return
        self.analysis_job_active=False;self.pause_playback_only();self.show_error(text)
    def request_next_analysis_playback_frame(self):
        if self.cap is None or not self.analysis_active or not self.is_playing or self.analysis_job_active:return
        if self.source_mode=="webcam":
            ok,f=self.cap.read()
            if not ok:self.pause_playback_only();return
            self.last_live_frame=f.copy();self.current_frame+=1
            if self.recording_active:self.record_current_webcam_frame(f)
        else:
            f=self.read_next_video_frame_for_playback()
            if f is None:self.pause_playback_only();return
        self.submit_analysis_frame(f,self.current_frame,True)
    def refresh_current_frame_display(self):
        if self.cap is None:return
        self.invalidate_live_jobs();f=self.read_frame_exact(self.current_frame)
        if f is None:return
        if self.source_mode!="webcam":self.state.reset()
        if self.analysis_active:
            wait=self.prepare_display_frame(f);cv2.putText(wait,"Running inference...",(14,28),cv2.FONT_HERSHEY_SIMPLEX,.8,(220,220,220),2,cv2.LINE_AA);self.preview.set_frame(wait);self.submit_analysis_frame(f,self.current_frame,False)
        else:self.preview.set_frame(self.render_display_frame(f,self.current_frame,False))
        self.preview.set_recording(self.recording_active,self.recording_frame_count/max(self.fps,1));self.update_roi_buttons();self.update_info_labels()

    # ---------------- ROI/timeline/playback ----------------
    def on_crop_changed(self,crop):
        x1,y1,x2,y2=crop;self.crop_info.setText(f"ROI: x={x1}:{x2}, y={y1}:{y2} | {x2-x1} × {y2-y1}" if x2>x1 and y2>y1 else "ROI: Not set")
    def apply_roi(self):
        if self.cap is None or not self.preview.has_crop:self.show_error("Please load video and draw ROI first.");return
        self.invalidate_live_jobs();self.clear_zones_for_coordinate_change();self.confirmed_roi=tuple(map(int,self.preview.crop));self.update_roi_buttons();self.refresh_current_frame_display();self.log(f"ROI applied: {self.confirmed_roi}")
    def cancel_roi(self):
        if self.confirmed_roi is None:return
        self.invalidate_live_jobs();self.clear_zones_for_coordinate_change();self.confirmed_roi=None;self.update_roi_buttons();self.refresh_current_frame_display()
    def reset_full_roi(self):self.invalidate_live_jobs();self.clear_zones_for_coordinate_change();self.confirmed_roi=None;self.preview.reset_full_crop();self.update_roi_buttons();self.refresh_current_frame_display()
    def toggle_analysis(self):
        if self.cap is None:self.show_error("Please load video/webcam first.");return
        if not self.analysis_active and not self.ensure_live_worker():return
        self.analysis_active=not self.analysis_active;self.state.reset();self.invalidate_live_jobs();self.update_analysis_button();self.refresh_current_frame_display()
    def pause_playback_only(self):self.is_playing=False;self.timer.stop();self.analysis_waiting_for_playback=False;self.update_play_button()
    def toggle_play_pause(self):
        if self.cap is None:return
        if self.is_playing:self.pause_playback_only();return
        self.is_playing=True;self.update_play_button()
        if self.analysis_active:self.timer.stop();self.analysis_waiting_for_playback=True if self.analysis_job_active else False;self.request_next_analysis_playback_frame() if not self.analysis_job_active else None
        else:self.timer.start(max(1,int(round(1000/max(self.fps,1)))))
    def stop_to_beginning(self):
        if self.cap is None:return
        self.pause_playback_only();self.current_frame=0;self.timeline.setPlayhead(0);self.reset_frame_cache();self.state.reset();self.refresh_current_frame_display()
    def advance_playback(self):
        if self.cap is None:self.pause_playback_only();return
        if self.analysis_active:self.request_next_analysis_playback_frame();return
        if self.source_mode=="webcam":
            ok,f=self.cap.read()
            if not ok:self.pause_playback_only();return
            self.last_live_frame=f.copy();self.current_frame+=1
            if self.recording_active:self.record_current_webcam_frame(f)
        else:
            f=self.read_next_video_frame_for_playback()
            if f is None:self.pause_playback_only();return
        self.preview.set_frame(self.render_display_frame(f,self.current_frame,False));self.update_info_labels()
    def on_timeline_range_changed(self,l,r):self.pause_playback_only();self.invalidate_live_jobs();self.current_frame=clamp(self.current_frame,l,r);self.timeline.setPlayhead(self.current_frame);self.refresh_current_frame_display()
    def on_timeline_scrub_changed(self,v):self.pause_playback_only();self.current_frame=int(v);self.refresh_current_frame_display()
    def set_in_here(self):self.timeline.setSelection(min(self.current_frame,self.timeline.right_value-1),self.timeline.right_value);self.on_timeline_range_changed(self.timeline.left_value,self.timeline.right_value)
    def set_out_here(self):self.timeline.setSelection(self.timeline.left_value,max(self.current_frame,self.timeline.left_value+1));self.update_info_labels()
    def step_frame(self,d):
        if self.source_mode!="video" or self.total_frames<=0:return
        self.pause_playback_only();self.current_frame=clamp(self.current_frame+d,0,self.total_frames-1);self.timeline.setPlayhead(self.current_frame);self.refresh_current_frame_display()

    def _save_zone_reference_for_output(self, out_dir, base_name, frame=None):
        """Save `<base>_ZONES_PREVIEW.png` when current Tracker has Zones."""
        zones = self.current_analysis_zones()
        if not zones:
            return None

        clean = frame
        if clean is None:
            clean = self.read_frame_exact(self.current_frame)
        if clean is None:
            self.log("[Warning] Could not save Zone reference image: no frame available.")
            return None

        # Zone coordinates are defined in the active Tracker coordinate system:
        # full frame before Apply ROI, ROI coordinates after Apply ROI.
        clean = self.prepare_display_frame(clean)
        path = Path(out_dir) / f"{base_name}_ZONES_PREVIEW.png"
        try:
            if save_zone_reference_image(path, clean, zones):
                self.log(f"Zone reference image saved: {path}")
                return str(path)
            self.log("[Warning] Could not encode Zone reference image.")
        except Exception as exc:
            self.log(f"[Warning] Zone reference image failed: {exc}")
        return None

    # ---------------- Export / webcam recording ----------------
    def export_selected_outputs(self):
        if self.cap is None:self.show_error("Please load video/webcam first.");return
        if not any([self.chk_export_raw.isChecked(),self.chk_export_annotated.isChecked(),self.chk_export_csv.isChecked()]):self.show_error("Select at least one output.");return
        if (self.chk_export_annotated.isChecked() or self.chk_export_csv.isChecked()) and not self.model_path:self.show_error("Load model first.");return
        if self.source_mode=="webcam":
            if self.recording_active:self.stop_recording_session(True);return
            out=QFileDialog.getExistingDirectory(self,"Select Output Folder",self.recording_started_dir or os.getcwd())
            if out:self.start_recording_session(out)
            return
        out=QFileDialog.getExistingDirectory(self,"Select Output Folder",os.path.dirname(self.video_path) or "")
        if not out:return
        base=os.path.splitext(os.path.basename(self.video_path))[0];self._save_zone_reference_for_output(out,base);params={"video_path":self.video_path,"model_path":self.model_path,"imgsz":int(self.imgsz_combo.currentData()),"start_frame":self.timeline.left_value,"end_frame":self.timeline.right_value,"confirmed_roi":self.confirmed_roi,"det_conf":self.det_conf_value,"kpt_conf":self.kpt_conf_value,"smoothing":self.chk_smoothing.isChecked(),"show_points":self.chk_points.isChecked(),"show_skeleton":self.chk_skeleton.isChecked(),"show_labels":self.chk_labels.isChecked(),"show_traj":self.chk_traj.isChecked(),"show_heading":self.chk_heading.isChecked(),"export_raw":self.chk_export_raw.isChecked(),"export_annotated":self.chk_export_annotated.isChecked(),"export_csv":self.chk_export_csv.isChecked(),"zones":self.current_analysis_zones(),"show_zones":self.chk_show_zones.isChecked(),"standing_settings":self.get_standing_settings(),"raw_output_path":os.path.join(out,f"{base}_ROIVIDEO.mp4"),"annotated_output_path":os.path.join(out,f"{base}_ANNOTATIONVIDEO.mp4"),"csv_output_path":os.path.join(out,f"{base}_CSV.csv")}
        params["grid_calibration"] = getattr(self, "grid_calibration", None)
        params["arena_crop"] = self.active_arena_crop()
        self.pause_playback_only();self.export_worker=BatchExportWorker(params);self.export_worker.progressChanged.connect(self.progress.setValue);self.export_worker.statusChanged.connect(self.log);self.export_worker.doneSignal.connect(self.on_export_done);self.export_worker.errorSignal.connect(self.on_export_error);self.set_export_busy(True);self.export_worker.start()
    def start_recording_session(self,out):
        os.makedirs(out,exist_ok=True);self.recording_started_dir=out;self.recording_export_raw=self.chk_export_raw.isChecked();self.recording_export_annotated=self.chk_export_annotated.isChecked();self.recording_export_csv=self.chk_export_csv.isChecked();self.recording_imgsz=int(self.imgsz_combo.currentData());self.recording_frame_count=0;self.recording_csv_rows=[];self.recording_zones=self.current_analysis_zones();self.recording_standing_settings=self.get_standing_settings();self.state.reset();self._save_zone_reference_for_output(out,"webcam_capture",self.last_live_frame);roi=self.confirmed_roi or tuple(self.preview.crop);x1,y1,x2,y2=roi;cw,ch=x2-x1,y2-y1;ow,oh=cw,ch;self.recording_raw_path=os.path.join(out,"webcam_capture_ROIVIDEO.mp4");self.recording_ann_path=os.path.join(out,"webcam_capture_ANNOTATIONVIDEO.mp4");self.recording_csv_path=os.path.join(out,"webcam_capture_CSV.csv")
        if self.recording_export_raw:self.recording_raw_writer=cv2.VideoWriter(self.recording_raw_path,cv2.VideoWriter_fourcc(*"mp4v"),self.fps,(ow,oh))
        if self.recording_export_annotated:self.recording_ann_writer=cv2.VideoWriter(self.recording_ann_path,cv2.VideoWriter_fourcc(*"mp4v"),self.fps,(ow,oh))
        self.recording_active=True;self.preview.set_recording(True,0);self.set_export_busy(False)
        if not self.is_playing:self.toggle_play_pause()
    def record_current_webcam_frame(self,frame):
        roi=self.confirmed_roi or tuple(self.preview.crop);x1,y1,x2,y2=roi;crop=frame[y1:y2,x1:x2];cw,ch=crop.shape[1],crop.shape[0];ow,oh=cw,ch;kxy=kcf=None;bc=0.;t=self.recording_frame_count/max(self.fps,1)
        if self.recording_export_annotated or self.recording_export_csv:
            result=self.model(crop,imgsz=self.recording_imgsz,verbose=False)[0];kxy,kcf,bc=extract_single_mouse_from_result(result,self.det_conf_value,self.kpt_conf_value);self.state.update(self.recording_frame_count,t,kxy,kcf,self.kpt_conf_value,bc,self.chk_smoothing.isChecked(),self.recording_standing_settings);r=self.state.records[-1]
            if self.recording_export_csv:
                row=[r.frame_idx,r.time_sec,fmt_time(r.time_sec),int(math.floor(r.time_sec)),r.detected,r.center_x,r.center_y,r.heading_deg,r.speed_px_s,r.box_conf]
                if self.recording_zones:row.append(classify_point_zone((r.center_x,r.center_y),self.recording_zones) if r.detected else DEFAULT_ZONE_MISSING)
                if self.recording_standing_settings.get("enabled",False):row += [r.nose_neck_dist_px,r.neck_pelvis_dist_px,r.pelvis_tail_dist_px,r.max_bend_angle_deg,r.standing_score,r.standing_probability_percent,r.standing,r.posture]
                row.extend(keypoint_csv_values(kxy, kcf))
                self.recording_csv_rows.append(row)
        raw=crop
        if self.recording_raw_writer is not None:self.recording_raw_writer.write(raw)
        if self.recording_ann_writer is not None:
            d=crop.copy();draw_zones_cv2(d,self.recording_zones,True) if self.chk_show_zones.isChecked() else None;draw_pose(d,kxy,kcf,self.kpt_conf_value,self.chk_points.isChecked(),self.chk_skeleton.isChecked(),self.chk_labels.isChecked()) if kxy is not None else None;draw_trajectory(d,self.state.trajectory) if self.chk_traj.isChecked() else None;draw_heading_arrow(d,self.state.center_smooth,self.state.heading_deg) if self.chk_heading.isChecked() else None
            if self.recording_standing_settings.get("enabled",False):draw_standing_overlay(d,self.state.standing_metrics,self.recording_standing_settings.get("show_lines",True))
            draw_status_badge(d,kxy is not None,bc,self.state.standing_metrics,self.recording_standing_settings.get("enabled",False),self.recording_frame_count);self.recording_ann_writer.write(d)
        self.recording_frame_count+=1
    def stop_recording_session(self,write_csv=True):
        if self.recording_raw_writer is not None:self.recording_raw_writer.release();self.recording_raw_writer=None
        if self.recording_ann_writer is not None:self.recording_ann_writer.release();self.recording_ann_writer=None
        if write_csv and self.recording_export_csv and self.recording_csv_path:
            with open(self.recording_csv_path,"w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f);h=["frame_idx","time_sec","time_label","second_idx","detected","center_x","center_y","heading_deg","speed_px_s","box_conf"]
                if self.recording_zones:h.append("zone")
                if self.recording_standing_settings.get("enabled",False):h += ["nose_neck_dist_px","neck_pelvis_dist_px","pelvis_tail_dist_px","max_bend_angle_deg","standing_score","standing_probability_percent","standing","posture"]
                h.extend(KPT_CSV_HEADER)
                w.writerow(h);w.writerows(map(spreadsheet_cell, row) for row in self.recording_csv_rows)
        self.recording_active=False;self.preview.set_recording(False,0);self.recording_export_raw=self.recording_export_annotated=self.recording_export_csv=False;self.recording_csv_rows=[];self.recording_zones=[];self.recording_frame_count=0;self.set_export_busy(False)
    def cancel_export(self):
        if self.recording_active:self.stop_recording_session(True)
        elif self.export_worker is not None and self.export_worker.isRunning():self.export_worker.cancel()
    def on_export_done(self,text):self.progress.setValue(100);self.set_export_busy(False);self.export_worker=None;self.log(text);QMessageBox.information(self,"Completed",text)
    def on_export_error(self,text):self.set_export_busy(False);self.export_worker=None;self.log(text);QMessageBox.critical(self,"Error",text)
    def closeEvent(self,event):
        self.pause_playback_only();self.stop_recording_session(True)
        if self.export_worker is not None and self.export_worker.isRunning():self.export_worker.cancel();self.export_worker.wait(1500)
        self.stop_live_worker();safe_release(self.cap);return super().closeEvent(event)


def main():
    app=QApplication(sys.argv);win=MainWindow();win.show();sys.exit(app.exec() if is_qt6() else app.exec_())

if __name__=="__main__":
    main()
