"""Fit and approve the EZM layout against a sampled frame of the matching video."""

import json
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QIODevice, QSaveFile
from PyQt5.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QVBoxLayout,
)

from ...common.arena import source_signature
from ...common.arena_dialog import BackgroundLoader, CornerCanvas
from .ezm import EzmLayout, detect_ring


class EzmDialog(QDialog):
    def __init__(self, parent, video, layout=None):
        super().__init__(parent)
        self.setWindowTitle("Elevated Zero Maze Setup")
        self.video = video
        self.initial_layout = layout
        self.layout_result = None
        self.size = None
        self.reference_source = None

        root = QVBoxLayout(self)
        actions = QHBoxLayout()
        for title, action in (
            ("Detect Maze", self.detect_maze), ("Reset Markers", self.reset_markers),
            ("Load Layout…", self.load_layout), ("Save Layout…", self.save_layout),
        ):
            button = QPushButton(title)
            button.clicked.connect(action)
            actions.addWidget(button)
        self.confirm_button = QPushButton("Confirm EZM Zones")
        self.confirm_button.setToolTip("Replace the working zones. Save Configuration As creates a separate CSV.")
        self.confirm_button.clicked.connect(self.confirm)
        self.confirm_button.setEnabled(False)
        actions.addWidget(self.confirm_button)
        root.addLayout(actions)

        guide = QLabel(
            "Fit the inner and outer floor edges and click the four wall boundaries clockwise. "
            "Drag a numbered marker to adjust it. The first sector runs from marker 1 to marker 2."
        )
        guide.setWordWrap(True)
        root.addWidget(guide)
        self.canvas = CornerCanvas()
        self.canvas.changed = self.refresh
        root.addWidget(self.canvas)

        controls = QGridLayout()
        self.spins = []
        for index, label in enumerate((
            "Center X (px)", "Center Y (px)", "Rotation (°)",
            "Outer X radius (px)", "Outer Y radius (px)",
            "Inner X radius (px)", "Inner Y radius (px)",
        )):
            row, col = divmod(index, 4)
            name = QLabel(label)
            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(-360 if index == 2 else 0, 360 if index == 2 else 100000)
            spin.valueChanged.connect(self.refresh)
            name.setBuddy(spin)
            controls.addWidget(name, row * 2, col)
            controls.addWidget(spin, row * 2 + 1, col)
            self.spins.append(spin)
        (self.center_x, self.center_y, self.rotation, self.outer_x,
         self.outer_y, self.inner_x, self.inner_y) = self.spins
        self.first_sector = QComboBox()
        self.first_sector.addItems(["Open", "Closed"])
        self.first_sector.currentIndexChanged.connect(self.refresh)
        sector_label = QLabel("Sector 1 → 2")
        sector_label.setBuddy(self.first_sector)
        controls.addWidget(sector_label, 2, 3)
        controls.addWidget(self.first_sector, 3, 3)
        root.addLayout(controls)

        self.status = QLabel("Sampling reference video…")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.loader = BackgroundLoader(video, self)
        self.loader.loaded.connect(self.loaded)
        self.loader.failed.connect(self.status.setText)
        try:
            self.reference_source = source_signature(video)
        except OSError as exc:
            self.status.setText(str(exc))
        else:
            self.loader.start()

    def loaded(self, frame, size):
        self.size = tuple(size)
        self.canvas.frame = frame
        radius = min(size) * .40
        if radius >= 3:
            self.set_ring(EzmLayout(dict(
                version=1, image_size=list(size), center=((np.asarray(size) - 1) / 2).tolist(),
                outer=[radius] * 2, inner=[radius * .65] * 2, rotation=0,
            )))
        else:
            self.refresh()
        if self.initial_layout is not None:
            try:
                self.apply(self.initial_layout)
            except ValueError as exc:
                self.status.setText(str(exc))

    def set_ring(self, layout):
        for spin, value in zip(self.spins, (*layout.center, layout.rotation, *layout.outer, *layout.inner)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.refresh()

    def apply(self, layout):
        if not np.array_equal(layout.size, self.size):
            raise ValueError("Saved frame dimensions differ. Fit the maze again on this video.")
        self.canvas.points = list(layout.marker_positions() / self.frame_scale())
        self.first_sector.blockSignals(True)
        self.first_sector.setCurrentIndex(0 if layout.first_open else 1)
        self.first_sector.blockSignals(False)
        self.set_ring(layout)

    def frame_scale(self):
        return np.asarray(self.size) / self.canvas.frame.shape[1::-1]

    def ring(self):
        x, y, rotation, outer_x, outer_y, inner_x, inner_y = [spin.value() for spin in self.spins]
        return EzmLayout(dict(version=1, image_size=list(self.size), center=[x, y], rotation=rotation,
                              outer=[outer_x, outer_y], inner=[inner_x, inner_y]))

    def refresh(self):
        self.confirm_button.setEnabled(False)
        if self.size is None:
            return
        preview = None
        try:
            preview = self.ring()
            if len(self.canvas.points) == 4:
                preview = preview.with_markers(np.asarray(self.canvas.points) * self.frame_scale(),
                                               self.first_sector.currentIndex() == 0)
                self.confirm_button.setEnabled(True)
                self.status.setText("Review both floor edges and the Open and Closed sectors, then confirm.")
            else:
                self.status.setText(f"Wall boundary markers placed: {len(self.canvas.points)} of 4.")
        except ValueError as exc:
            self.status.setText(str(exc))
        self.canvas.render(preview)

    def reset_markers(self):
        self.canvas.points = []
        self.refresh()

    def detect_maze(self):
        if self.size is None:
            return
        try:
            self.set_ring(detect_ring(self.canvas.frame, self.size))
            self.status.setText("Suggested maze edges. Check alignment and adjust as needed.")
        except (ValueError, cv2.error) as exc:
            self.status.setText(str(exc))

    def current(self):
        if self.size is None or len(self.canvas.points) != 4:
            raise ValueError("Fit the maze and mark all four wall boundaries.")
        return self.ring().with_markers(np.asarray(self.canvas.points) * self.frame_scale(),
                                        self.first_sector.currentIndex() == 0)

    def load_layout(self):
        if self.size is None:
            return
        filename, _ = QFileDialog.getOpenFileName(self, "Load EZM Layout", "", "JSON (*.json)")
        if filename:
            try:
                self.apply(EzmLayout(json.loads(Path(filename).read_text(encoding="utf-8"))))
            except (ValueError, KeyError, TypeError, OverflowError, OSError, cv2.error) as exc:
                self.status.setText(f"Could not load the EZM layout. {exc}")

    def save_layout(self):
        try:
            layout = self.current()
            filename, _ = QFileDialog.getSaveFileName(self, "Save EZM Layout", "maze.json", "JSON (*.json)")
            if not filename:
                return
            if Path(filename).suffix.lower() != ".json":
                filename += ".json"
                if Path(filename).exists() and QMessageBox.question(
                    self, "Replace EZM Layout?", f"Replace {Path(filename).name}?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                ) != QMessageBox.Yes:
                    return
            data = json.dumps(layout.data, indent=2).encode("utf-8")
            file = QSaveFile(filename)
            if not file.open(QIODevice.WriteOnly) or file.write(data) != len(data) or not file.commit():
                raise OSError(file.errorString())
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))

    def confirm(self):
        try:
            layout = self.current()
            if source_signature(self.video) != self.reference_source:
                raise ValueError("The video changed while setting up the maze. Reopen EZM Setup.")
            layout.data["approved_source"] = self.reference_source
            self.layout_result = layout
            self.accept()
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))

    def done(self, result):
        if self.loader.isRunning():
            self.status.setText("Please wait for reference sampling to finish.")
            return
        super().done(result)

    def closeEvent(self, event):
        if self.loader.isRunning():
            event.ignore()
            return
        super().closeEvent(event)
