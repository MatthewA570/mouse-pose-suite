"""Reusable arena editor. Coordinates stay in original image pixels."""
import json
from pathlib import Path
import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QComboBox, QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QDoubleSpinBox, QFileDialog, QMessageBox
from .arena import LAB_SIDE_CM, Calibration, background, detect, source_signature


class BackgroundLoader(QThread):
    loaded = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(self, video, parent):
        super().__init__(parent)
        self.video = video

    def run(self):
        try:
            frame, size = background(self.video)
            self.loaded.emit(frame, size)
        except Exception as exc:
            self.failed.emit(str(exc))


class CornerCanvas(QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(800, 520)
        self.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.frame = None
        self.points = []
        self.drag = None
        self.changed = lambda: None

    def mousePressEvent(self, event):
        if self.frame is None:
            return
        p = np.array([event.x(), event.y()], float)/self.scale
        p = np.clip(p, [0,0], np.array(self.frame.shape[1::-1])-1)
        if len(self.points) < 4:
            self.points.append(p)
        else:
            self.drag = int(np.argmin(np.linalg.norm(np.asarray(self.points)-p, axis=1)))
            self.points[self.drag] = p
        self.changed()

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            p = np.array([event.x(), event.y()], float)/self.scale
            self.points[self.drag] = np.clip(p, [0,0], np.array(self.frame.shape[1::-1])-1)
            self.changed()

    def mouseReleaseEvent(self, event):
        self.drag = None

    def render(self, cal=None):
        if self.frame is None:
            return
        frame = self.frame.copy()
        if cal:
            cal.draw(frame)
        for i, p in enumerate(self.points):
            cv2.circle(frame, tuple(np.asarray(p, int)), 7, (0,100,255), -1)
            cv2.putText(frame, str(i+1), tuple(np.asarray(p, int)+10), 0, .7, (0,100,255), 2)
        self.scale = min(800/frame.shape[1], 520/frame.shape[0])
        rgb = cv2.cvtColor(cv2.resize(frame, None, fx=self.scale, fy=self.scale), cv2.COLOR_BGR2RGB)
        self.setPixmap(QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()))


class ArenaDialog(QDialog):
    def __init__(self, parent=None, video='', calibration=None, *, fixed_video=False):
        super().__init__(parent)
        self.setWindowTitle('Arena Setup')
        self.calibration = calibration
        self.video = video
        self.size = None
        self.loader = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        for title, callback in [('Choose Video', self.choose_video), ('Detect Arena', self.detect_arena), ('Place Corners', self.clear), ('Load', self.load), ('Save', self.save), ('Confirm', self.confirm)]:
            if fixed_video and title == "Choose Video":
                continue
            button = QPushButton(title); button.clicked.connect(callback); row.addWidget(button)
        layout.addLayout(row)
        self.preset = QComboBox()
        self.preset.addItem('Lab arena', 'lab')
        self.preset.addItem('Custom', 'custom')
        self.guide = QLabel()
        self.guide.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.preset)
        row.addWidget(self.guide, 1)
        layout.addLayout(row)
        self.canvas = CornerCanvas(); self.canvas.changed = self.refresh; layout.addWidget(self.canvas)
        row = QHBoxLayout(); self.spins = []
        for label in ('Arena width (cm)', 'Arena height (cm)', 'Periphery width (cm)'):
            row.addWidget(QLabel(label)); spin = QDoubleSpinBox(); spin.setRange(0, 10000); spin.setDecimals(2); spin.valueChanged.connect(self.refresh); row.addWidget(spin); self.spins.append(spin)
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.preset.currentIndexChanged.connect(self.change_preset)
        self.change_preset()
        if video:
            self.read_video()
        if calibration and not video:
            self.apply(calibration)

    def change_preset(self):
        lab = self.preset.currentData() == 'lab'
        boundary = ('Align all four markers with the outer corners of the black square, even where the plexiglass sits farther in.'
                    if lab else 'Mark the four corners of the measured floor.')
        self.guide.setText(boundary + ' Start at top left and go clockwise. Drag to adjust. Periphery extends inward from these edges.')
        if lab:
            self.canvas.points = []
            if not self.video:
                self.canvas.frame = None
                self.canvas.clear()
        for spin in self.spins[:2]:
            spin.setReadOnly(lab)
            if lab:
                spin.setValue(LAB_SIDE_CM)
        self.refresh()

    def read_video(self):
        if self.loader and self.loader.isRunning():
            return
        self.canvas.frame = None
        self.canvas.clear()
        self.status.setText('Sampling reference video…')
        self.loader = BackgroundLoader(self.video, self)
        self.loader.loaded.connect(self.loaded)
        self.loader.failed.connect(self.status.setText)
        self.loader.start()

    def loaded(self, frame, size):
        self.size = size
        self.canvas.frame = frame
        self.canvas.points = []
        if self.calibration:
            self.apply(self.calibration)
        else:
            self.refresh()

    def done(self, result):
        if self.loader and self.loader.isRunning():
            self.status.setText('Please wait for reference sampling to finish.')
            return
        super().done(result)

    def closeEvent(self, event):
        if self.loader and self.loader.isRunning():
            event.ignore()
        else:
            super().closeEvent(event)

    def choose_video(self):
        if self.loader and self.loader.isRunning():
            return
        p, _ = QFileDialog.getOpenFileName(self, 'Reference video', '', 'Videos (*.mp4 *.avi *.mov *.mkv *.webm)')
        if p:
            self.calibration = None
            self.video = p; self.read_video()

    def clear(self):
        self.canvas.points = []; self.refresh()

    def detect_arena(self):
        try:
            if self.canvas.frame is None:
                raise ValueError('Choose a video and wait for sampling to finish.')
            self.canvas.points = list(detect(self.canvas.frame)); self.refresh()
        except Exception as e:
            self.status.setText(str(e))

    def current(self):
        if self.canvas.frame is None or len(self.canvas.points) != 4:
            raise ValueError('Choose a video and detect or place four arena corners.')
        scale = np.asarray(self.size)/np.asarray(self.canvas.frame.shape[1::-1])
        return Calibration(dict(version=1, preset=self.preset.currentData(), image_size=list(self.size), corners=(np.asarray(self.canvas.points)*scale).tolist(), width_cm=self.spins[0].value(), height_cm=self.spins[1].value(), border_cm=self.spins[2].value(), detector=dict(samples=25, overlap_min=.90, displacement_max=.02)))

    def refresh(self):
        try:
            cal = self.current()
            preview = cal.scaled(self.canvas.frame.shape[1::-1])
            self.status.setText(('Review the corners and zones, then Confirm or Save.' if self.video else 'Schematic preview. Choose a video to check alignment before using this layout.'))
        except Exception as e:
            preview = None
            self.status.setText(str(e))
        self.canvas.render(preview)

    def apply(self, data):
        try:
            cal = Calibration(data)
            if self.canvas.frame is not None and self.video:
                cal = cal.scaled(self.size)
            self.preset.setCurrentIndex(0 if data.get('preset') == 'lab' else 1)
            if not self.video or self.canvas.frame is None:
                self.size = tuple(map(int, cal.size))
                # Preserve aspect ratio for a schematic if no reference is loaded.
                self.canvas.frame = np.zeros((round(800*cal.size[1]/cal.size[0]),800,3), np.uint8)
            self.canvas.points = list(cal.corners*np.asarray(self.canvas.frame.shape[1::-1])/cal.size)
            for spin, value in zip(self.spins, (cal.width,cal.height,cal.border)):
                spin.setValue(value)
            self.refresh()
        except Exception as e:
            QMessageBox.warning(self, 'Calibration', str(e))

    def load(self):
        if self.loader and self.loader.isRunning():
            self.status.setText('Please wait for reference sampling to finish before loading a calibration.')
            return
        p, _ = QFileDialog.getOpenFileName(self, 'Load arena calibration', '', 'JSON (*.json)')
        if p:
            try: self.apply(json.loads(Path(p).read_text()))
            except Exception as e: QMessageBox.warning(self, 'Calibration', str(e))

    def save(self):
        try:
            cal = self.current()
            if self.video:
                cal.data['approved_source'] = source_signature(self.video)
            p, _ = QFileDialog.getSaveFileName(self, 'Save arena calibration', 'arena.json', 'JSON (*.json)')
            if p:
                Path(p).write_text(json.dumps(cal.data, indent=2))
                preview = cal.scaled(self.canvas.frame.shape[1::-1]).draw(self.canvas.frame.copy())
                cv2.imwrite(str(Path(p).with_suffix('.png')), preview)
        except Exception as e:
            QMessageBox.warning(self, 'Calibration', str(e))

    def confirm(self):
        try:
            self.calibration = self.current().data
            if self.video:
                self.calibration['approved_source'] = source_signature(self.video)
            self.accept()
        except Exception as e:
            QMessageBox.warning(self, 'Calibration', str(e))
