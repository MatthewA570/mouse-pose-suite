"""Reusable arena editor. Coordinates stay in original image pixels."""
import json
from pathlib import Path
import cv2
import numpy as np
from PyQt5.QtCore import Qt, QSettings, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QDoubleSpinBox, QFileDialog, QMessageBox, QGridLayout, QGroupBox, QSizePolicy, QWidget
from .fields import Dropdown, Switch
from .arena import LAB_SIDE_CM, ArenaCrop, Calibration, background, check_crop_stability, crop_calibration_for_video, detect, source_signature


def camera_settings():
    return QSettings('Mouse Pose Suite', 'Arena')


def camera_reference():
    saved = camera_settings().value('fixedCamera', '')
    return json.loads(saved) if saved else None


class BackgroundLoader(QThread):
    loaded = pyqtSignal(object, object, object, object)
    failed = pyqtSignal(str)

    def __init__(self, video, parent):
        super().__init__(parent)
        self.video = video

    def run(self):
        try:
            self.loaded.emit(*background(self.video, with_segments=True, with_preview=True))
        except Exception as exc:
            self.failed.emit(str(exc))


class CornerCanvas(QLabel):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.overlay = None
        self.frame = None
        self.points = []
        self.drag = None
        self.changed = lambda: None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.render(self.overlay)

    def frame_position(self, event):
        pixmap = self.pixmap()
        if pixmap is None or self.frame is None:
            return None
        size = np.asarray(self.frame.shape[1::-1])
        shown = np.array([pixmap.width(), pixmap.height()])
        origin = (np.array([self.width(), self.height()]) - shown) // 2
        point = np.array([event.x(), event.y()]) - origin
        return np.clip(point * size / shown, 0, size - 1)

    def mousePressEvent(self, event):
        p = self.frame_position(event)
        if p is None:
            return
        if len(self.points) < 4:
            self.points.append(p)
        else:
            self.drag = int(np.argmin(np.linalg.norm(np.asarray(self.points)-p, axis=1)))
            self.points[self.drag] = p
        self.changed()

    def mouseMoveEvent(self, event):
        if self.drag is not None and (point := self.frame_position(event)) is not None:
            self.points[self.drag] = point
            self.changed()

    def mouseReleaseEvent(self, event):
        self.drag = None

    def render(self, cal=None):
        if self.frame is None:
            return
        self.overlay = cal
        frame = self.frame.copy()
        if cal:
            cal.draw(frame)
        for i, p in enumerate(self.points):
            cv2.circle(frame, tuple(np.asarray(p, int)), 7, (0,100,255), -1)
            cv2.putText(frame, str(i+1), tuple(np.asarray(p, int)+10), 0, .7, (0,100,255), 2)
        scale = min(self.width() / frame.shape[1], self.height() / frame.shape[0])
        rgb = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2RGB)
        self.setPixmap(QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()))


class ArenaDialog(QDialog):
    def __init__(self, parent=None, video='', calibration=None, *, fixed_video=False, crop_only=False, automatic=False):
        super().__init__(parent)
        self.setWindowTitle('Arena Setup')
        self.calibration = calibration
        self.automatic = automatic
        self.crop_only = crop_only
        self.video = video
        self.size = None
        self.loader = None
        self.segments = []
        self.preview_frames = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        self.editor = QWidget()
        layout.addWidget(self.editor, 1)
        body = QGridLayout(self.editor)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(16)
        body.setColumnStretch(0, 1)
        body.setRowStretch(1, 1)

        def action(title, callback):
            button = QPushButton(title)
            button.clicked.connect(callback)
            return button

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        if not fixed_video:
            toolbar.addWidget(action("Choose Video", self.choose_video))
        toolbar.addWidget(action("Detect Arena", self.detect_arena))
        toolbar.addWidget(action("Place Corners", self.clear))
        toolbar.addStretch()
        body.addLayout(toolbar, 0, 0)
        self.canvas = CornerCanvas()
        self.canvas.changed = self.refresh
        body.addWidget(self.canvas, 1, 0)
        self.guide = QLabel()
        self.guide.setObjectName("muted")
        self.guide.setWordWrap(True)
        body.addWidget(self.guide, 2, 0)

        inspector = QVBoxLayout()
        inspector.setSpacing(12)
        body.addLayout(inspector, 0, 1, 3, 1)
        dimensions = QGroupBox("Arena")
        form = QGridLayout(dimensions)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(12)
        self.preset = Dropdown()
        self.preset.addItem("Lab arena", "lab")
        self.preset.addItem("Custom", "custom")
        form.addWidget(self.preset, 0, 0, 1, 2)
        self.spins = []
        for row, name in enumerate(("Width", "Height", "Periphery width"), 1):
            spin = QDoubleSpinBox()
            spin.setRange(0, 10000)
            spin.setDecimals(2)
            spin.setSuffix(" cm")
            spin.valueChanged.connect(self.refresh)
            label = QLabel(name)
            label.setBuddy(spin)
            form.addWidget(label, row, 0)
            form.addWidget(spin, row, 1)
            self.spins.append(spin)
        inspector.addWidget(dimensions)
        crop = QGroupBox("Tabletop crop")
        controls = QGridLayout(crop)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(12)
        self.crop_enabled = Switch("Crop and straighten for prediction")
        controls.addWidget(self.crop_enabled, 0, 0, 1, 2)
        self.crop_padding = QDoubleSpinBox()
        self.crop_padding.setRange(0, 50)
        self.crop_padding.setDecimals(1)
        self.crop_padding.setValue((calibration or {}).get("crop_padding", 10))
        self.crop_enabled.setChecked("crop_padding" in (calibration or {}))
        self.crop_padding.setSuffix("%")
        padding_label = QLabel("Padding per side")
        padding_label.setBuddy(self.crop_padding)
        controls.addWidget(padding_label, 1, 0)
        controls.addWidget(self.crop_padding, 1, 1)
        controls.addWidget(action("Preview Crop", self.preview_crop), 2, 0, 1, 2)
        self.remember_camera = Switch("Remember tabletop for this camera")
        self.remember_camera.setChecked(camera_reference() is not None)
        self.remember_camera.setVisible(self.crop_enabled.isChecked())
        self.crop_enabled.toggled.connect(self.remember_camera.setVisible)
        controls.addWidget(self.remember_camera, 3, 0, 1, 2)
        inspector.addWidget(crop)
        inspector.addStretch()
        actions = QHBoxLayout()
        actions.setSpacing(8)
        actions.addWidget(action("Load", self.load))
        actions.addWidget(action("Save", self.save))
        confirm = action("Confirm", self.confirm)
        confirm.setObjectName("primary")
        actions.addWidget(confirm)
        inspector.addLayout(actions)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.preset.currentIndexChanged.connect(self.change_preset)
        self.change_preset()
        if crop_only:
            self.setWindowTitle("Tabletop Crop")
            self.crop_enabled.setChecked(True)
            self.crop_enabled.hide()
            self.spins[2].setValue(10)
            dimensions.hide()
        if automatic:
            self.editor.hide()
        else:
            self.resize(980, 620)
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
        self.segments = []
        self.preview_frames = []
        self.canvas.clear()
        self.status.setText('Sampling reference video…')
        self.loader = BackgroundLoader(self.video, self)
        self.loader.loaded.connect(self.loaded)
        self.loader.failed.connect(self.show_editor)
        self.loader.start()

    def show_editor(self, message):
        if self.automatic:
            self.automatic = False
            self.editor.show()
            self.resize(980, 620)
        self.status.setText(message)

    def loaded(self, frame, size, segments=(), preview_frames=()):
        self.size = size
        self.canvas.frame = frame
        self.segments = segments
        self.preview_frames = preview_frames
        self.canvas.points = []
        if self.automatic:
            try:
                ref = self.calibration
                if not ref or 'approved_source' not in ref:
                    ref = camera_reference() or ref
                cal = crop_calibration_for_video(self.video, ref, (frame, size, segments))
                padding = (ref or {}).get('crop_padding', 10)
                ArenaCrop(cal, padding)
                self.calibration = dict(cal.data, crop_padding=padding)
                self.loader.wait()
                self.accept()
                return
            except ValueError as exc:
                self.canvas.render()
                self.show_editor(str(exc))
                return
        if self.calibration:
            self.apply(self.calibration, restore_crop=False)
        else:
            self.refresh()
            self.detect_arena()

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
        return Calibration(dict(version=1, preset=self.preset.currentData(), image_size=list(self.size), corners=(np.asarray(self.canvas.points)*scale).tolist(), width_cm=self.spins[0].value(), height_cm=self.spins[1].value(), border_cm=self.spins[2].value(), detector=dict(samples=25, overlap_min=.90, displacement_max=.02),
                                **({'crop_padding': self.crop_padding.value()} if self.crop_enabled.isChecked() else {})))

    def preview_crop(self):
        try:
            cal = self.current().scaled(self.canvas.frame.shape[1::-1])
            crop = ArenaCrop(cal, self.crop_padding.value())
        except ValueError as exc:
            QMessageBox.warning(self, 'Crop preview', str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('Crop Preview')
        dialog.resize(820, 580)
        layout = QVBoxLayout(dialog)
        selector = Dropdown()
        frames = [self.canvas.frame, *self.preview_frames]
        selector.addItems(['Median reference', *[f'Sample {i+1} of {len(self.preview_frames)}' for i in range(len(self.preview_frames))]])
        layout.addWidget(selector)
        canvas = CornerCanvas()
        canvas.setAttribute(Qt.WA_TransparentForMouseEvents)
        layout.addWidget(canvas)

        def display(index):
            canvas.frame = crop.apply(frames[index])
            canvas.render()

        selector.currentIndexChanged.connect(display)
        display(0)
        dialog.exec_()

    def check_crop(self, cal):
        if 'crop_padding' in cal.data:
            check_crop_stability(self.segments)
            ArenaCrop(cal, cal.data['crop_padding'])

    def refresh(self):
        try:
            cal = self.current()
            preview = cal.scaled(self.canvas.frame.shape[1::-1])
            self.status.setText(('Review the corners and zones, then Confirm or Save.' if self.video else 'Schematic preview. Choose a video to check alignment before using this layout.'))
        except Exception as e:
            preview = None
            self.status.setText(str(e))
        self.canvas.render(preview)

    def apply(self, data, *, restore_crop=True):
        try:
            cal = Calibration(data)
            if self.video:
                if self.canvas.frame is None:
                    raise ValueError('Choose a readable reference video before loading this calibration.')
                cal = cal.scaled(self.size)
            if restore_crop:
                self.crop_enabled.setChecked(self.crop_only or 'crop_padding' in data)
                self.crop_padding.setValue(data.get('crop_padding', 10))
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
            self.check_crop(cal)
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
            cal = self.current()
            self.check_crop(cal)
            self.calibration = cal.data
            if self.video:
                self.calibration['approved_source'] = source_signature(self.video)
            if self.crop_enabled.isChecked():
                if self.remember_camera.isChecked():
                    self.calibration['fixed_camera'] = True
                    camera_settings().setValue('fixedCamera', json.dumps(self.calibration))
                else:
                    camera_settings().remove('fixedCamera')
            self.accept()
        except Exception as e:
            QMessageBox.warning(self, 'Calibration', str(e))
