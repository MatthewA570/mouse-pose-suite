"""Thin Mouse Pose Suite adapter around the Tracker implementation.

The Tracker itself stays in legacy.py.  Suite-only changes here are the same
ones used by the original unified application: hide Standing/Rearing, hide the
per-tool Log box, send logs to the shared dock, and place Export progress inside
the Export group.  Zone V2 behavior lives in legacy.py.
"""
from __future__ import annotations
from pathlib import Path
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QCheckBox, QDoubleSpinBox, QGroupBox, QLabel, QPushButton, QWidget
from ...common.arena import ArenaCrop, Calibration
from ...common.cheatsheet import TRACKER_SHORTCUTS
from .legacy import MainWindow as LegacyMainWindow, qpixmap_from_bgr

class TrackerView(LegacyMainWindow):
    def __init__(self, ctx, parent=None):
        self.ctx = ctx
        self.arena_calibration = None
        self.grid_calibration = None
        self.arena_crop = None
        self.crop_data = None
        super().__init__()
        if parent is not None:
            self.setParent(parent)

    def build_standing_box(self):
        box = super().build_standing_box()
        box.setVisible(False)
        box.setMinimumHeight(0)
        box.setMaximumHeight(0)
        return box

    def build_log_box(self):
        box = super().build_log_box()
        box.setVisible(False)
        box.setMinimumHeight(0)
        box.setMaximumHeight(0)
        return box

    def build_file_box(self):
        box = super().build_file_box()
        button = QPushButton('Arena Setup')
        button.clicked.connect(self.setup_arena)
        box.layout().addWidget(button, 3, 0, 1, 3)
        self.show_arena_grid = QCheckBox('Show arena grid')
        self.show_arena_grid.setEnabled(False)
        self.show_arena_grid.toggled.connect(self.update_arena_grid)
        box.layout().addWidget(self.show_arena_grid, 4, 0, 1, 3)
        self.grid_spacing = QDoubleSpinBox()
        self.grid_spacing.setRange(0.01, 10000)
        self.grid_spacing.setDecimals(2)
        self.grid_spacing.setValue(5)
        self.grid_spacing.setEnabled(False)
        self.grid_spacing.valueChanged.connect(self.update_arena_grid)
        label = QLabel('Cell size (cm)')
        label.setBuddy(self.grid_spacing)
        box.layout().addWidget(label, 5, 0)
        box.layout().addWidget(self.grid_spacing, 5, 1, 1, 2)
        self.grid_status = QLabel('Confirm floor dimensions and corners in Arena Setup.')
        self.grid_status.setWordWrap(True)
        box.layout().addWidget(self.grid_status, 6, 0, 1, 3)
        self.auto_crop = QCheckBox('Auto-crop and straighten')
        self.auto_crop.clicked.connect(self.toggle_crop)
        box.layout().addWidget(self.auto_crop, 7, 0, 1, 2)
        adjust = QPushButton('Adjust crop')
        adjust.clicked.connect(lambda: self.configure_crop(False))
        box.layout().addWidget(adjust, 7, 2)
        self.crop_preview = QLabel()
        self.crop_preview.hide()
        box.layout().addWidget(self.crop_preview, 8, 0, 1, 3)
        return box

    def toggle_crop(self, enabled):
        if enabled:
            self.configure_crop(True)
        else:
            self.arena_crop = None
            self.crop_preview.hide()
            self.refresh_current_frame_display()

    def update_roi_buttons(self):
        super().update_roi_buttons()
        if hasattr(self, 'crop_preview'):
            self.crop_preview.setVisible(self.active_arena_crop() is not None
                                         and self.crop_preview.pixmap() is not None)

    def configure_crop(self, automatic):
        from ...common.arena_dialog import ArenaDialog
        if self.source_mode != 'video' or self.cap is None or self.confirmed_roi is not None:
            self.auto_crop.setChecked(self.arena_crop is not None)
            self.show_error('Load a video and clear any applied manual ROI to use tabletop cropping.')
            return
        dialog = ArenaDialog(self, self.video_path, self.crop_data, fixed_video=True,
                             crop_only=True, automatic=automatic)
        if dialog.exec_():
            self.crop_data = dialog.calibration
            self.arena_crop = ArenaCrop(Calibration(self.crop_data), self.crop_data['crop_padding'])
            frame = self.read_frame_exact(self.current_frame)
            if frame is not None:
                image = qpixmap_from_bgr(self.arena_crop.apply(frame))
                self.crop_preview.setPixmap(image.scaled(250, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.crop_preview.show()
            self.refresh_current_frame_display()
        self.auto_crop.setChecked(self.arena_crop is not None)

    def update_arena_grid(self):
        self.preview.arena_grid_segments = []
        if self.grid_calibration is not None:
            try:
                spacing = self.grid_spacing.value()
                segments = self.grid_calibration.grid_segments(spacing)
                self.preview.arena_grid_label = (
                    f'Grid {spacing:g} cm | {self.grid_calibration.width:g} × '
                    f'{self.grid_calibration.height:g} cm | Edge cells may be smaller')
                if self.show_arena_grid.isChecked():
                    self.preview.arena_grid_segments = segments
                self.grid_status.setText('Magenta grid uses floor centimeters; edge cells may be smaller.')
            except ValueError as exc:
                self.grid_status.setText(str(exc))
        self.preview.update()

    def clear_arena_grid(self):
        self.arena_calibration = self.grid_calibration = None
        self.arena_crop = None
        self.crop_data = None
        self.auto_crop.setChecked(False)
        self.crop_preview.hide()
        self.show_arena_grid.setChecked(False)
        self.show_arena_grid.setEnabled(False)
        self.grid_spacing.setEnabled(False)
        self.preview.arena_grid_segments = []
        self.preview.arena_grid_label = ''
        self.grid_status.setText('Confirm floor dimensions and corners in Arena Setup.')
        self.preview.update()

    def open_video(self):
        previous = self.cap
        super().open_video()
        if self.cap is not previous:
            self.clear_arena_grid()

    def open_webcam(self):
        previous = self.cap
        super().open_webcam()
        if self.cap is not previous:
            self.clear_arena_grid()

    def build_ui(self):
        super().build_ui()
        export_box = None
        for box in self.findChildren(QGroupBox):
            if box.title() == "Export":
                export_box = box
                break
        if export_box is not None and export_box.layout() is not None and hasattr(self, "progress"):
            export_box.layout().addWidget(self.progress)
            self.edit_zones = QPushButton("Edit Analysis Zones")
            self.edit_zones.setEnabled(False)
            self.edit_zones.clicked.connect(self.open_analysis_zones)
            self.zone_export_hint = QLabel("Complete an export with CSV and Raw ROI Video to edit analysis zones.")
            self.zone_export_hint.setWordWrap(True)
            self._zone_result = None
            export_box.layout().addWidget(self.edit_zones)
            export_box.layout().addWidget(self.zone_export_hint)

    def set_export_busy(self, busy):
        super().set_export_busy(busy)
        if busy and hasattr(self, "edit_zones"):
            self._zone_result = None
            self.edit_zones.setEnabled(False)
            self.zone_export_hint.setText("Complete an export with CSV and Raw ROI Video to edit analysis zones.")

    def on_export_done(self, text):
        params = self.export_worker.params if self.export_worker is not None else {}
        if text.startswith("Export completed:"):
            video, csv_path = params.get("raw_output_path", ""), params.get("csv_output_path", "")
            ready = (params.get("export_raw") and params.get("export_csv")
                     and Path(video).is_file() and Path(csv_path).is_file())
            if ready:
                self._zone_result = dict(video_path=video, csv_path=csv_path)
                self.edit_zones.setEnabled(True)
                self.zone_export_hint.setText("Edit zones using saved tracking positions; no tracking rerun is needed.")
        super().on_export_done(text)

    def open_analysis_zones(self):
        if self._zone_result:
            if not all(Path(path).is_file() for path in self._zone_result.values()):
                self.show_error("The saved CSV or raw video is no longer available.")
                return
            self.ctx.handoff.send("zone_csv", self._zone_result)

    def setup_arena(self):
        from ...common.arena_dialog import ArenaDialog
        from ..zone_csv.view import zone_from_dict
        import json
        if self.cap is None or self.source_mode != 'video':
            self.show_error('Load a video before setting up the arena grid.')
            return
        dialog = ArenaDialog(self, self.video_path, self.arena_calibration, fixed_video=True)
        if dialog.exec_():
            try:
                cal = Calibration(dialog.calibration).scaled((self.frame_w, self.frame_h))
                padding = cal.data.get('crop_padding')
                crop = ArenaCrop(cal, padding) if padding is not None else None
            except ValueError as exc:
                self.show_error(str(exc))
                return
            self.arena_calibration = dialog.calibration
            self.arena_crop = crop
            self.crop_data = dialog.calibration if crop is not None else None
            self.auto_crop.setChecked(crop is not None)
            self.crop_preview.hide()
            self.crop_preview.clear()
            if self.cap is not None:
                self.reset_full_roi()
                self.preview.zones = [zone_from_dict(z) for z in json.loads(cal.layout())['zones']]
                self.preview._emit_zones_changed()
                self.grid_calibration = cal
                self.grid_spacing.setEnabled(True)
                self.show_arena_grid.setEnabled(True)
                self.show_arena_grid.setChecked(True)
                self.update_arena_grid()
                self.preview.update()
                self.log('Arena zones applied. Save the calibration in Arena Setup for Batch Predict physical measurements.')
                if crop is not None:
                    self.log(f'Arena inference crop enabled with {padding:g}% padding per side. Applying a manual ROI overrides it.')

    def log(self, text):
        try:
            super().log(text)
        finally:
            if getattr(self, "ctx", None) is not None:
                self.ctx.log_line(str(text), "info")

    def show_error(self, text):
        # Legacy show_error already calls self.log(), which forwards the complete
        # text to the shared LogDock, then shows the original dialog.
        return super().show_error(text)

    def shortcuts_help(self):
        return TRACKER_SHORTCUTS

    def receive_handoff(self, payload):
        data = getattr(payload, "data", {}) or {}
        model_path = data.get("model_path")
        video_path = data.get("video_path")
        if model_path and hasattr(self, "model_edit"):
            self.model_edit.setText(str(model_path))
        if video_path and hasattr(self, "video_edit"):
            self.video_edit.setText(str(video_path))

    def cleanup(self):
        try:
            self.pause_playback_only()
        except Exception:
            pass
        try:
            self.stop_recording_session(write_csv=True)
        except Exception:
            pass
        try:
            if self.export_worker is not None and self.export_worker.isRunning():
                self.export_worker.cancel(); self.export_worker.wait(1500)
        except Exception:
            pass
        try:
            self.stop_live_worker()
        except Exception:
            pass
        try:
            from .legacy import safe_release
            safe_release(self.cap)
        except Exception:
            pass
