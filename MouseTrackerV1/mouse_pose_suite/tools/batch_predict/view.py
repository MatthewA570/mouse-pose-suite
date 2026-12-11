from __future__ import annotations

from collections import Counter
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from ...common.cheatsheet import BATCH_PREDICT_SHORTCUTS
from ...common.arena_dialog import camera_reference
from .workers import PredictConfig, PredictWorker, video_files


class PathRow(QWidget):
    def __init__(self, label):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.label = QLabel(label)
        self.label.setMinimumWidth(92)
        self.edit = QLineEdit()
        self.btn = QPushButton("Browse")
        self.btn.setMinimumWidth(82)
        lay.addWidget(self.label)
        lay.addWidget(self.edit, 1)
        lay.addWidget(self.btn)


class BatchPredictView(QWidget):
    """Folder-first, fully automatic Batch Predict UI.

    Hardware, device count and inference batch sizes are intentionally automatic.
    Prediction JSON is always produced. Optional exports mirror Tracker.
    """

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.worker = None
        self.arena_calibration = None
        self._zone_pairs = []
        self._build_ui()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        root = QVBoxLayout(content)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        io_box = QGroupBox("Source / Output")
        io = QGridLayout(io_box)
        io.setHorizontalSpacing(10)
        io.setVerticalSpacing(8)

        self.p_mode = QComboBox()
        # Folder is the primary/default workflow. Single video remains available.
        self.p_mode.addItems(["Video folder", "Single video"])
        self.p_mode.currentIndexChanged.connect(self._source_mode_changed)
        io.addWidget(QLabel("Source Mode"), 0, 0)
        io.addWidget(self.p_mode, 0, 1)

        self.p_src = PathRow("Source")
        self.p_src.edit.setPlaceholderText("Choose a folder containing videos")
        self.p_src.btn.clicked.connect(self._pick_source)
        io.addWidget(self.p_src, 1, 0, 1, 3)

        self.p_out = PathRow("Output Folder")
        self.p_out.btn.clicked.connect(lambda: self._dir(self.p_out))
        io.addWidget(self.p_out, 2, 0, 1, 3)
        root.addWidget(io_box)

        arena_box = QGroupBox('Arena Analysis')
        arena_layout = QVBoxLayout(arena_box)
        self.arena_enabled = QCheckBox('Enable Arena Analysis')
        arena_layout.addWidget(self.arena_enabled)
        crop_row = QHBoxLayout()
        self.crop_enabled = QCheckBox('Auto-crop and straighten for prediction')
        self.crop_padding = QDoubleSpinBox()
        self.crop_padding.setRange(0, 50)
        self.crop_padding.setDecimals(1)
        self.crop_padding.setValue(10)
        self.crop_padding.setSuffix('%')
        self.crop_padding.setEnabled(False)
        self.crop_enabled.toggled.connect(self.crop_padding.setEnabled)
        padding_label = QLabel('Padding per side')
        padding_label.setBuddy(self.crop_padding)
        crop_row.addWidget(self.crop_enabled)
        crop_row.addWidget(padding_label)
        crop_row.addWidget(self.crop_padding)
        arena_layout.addLayout(crop_row)
        self.arena_label = QLabel('No calibration selected. Use one approved layout per camera setup.')
        arena_layout.addWidget(self.arena_label)
        button = QPushButton('Set Up / Load Arena')
        button.clicked.connect(self.setup_arena)
        arena_layout.addWidget(button)
        self.arena_review = QPushButton('Review flagged videos')
        self.arena_review.clicked.connect(self.review_arena)
        arena_layout.addWidget(self.arena_review)
        root.addWidget(arena_box)

        model_box = QGroupBox("Model / Automatic Hardware")
        mg = QGridLayout(model_box)
        mg.setHorizontalSpacing(10)
        mg.setVerticalSpacing(8)

        self.p_model = PathRow("YOLO Model")
        self.p_model.btn.clicked.connect(
            lambda: self._file(self.p_model, "YOLO Models (*.pt *.onnx *.engine)")
        )
        mg.addWidget(self.p_model, 0, 0, 1, 4)

        self.p_imgsz = QComboBox()
        self.p_imgsz.addItem("1280 (OFT recommended)", 1280)
        self.p_imgsz.addItem("640 (faster)", 640)
        self.p_imgsz.setToolTip("Model input size only; source and exported video resolution stay unchanged.")
        mg.addWidget(QLabel("Model Input Size"), 1, 0)
        mg.addWidget(self.p_imgsz, 1, 1, 1, 3)

        self.p_runtime = QLabel("Hardware: auto-detect on Start")
        self.p_runtime.setWordWrap(True)
        self.p_runtime.setStyleSheet(
            "color:#b9c7d8;background:#141a21;border:1px solid #313b48;"
            "border-radius:8px;padding:8px;font-size:12px;"
        )
        mg.addWidget(self.p_runtime, 2, 0, 1, 4)

        auto = QLabel(
            "GPU count, GPU model, VRAM, device assignment and inference batch size are automatic. "
            "Multiple GPUs process separate videos concurrently; each video stays in chronological order. OOM automatically reduces only that GPU's batch. "
            "If no supported GPU is available the worker falls back to MPS/CPU."
        )
        auto.setWordWrap(True)
        auto.setStyleSheet("color:#8f9aa9;font-size:11px;")
        mg.addWidget(auto, 3, 0, 1, 4)
        root.addWidget(model_box)

        export = QGroupBox("Export")
        ex = QVBoxLayout(export)
        self.p_export_json = QCheckBox("Export Keypoint JSON")
        self.p_export_csv = QCheckBox("Export CSV")
        self.p_export_annotated = QCheckBox("Export Annotated ROI Video")
        self.p_export_raw = QCheckBox("Export Raw ROI Video")
        self.p_export_json.setChecked(True)
        self.p_export_csv.setChecked(True)
        self.p_export_annotated.setChecked(True)
        self.p_export_raw.setChecked(True)
        ex.addWidget(self.p_export_json)
        ex.addWidget(self.p_export_csv)
        ex.addWidget(self.p_export_annotated)
        ex.addWidget(self.p_export_raw)

        naming = QLabel(
            "Files are written directly into Output Folder using the source video name:\n"
            "video_PREDICTIONS.json · video_CSV.csv · video_ANNOTATIONVIDEO.mp4 · video_ROIVIDEO.mp4"
        )
        naming.setWordWrap(True)
        naming.setStyleSheet("color:#8f9aa9;font-size:11px;")
        ex.addWidget(naming)
        root.addWidget(export)

        run = QGroupBox("Run")
        rv = QVBoxLayout(run)
        self.p_status = QLabel("Ready")
        self.p_status.setStyleSheet("color:#c8d2de;font-size:13px;font-weight:600;")
        self.p_prog = QProgressBar()
        self.p_prog.setRange(0, 100)
        self.p_prog.setValue(0)
        self.p_prog.setFormat("%p%")

        # Explicit large completion badge so completion is unmistakable.
        self.p_complete = QLabel("○ Ready")
        self.p_complete.setAlignment(Qt.AlignCenter)
        self.p_complete.setMinimumHeight(40)
        self._set_completion("ready")

        row = QHBoxLayout()
        self.p_start = QPushButton("Start")
        self.p_start.setMinimumHeight(38)
        self.p_start.setStyleSheet(
            "QPushButton{background:#2e6fb7;color:white;border:1px solid #4d8ed7;"
            "border-radius:10px;padding:8px 18px;font-size:14px;font-weight:700;}"
            "QPushButton:hover{background:#377fc9;} QPushButton:disabled{background:#28313b;color:#788493;}"
        )
        self.p_stop = QPushButton("Stop")
        self.p_stop.setMinimumHeight(38)
        self.p_stop.setEnabled(False)
        self.p_stop.setStyleSheet(
            "QPushButton{background:#6f3035;color:#ffffff;border:1px solid #9a4950;"
            "border-radius:10px;padding:8px 18px;font-size:14px;font-weight:700;}"
            "QPushButton:hover{background:#843a40;} QPushButton:disabled{background:#28313b;color:#788493;}"
        )
        self.p_start.clicked.connect(self.start_predict)
        self.p_stop.clicked.connect(self.stop)
        row.addWidget(self.p_start)
        row.addWidget(self.p_stop)

        rv.addWidget(self.p_status)
        rv.addWidget(self.p_prog)
        rv.addWidget(self.p_complete)
        rv.addLayout(row)
        self.edit_zones = QPushButton("Edit Analysis Zones")
        self.edit_zones.setEnabled(False)
        self.edit_zones.clicked.connect(self.open_analysis_zones)
        rv.addWidget(self.edit_zones)
        self.zone_export_hint = QLabel("Complete a run with CSV and Raw ROI Video to edit analysis zones.")
        self.zone_export_hint.setWordWrap(True)
        rv.addWidget(self.zone_export_hint)
        root.addWidget(run)
        root.addStretch(1)

    def _set_completion(self, state):
        if state == "running":
            self.p_complete.setText("● Running")
            self.p_complete.setStyleSheet(
                "background:#18283a;color:#8fc5ff;border:1px solid #31577d;"
                "border-radius:10px;font-size:17px;font-weight:800;padding:7px;"
            )
        elif state == "done":
            self.p_complete.setText("✓ Completed")
            self.p_complete.setStyleSheet(
                "background:#173426;color:#83e5a8;border:1px solid #357b50;"
                "border-radius:10px;font-size:18px;font-weight:900;padding:7px;"
            )
        elif state == "stopped":
            self.p_complete.setText("■ Stopped")
            self.p_complete.setStyleSheet(
                "background:#382b18;color:#f4c873;border:1px solid #7c6232;"
                "border-radius:10px;font-size:17px;font-weight:800;padding:7px;"
            )
        elif state == "failed":
            self.p_complete.setText("✕ Failed")
            self.p_complete.setStyleSheet(
                "background:#3a1e22;color:#ff9da5;border:1px solid #7b3941;"
                "border-radius:10px;font-size:17px;font-weight:800;padding:7px;"
            )
        else:
            self.p_complete.setText("○ Ready")
            self.p_complete.setStyleSheet(
                "background:#171d24;color:#b3bfcc;border:1px solid #38424e;"
                "border-radius:10px;font-size:16px;font-weight:700;padding:7px;"
            )

    def _source_mode_changed(self):
        self.p_src.edit.clear()
        if self.p_mode.currentIndex() == 0:
            self.p_src.edit.setPlaceholderText("Choose a folder containing videos")
        else:
            self.p_src.edit.setPlaceholderText("Choose one video")

    def _file(self, row, flt):
        p, _ = QFileDialog.getOpenFileName(self, "Choose file", "", flt + ";;All Files (*)")
        if p:
            row.edit.setText(p)

    def _dir(self, row):
        p = QFileDialog.getExistingDirectory(self, "Choose folder")
        if p:
            row.edit.setText(p)

    def _pick_source(self):
        if self.p_mode.currentIndex() == 0:
            self._dir(self.p_src)
        else:
            self._file(
                self.p_src,
                "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.wmv *.mpg *.mpeg)",
            )

    def start_predict(self):
        model = self.p_model.edit.text().strip()
        src = self.p_src.edit.text().strip()
        out = self.p_out.edit.text().strip()
        if self.arena_enabled.isChecked() and self.arena_calibration is None:
            QMessageBox.warning(self, 'Arena', 'Set up or load an approved arena calibration first.')
            return

        if not Path(model).is_file():
            QMessageBox.warning(self, "YOLO Model", "Choose a valid YOLO model.")
            return
        if not Path(src).exists():
            QMessageBox.warning(self, "Source", "Choose a valid video folder or video.")
            return
        if not out:
            QMessageBox.warning(self, "Output Folder", "Choose an output folder.")
            return

        videos = video_files(src) if self.p_mode.currentIndex() == 0 else [src]
        if not videos:
            QMessageBox.warning(self, "Source", "No supported videos were found.")
            return

        # Flat output naming requires unique source stems; fail early instead of
        # silently overwriting results from two different nested folders.
        stems = [Path(v).stem.casefold() for v in videos]
        dup = sorted([s for s, count in Counter(stems).items() if count > 1])
        if dup:
            QMessageBox.warning(
                self, "Duplicate video names",
                "Two or more videos have the same file name, which would overwrite outputs.\n\n"
                "Rename duplicate source videos first.\n\n" + "\n".join(dup[:12]),
            )
            return

        Path(out).mkdir(parents=True, exist_ok=True)
        cfg = PredictConfig(
            model_path=model,
            videos=videos,
            output_dir=out,
            export_json=self.p_export_json.isChecked(),
            export_csv=self.p_export_csv.isChecked(),
            export_annotated=self.p_export_annotated.isChecked(),
            export_raw=self.p_export_raw.isChecked(),
            arena_calibration=self.arena_calibration if self.arena_enabled.isChecked() else None,
            crop_padding=self.crop_padding.value() if self.crop_enabled.isChecked() else None,
            approved_crop=(self.arena_calibration or camera_reference()) if self.crop_enabled.isChecked() else None,
            imgsz=int(self.p_imgsz.currentData()),
        )
        self._zone_pairs = []
        self.edit_zones.setEnabled(False)
        self.zone_export_hint.setText("Complete a run with CSV and Raw ROI Video to edit analysis zones.")
        self.worker = PredictWorker(cfg, self.ctx.models)
        self.worker.progress.connect(self._progress)
        self.worker.runtime.connect(self._runtime)
        self.worker.log.connect(self.ctx.log_line)
        self.worker.jobFinished.connect(self._done)
        self.worker.finished.connect(self._thread_really_finished)

        self.p_prog.setRange(0, 100)
        self.p_prog.setValue(0)
        self.p_status.setText(f"Starting · {len(videos)} video(s)")
        self.p_runtime.setText("Hardware: detecting…")
        self._set_completion("running")
        self.p_start.setEnabled(False)
        self.p_stop.setEnabled(True)
        self.worker.start()

    def arena_dialog(self, video, *, review=False):
        from ...common.arena_dialog import ArenaDialog
        dialog = ArenaDialog(self, video, None if review else self.arena_calibration, fixed_video=review,
                             crop_only=review and self.crop_enabled.isChecked() and not self.arena_enabled.isChecked())
        dialog.crop_enabled.setChecked(self.crop_enabled.isChecked())
        dialog.crop_padding.setValue(self.crop_padding.value())
        return dialog

    def accept_arena(self, calibration):
        self.arena_calibration = calibration
        padding = calibration.get('crop_padding')
        if padding is None and not self.crop_enabled.isChecked():
            self.arena_enabled.setChecked(True)
        self.crop_enabled.setChecked(padding is not None)
        if padding is not None:
            self.crop_padding.setValue(padding)

    def setup_arena(self):
        src = Path(self.p_src.edit.text().strip())
        videos = video_files(str(src)) if src.is_dir() else ([str(src)] if src.is_file() else [])
        dialog = self.arena_dialog(videos[0] if videos else '')
        if dialog.exec_():
            self.accept_arena(dialog.calibration)
            c = self.arena_calibration
            self.arena_label.setText(f"Approved: {c['width_cm']:g} × {c['height_cm']:g} cm; border {c['border_cm']:g} cm")

    def review_arena(self):
        import csv
        from PyQt5.QtWidgets import QInputDialog
        output = self.p_out.edit.text().strip()
        if not output:
            QMessageBox.information(self, 'Arena review', 'Choose the output folder first.')
            return
        path = Path(output) / 'arena_batch_summary.csv'
        if not path.is_file():
            QMessageBox.information(self, 'Arena review', 'Run a batch with arena analysis or auto-crop first.'); return
        with path.open() as f:
            videos = [r['video'] for r in csv.DictReader(f) if r.get('status') == 'Needs arena review']
        if not videos:
            QMessageBox.information(self, 'Arena review', 'No flagged videos.'); return
        video, ok = QInputDialog.getItem(self, 'Arena review', 'Select a video to correct and rerun:', videos, 0, False)
        if ok:
            dialog = self.arena_dialog(video, review=True)
            if dialog.exec_():
                self.accept_arena(dialog.calibration)
                self.arena_label.setText('Corrected calibration — single-video rerun ready')
                self.p_mode.setCurrentIndex(1)
                self.p_src.edit.setText(video)

    def _runtime(self, text):
        self.p_runtime.setText(str(text))

    def _progress(self, current, total, text):
        total = max(1, int(total))
        pct = int(round(max(0, min(total, int(current))) * 100 / total))
        self.p_prog.setRange(0, 100)
        self.p_prog.setValue(pct)
        self.p_status.setText(str(text))

    def _done(self, ok, msg):
        # IMPORTANT: do not drop the QThread reference here. jobFinished is
        # emitted from inside run(), while multiprocessing cleanup may still be
        # executing in the worker's finally block. Releasing the last Python
        # reference here caused: "QThread: Destroyed while thread is still running".
        self.p_start.setEnabled(True)
        self.p_stop.setEnabled(False)
        self._zone_pairs = []
        self.edit_zones.setEnabled(False)
        if ok:
            cfg = self.worker.cfg
            if cfg.export_csv and cfg.export_raw:
                self._zone_pairs = [
                    (str(Path(cfg.output_dir) / f"{Path(video).stem}_ROIVIDEO.mp4"),
                     str(Path(cfg.output_dir) / f"{Path(video).stem}_CSV.csv"))
                    for video in self.worker.completed_videos
                ]
                if all(Path(path).is_file() for pair in self._zone_pairs for path in pair):
                    self.edit_zones.setEnabled(bool(self._zone_pairs))
                    self.zone_export_hint.setText("Edit zones using saved tracking positions; no tracking rerun is needed.")
                else:
                    self._zone_pairs = []
            self.p_prog.setValue(100)
            self.p_status.setText("Batch Predict completed")
            self._set_completion("done")
            self.ctx.log_line(msg, "ok")
        else:
            stopped = "stopped" in str(msg).lower()
            self.p_status.setText("Stopped" if stopped else "Failed")
            self._set_completion("stopped" if stopped else "failed")
            self.ctx.log_line(msg, "warning")

    def open_analysis_zones(self):
        if self._zone_pairs:
            if not all(Path(path).is_file() for pair in self._zone_pairs for path in pair):
                QMessageBox.warning(self, "Analysis zones", "The saved CSV or raw video is no longer available.")
                return
            self.ctx.handoff.send("zone_csv", {"pairs": self._zone_pairs})

    def _thread_really_finished(self):
        # QThread's built-in finished signal fires only after run() and all child
        # process cleanup have actually returned.
        worker = self.worker
        self.worker = None
        if worker is not None:
            try:
                worker.deleteLater()
            except Exception:
                pass

    def stop(self):
        if self.worker is not None and self.worker.isRunning():
            self.p_status.setText("Stopping after current GPU batch…")
            self.worker.stop()

    def receive_handoff(self, payload):
        pass

    def shortcuts_help(self):
        return BATCH_PREDICT_SHORTCUTS

    def cleanup(self):
        worker = self.worker
        if worker is None:
            return
        worker.stop()
        if worker.isRunning():
            # Give the current GPU batch time to return cleanly first.
            if not worker.wait(5000):
                worker.force_terminate_children()
                # After child processes are terminated, the QThread monitor
                # must be allowed to leave its result-queue loop before QWidget
                # destruction.
                worker.wait()
