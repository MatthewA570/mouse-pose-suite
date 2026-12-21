from __future__ import annotations

from collections import Counter
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...common.fields import Dropdown, Switch
from ...common.icons import icon
from ...common.cheatsheet import BATCH_PREDICT_SHORTCUTS
from ...common.arena_dialog import camera_reference
from .workers import PredictConfig, PredictWorker, video_files


class PathRow(QWidget):
    def __init__(self, label, placeholder):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.label = QLabel(label)
        self.edit = QLineEdit()
        self.edit.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.edit.setPlaceholderText(placeholder)
        self.edit.textChanged.connect(self.edit.setToolTip)
        self.edit.setProperty("joined", "left")
        self.label.setBuddy(self.edit)
        self.btn = QPushButton(icon("folder"), "Browse")
        self.btn.setProperty("joined", "right")
        self.btn.setAccessibleName(f"Browse for {label.lower()}")
        row = QHBoxLayout()
        row.setSpacing(0)
        row.addWidget(self.edit, 1)
        row.addWidget(self.btn)
        layout.addWidget(self.label)
        layout.addLayout(row)


def hint(text):
    label = QLabel(text)
    label.setObjectName("muted")
    label.setWordWrap(True)
    return label


class BatchPredictView(QWidget):
    """Choose recordings, configure analysis and run a batch."""

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.worker = None
        self.arena_calibration = None
        self._zone_pairs = []
        self._build_ui()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(16)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        root = QHBoxLayout(content)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)
        files = QVBoxLayout()
        options = QVBoxLayout()
        files.setSpacing(16)
        options.setSpacing(16)
        root.addLayout(files, 1)
        root.addLayout(options, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        io_box = QGroupBox("Recordings")
        io = QVBoxLayout(io_box)
        io.setSpacing(12)
        self.p_mode = Dropdown()
        self.p_mode.addItems(["Video folder", "Single video"])
        self.p_mode.currentIndexChanged.connect(self._source_mode_changed)
        mode = QHBoxLayout()
        mode.addWidget(QLabel("Source mode"))
        mode.addStretch()
        mode.addWidget(self.p_mode)
        io.addLayout(mode)
        self.p_src = PathRow("Source", "Choose a folder containing videos")
        self.p_src.btn.clicked.connect(self._pick_source)
        io.addWidget(self.p_src)
        self.p_out = PathRow("Output folder", "Choose a destination")
        self.p_out.btn.clicked.connect(lambda: self._dir(self.p_out))
        io.addWidget(self.p_out)
        files.addWidget(io_box)

        model_box = QGroupBox("Inference")
        model = QVBoxLayout(model_box)
        model.setSpacing(12)
        self.p_model = PathRow("YOLO model", "Choose a trusted model")
        self.p_model.btn.clicked.connect(
            lambda: self._file(self.p_model, "YOLO Models (*.pt *.onnx *.engine)")
        )
        model.addWidget(self.p_model)
        self.p_imgsz = Dropdown()
        self.p_imgsz.addItem("1280 (OFT recommended)", 1280)
        self.p_imgsz.addItem("640 (faster)", 640)
        self.p_imgsz.setToolTip("Input size does not change the exported video resolution.")
        size = QHBoxLayout()
        size.addWidget(QLabel("Model input size"))
        size.addStretch()
        size.addWidget(self.p_imgsz)
        model.addLayout(size)
        self.p_runtime = hint("Hardware and batch size are selected automatically.")
        model.addWidget(self.p_runtime)
        files.addWidget(model_box)
        files.addStretch()

        arena_box = QGroupBox("Arena")
        arena_layout = QVBoxLayout(arena_box)
        arena_layout.setSpacing(12)
        self.arena_enabled = Switch("Enable arena analysis")
        arena_layout.addWidget(self.arena_enabled)
        self.arena_label = hint("No calibration selected.")
        arena_layout.addWidget(self.arena_label)
        button = QPushButton("Set Up / Load Arena")
        button.clicked.connect(self.setup_arena)
        self.arena_review = QPushButton("Review flagged videos")
        self.arena_review.clicked.connect(self.review_arena)
        arena_actions = QHBoxLayout()
        arena_actions.setSpacing(8)
        arena_actions.addWidget(button)
        arena_actions.addWidget(self.arena_review)
        arena_layout.addLayout(arena_actions)
        self.crop_enabled = Switch("Auto-crop and straighten for prediction")
        arena_layout.addWidget(self.crop_enabled)
        self.crop_padding = QDoubleSpinBox()
        self.crop_padding.setRange(0, 50)
        self.crop_padding.setDecimals(1)
        self.crop_padding.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.crop_padding.setValue(10)
        self.crop_padding.setSuffix("%")
        self.crop_padding.setEnabled(False)
        self.crop_enabled.toggled.connect(self.crop_padding.setEnabled)
        padding_label = QLabel("Padding per side")
        padding_label.setBuddy(self.crop_padding)
        crop_row = QHBoxLayout()
        crop_row.addWidget(padding_label)
        crop_row.addStretch()
        crop_row.addWidget(self.crop_padding)
        arena_layout.addLayout(crop_row)
        options.addWidget(arena_box)

        export = QGroupBox("Export")
        ex = QVBoxLayout(export)
        ex.setSpacing(12)
        self.p_export_json = Switch("Keypoint JSON")
        self.p_export_csv = Switch("CSV")
        self.p_export_annotated = Switch("Annotated ROI video")
        self.p_export_raw = Switch("Raw ROI video")
        for box in (
            self.p_export_json,
            self.p_export_csv,
            self.p_export_annotated,
            self.p_export_raw,
        ):
            box.setChecked(True)
            ex.addWidget(box)
        self.zone_export_hint = hint("Select CSV and raw ROI video to edit zones after prediction.")
        ex.addWidget(self.zone_export_hint)
        options.addWidget(export)
        options.addStretch()

        self.p_status = QLabel("Ready")
        self.p_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.p_status.setTextFormat(Qt.TextFormat.PlainText)
        self.p_prog = QProgressBar()
        self.p_prog.setRange(0, 100)
        self.p_prog.setValue(0)
        progress = QVBoxLayout()
        progress.setSpacing(8)
        progress.addWidget(self.p_status)
        progress.addWidget(self.p_prog)
        self.p_start = QPushButton("Start")
        self.p_start.setObjectName("primary")
        self.p_stop = QPushButton("Stop")
        self.p_stop.setObjectName("danger")
        self.p_stop.setEnabled(False)
        self.p_start.clicked.connect(self.start_predict)
        self.p_stop.clicked.connect(self.stop)
        self.edit_zones = QPushButton("Edit Analysis Zones")
        self.edit_zones.setEnabled(False)
        self.edit_zones.clicked.connect(self.open_analysis_zones)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addLayout(progress, 1)
        row.addSpacing(8)
        row.addWidget(self.edit_zones)
        row.addWidget(self.p_stop)
        row.addWidget(self.p_start)
        outer.addLayout(row)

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
            QMessageBox.warning(
                self, "Arena", "Set up or load an approved arena calibration first."
            )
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
                self,
                "Duplicate video names",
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
            approved_crop=(self.arena_calibration or camera_reference())
            if self.crop_enabled.isChecked()
            else None,
            imgsz=int(self.p_imgsz.currentData()),
        )
        self._zone_pairs = []
        self.edit_zones.setEnabled(False)
        self.zone_export_hint.setText(
            "Select CSV and raw ROI video to edit zones after prediction."
        )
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
        self.p_start.setEnabled(False)
        self.p_stop.setEnabled(True)
        self.worker.start()

    def arena_dialog(self, video, *, review=False):
        from ...common.arena_dialog import ArenaDialog

        dialog = ArenaDialog(
            self,
            video,
            None if review else self.arena_calibration,
            fixed_video=review,
            crop_only=review
            and self.crop_enabled.isChecked()
            and not self.arena_enabled.isChecked(),
        )
        dialog.crop_enabled.setChecked(self.crop_enabled.isChecked())
        dialog.crop_padding.setValue(self.crop_padding.value())
        return dialog

    def accept_arena(self, calibration):
        self.arena_calibration = calibration
        padding = calibration.get("crop_padding")
        if padding is None and not self.crop_enabled.isChecked():
            self.arena_enabled.setChecked(True)
        self.crop_enabled.setChecked(padding is not None)
        if padding is not None:
            self.crop_padding.setValue(padding)

    def setup_arena(self):
        src = Path(self.p_src.edit.text().strip())
        videos = video_files(str(src)) if src.is_dir() else ([str(src)] if src.is_file() else [])
        dialog = self.arena_dialog(videos[0] if videos else "")
        if dialog.exec_() and dialog.calibration is not None:
            self.accept_arena(dialog.calibration)
            c = dialog.calibration
            self.arena_label.setText(
                f"Approved: {c['width_cm']:g} × {c['height_cm']:g} cm; border {c['border_cm']:g} cm"
            )

    def review_arena(self):
        import csv
        from PyQt5.QtWidgets import QInputDialog

        output = self.p_out.edit.text().strip()
        if not output:
            QMessageBox.information(self, "Arena review", "Choose the output folder first.")
            return
        path = Path(output) / "arena_batch_summary.csv"
        if not path.is_file():
            QMessageBox.information(
                self, "Arena review", "Run a batch with arena analysis or auto-crop first."
            )
            return
        with path.open() as f:
            videos = [
                r["video"] for r in csv.DictReader(f) if r.get("status") == "Needs arena review"
            ]
        if not videos:
            QMessageBox.information(self, "Arena review", "No flagged videos.")
            return
        video, ok = QInputDialog.getItem(
            self, "Arena review", "Select a video to correct and rerun:", videos, 0, False
        )
        if ok:
            dialog = self.arena_dialog(video, review=True)
            if dialog.exec_() and dialog.calibration is not None:
                self.accept_arena(dialog.calibration)
                self.arena_label.setText("Corrected calibration — single-video rerun ready")
                self.p_mode.setCurrentIndex(1)
                self.p_src.edit.setText(video)

    def _runtime(self, text):
        self.p_runtime.setText(str(text))

    def _progress(self, current, total, text):
        total = max(1, int(total))
        pct = int(round(max(0, min(total, int(current))) * 100 / total))
        self.p_prog.setRange(0, 100)
        self.p_prog.setValue(pct)
        self.p_status.setText(
            self.fontMetrics().elidedText(
                str(text), Qt.TextElideMode.ElideMiddle, self.p_status.width()
            )
        )
        self.p_status.setToolTip(str(text))

    def _done(self, ok, msg):
        # IMPORTANT: do not drop the QThread reference here. jobFinished is
        # emitted from inside run(), while multiprocessing cleanup may still be
        # executing in the worker's finally block. Releasing the last Python
        # reference here caused: "QThread: Destroyed while thread is still running".
        self.p_status.setToolTip("")
        self.p_stop.setEnabled(False)
        self._zone_pairs = []
        self.edit_zones.setEnabled(False)
        if ok:
            cfg = self.worker.cfg
            if cfg.export_csv and cfg.export_raw:
                self._zone_pairs = [
                    (
                        str(Path(cfg.output_dir) / f"{Path(video).stem}_ROIVIDEO.mp4"),
                        str(Path(cfg.output_dir) / f"{Path(video).stem}_CSV.csv"),
                    )
                    for video in self.worker.completed_videos
                ]
                if all(Path(path).is_file() for pair in self._zone_pairs for path in pair):
                    self.edit_zones.setEnabled(bool(self._zone_pairs))
                    self.zone_export_hint.setText(
                        "Open saved positions to edit zones without rerunning prediction."
                    )
                else:
                    self._zone_pairs = []
            self.p_prog.setValue(100)
            self.p_status.setText("Batch Predict completed")
            self.ctx.log_line(msg, "ok")
        else:
            stopped = "stopped" in str(msg).lower()
            self.p_status.setText("Stopped" if stopped else "Failed")
            self.ctx.log_line(msg, "warning")

    def open_analysis_zones(self):
        if self._zone_pairs:
            if not all(Path(path).is_file() for pair in self._zone_pairs for path in pair):
                QMessageBox.warning(
                    self, "Analysis zones", "The saved CSV or raw video is no longer available."
                )
                return
            self.ctx.handoff.send("zone_csv", {"pairs": self._zone_pairs})

    def _thread_really_finished(self):
        # QThread's built-in finished signal fires only after run() and all child
        # process cleanup have actually returned.
        worker = self.worker
        self.worker = None
        self.p_start.setEnabled(True)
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
