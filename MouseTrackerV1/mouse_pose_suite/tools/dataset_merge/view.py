from __future__ import annotations
from pathlib import Path
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QShortcut,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from ...common.fields import Switch
from ...common.icons import icon
from ...common.cheatsheet import DATASET_MERGE_SHORTCUTS
from .merge import MergeConfig, merge_project


class MergeWorker(QThread):
    progress = pyqtSignal(int, int, str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.success = False
        self.result = None

    def run(self):
        try:
            self.result = merge_project(self.cfg, self.progress.emit)
            self.success = True
        except Exception as e:
            self.result = str(e)


class DatasetMergeView(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.worker = None
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(16)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(16)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        files = QGroupBox("Folders")
        paths = QVBoxLayout(files)
        paths.setSpacing(8)
        self.project = QLineEdit()
        self.output = QLineEdit()
        for name, field, placeholder, pick in (
            (
                "Project folder",
                self.project,
                "Choose a project containing items/",
                self.pick_project,
            ),
            ("Output folder", self.output, "Choose an empty destination", self.pick_output),
        ):
            label = QLabel(name)
            label.setBuddy(field)
            paths.addWidget(label)
            field.setPlaceholderText(placeholder)
            field.textChanged.connect(field.setToolTip)
            field.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            field.setProperty("joined", "left")
            browse = QPushButton(icon("folder"), "Browse")
            browse.setProperty("joined", "right")
            browse.setAccessibleName(f"Browse for {name.lower()}")
            browse.clicked.connect(pick)
            row = QHBoxLayout()
            row.setSpacing(0)
            row.addWidget(field, 1)
            row.addWidget(browse)
            paths.addLayout(row)
        grid.addWidget(files, 0, 0, 1, 2)

        images = QGroupBox("Images")
        options = QVBoxLayout(images)
        options.setSpacing(12)
        size = QHBoxLayout()
        self.long_edge = QSpinBox()
        self.long_edge.setRange(0, 8192)
        self.long_edge.setSuffix(" px")
        self.long_edge.setSpecialValueText("Original")
        self.long_edge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        size.addWidget(QLabel("Resize long edge"))
        size.addStretch()
        size.addWidget(self.long_edge)
        options.addLayout(size)
        self.skip = Switch("Skip empty frames")
        self.allow = Switch("Allow existing output")
        options.addWidget(self.skip)
        options.addWidget(self.allow)
        warning = QLabel(
            "Existing images stay in place. New annotations and split lists replace the old files."
        )
        warning.setObjectName("muted")
        warning.setWordWrap(True)
        warning.hide()
        self.allow.toggled.connect(warning.setVisible)
        options.addWidget(warning)
        options.addStretch()
        grid.addWidget(images, 1, 0)

        split = QGroupBox("Dataset splits")
        ratios = QGridLayout(split)
        ratios.setSpacing(12)
        self.splits = Switch("Write train, validation and test lists")
        self.splits.setChecked(True)
        ratios.addWidget(self.splits, 0, 0, 1, 2)
        self.train = QDoubleSpinBox()
        self.val = QDoubleSpinBox()
        self.test = QDoubleSpinBox()
        for i, (name, field, default) in enumerate(
            (
                ("Train ratio", self.train, 0.8),
                ("Validation ratio", self.val, 0.1),
                ("Test ratio", self.test, 0.1),
            ),
            1,
        ):
            field.setRange(0, 1)
            field.setValue(default)
            field.setSingleStep(0.05)
            field.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.splits.toggled.connect(field.setEnabled)
            label = QLabel(name)
            label.setBuddy(field)
            ratios.addWidget(label, i, 0)
            ratios.addWidget(field, i, 1)
        ratios.setColumnStretch(0, 1)
        ratios.setRowStretch(4, 1)
        grid.addWidget(split, 1, 1)
        grid.setRowStretch(2, 1)

        self.status = QLabel("Ready")
        self.progress = QProgressBar()
        self.progress.setValue(0)
        progress = QVBoxLayout()
        progress.setSpacing(8)
        progress.addWidget(self.status)
        progress.addWidget(self.progress)
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addLayout(progress, 1)
        self.start = QPushButton("Start Merge")
        self.start.setObjectName("primary")
        self.start.clicked.connect(self.run_merge)
        row.addWidget(self.start)
        root.addLayout(row)
        self.sc = QShortcut(QKeySequence("Ctrl+Enter"), self)
        self.sc.activated.connect(self.run_merge)

    def pick_project(self):
        p = QFileDialog.getExistingDirectory(
            self, "Choose Project Folder", self.project.text() or ""
        )
        if p:
            self.project.setText(p)

    def pick_output(self):
        p = QFileDialog.getExistingDirectory(self, "Choose Output Folder", self.output.text() or "")
        if p:
            self.output.setText(p)

    def run_merge(self):
        if self.worker is not None:
            return
        p = self.project.text().strip()
        o = self.output.text().strip()
        if not p or not Path(p).exists() or not o:
            QMessageBox.warning(self, "Dataset Merge", "Choose a valid project and output folder.")
            return
        cfg = MergeConfig(
            p,
            o,
            self.long_edge.value(),
            self.skip.isChecked(),
            self.allow.isChecked(),
            self.splits.isChecked(),
            self.train.value(),
            self.val.value(),
            self.test.value(),
        )
        self.worker = MergeWorker(cfg)
        self.worker.progress.connect(self._prog)
        self.worker.finished.connect(self._done)
        self.status.setText("Merging")
        self.progress.setRange(0, 0)
        self.start.setEnabled(False)
        self.worker.start()

    def _prog(self, c, t, s):
        self.progress.setMaximum(max(1, t))
        self.progress.setValue(c)
        self.status.setText(s)

    def _done(self):
        worker = self.worker
        if worker is None:
            return
        ok, res = worker.success, worker.result
        self.progress.setRange(0, 100)
        self.progress.setValue(100 if ok else 0)
        self.start.setEnabled(True)
        self.worker = None
        self.status.setText("Completed" if ok else "Failed")
        self.ctx.log_line(f"Dataset Merge: {res}", "ok" if ok else "error")
        if ok:
            QMessageBox.information(self, "Dataset Merge", str(res))
        else:
            QMessageBox.critical(self, "Dataset Merge", str(res))

    def receive_handoff(self, payload):
        data = getattr(payload, "data", {}) or {}
        p = data.get("dataset_ready") or data.get("project_dir")
        if p:
            self.project.setText(str(p))
            if not self.output.text():
                self.output.setText(str(Path(p) / "merged_dataset"))

    def shortcuts_help(self):
        return DATASET_MERGE_SHORTCUTS

    def cleanup(self):
        if self.worker and self.worker.isRunning():
            self.worker.wait()
