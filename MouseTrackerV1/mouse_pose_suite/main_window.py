from __future__ import annotations

import importlib
import traceback
from dataclasses import dataclass
from typing import Dict, List

from PyQt5.QtCore import QSize
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMainWindow,
    QPlainTextEdit,
    QScrollArea,
    QShortcut,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .common.cheatsheet import GLOBAL_SHORTCUTS
from .common.log_dock import LogDock
from .common.styles import COMPACT_QSS, THEME_KEY, apply_theme
from .common.top_tabs import ToolSidebar


@dataclass(frozen=True)
class ToolSpec:
    key: str
    title: str
    icon: str
    description: str
    section: str
    module: str
    class_name: str


TOOLS: List[ToolSpec] = [
    ToolSpec(
        "tracker",
        "Tracker",
        "track",
        "Live mouse pose tracking, ROI, Zones and export",
        "Analysis",
        ".tools.tracker.view",
        "TrackerView",
    ),
    ToolSpec(
        "batch_predict",
        "Batch Predict",
        "layers",
        "Batch predict once and export JSON / CSV / annotated video",
        "Analysis",
        ".tools.batch_predict.view",
        "BatchPredictView",
    ),
    ToolSpec(
        "zone_csv",
        "Edit Analysis Zones",
        "zones",
        "Open previously analyzed CSV + raw ROI video and edit zones without rerunning tracking",
        "Analysis",
        ".tools.zone_csv.view",
        "ZoneCsvView",
    ),
    ToolSpec(
        "label_editor",
        "Label Editor",
        "edit",
        "Edit MUJAN pose annotations",
        "Annotations",
        ".tools.label_editor.view",
        "LabelEditorView",
    ),
    ToolSpec(
        "quality_check",
        "Quality Check",
        "quality",
        "Review annotations and export YOLO-Pose data",
        "Annotations",
        ".tools.quality_check.view",
        "QualityCheckView",
    ),
    ToolSpec(
        "dataset_merge",
        "Dataset Merge",
        "merge",
        "Flatten project items into a merged dataset",
        "Annotations",
        ".tools.dataset_merge.view",
        "DatasetMergeView",
    ),
]


class ToolStack(QStackedWidget):
    """Only the visible tool determines the scrollable work area."""

    def minimumSizeHint(self) -> QSize:
        page = self.currentWidget()
        return page.minimumSizeHint().expandedTo(page.minimumSize()) if page else QSize()

    def sizeHint(self) -> QSize:
        return self.minimumSizeHint()


class MainWindow(QMainWindow):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle("Mouse Pose Suite")
        self.resize(1540, 960)
        self._instances: Dict[str, QWidget] = {}
        self._keys = [t.key for t in TOOLS]
        self._current_key = self._keys[0]
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        workspace = QHBoxLayout()
        workspace.setSpacing(0)
        lay.addLayout(workspace, 1)
        self.tabs = ToolSidebar(TOOLS, self.select_tool, self.show_help)
        self.tabs.theme.toggled.connect(self._set_theme)
        self.tabs.density.toggled.connect(self._set_density)
        workspace.addWidget(self.tabs)
        self.stack = ToolStack()
        if stack_layout := self.stack.layout():
            stack_layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self.stack.currentChanged.connect(self.stack.updateGeometry)
        viewport = QScrollArea()
        viewport.setWidgetResizable(True)
        viewport.setWidget(self.stack)
        workspace.addWidget(viewport, 1)
        self.log_dock = LogDock()
        self.log_dock.bind_to(ctx.log)
        lay.addWidget(self.log_dock)
        self.status = self.log_dock.last_msg
        ctx.handoff.requested.connect(self._on_handoff)
        self._setup_shortcuts()
        self.select_tool(self._current_key)

    def _set_theme(self, dark):
        apply_theme(QApplication.instance(), dark)
        self.ctx.recent.settings.setValue(THEME_KEY, dark)

    def _set_density(self, compact):
        self.setStyleSheet(COMPACT_QSS if compact else "")
        for tool in self._instances.values():
            self._space_forms(tool, compact)

    @staticmethod
    def _space_forms(tool, compact):
        for panel in tool.findChildren(QWidget, "inspector"):
            layout = panel.layout()
            inset = 12 if compact else 16
            layout.setContentsMargins(inset, inset, inset, inset)
            layout.setSpacing(16 if compact else 24)
        for section in tool.findChildren(QWidget, "formSection") + tool.findChildren(QGroupBox):
            layout = section.layout()
            if layout is None:
                continue
            if isinstance(section, QGroupBox):
                layout.setContentsMargins(0, 0, 0, 0)
            if layout.spacing() in (8, 12):
                layout.setSpacing(8 if compact else 12)

    def resizeEvent(self, event):
        self.tabs.adapt_to_width(event.size().width())
        super().resizeEvent(event)

    def _setup_shortcuts(self):
        self._shortcuts = []
        for i, key in enumerate(self._keys, 1):
            sc = QShortcut(QKeySequence(f"Ctrl+{i}"), self)
            sc.activated.connect(lambda k=key: self.select_tool(k))
            self._shortcuts.append(sc)
        for seq, fn in [
            ("Ctrl+Tab", lambda: self._cycle(1)),
            ("Ctrl+Shift+Tab", lambda: self._cycle(-1)),
            ("F1", self.show_help),
            ("Ctrl+L", self._open_logs),
            ("Ctrl+`", self.log_dock.toggle_expanded),
            ("Ctrl+Q", self.close),
        ]:
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(fn)
            self._shortcuts.append(sc)

    def _open_logs(self):
        self.log_dock.set_expanded(True)
        self.log_dock.body.setFocus()

    def _cycle(self, d):
        i = self._keys.index(self._current_key) if self._current_key in self._keys else 0
        self.select_tool(self._keys[(i + d) % len(self._keys)])

    def _spec(self, key):
        return next(t for t in TOOLS if t.key == key)

    def _build_tool(self, key):
        spec = self._spec(key)
        try:
            mod = importlib.import_module(spec.module, package=__package__)
            cls = getattr(mod, spec.class_name)
            w = cls(self.ctx)
            self._space_forms(w, self.tabs.density.isChecked())
            self._instances[key] = w
            self.stack.addWidget(w)
            return w
        except Exception:
            tb = traceback.format_exc()
            self.ctx.log_line(f"Failed to load {spec.title}\n{tb}", "error")
            placeholder = QWidget()
            v = QVBoxLayout(placeholder)
            t = QLabel(f"{spec.title} could not be loaded.")
            t.setObjectName("mainTitle")
            v.addWidget(t)
            body = QPlainTextEdit(tb)
            body.setReadOnly(True)
            v.addWidget(body, 1)
            self._instances[key] = placeholder
            self.stack.addWidget(placeholder)
            return placeholder

    def select_tool(self, key):
        if key not in self._keys:
            return
        w = self._instances.get(key) or self._build_tool(key)
        self.stack.setCurrentWidget(w)
        self._current_key = key
        self.tabs.select(key)
        self.status.setText(self._spec(key).description)
        self.status.setToolTip(self._spec(key).description)

    def _on_handoff(self, payload):
        target = getattr(payload, "target_tool", "")
        self.select_tool(target)
        w = self._instances.get(target)
        if w is not None and hasattr(w, "receive_handoff"):
            try:
                w.receive_handoff(payload)
            except Exception:
                self.ctx.log_line(traceback.format_exc(), "error")

    def show_help(self):
        w = self._instances.get(self._current_key)
        sections = {
            "Global": [
                (f"Ctrl+1 .. Ctrl+{len(TOOLS)}", "Jump to tool by position"),
                *GLOBAL_SHORTCUTS,
            ]
        }
        if w is not None and hasattr(w, "shortcuts_help"):
            try:
                sections.update(w.shortcuts_help() or {})
            except Exception:
                self.ctx.log_line(traceback.format_exc(), "warning")
        dlg = QDialog(self)
        dlg.setWindowTitle("Keyboard Shortcuts")
        dlg.resize(620, 520)
        area = QScrollArea()
        area.setWidgetResizable(True)
        content = QWidget()
        v = QVBoxLayout(content)
        area.setWidget(content)
        QVBoxLayout(dlg).addWidget(area)
        for name, items in sections.items():
            title = QLabel(name)
            title.setObjectName("brand")
            v.addWidget(title)
            for key, action in items:
                row = QHBoxLayout()
                k = QLabel(key)
                k.setFixedWidth(190)
                a = QLabel(action)
                row.addWidget(k)
                row.addWidget(a, 1)
                v.addLayout(row)
        dlg.exec_()

    def closeEvent(self, event):
        for w in list(self._instances.values()):
            if hasattr(w, "cleanup"):
                try:
                    w.cleanup()
                except Exception:
                    self.ctx.log_line(traceback.format_exc(), "warning")
        return super().closeEvent(event)
