from __future__ import annotations
import importlib, traceback
from dataclasses import dataclass
from typing import Dict, List
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QShortcut, QStackedWidget, QVBoxLayout, QWidget,
)
from .common.cheatsheet import GLOBAL_SHORTCUTS
from .common.log_dock import LogDock
from .common.top_tabs import TopTabs

@dataclass(frozen=True)
class ToolSpec:
    key: str; title: str; icon: str; description: str; section: str; module: str; class_name: str

TOOLS: List[ToolSpec] = [
    ToolSpec("tracker", "Tracker", "🎯", "Live mouse pose tracking, ROI, Zones and export", "MAIN", ".tools.tracker.view", "TrackerView"),
    ToolSpec("batch_predict", "Batch Predict", "📦", "Batch predict once and export JSON / CSV / annotated video", "MAIN", ".tools.batch_predict.view", "BatchPredictView"),
    ToolSpec("zone_csv", "Edit Analysis Zones", "▦", "Open previously analyzed CSV + raw ROI video and edit zones without rerunning tracking", "MAIN", ".tools.zone_csv.view", "ZoneCsvView"),
    ToolSpec("label_editor", "Label Editor", "✏️", "Edit MUJAN pose annotations", "MAIN", ".tools.label_editor.view", "LabelEditorView"),
    ToolSpec("quality_check", "Quality Check", "🔍", "Review annotations and export YOLO-Pose data", "MAIN", ".tools.quality_check.view", "QualityCheckView"),
    ToolSpec("dataset_merge", "Dataset Merge", "🧩", "Flatten project items into a merged dataset", "PIPELINE", ".tools.dataset_merge.view", "DatasetMergeView"),
]

class MainWindow(QMainWindow):
    def __init__(self, ctx):
        super().__init__(); self.ctx=ctx; self.setWindowTitle("Mouse Pose Suite"); self.resize(1540, 960)
        self._instances: Dict[str,QWidget] = {}; self._keys=[t.key for t in TOOLS]; self._current_key=self._keys[0]
        root=QWidget(); self.setCentralWidget(root); lay=QVBoxLayout(root); lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        self.tabs=TopTabs(TOOLS); self.tabs.toolSelected.connect(self.select_tool); self.tabs.helpRequested.connect(self.show_help); lay.addWidget(self.tabs)
        self.stack=QStackedWidget(); lay.addWidget(self.stack,1)
        self.log_dock=LogDock(); self.log_dock.bind_to(ctx.log); lay.addWidget(self.log_dock)
        self.status=QLabel("Ready"); self.statusBar().addPermanentWidget(self.status,1)
        ctx.log.line.connect(self._on_log); ctx.handoff.requested.connect(self._on_handoff)
        self._setup_shortcuts(); self.select_tool(self._current_key)
    def _setup_shortcuts(self):
        self._shortcuts=[]
        for i,key in enumerate(self._keys,1):
            sc=QShortcut(QKeySequence(f"Ctrl+{i}"),self); sc.activated.connect(lambda k=key:self.select_tool(k)); self._shortcuts.append(sc)
        for seq,fn in [("Ctrl+Tab",lambda:self._cycle(1)),("Ctrl+Shift+Tab",lambda:self._cycle(-1)),("F1",self.show_help),("Ctrl+L",self._open_logs),("Ctrl+`",self.log_dock.toggle_expanded),("Ctrl+Q",self.close)]:
            sc=QShortcut(QKeySequence(seq),self); sc.activated.connect(fn); self._shortcuts.append(sc)
    def _open_logs(self): self.log_dock.set_expanded(True); self.log_dock.body.setFocus()
    def _cycle(self,d):
        i=self._keys.index(self._current_key) if self._current_key in self._keys else 0; self.select_tool(self._keys[(i+d)%len(self._keys)])
    def _spec(self,key): return next(t for t in TOOLS if t.key==key)
    def _build_tool(self,key):
        spec=self._spec(key)
        try:
            mod=importlib.import_module(spec.module, package=__package__); cls=getattr(mod,spec.class_name); w=cls(self.ctx); self._instances[key]=w; self.stack.addWidget(w); return w
        except Exception:
            tb=traceback.format_exc(); self.ctx.log_line(f"Failed to load {spec.title}\n{tb}","error")
            placeholder=QWidget(); v=QVBoxLayout(placeholder); t=QLabel(f"{spec.title} could not be loaded."); t.setObjectName("mainTitle"); v.addWidget(t); body=QPlainTextEdit(tb); body.setReadOnly(True); v.addWidget(body,1); self._instances[key]=placeholder; self.stack.addWidget(placeholder); return placeholder
    def select_tool(self,key):
        if key not in self._keys:return
        w=self._instances.get(key) or self._build_tool(key); self.stack.setCurrentWidget(w); self._current_key=key; self.tabs.select(key); self.status.setText(self._spec(key).description)
    def _on_log(self,text,level): self.status.setText((str(text).splitlines() or [""])[0][:220])
    def _on_handoff(self,payload):
        target=getattr(payload,"target_tool",""); self.select_tool(target); w=self._instances.get(target)
        if w is not None and hasattr(w,"receive_handoff"):
            try: w.receive_handoff(payload)
            except Exception: self.ctx.log_line(traceback.format_exc(),"error")
    def show_help(self):
        w=self._instances.get(self._current_key); sections=dict(GLOBAL_SHORTCUTS)
        if w is not None and hasattr(w,"shortcuts_help"):
            try: sections.update(w.shortcuts_help() or {})
            except Exception: pass
        dlg=QDialog(self); dlg.setWindowTitle("Keyboard Shortcuts"); dlg.resize(620,520); v=QVBoxLayout(dlg)
        for name,items in sections.items():
            title=QLabel(name); title.setStyleSheet("font-weight:800;font-size:15px;margin-top:8px;"); v.addWidget(title)
            for key,action in items:
                row=QHBoxLayout(); k=QLabel(key); k.setFixedWidth(190); a=QLabel(action); row.addWidget(k); row.addWidget(a,1); v.addLayout(row)
        dlg.exec_()
    def closeEvent(self,event):
        for w in list(self._instances.values()):
            if hasattr(w,"cleanup"):
                try:w.cleanup()
                except Exception:pass
        return super().closeEvent(event)
