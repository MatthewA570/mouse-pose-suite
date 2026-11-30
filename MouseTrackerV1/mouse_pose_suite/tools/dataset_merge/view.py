from __future__ import annotations
from pathlib import Path
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QCheckBox,QDoubleSpinBox,QFileDialog,QGridLayout,QGroupBox,QHBoxLayout,QLabel,QLineEdit,QMessageBox,QProgressBar,QPushButton,QShortcut,QSpinBox,QVBoxLayout,QWidget
from ...common.cheatsheet import DATASET_MERGE_SHORTCUTS
from .merge import MergeConfig,merge_project

class MergeWorker(QThread):
    progress=pyqtSignal(int,int,str);finishedResult=pyqtSignal(bool,object)
    def __init__(self,cfg):super().__init__();self.cfg=cfg
    def run(self):
        try:self.finishedResult.emit(True,merge_project(self.cfg,lambda c,t,s:self.progress.emit(c,t,s)))
        except Exception as e:self.finishedResult.emit(False,str(e))

class DatasetMergeView(QWidget):
    def __init__(self,ctx,parent=None):
        super().__init__(parent);self.ctx=ctx;self.worker=None;root=QVBoxLayout(self);g=QGroupBox("Dataset Merge");grid=QGridLayout(g);self.project=QLineEdit();self.output=QLineEdit();bp=QPushButton("Browse");bo=QPushButton("Browse");bp.clicked.connect(self.pick_project);bo.clicked.connect(self.pick_output);grid.addWidget(QLabel("Project Folder"),0,0);grid.addWidget(self.project,0,1);grid.addWidget(bp,0,2);grid.addWidget(QLabel("Output Folder"),1,0);grid.addWidget(self.output,1,1);grid.addWidget(bo,1,2);self.resize=QSpinBox();self.resize.setRange(0,8192);self.resize.setValue(0);self.resize.setSpecialValueText("Keep original");self.skip=QCheckBox("Skip Empty Frames");self.allow=QCheckBox("Allow Existing Output");self.splits=QCheckBox("Write Train / Validation / Test Split Files");self.splits.setChecked(True);grid.addWidget(QLabel("Resize Long Edge"),2,0);grid.addWidget(self.resize,2,1);grid.addWidget(self.skip,3,0,1,2);grid.addWidget(self.allow,4,0,1,2);grid.addWidget(self.splits,5,0,1,2);self.train=QDoubleSpinBox();self.val=QDoubleSpinBox();self.test=QDoubleSpinBox();
        for w,v in [(self.train,.8),(self.val,.1),(self.test,.1)]:w.setRange(0,1);w.setValue(v);w.setSingleStep(.05)
        grid.addWidget(QLabel("Train Ratio"),6,0);grid.addWidget(self.train,6,1);grid.addWidget(QLabel("Validation Ratio"),7,0);grid.addWidget(self.val,7,1);grid.addWidget(QLabel("Test Ratio"),8,0);grid.addWidget(self.test,8,1);root.addWidget(g);self.status=QLabel("Ready");self.progress=QProgressBar();root.addWidget(self.status);root.addWidget(self.progress);row=QHBoxLayout();self.start=QPushButton("Start Merge");self.start.setObjectName("primary");self.start.clicked.connect(self.run_merge);row.addWidget(self.start);row.addStretch(1);root.addLayout(row);root.addStretch(1);self.sc=QShortcut(QKeySequence("Ctrl+Enter"),self);self.sc.activated.connect(self.run_merge)
    def pick_project(self):
        p=QFileDialog.getExistingDirectory(self,"Choose Project Folder",self.project.text() or "");
        if p:self.project.setText(p)
    def pick_output(self):
        p=QFileDialog.getExistingDirectory(self,"Choose Output Folder",self.output.text() or "");
        if p:self.output.setText(p)
    def run_merge(self):
        if self.worker and self.worker.isRunning():return
        p=self.project.text().strip();o=self.output.text().strip()
        if not p or not Path(p).exists() or not o:QMessageBox.warning(self,"Dataset Merge","Choose a valid project and output folder.");return
        cfg=MergeConfig(p,o,self.resize.value(),self.skip.isChecked(),self.allow.isChecked(),self.splits.isChecked(),self.train.value(),self.val.value(),self.test.value());self.worker=MergeWorker(cfg);self.worker.progress.connect(self._prog);self.worker.finishedResult.connect(self._done);self.start.setEnabled(False);self.worker.start()
    def _prog(self,c,t,s):self.progress.setMaximum(max(1,t));self.progress.setValue(c);self.status.setText(s)
    def _done(self,ok,res):self.start.setEnabled(True);self.worker=None;self.status.setText("Completed" if ok else "Failed");self.ctx.log_line(f"Dataset Merge: {res}","ok" if ok else "error");QMessageBox.information(self,"Dataset Merge",str(res)) if ok else QMessageBox.critical(self,"Dataset Merge",str(res))
    def receive_handoff(self,payload):
        data=getattr(payload,"data",{}) or {};p=data.get("dataset_ready") or data.get("project_dir");
        if p:self.project.setText(str(p)); self.output.setText(str(Path(p)/"merged_dataset")) if not self.output.text() else None
    def shortcuts_help(self):return DATASET_MERGE_SHORTCUTS
    def cleanup(self):
        if self.worker and self.worker.isRunning():self.worker.wait(1500)
