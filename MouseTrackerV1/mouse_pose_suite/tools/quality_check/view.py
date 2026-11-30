from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PyQt5.QtCore import QSettings, Qt
from PyQt5.QtGui import QImage, QKeySequence
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QListWidget, QMessageBox, QPushButton,
    QShortcut, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from ...common.cheatsheet import QUALITY_CHECK_SHORTCUTS
from ..label_editor.mujan_io import get_point, mouse_keys, record_filename, record_labels, set_point
from ..label_editor.project import LabelProject
from .canvas import QualityCanvas
from .convert import ExportSample, export_yolo_pose
from .outlier import OutlierSettings, detect_outlier_indices


class QualityCheckView(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent); self.ctx=ctx; self.project:Optional[LabelProject]=None; self.refs:List[Tuple[int,int]]=[]; self.index=0; self.outliers=set(); self.settings=QSettings("MousePoseSuite","QualityCheck"); self._ratio_guard=False; self._shortcuts=[]; self.selected_kpt=0
        self._build_ui(); self._setup_shortcuts()

    def _build_ui(self):
        root=QVBoxLayout(self); root.setContentsMargins(8,8,8,8)
        top=QHBoxLayout(); bopen=QPushButton("Open Project"); bopen.clicked.connect(self.open_project); bsave=QPushButton("Save JSON"); bsave.clicked.connect(self.save_all); bsend=QPushButton("Send to Dataset Merge →"); bsend.clicked.connect(self.send_merge); self.project_label=QLabel("Project: not loaded"); top.addWidget(bopen);top.addWidget(bsave);top.addWidget(bsend);top.addWidget(self.project_label,1);root.addLayout(top)
        split=QSplitter(Qt.Horizontal)
        left=QWidget();lv=QVBoxLayout(left);lv.setContentsMargins(0,0,0,0);lv.addWidget(QLabel("Frames"));self.list=QListWidget();self.list.currentRowChanged.connect(self._list_changed);lv.addWidget(self.list,1); split.addWidget(left)
        center=QWidget();cv=QVBoxLayout(center);cv.setContentsMargins(0,0,0,0);self.canvas=QualityCanvas();self.canvas.imageClicked.connect(self._edit_click);cv.addWidget(self.canvas,1);nav=QHBoxLayout();bp=QPushButton("← Previous");bn=QPushButton("Next →");bp.clicked.connect(lambda:self.step(-1));bn.clicked.connect(lambda:self.step(1));self.status=QLabel("Ready");nav.addWidget(bp);nav.addWidget(bn);nav.addWidget(self.status,1);cv.addLayout(nav);split.addWidget(center)
        right=QWidget();rv=QVBoxLayout(right);rv.setContentsMargins(0,0,0,0)
        view=QGroupBox("View / Review");vg=QGridLayout(view);self.chk_review=QCheckBox("Reviewed");self.chk_review.toggled.connect(self._review_changed);self.chk_bbox=QCheckBox("Show Bounding Box");self.chk_bbox.setChecked(True);self.chk_skel=QCheckBox("Show Skeleton");self.chk_skel.setChecked(True);self.chk_hud=QCheckBox("Show HUD");self.chk_hud.setChecked(True);self.chk_labels=QCheckBox("Show Labels");self.chk_labels.setChecked(True);self.chk_edit=QCheckBox("Edit Mode");
        for w in [self.chk_bbox,self.chk_skel,self.chk_hud,self.chk_labels,self.chk_edit]:w.toggled.connect(self._view_changed)
        vg.addWidget(self.chk_review,0,0,1,2);vg.addWidget(self.chk_bbox,1,0);vg.addWidget(self.chk_skel,1,1);vg.addWidget(self.chk_hud,2,0);vg.addWidget(self.chk_labels,2,1);vg.addWidget(self.chk_edit,3,0,1,2);self.kpt_combo=QComboBox();self.kpt_combo.currentIndexChanged.connect(lambda i:setattr(self,"selected_kpt",max(0,i)));vg.addWidget(QLabel("Edit Keypoint"),4,0);vg.addWidget(self.kpt_combo,4,1);rv.addWidget(view)
        out=QGroupBox("Outlier Detector");og=QGridLayout(out);self.jump=QDoubleSpinBox();self.jump.setRange(0,10000);self.jump.setValue(120);self.min_area=QDoubleSpinBox();self.min_area.setRange(0,1e9);self.min_area.setValue(25);self.max_area=QDoubleSpinBox();self.max_area.setRange(0,1e10);self.max_area.setValue(1e9);self.anom=QDoubleSpinBox();self.anom.setRange(0,10000);self.anom.setValue(180);brun=QPushButton("Run Outlier Check");brun.clicked.connect(self.run_outliers)
        for r,(lab,w) in enumerate([("Jump Distance",self.jump),("Minimum BBox Area",self.min_area),("Maximum BBox Area",self.max_area),("Frame Anomaly",self.anom)]):og.addWidget(QLabel(lab),r,0);og.addWidget(w,r,1)
        og.addWidget(brun,4,0,1,2);rv.addWidget(out)
        exp=QGroupBox("YOLO-Pose Export");eg=QGridLayout(exp);self.kpt_count=QComboBox();self.kpt_count.addItems(["7","9"]);self.padding=QDoubleSpinBox();self.padding.setRange(0,500);self.padding.setValue(8);self.skip_empty=QCheckBox("Skip Empty Frames");self.skip_empty.setChecked(True);self.train=QDoubleSpinBox();self.val=QDoubleSpinBox();self.test=QDoubleSpinBox();
        for w,v in [(self.train,.7),(self.val,.2),(self.test,.1)]:w.setRange(0,1);w.setDecimals(2);w.setSingleStep(.05);w.setValue(v)
        self.train.valueChanged.connect(lambda v:self._ratio_changed("train",v));self.val.valueChanged.connect(lambda v:self._ratio_changed("val",v));self.test.valueChanged.connect(lambda v:self._ratio_changed("test",v));self.padding.valueChanged.connect(lambda _:self._view_changed());self.export_dir=QLabel("Output: not selected");bout=QPushButton("Choose Output");bout.clicked.connect(self.choose_export);bexp=QPushButton("Export YOLO-Pose");bexp.setObjectName("primary");bexp.clicked.connect(self.export_yolo)
        eg.addWidget(QLabel("Keypoints"),0,0);eg.addWidget(self.kpt_count,0,1);eg.addWidget(QLabel("BBox Padding"),1,0);eg.addWidget(self.padding,1,1);eg.addWidget(self.skip_empty,2,0,1,2);eg.addWidget(QLabel("Train"),3,0);eg.addWidget(self.train,3,1);eg.addWidget(QLabel("Validation"),4,0);eg.addWidget(self.val,4,1);eg.addWidget(QLabel("Test"),5,0);eg.addWidget(self.test,5,1);eg.addWidget(self.export_dir,6,0,1,2);eg.addWidget(bout,7,0);eg.addWidget(bexp,7,1);rv.addWidget(exp);rv.addStretch(1);split.addWidget(right);split.setSizes([280,880,350]);root.addWidget(split,1)

    def open_project(self,path=None):
        if not path:path=QFileDialog.getExistingDirectory(self,"Open Mouse Pose Project",self.ctx.recent.get("quality_project","") or "")
        if not path:return
        try:
            p=LabelProject(path)
            if not p.items:raise RuntimeError("No project items found.")
            self.project=p;self.ctx.recent.remember_path("quality_project",path);self.project_label.setText(f"Project: {path}");self._rebuild_refs();self.ctx.log_line(f"Quality Check opened {path}","ok")
        except Exception as e:QMessageBox.critical(self,"Open Project",str(e));self.ctx.log_line(str(e),"error")
    def _rebuild_refs(self):
        self.refs=[]
        if self.project:
            for ii,item in enumerate(self.project.items):
                for ri,_ in enumerate(item.records):self.refs.append((ii,ri))
        self.list.blockSignals(True);self.list.clear()
        for i,(ii,ri) in enumerate(self.refs):
            rec=self.project.items[ii].records[ri];flag="✓ " if self._is_reviewed(ii,ri) else "";out="⚠ " if i in self.outliers else "";self.list.addItem(f"{out}{flag}{self.project.items[ii].item_id} / {record_filename(rec) or ri}")
        self.list.blockSignals(False);self.index=min(self.index,max(0,len(self.refs)-1));self.list.setCurrentRow(self.index if self.refs else -1);self._load()
    def _list_changed(self,row):
        if 0<=row<len(self.refs):self.index=row;self._load()
    def current(self):
        if not self.project or not (0<=self.index<len(self.refs)):return None,None,None,None
        ii,ri=self.refs[self.index];item=self.project.items[ii];return ii,ri,item,item.records[ri]
    def _review_key(self,ii,ri):
        _,_,item,rec=self.current() if (ii,ri)==self.refs[self.index] else (None,None,self.project.items[ii],self.project.items[ii].records[ri]);return "reviewed/"+str(item.image_path(rec,ri).resolve())
    def _is_reviewed(self,ii,ri):
        record = self.project.items[ii].records[ri]
        return bool(record["reviewed"]) if "reviewed" in record else str(self.settings.value(self._review_key(ii,ri),"0")) in ("1","true","True")
    def _load(self):
        ii,ri,item,rec=self.current()
        if rec is None:return
        img=QImage(str(item.image_path(rec,ri)));self.canvas.set_data(img,rec);self.chk_review.blockSignals(True);self.chk_review.setChecked(self._is_reviewed(ii,ri));self.chk_review.blockSignals(False);self.kpt_combo.blockSignals(True);self.kpt_combo.clear();self.kpt_combo.addItems(record_labels(rec));self.kpt_combo.setCurrentIndex(min(self.selected_kpt,max(0,self.kpt_combo.count()-1)));self.kpt_combo.blockSignals(False);self._view_changed();self.status.setText(f"{self.index+1}/{len(self.refs)} · {item.item_id} · {'OUTLIER' if self.index in self.outliers else 'OK'}")
    def step(self,d):
        if not self.refs:return
        self.list.setCurrentRow(max(0,min(len(self.refs)-1,self.index+int(d))))
    def goto(self):
        if not self.refs:return
        v,ok=QInputDialog.getInt(self,"Go to","Frame number (1-based):",self.index+1,1,len(self.refs));
        if ok:self.list.setCurrentRow(v-1)
    def _review_changed(self,on):
        ii,ri,_,rec=self.current()
        if ii is None:return
        rec["reviewed"] = bool(on)
        self.settings.setValue(self._review_key(ii,ri),"1" if on else "0");self._rebuild_refs()
    def _view_changed(self):
        self.canvas.show_bbox=self.chk_bbox.isChecked();self.canvas.show_skeleton=self.chk_skel.isChecked();self.canvas.show_hud=self.chk_hud.isChecked();self.canvas.show_labels=self.chk_labels.isChecked();self.canvas.edit_mode=self.chk_edit.isChecked();self.canvas.bbox_padding=self.padding.value();self.canvas.update()
    def _edit_click(self,x,y):
        _,_,_,rec=self.current()
        if rec is None:return
        keys=mouse_keys(rec)
        if not keys:return
        set_point(rec,keys[0],self.selected_kpt,(x,y));rec["reviewed"] = False;self._load();self.ctx.log_line("Quality Check keypoint edited.")
    def delete_current(self):
        ii,ri,item,rec=self.current()
        if rec is None:return
        if QMessageBox.question(self,"Delete Record","Delete this JSON record? The image/video file will not be removed.")!=QMessageBox.Yes:return
        item.records.pop(ri);self.outliers=set();self._rebuild_refs()
    def save_all(self):
        if not self.project:return
        try:self.project.save_all();self.ctx.log_line("Quality Check JSON saved.","ok")
        except Exception as e:QMessageBox.critical(self,"Save",str(e));self.ctx.log_line(str(e),"error")
    def run_outliers(self):
        self.outliers=set()
        if not self.project:return
        offset=0;cfg=OutlierSettings(self.jump.value(),self.min_area.value(),self.max_area.value(),self.anom.value())
        for item in self.project.items:
            for j in detect_outlier_indices(item.records,cfg):self.outliers.add(offset+j)
            offset+=len(item.records)
        self.ctx.log_line(f"Outlier detector found {len(self.outliers)} frame(s).","warning" if self.outliers else "ok");self._rebuild_refs()
    def _ratio_changed(self,which,value):
        if self._ratio_guard:return
        self._ratio_guard=True
        try:
            t,v,e=self.train.value(),self.val.value(),self.test.value()
            if which=="train":
                v=max(0.0,1.0-t-e)
                if t+e>1.0:e=max(0.0,1.0-t);self.test.setValue(e);v=0.0
                self.val.setValue(v)
            elif which=="val":
                t=max(0.0,1.0-v-e)
                if v+e>1.0:e=max(0.0,1.0-v);self.test.setValue(e);t=0.0
                self.train.setValue(t)
            else:
                rem=max(0.0,1.0-e);base=t+v
                if base<=1e-9:self.train.setValue(rem);self.val.setValue(0.0)
                else:self.train.setValue(rem*t/base);self.val.setValue(rem*v/base)
        finally:self._ratio_guard=False
    def choose_export(self):
        p=QFileDialog.getExistingDirectory(self,"Choose YOLO-Pose Output");
        if p:self.export_dir.setText("Output: "+p);self.export_dir.setProperty("path",p)
    def export_yolo(self):
        if not self.project:return
        out=self.export_dir.property("path") or ""
        if not out:QMessageBox.warning(self,"Export","Choose an output directory.");return
        samples=[]
        for item in self.project.items:
            for ri,rec in enumerate(item.records):samples.append(ExportSample(item.image_path(rec,ri),rec))
        try:
            res=export_yolo_pose(samples,out,self.train.value(),self.val.value(),self.test.value(),int(self.kpt_count.currentText()),self.padding.value(),self.skip_empty.isChecked());self.ctx.log_line(f"YOLO-Pose export complete: {res}","ok");QMessageBox.information(self,"Export",f"Exported {res['total']} samples to\n{res['output']}")
        except Exception as e:QMessageBox.critical(self,"Export",str(e));self.ctx.log_line(str(e),"error")
    def send_merge(self):
        if self.project:self.save_all();self.ctx.handoff.send("dataset_merge",{"project_dir":str(self.project.root),"dataset_ready":str(self.project.root)})
    def receive_handoff(self,payload):
        data=getattr(payload,"data",{}) or {};p=data.get("corrected_project") or data.get("project_dir");
        if p and Path(p).exists():self.open_project(str(p))
    def _setup_shortcuts(self):
        def add(seq,fn):s=QShortcut(QKeySequence(seq),self);s.activated.connect(fn);self._shortcuts.append(s)
        for seq,fn in [("A",lambda:self.step(-1)),("D",lambda:self.step(1)),("Left",lambda:self.step(-1)),("Right",lambda:self.step(1)),("PageUp",lambda:self.step(-1)),("PageDown",lambda:self.step(1)),("Home",lambda:self.list.setCurrentRow(0)),("End",lambda:self.list.setCurrentRow(len(self.refs)-1)),("Space",lambda:self.chk_review.toggle()),("Delete",self.delete_current),("Ctrl+S",self.save_all),("B",lambda:self.chk_bbox.toggle()),("S",lambda:self.chk_skel.toggle()),("H",lambda:self.chk_hud.toggle()),("L",lambda:self.chk_labels.toggle()),("E",lambda:self.chk_edit.toggle()),("G",self.goto)]:add(seq,fn)
    def shortcuts_help(self):return QUALITY_CHECK_SHORTCUTS
    def cleanup(self):pass
