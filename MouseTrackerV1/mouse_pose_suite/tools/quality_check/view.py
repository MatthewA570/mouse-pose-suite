from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PyQt5.QtCore import QSettings, Qt
from PyQt5.QtGui import QImage, QKeySequence
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidgetItem,
    QMessageBox,
    QShortcut,
    QWidget,
)

from ...common.fields import Dropdown, Switch
from ...common.cheatsheet import QUALITY_CHECK_SHORTCUTS
from ...common.icons import icon
from ...common.styles import ACCENT
from ..label_editor.mujan_io import mouse_keys, record_filename, record_labels, set_point
from ..label_editor.project import LabelProject
from ..label_editor.workspace import AnnotationWorkspace, action, caption, row, section
from .canvas import QualityCanvas
from .convert import ExportSample, export_yolo_pose
from .outlier import OutlierSettings, detect_outlier_indices


class QualityCheckView(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent); self.ctx=ctx; self.project:Optional[LabelProject]=None; self.refs:List[Tuple[int,int]]=[]; self.index=0; self.outliers=set(); self.settings=QSettings("MousePoseSuite","QualityCheck"); self._ratio_guard=False; self._shortcuts=[]; self.selected_kpt=0
        self._build_ui(); self._setup_shortcuts()

    def _build_ui(self):
        self.canvas = QualityCanvas()
        self.canvas.imageClicked.connect(self._edit_click)
        work = AnnotationWorkspace(
            self,
            "Quality Check",
            "Frames",
            self.canvas,
            action("Save JSON", self.save_all, "primary"),
            action("Send to Dataset Merge", self.send_merge, symbol="merge"),
        )
        self.project_label = work.path
        self.list = work.items
        self.outlier_icon = icon("points", ACCENT)
        self.reviewed_icon = icon("quality")
        self.list.currentRowChanged.connect(self._list_changed)
        self.status = caption("Ready")
        work.navigation.addWidget(action("Previous", lambda: self.step(-1), "compact", "prev"))
        work.navigation.addWidget(action("Next", lambda: self.step(1), "compact", "next"))
        work.navigation.addWidget(self.status, 1)
        self.chk_review = Switch("Reviewed")
        self.chk_review.toggled.connect(self._review_changed)
        self.chk_edit = Switch("Edit mode")
        self.chk_edit.toggled.connect(self._view_changed)
        self.kpt_combo = Dropdown()
        self.kpt_combo.setAccessibleName("Edit keypoint")
        self.kpt_combo.currentIndexChanged.connect(
            lambda i: setattr(self, "selected_kpt", max(0, i))
        )
        self.chk_bbox = Switch("Bounding box")
        self.chk_skel = Switch("Skeleton")
        self.chk_hud = Switch("Mode indicator")
        self.chk_labels = Switch("Keypoint labels")
        overlays = (self.chk_bbox, self.chk_skel, self.chk_hud, self.chk_labels)
        for toggle in overlays:
            toggle.setChecked(True)
            toggle.toggled.connect(self._view_changed)
        work.add_page(
            "Review",
            section(
                "Frame", self.chk_review, self.chk_edit, row(QLabel("Keypoint"), self.kpt_combo)
            ),
            section("Display", *overlays),
        )

        def number(name, maximum, value, step=1.0):
            field = QDoubleSpinBox()
            field.setAccessibleName(name)
            field.setRange(0, maximum)
            field.setSingleStep(step)
            field.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if maximum > 10000:
                field.setStyleSheet("min-width:196px")
            field.setValue(value)
            return field

        self.jump = number("Jump distance", 10000, 120)
        self.min_area = number("Minimum box area", 1e9, 25)
        self.max_area = number("Maximum box area", 1e10, 1e9)
        self.anom = number("Frame anomaly", 10000, 180)
        work.add_page(
            "Outliers",
            section(
                "Distance thresholds (px)",
                row(QLabel("Jump"), self.jump),
                row(QLabel("Anomaly"), self.anom),
            ),
            section(
                "Box area (px²)",
                row(QLabel("Minimum"), self.min_area),
                row(QLabel("Maximum"), self.max_area),
                action("Run Outlier Check", self.run_outliers, "primary"),
            ),
        )

        self.kpt_count = Dropdown()
        self.kpt_count.addItems(["7", "9"])
        self.padding = number("Box padding", 500, 8)
        self.padding.valueChanged.connect(lambda _: self._view_changed())
        self.skip_empty = Switch("Skip empty frames")
        self.skip_empty.setChecked(True)
        self.train = number("Train", 1, 0.7, 0.05)
        self.val = number("Validation", 1, 0.2, 0.05)
        self.test = number("Test", 1, 0.1, 0.05)
        self.train.valueChanged.connect(lambda v: self._ratio_changed("train", v))
        self.val.valueChanged.connect(lambda v: self._ratio_changed("val", v))
        self.test.valueChanged.connect(lambda v: self._ratio_changed("test", v))
        self.export_dir = QLineEdit()
        self.export_dir.setReadOnly(True)
        self.export_dir.setPlaceholderText("Output folder")
        self.export_dir.setProperty("joined", "left")
        browse = action("Choose Output", self.choose_export)
        browse.setProperty("joined", "right")
        output = row(self.export_dir, browse)
        output.setSpacing(0)
        work.add_page(
            "Export",
            section(
                "YOLO pose",
                row(QLabel("Keypoints"), self.kpt_count),
                row(QLabel("Box padding (px)"), self.padding),
                self.skip_empty,
            ),
            section(
                "Dataset split",
                row(QLabel("Train"), self.train),
                row(QLabel("Validation"), self.val),
                row(QLabel("Test"), self.test),
            ),
            section("Destination", output, action("Export YOLO-Pose", self.export_yolo, "primary")),
        )

    def open_project(self,path=None):
        if not path:path=QFileDialog.getExistingDirectory(self,"Open Mouse Pose Project",self.ctx.recent.get("quality_project","") or "")
        if not path:return
        try:
            p=LabelProject(path)
            if not p.items:raise RuntimeError("No project items found.")
            self.project = p
            self.ctx.recent.remember_path("quality_project", path)
            self.project_label.setText(Path(path).name)
            self.project_label.setToolTip(str(path))
            self._rebuild_refs()
            self.ctx.log_line(f"Quality Check opened {path}", "ok")
        except Exception as e:
            QMessageBox.critical(self, "Open Project", str(e))
            self.ctx.log_line(str(e), "error")
    def _rebuild_refs(self):
        self.refs=[]
        if self.project:
            for ii,item in enumerate(self.project.items):
                for ri,_ in enumerate(item.records):self.refs.append((ii,ri))
        self.list.blockSignals(True);self.list.clear()
        if self.project is None:
            self.list.blockSignals(False)
            return
        for i,(ii,ri) in enumerate(self.refs):
            item = self.project.items[ii]
            name = f"{item.item_id} / {record_filename(item.records[ri]) or ri}"
            entry = QListWidgetItem(name, self.list)
            flags = []
            if i in self.outliers:
                entry.setIcon(self.outlier_icon)
                flags.append("Outlier")
            if self._is_reviewed(ii, ri):
                if not flags:
                    entry.setIcon(self.reviewed_icon)
                flags.append("Reviewed")
            entry.setToolTip("\n".join([name, *flags]))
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
        if rec is None or item is None or ri is None:
            return
        img = QImage(str(item.image_path(rec, ri)))
        self.canvas.set_data(img, rec)
        self.chk_review.blockSignals(True)
        self.chk_review.setChecked(self._is_reviewed(ii, ri))
        self.chk_review.blockSignals(False)
        self.kpt_combo.blockSignals(True)
        self.kpt_combo.clear()
        self.kpt_combo.addItems(record_labels(rec))
        self.kpt_combo.setCurrentIndex(min(self.selected_kpt, max(0, self.kpt_combo.count() - 1)))
        self.kpt_combo.blockSignals(False)
        self._view_changed()
        state = "Outlier" if self.index in self.outliers else "OK"
        self.status.setText(f"{self.index + 1} / {len(self.refs)} · {state}")
        self.status.setToolTip(item.item_id)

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
    def save_all(self) -> bool:
        if not self.project:
            return False
        try:
            self.project.save_all()
        except Exception as exc:
            QMessageBox.critical(self, "Save", str(exc))
            self.ctx.log_line(str(exc), "error")
            return False
        self.ctx.log_line("Quality Check JSON saved.", "ok")
        return True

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
        if p:
            self.export_dir.setText(p)
            self.export_dir.setToolTip(p)
    def export_yolo(self):
        if not self.project:return
        out = self.export_dir.text()
        if not out:QMessageBox.warning(self,"Export","Choose an output directory.");return
        samples=[]
        for item in self.project.items:
            for ri,rec in enumerate(item.records):samples.append(ExportSample(item.image_path(rec,ri),rec))
        try:
            res=export_yolo_pose(samples,out,self.train.value(),self.val.value(),self.test.value(),int(self.kpt_count.currentText()),self.padding.value(),self.skip_empty.isChecked());self.ctx.log_line(f"YOLO-Pose export complete: {res}","ok");QMessageBox.information(self,"Export",f"Exported {res['total']} samples to\n{res['output']}")
        except Exception as e:QMessageBox.critical(self,"Export",str(e));self.ctx.log_line(str(e),"error")
    def send_merge(self):
        if self.project and self.save_all():
            root = str(self.project.root)
            self.ctx.handoff.send("dataset_merge", {"project_dir": root, "dataset_ready": root})

    def receive_handoff(self,payload):
        data=getattr(payload,"data",{}) or {};p=data.get("corrected_project") or data.get("project_dir");
        if p and Path(p).exists():self.open_project(str(p))
    def _setup_shortcuts(self):
        def add(seq,fn):s=QShortcut(QKeySequence(seq),self);s.activated.connect(fn);self._shortcuts.append(s)
        for seq,fn in [("A",lambda:self.step(-1)),("D",lambda:self.step(1)),("Left",lambda:self.step(-1)),("Right",lambda:self.step(1)),("PageUp",lambda:self.step(-1)),("PageDown",lambda:self.step(1)),("Home",lambda:self.list.setCurrentRow(0)),("End",lambda:self.list.setCurrentRow(len(self.refs)-1)),("Space",lambda:self.chk_review.toggle()),("Delete",self.delete_current),("Ctrl+S",self.save_all),("B",lambda:self.chk_bbox.toggle()),("S",lambda:self.chk_skel.toggle()),("H",lambda:self.chk_hud.toggle()),("L",lambda:self.chk_labels.toggle()),("E",lambda:self.chk_edit.toggle()),("G",self.goto)]:add(seq,fn)
    def shortcuts_help(self):return QUALITY_CHECK_SHORTCUTS
    def cleanup(self):pass
