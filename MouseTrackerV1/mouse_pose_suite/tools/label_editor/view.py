from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Optional

from PyQt5.QtCore import QSize, Qt, QTimer
from PyQt5.QtGui import QImage, QKeySequence
from PyQt5.QtWidgets import (
    QFileDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QShortcut,
    QUndoStack,
    QWidget,
)

from ...common.fields import Dropdown, Switch
from ...common.cheatsheet import LABEL_EDITOR_SHORTCUTS
from ...common.icons import icon
from .canvas import PoseCanvas
from .mujan_io import (
    copy_coords,
    ensure_mouse,
    get_bbox,
    get_point,
    get_visibility,
    mouse_keys,
    next_mouse_key,
    record_labels,
    restore_coords,
    set_bbox,
    set_point,
    set_visibility,
)
from .project import LabelProject, ProjectItem
from .timeline import FrameTimeline
from .undo_cmds import CoordsSnapshotCommand
from .workspace import AnnotationWorkspace, action, caption, row, section


def _load_qimage(path: Path) -> QImage:
    img = QImage(str(path))
    return img


class LabelEditorView(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.project: Optional[LabelProject] = None
        self.item_index = -1
        self.frame_index = 0
        self.selected_mouse = ""
        self.selected_kpt = 0
        self.edit_mode = False
        self.wizard_active = False
        self.wizard_mouse = ""
        self.wizard_index = 0
        self.box_corner = None
        self.drawing_box = False
        self.original_coords: Dict[tuple, dict] = {}
        self.unsaved: Dict[Path, ProjectItem] = {}
        self.undo = QUndoStack(self)
        self.autosave = QTimer(self)
        self.autosave.setSingleShot(True)
        self.autosave.setInterval(800)
        self.autosave.timeout.connect(self.save_pending)
        self._shortcuts = []
        self._build_ui(); self._setup_shortcuts()

    def _build_ui(self):
        self.canvas = PoseCanvas()
        self.canvas.imageClicked.connect(self._canvas_click)
        work = AnnotationWorkspace(
            self,
            "Label Editor",
            "Project items",
            self.canvas,
            action("Save All", self.save_all, "primary"),
            action("Send to Quality Check", self.send_quality_check, symbol="quality"),
        )
        self.project_label = work.path
        self.item_list = work.items
        self.item_list.currentRowChanged.connect(self._item_changed)
        self.mode_label = QLabel("VIEW")
        self.mode_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.mode_label.setToolTip("Press Tab to switch between viewing and editing")
        self.info = caption("No frame loaded")
        work.center.insertLayout(0, row(self.info, self.mode_label))
        self.timeline = FrameTimeline()
        self.timeline.frameChanged.connect(self._timeline_changed)
        self.btn_prev = action("", lambda: self.step_frame(-1), "compact", "prev")
        self.btn_prev.setAccessibleName("Previous Frame")
        self.btn_prev.setToolTip("Previous frame (A)")
        self.btn_next = action("", lambda: self.step_frame(1), "compact", "next")
        self.btn_next.setAccessibleName("Next Frame")
        self.btn_next.setToolTip("Next frame (D)")
        work.navigation.addWidget(self.btn_prev)
        work.navigation.addWidget(self.timeline, 1)
        work.navigation.addWidget(self.btn_next)

        self.mouse_combo = Dropdown()
        self.mouse_combo.setAccessibleName("Mouse")
        self.mouse_combo.currentTextChanged.connect(self._mouse_changed)
        self.box_button = action("Draw body box", self._start_box, symbol="crop")
        self.box_button.setToolTip("Click two opposite corners of the mouse body box")
        mouse = section(
            "Mouse",
            self.mouse_combo,
            row(
                action("Place Mouse Wizard", self.start_wizard),
                action("Delete mouse", self.delete_mouse, "danger"),
            ),
            self.box_button,
        )
        self.kpt_list = QListWidget()
        self.kpt_list.setMinimumHeight(244)
        self.kpt_list.setIconSize(QSize(16, 16))
        self.kpt_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.kpt_list.currentRowChanged.connect(self._kpt_changed)
        self.visibility_combo = Dropdown()
        self.visibility_combo.setAccessibleName("Keypoint visibility")
        self.visibility_combo.addItems(["Unknown / unlabeled", "Occluded, locatable", "Visible"])
        self.visibility_combo.currentIndexChanged.connect(self._visibility_changed)
        work.add_page(
            "Annotate",
            mouse,
            section(
                "Keypoints",
                self.kpt_list,
                self.visibility_combo,
                action("Toggle edit mode", self.toggle_edit, "flat", "edit"),
            ),
        )
        self.observation_combo = Dropdown()
        self.observation_combo.addItems(["uncertain", "visible", "partial", "hidden", "absent"])
        self.observation_combo.currentTextChanged.connect(self._observation_changed)
        self.review_checkbox = Switch("Annotations reviewed")
        self.review_checkbox.toggled.connect(self._review_changed)
        self.ghost = Switch("Show previous pose")
        self.ghost.toggled.connect(self._ghost_toggled)
        work.add_page(
            "Frame",
            section("Mouse visibility in frame", self.observation_combo, self.review_checkbox),
            section(
                "Frame actions",
                self.ghost,
                action("Copy previous pose", self.copy_previous),
                action("Revert current frame", self.revert_current, "danger"),
            ),
        )

    # -------- data helpers --------
    def current_item(self) -> Optional[ProjectItem]:
        if self.project and 0 <= self.item_index < len(self.project.items): return self.project.items[self.item_index]
        return None
    def current_record(self) -> Optional[dict]:
        item=self.current_item()
        if item and 0 <= self.frame_index < len(item.records): return item.records[self.frame_index]
        return None

    def open_project(self, path: Optional[str]=None):
        if not path:
            path=QFileDialog.getExistingDirectory(self,"Open Mouse Pose Project", self.ctx.recent.get("label_project", "") or "")
        if not path: return
        try:
            self.save_pending()
            if self.unsaved:
                raise RuntimeError(
                    "Annotation edits could not be saved. Resolve the save error before opening another project."
                )
            project=LabelProject(path)
            if not project.items: raise RuntimeError("No items/<id>/{frames,annotations.json} were found.")
            self.project = project
            self.ctx.recent.remember_path("label_project", path)
            self.project_label.setText(Path(path).name)
            self.project_label.setToolTip(str(path))
            self.item_list.blockSignals(True)
            self.item_list.clear()
            for item in project.items:
                entry = QListWidgetItem(item.item_id, self.item_list)
                entry.setToolTip(item.item_id)
            self.item_list.blockSignals(False)
            self.item_list.setCurrentRow(0); self.ctx.log_line(f"Label Editor opened project: {path}","ok")
        except Exception as e:
            QMessageBox.critical(self,"Open Project",str(e)); self.ctx.log_line(f"Label Editor open failed: {e}","error")

    def _item_changed(self,row):
        if not self.project or not (0 <= row < len(self.project.items)): return
        self.drawing_box=False; self.box_corner=None
        self.item_index=int(row); self.frame_index=0; self.undo.clear(); self.original_coords={}
        item=self.current_item(); self.timeline.blockSignals(True); self.timeline.set_count(len(item.records)); self.timeline.set_frame(0); self.timeline.blockSignals(False); self._load_frame()
    def _timeline_changed(self,i):
        item=self.current_item()
        if not item or not (0 <= i < len(item.records)) or i==self.frame_index:return
        self.drawing_box=False; self.box_corner=None
        self.frame_index=int(i); self._load_frame()
    def step_frame(self,d):
        item=self.current_item()
        if not item:return
        self.drawing_box=False; self.box_corner=None
        self.frame_index=max(0,min(len(item.records)-1,self.frame_index+int(d))); self.timeline.set_frame(self.frame_index); self._load_frame()
    def step_item(self,d):
        if not self.project:return
        self.item_list.setCurrentRow(max(0,min(len(self.project.items)-1,self.item_index+int(d))))

    def _load_frame(self):
        rec=self.current_record(); item=self.current_item()
        if rec is None or item is None:return
        key=(self.item_index,self.frame_index)
        if key not in self.original_coords:
            self.original_coords[key] = copy_coords(rec)
        img_path=item.image_path(rec,self.frame_index); img=_load_qimage(img_path); self.canvas.set_image(img)
        keys=mouse_keys(rec); self.mouse_combo.blockSignals(True); self.mouse_combo.clear(); self.mouse_combo.addItems(keys)
        self.selected_mouse = self.selected_mouse if self.selected_mouse in keys else (keys[0] if keys else "")
        if self.selected_mouse:self.mouse_combo.setCurrentText(self.selected_mouse)
        self.mouse_combo.blockSignals(False)
        labels=record_labels(rec); self.kpt_list.blockSignals(True); self.kpt_list.clear();
        for i,name in enumerate(labels):
            pt = get_point(rec, self.selected_mouse, i) if self.selected_mouse else None
            entry = QListWidgetItem(f"{i+1}. {name}", self.kpt_list)
            entry.setToolTip(name)
            if pt:
                entry.setIcon(icon("quality"))
        self.kpt_list.blockSignals(False); self.selected_kpt=max(0,min(self.selected_kpt,max(0,len(labels)-1))); self.kpt_list.setCurrentRow(self.selected_kpt if labels else -1)
        self._refresh_canvas()
        modified = item.annotations_path in self.unsaved
        self.info.setText(("Modified · " if modified else "") + img_path.name)
        self.info.setToolTip(str(img_path))

    def _points_dict(self,rec):
        out={}; labels=record_labels(rec)
        for key in mouse_keys(rec): out[key]=[get_point(rec,key,i) for i in range(len(labels))]
        return out
    def _ghost_points(self):
        item=self.current_item()
        if not item or self.frame_index<=0:return {}
        return self._points_dict(item.records[self.frame_index-1])
    def _refresh_canvas(self):
        rec=self.current_record()
        if not rec:return
        self.canvas.boxes = {mk: get_bbox(rec, mk) for mk in mouse_keys(rec)}
        self.canvas.set_annotation(self._points_dict(rec),self.selected_mouse,self.selected_kpt,self._ghost_points())
        self.visibility_combo.blockSignals(True)
        self.visibility_combo.setEnabled(bool(self.selected_mouse))
        self.visibility_combo.setCurrentIndex(get_visibility(rec, self.selected_mouse, self.selected_kpt) if self.selected_mouse else 0)
        self.visibility_combo.blockSignals(False)
        self.observation_combo.blockSignals(True)
        self.observation_combo.setCurrentText(rec.get("observation", "uncertain"))
        self.observation_combo.blockSignals(False)
        self.review_checkbox.blockSignals(True); self.review_checkbox.setChecked(bool(rec.get("reviewed"))); self.review_checkbox.blockSignals(False)
    def _mouse_changed(self,text): self.drawing_box=False; self.box_corner=None; self.selected_mouse=str(text); self._load_frame()
    def _kpt_changed(self,row):
        if row>=0:self.selected_kpt=int(row); self._refresh_canvas()
    def _ghost_toggled(self,on): self.canvas.ghost_enabled=bool(on); self._refresh_canvas()

    # -------- editing --------
    def _apply_edit(self,mutator,text="Edit annotation"):
        rec=self.current_record()
        if rec is None:return
        before=copy_coords(rec); mutator(rec); after=copy_coords(rec); restore_coords(rec,before)
        self.undo.push(CoordsSnapshotCommand(rec,before,after,self._after_edit,text))
    def _after_edit(self):
        self.current_record()["reviewed"] = False
        self._mark_unsaved()
        self._load_frame()

    def _mark_unsaved(self):
        item = self.current_item()
        if item is not None:
            self.unsaved[item.annotations_path] = item
            self.autosave.start()

    def _review_changed(self, value):
        rec = self.current_record()
        if rec is not None:
            rec["reviewed"] = bool(value)
            self._mark_unsaved()

    def _observation_changed(self, value):
        rec = self.current_record()
        if rec is not None:
            rec["observation"] = value; self._after_edit()
    def _visibility_changed(self, value):
        if not self.selected_mouse:return
        try:
            self._apply_edit(lambda r: set_visibility(r, self.selected_mouse, self.selected_kpt, value), "Change visibility")
        except ValueError as error:
            self.ctx.log_line(str(error), "error"); self._refresh_canvas()
    def _start_box(self):
        if self.current_record() is None:return
        if not self.selected_mouse:
            mouse = next_mouse_key(self.current_record())
            self._apply_edit(lambda r: ensure_mouse(r, mouse, len(record_labels(r))), "Add mouse")
            self.selected_mouse = mouse
        self.wizard_active=False; self.drawing_box=True; self.box_corner=None
        self.ctx.log_line("Click two opposite corners of the mouse body box. Escape cancels.")
    def _canvas_click(self,button,x,y):
        if self.drawing_box:
            if button != int(Qt.LeftButton):return
            if self.box_corner is None:
                self.box_corner=(x,y); return
            ax, ay = self.box_corner
            box = (min(ax,x), min(ay,y), max(ax,x), max(ay,y))
            try:
                self._apply_edit(lambda r: set_bbox(r, self.selected_mouse, box), "Draw body box")
            except ValueError as error:
                self.ctx.log_line(str(error), "error")
            self.drawing_box=False; self.box_corner=None
            return
        if not self.edit_mode and not self.wizard_active:return
        rec=self.current_record()
        if rec is None:return
        if self.wizard_active:
            idx=self.wizard_index; mouse=self.wizard_mouse
            self._apply_edit(lambda r:set_point(r,mouse,idx,(x,y)),f"Place {mouse} keypoint {idx+1}"); self.wizard_index+=1
            if self.wizard_index>=len(record_labels(rec)): self.finish_wizard()
            else: self.selected_mouse=mouse; self.selected_kpt=self.wizard_index; self._load_frame()
            return
        if not self.selected_mouse or self.selected_kpt<0:return
        point=None if button==int(Qt.RightButton) else (x,y)
        self._apply_edit(lambda r:set_point(r,self.selected_mouse,self.selected_kpt,point),"Move / delete keypoint")
    def toggle_edit(self): self.edit_mode=not self.edit_mode; self.mode_label.setText("EDIT" if self.edit_mode else "VIEW"); self.ctx.log_line(f"Label Editor mode: {self.mode_label.text()}")
    def start_wizard(self):
        rec=self.current_record()
        if rec is None:return
        mouse=next_mouse_key(rec); n=len(record_labels(rec)); self._apply_edit(lambda r:ensure_mouse(r,mouse,n),"Add mouse")
        self.wizard_active=True; self.wizard_mouse=mouse; self.wizard_index=0; self.selected_mouse=mouse; self.selected_kpt=0; self.edit_mode=True; self.mode_label.setText("EDIT · PLACE MOUSE"); self._load_frame()
    def finish_wizard(self): self.wizard_active=False; self.mode_label.setText("EDIT"); self.ctx.log_line("Place Mouse Wizard finished.","ok")
    def cancel_wizard(self): self.wizard_active=False; self.drawing_box=False; self.box_corner=None; self.mode_label.setText("EDIT" if self.edit_mode else "VIEW"); self._load_frame()
    def wizard_skip(self):
        if not self.wizard_active:return
        self.wizard_index+=1
        if self.wizard_index>=len(record_labels(self.current_record())):self.finish_wizard()
        else:self.selected_kpt=self.wizard_index; self._load_frame()
    def wizard_back(self):
        if self.wizard_active and self.wizard_index>0:self.wizard_index-=1; self.selected_kpt=self.wizard_index; self.undo.undo(); self._load_frame()
    def delete_mouse(self):
        if not self.selected_mouse:return
        key=self.selected_mouse
        def mut(r):
            coords=r.get("coords") or {}; coords.pop(key,None); r["coords"]=coords
        self._apply_edit(mut,"Delete mouse")
    def copy_previous(self):
        item=self.current_item(); rec=self.current_record()
        if not item or not rec or self.frame_index<=0:return
        prev=copy_coords(item.records[self.frame_index-1]); self._apply_edit(lambda r:restore_coords(r,prev),"Copy previous frame")
    def revert_current(self):
        rec=self.current_record(); key=(self.item_index,self.frame_index)
        if rec is None or key not in self.original_coords:return
        orig=copy.deepcopy(self.original_coords[key]); self._apply_edit(lambda r:restore_coords(r,orig),"Revert frame")

    # -------- save/handoff --------
    def save_current(self):
        item = self.current_item()
        if item is not None:
            self._save_items([item])

    def save_pending(self):
        self.autosave.stop()
        self._save_items(list(self.unsaved.values()))

    def _save_items(self, items):
        for item in items:
            try:
                item.save()
            except Exception as e:
                self.ctx.log_line(str(e), "error")
                continue
            self.unsaved.pop(item.annotations_path, None)
            self.ctx.log_line(f"Saved {item.annotations_path}", "ok")

    def save_all(self) -> bool:
        if not self.project:
            return False
        try:
            self.project.save_all()
        except Exception as exc:
            QMessageBox.critical(self, "Save All", str(exc))
            self.ctx.log_line(str(exc), "error")
            return False
        self.autosave.stop()
        self.unsaved.clear()
        self.ctx.log_line("Label Editor: all annotations saved.", "ok")
        return True

    def send_quality_check(self):
        if self.project and self.save_all():
            root = str(self.project.root)
            self.ctx.handoff.send("quality_check", {"project_dir": root, "corrected_project": root})

    def receive_handoff(self,payload):
        data=getattr(payload,"data",{}) or {}
        project_dir=data.get("project_dir") or data.get("corrected_project")
        if project_dir and Path(project_dir).exists(): self.open_project(str(project_dir)); return
        # Batch Predict handoff has video/json directories. Keep them visible in log;
        # the editor itself still operates on the established items/<id> project format.
        if data.get("video_dir") or data.get("json_dir"):
            self.ctx.log_line("Batch Predict handoff received. Open the corresponding Mouse Pose project directory in Label Editor.","warning")

    def _setup_shortcuts(self):
        def add(seq,fn): s=QShortcut(QKeySequence(seq),self); s.activated.connect(fn); self._shortcuts.append(s)

        add("A", lambda: self.step_frame(-1))
        add("D", lambda: self.step_frame(1))
        add("Shift+A", lambda: self.step_frame(-10))
        add("Shift+D", lambda: self.step_frame(10))
        add("Q", lambda: self.step_item(-1))
        add("E", lambda: self.step_item(1))
        add("Tab", self.toggle_edit)
        add("M", self.start_wizard)
        add("Backspace", self.wizard_back)
        add("Space", self.wizard_skip)
        add("Esc", self.cancel_wizard)
        add("V", self.copy_previous)
        add("G", self.ghost.toggle)
        add("R", self.revert_current)
        add("Ctrl+S", self.save_current)
        add("Ctrl+Z", self.undo.undo)
        add("Ctrl+Shift+Z", self.undo.redo)
        add("F", self.canvas.fit)
        for i in range(1,10): add(str(i),lambda i=i:self.kpt_list.setCurrentRow(i-1))
    def shortcuts_help(self): return LABEL_EDITOR_SHORTCUTS
    def cleanup(self):
        self.save_pending()
