"""Tracker workspace and integration with the shared desktop shell."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...common.arena import ArenaCrop, Calibration
from ...common.cheatsheet import TRACKER_SHORTCUTS
from ...common.fields import Dropdown, PercentField, Switch
from ...common.icons import icon
from .canvas import TrackerCanvas
from .legacy import MainWindow as LegacyMainWindow
from .legacy import fmt_time, qpixmap_from_bgr
from .pose_detail import PoseDetail
from .timeline import RangeTimeline


def button(text, slot, symbol=None, role="flat", tip=""):
    control = QPushButton(text)
    control.setObjectName(role)
    if symbol:
        control.setIcon(icon(symbol, "#ffffff") if role == "primary" else icon(symbol))
    if tip:
        control.setToolTip(tip)
        control.setAccessibleName(tip)
    control.clicked.connect(slot)
    return control


def panel(*widgets):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    body = QWidget()
    layout = QVBoxLayout(body)
    body.setObjectName("inspector")
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(24)
    for child in widgets:
        layout.addWidget(child)
    layout.addStretch()
    area.setWidget(body)
    return area


def section(title):
    body = QWidget()
    body.setObjectName("formSection")
    layout = QVBoxLayout(body)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)
    heading = QLabel(title.upper())
    heading.setObjectName("section")
    layout.addWidget(heading)
    return body, layout


def form_row(label, field):
    row = QHBoxLayout()
    caption = QLabel(label)
    caption.setBuddy(field)
    field.setAccessibleName(label)
    field.setFixedWidth(164 if isinstance(field, QDoubleSpinBox) else 148)
    row.addWidget(caption, 1)
    row.addWidget(field)
    return row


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

    def build_file_box(self):
        box, layout = section("Input")
        self.model_edit = QLineEdit()
        self.video_edit = QLineEdit()
        for field, prompt, title, slot in (
            (self.model_edit, "Choose a trusted model", "Load Model", self.open_model),
            (self.video_edit, "Choose a recording", "Open Video", self.open_video),
        ):
            field.setReadOnly(True)
            field.setPlaceholderText(prompt)
            field.setAccessibleName(prompt)
            field.setProperty("joined", "left")
            field.textChanged.connect(field.setToolTip)
            row = QHBoxLayout()
            row.setSpacing(0)
            row.addWidget(field, 1)
            pick = button(title, slot, role="")
            pick.setProperty("joined", "right")
            pick.setMinimumWidth(112)
            row.addWidget(pick)
            layout.addLayout(row)
        self.btn_webcam = QPushButton("Use Webcam")
        self.btn_webcam.setEnabled(False)
        self.btn_webcam.setToolTip("Not functional")
        webcam_note = QLabel("Not functional")
        webcam_note.setObjectName("subtext")
        webcam_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        webcam_group = QVBoxLayout()
        webcam_group.setSpacing(2)
        webcam_group.addWidget(self.btn_webcam)
        webcam_group.addWidget(webcam_note)
        layout.addLayout(webcam_group)
        return box

    def build_analysis_box(self):
        box, layout = section("Analysis")
        self.imgsz_combo = Dropdown()
        self.imgsz_combo.addItem("1280 px", 1280)
        self.imgsz_combo.addItem("640 px", 640)
        self.imgsz_combo.setToolTip("1280 px is recommended for open field tests. 640 px is faster.")
        self.imgsz_combo.currentIndexChanged.connect(self.refresh_current_frame_display)
        layout.addLayout(form_row("Input size", self.imgsz_combo))
        self.detection = PercentField("Detection confidence", round(self.det_conf_value * 100))
        self.keypoint = PercentField("Keypoint confidence", round(self.kpt_conf_value * 100))
        for field in (self.detection, self.keypoint):
            field.slider.sliderReleased.connect(self.update_confidence)
            field.number.valueChanged.connect(self.update_confidence)
            layout.addWidget(field)
        self.chk_smoothing = Switch("Smooth center point")
        self.chk_smoothing.setChecked(True)
        layout.addWidget(self.chk_smoothing)
        return box

    def update_confidence(self):
        if self.detection.slider.isSliderDown() or self.keypoint.slider.isSliderDown():
            return
        self.det_conf_value = self.detection.number.value() / 100
        self.kpt_conf_value = self.keypoint.number.value() / 100
        self.timeline.clear_speeds()
        self.refresh_current_frame_display()

    def build_roi_box(self):
        box, layout = section("Crop")
        self.roi_mode_combo = Dropdown()
        self.roi_mode_combo.addItems(["Free", "Lock ratio", "Square"])
        self.roi_mode_combo.currentIndexChanged.connect(self.on_ratio_mode_changed)
        layout.addLayout(form_row("Aspect ratio", self.roi_mode_combo))
        self.inset = PercentField("Centered inset", 0, 45)
        self.inset.setToolTip("Resize around the frame center. Drag the rectangle to position it manually.")
        self.inset.number.valueChanged.connect(self.set_inset)
        layout.addWidget(self.inset)
        self.crop_info = QLabel("Open a recording to set the crop.")
        self.crop_info.setObjectName("muted")
        self.crop_info.setWordWrap(True)
        layout.addWidget(self.crop_info)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.btn_roi_full = button("Full frame", self.reset_full_roi, role="")
        self.btn_roi_apply = button("Apply ROI", self.apply_roi, "crop", "primary")
        self.btn_roi_cancel = button("Cancel ROI", self.cancel_roi, role="")
        for control in (self.btn_roi_full, self.btn_roi_apply, self.btn_roi_cancel):
            buttons.addWidget(control, 1)
        layout.addLayout(buttons)
        return box

    def set_inset(self, percent):
        if self.confirmed_roi is not None or not self.preview.has_crop:
            return
        canvas = self.preview
        width, height = canvas.frame_w, canvas.frame_h
        ratio = canvas._ratio()
        scale = 1 - 2 * percent / 100
        w = round(scale * (min(width, height * ratio) if ratio else width))
        h = round(scale * (min(height, width / ratio) if ratio else height))
        x, y = (width - w) // 2, (height - h) // 2
        canvas.crop = canvas.normalize_crop(x, y, x + w, y + h)
        canvas.cropChanged.emit(tuple(canvas.crop))
        canvas.update()

    def on_crop_changed(self, crop):
        super().on_crop_changed(crop)
        x1, y1, x2, y2 = crop
        w, h = self.preview.frame_w, self.preview.frame_h
        if w and h and self.preview.has_crop:
            inset = min(x1 / w, y1 / h, (w - x2) / w, (h - y2) / h)
            with QSignalBlocker(self.inset.number):
                self.inset.number.setValue(round(100 * inset))
                self.inset.slider.setValue(self.inset.number.value())

    def build_display_box(self):
        box, layout = section("Pose overlay")
        self.chk_points = Switch("Keypoints")
        self.chk_skeleton = Switch("Skeleton")
        self.chk_labels = Switch("Point labels")
        self.chk_traj = Switch("Trajectory")
        self.chk_heading = Switch("Heading arrow")
        for check in (self.chk_points, self.chk_skeleton, self.chk_labels, self.chk_traj, self.chk_heading):
            check.setChecked(check is not self.chk_labels)
            check.toggled.connect(self.refresh_current_frame_display)
            layout.addWidget(check)
        return box

    def build_arena_box(self):
        box, layout = section("Arena")
        layout.addWidget(button("Arena Setup", self.setup_arena, role=""))
        self.show_arena_grid = Switch("Show arena grid")
        self.show_arena_grid.setEnabled(False)
        self.show_arena_grid.toggled.connect(self.update_arena_grid)
        layout.addWidget(self.show_arena_grid)
        self.grid_spacing = QDoubleSpinBox()
        self.grid_spacing.setRange(0.01, 10000)
        self.grid_spacing.setDecimals(2)
        self.grid_spacing.setValue(5)
        self.grid_spacing.setSuffix(" cm")
        self.grid_spacing.setSingleStep(0.5)
        self.grid_spacing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.grid_spacing.setEnabled(False)
        self.grid_spacing.valueChanged.connect(self.update_arena_grid)
        layout.addLayout(form_row("Cell size", self.grid_spacing))
        self.grid_status = QLabel("Confirm floor dimensions and corners in Arena Setup.")
        self.grid_status.setObjectName("muted")
        self.grid_status.setWordWrap(True)
        layout.addWidget(self.grid_status)
        self.auto_crop = Switch("Auto-crop and straighten")
        self.auto_crop.clicked.connect(self.toggle_crop)
        layout.addWidget(self.auto_crop)
        layout.addWidget(button("Adjust crop", lambda: self.configure_crop(False), role=""))
        self.crop_preview = QLabel()
        self.crop_preview.hide()
        layout.addWidget(self.crop_preview)
        return box

    def clear_zones_for_coordinate_change(self):
        self.timeline.clear_speeds()
        self.zoom(0)
        super().clear_zones_for_coordinate_change()

    def toggle_crop(self, enabled):
        if enabled:
            self.configure_crop(True)
        else:
            self.arena_crop = None
            self.timeline.clear_speeds()
            self.crop_preview.hide()
            self.refresh_current_frame_display()

    def update_roi_buttons(self):
        self.btn_roi_apply.setEnabled(
            self.cap is not None and self.preview.has_crop and self.confirmed_roi is None
        )
        locked = self.confirmed_roi is not None
        self.btn_roi_apply.setVisible(not locked)
        self.btn_roi_cancel.setVisible(locked)
        self.btn_roi_full.setEnabled(self.cap is not None)
        self.inset.setEnabled(self.cap is not None and not locked)
        self.roi_mode_combo.setEnabled(self.cap is not None and not locked)
        self.sync_tools()
        if hasattr(self, "crop_preview"):
            self.crop_preview.setVisible(
                self.active_arena_crop() is not None and self.crop_preview.pixmap() is not None
            )

    def configure_crop(self, automatic):
        from ...common.arena_dialog import ArenaDialog

        if self.source_mode != "video" or self.cap is None or self.confirmed_roi is not None:
            self.auto_crop.setChecked(self.arena_crop is not None)
            self.show_error(
                "Load a video and clear any applied manual ROI to use tabletop cropping."
            )
            return
        dialog = ArenaDialog(
            self,
            self.video_path,
            self.crop_data,
            fixed_video=True,
            crop_only=True,
            automatic=automatic,
        )
        if dialog.exec_() and dialog.calibration is not None:
            self.timeline.clear_speeds()
            self.crop_data = dialog.calibration
            self.arena_crop = ArenaCrop(Calibration(self.crop_data), self.crop_data["crop_padding"])
            frame = self.read_frame_exact(self.current_frame)
            if frame is not None:
                image = qpixmap_from_bgr(self.arena_crop.apply(frame))
                self.crop_preview.setPixmap(
                    image.scaled(
                        250,
                        150,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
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
                    f"Grid {spacing:g} cm | {self.grid_calibration.width:g} × "
                    f"{self.grid_calibration.height:g} cm | Edge cells may be smaller"
                )
                if self.show_arena_grid.isChecked():
                    self.preview.arena_grid_segments = segments
                self.grid_status.setText(
                    "Magenta grid uses floor centimeters; edge cells may be smaller."
                )
            except ValueError as exc:
                self.grid_status.setText(str(exc))
        self.preview.update()

    def reset_source_calibration(self):
        self.pose_detail.clear()
        self.timeline.clear_speeds()
        self.zoom(0)
        self.btn_region_create.setChecked(False)
        self.arena_calibration = self.grid_calibration = None
        self.arena_crop = None
        self.crop_data = None
        self.auto_crop.setChecked(False)
        self.crop_preview.hide()
        self.crop_preview.clear()
        self.show_arena_grid.setChecked(False)
        self.show_arena_grid.setEnabled(False)
        self.grid_spacing.setEnabled(False)
        self.preview.arena_grid_segments = []
        self.preview.arena_grid_label = ""
        self.grid_status.setText("Confirm floor dimensions and corners in Arena Setup.")
        self.preview.update()

    def build_ui(self):
        self.pose_detail = PoseDetail()
        self.preview = TrackerCanvas(self.pose_detail, lambda: self.show_page(self.zone_page))
        self.preview.cropChanged.connect(self.on_crop_changed)
        self.preview.zonesChanged.connect(self.on_zones_changed)
        self.preview.zoneSelectionChanged.connect(self.on_zone_canvas_selection_changed)
        self.preview.zoneCreateFinished.connect(self.on_zone_create_finished)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = QFrame()
        header.setObjectName("toolbar")
        header.setMinimumHeight(52)
        row = QHBoxLayout(header)
        row.setContentsMargins(16, 12, 16, 12)
        row.setSpacing(8)
        row.addWidget(QLabel("Tracker"))
        self.file_button = button("Open video…", self.open_video, "folder")
        self.file_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.file_button.setMaximumWidth(285)
        row.addWidget(self.file_button, 1)
        row.addStretch()
        self.btn_toggle_analysis = button("Start Analysis", self.toggle_analysis, role="")
        row.addWidget(self.btn_toggle_analysis)
        self.show_export = button("Export", self.toggle_export, "export", "primary")
        row.addWidget(self.show_export)
        root.addWidget(header)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)
        viewer = QWidget()
        center = QVBoxLayout(viewer)
        center.setContentsMargins(0, 0, 0, 0)
        center.setSpacing(0)
        split.addWidget(viewer)
        inspector = QWidget()
        inspector.setMinimumWidth(336)
        right = QVBoxLayout(inspector)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        split.addWidget(inspector)
        split.setStretchFactor(0, 1)
        split.setSizes([900, 336])
        self.pages = QStackedWidget()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        tab_bar = self.tabs.tabBar()
        if tab_bar is not None:
            tab_bar.setExpanding(True)
        self.pages.addWidget(self.tabs)
        right.addWidget(self.pages, 1)
        right.addWidget(self.pose_detail.pin_bar)
        self.source_page = panel(self.build_file_box(), self.build_analysis_box())
        self.roi_page = panel(self.build_roi_box(), self.build_arena_box())
        self.state_info = QLabel()
        self.state_info.setObjectName("muted")
        self.state_info.setWordWrap(True)
        self.state_info.hide()
        zones = self.build_zone_box(Switch)
        zone_layout = zones.layout()
        assert isinstance(zone_layout, QVBoxLayout)
        zone_layout.insertWidget(3, self.state_info)
        self.btn_region_create.toggled.connect(
            lambda: self.state_info.setVisible(self.btn_region_create.isChecked())
        )
        self.btn_zone_clear.setObjectName("danger")
        self.zone_page = panel(zones)
        self.pose_page = panel(self.pose_detail)
        for name, page in (
            ("Source", self.source_page),
            ("ROI", self.roi_page),
            ("Zones", self.zone_page),
            ("Display", panel(self.build_display_box())),
            ("Pose", self.pose_page),
        ):
            self.tabs.addTab(page, name)
        self.pages.addWidget(self.build_export_page())
        self.tabs.currentChanged.connect(self.sync_tools)
        self.pages.currentChanged.connect(self.sync_tools)
        center.addWidget(self.build_tools())
        center.addWidget(self.preview, 1)
        center.addWidget(self.build_transport())
        self.timeline = RangeTimeline()
        self.timeline.rangeChanged.connect(self.on_timeline_range_changed)
        self.timeline.scrubChanged.connect(self.on_timeline_scrub_changed)
        center.addWidget(self.timeline)
        info = QHBoxLayout()
        info.setSpacing(12)
        info.setContentsMargins(16, 4, 16, 4)
        self.video_info = QLabel()
        self.video_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.frame_info = QLabel()
        self.speed_label = QLabel()
        self.heading_label = QLabel()
        info.addWidget(self.video_info, 1)
        for label in (self.speed_label, self.heading_label, self.frame_info):
            info.addWidget(label)
        center.addLayout(info)
        self.imgsz_combo.currentIndexChanged.connect(lambda: self.timeline.clear_speeds())
        self.chk_smoothing.toggled.connect(lambda: self.timeline.clear_speeds())
        self.sync_tools()
        self.update_info_labels()
        self.pose_shortcut = QShortcut(QKeySequence("P"), self)
        self.pose_shortcut.activated.connect(lambda: self.show_page(self.pose_page))

    def build_tools(self):
        bar = QFrame()
        bar.setObjectName("toolbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(4)
        self.crop_button = button("Crop", lambda: self.show_page(self.roi_page), "crop")
        self.draw_button = button("Draw zone", self.draw_zone, "zones")
        row.addWidget(self.crop_button)
        row.addWidget(self.draw_button)
        for text, symbol, check in (
            ("Path", "track", self.chk_traj),
            ("Points", "points", self.chk_points),
        ):
            toggle = button(text, check.toggle, symbol)
            toggle.setCheckable(True)
            toggle.setChecked(check.isChecked())
            check.toggled.connect(toggle.setChecked)
            row.addWidget(toggle)
        row.addStretch()
        row.addWidget(button("", lambda: self.zoom(-0.25), "minus", tip="Zoom out"))
        self.fit = button(
            "Fit", lambda: self.zoom(0), tip="Fit frame. Alt-drag to pan when zoomed."
        )
        row.addWidget(self.fit)
        row.addWidget(button("", lambda: self.zoom(0.25), "plus", tip="Zoom in"))
        return bar

    def build_transport(self):
        bar = QFrame()
        bar.setObjectName("toolbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(16, 6, 16, 6)
        row.setSpacing(4)
        self.btn_set_in = button("Set In", self.set_in_here, role="")
        self.btn_set_out = button("Set Out", self.set_out_here, role="")
        self.btn_stop = button("", self.stop_to_beginning, "stop", tip="Stop and rewind")
        self.btn_play_pause = button("", self.toggle_play_pause, "play", "primary")
        self.previous = button("", lambda: self.step_frame(-1), "prev", tip="Previous frame (A)")
        self.next_frame = button("", lambda: self.step_frame(1), "next", tip="Next frame (D)")
        self.current_time_label = QLabel()
        self.current_time_label.setObjectName("currentTime")
        for control in (self.btn_set_in, self.btn_set_out):
            row.addWidget(control)
        row.addStretch()
        for control in (self.btn_stop, self.previous, self.btn_play_pause, self.next_frame):
            row.addWidget(control)
        row.addStretch()
        row.addWidget(self.current_time_label)
        return bar

    def build_export_page(self):
        box, controls = section("Export")
        self.chk_export_raw = Switch("Raw ROI video")
        self.chk_export_annotated = Switch("Annotated ROI video")
        self.chk_export_csv = Switch("CSV")
        for check in (self.chk_export_raw, self.chk_export_annotated, self.chk_export_csv):
            check.setChecked(True)
            controls.addWidget(check)
        self.btn_export_all = button("Start Export", self.export_selected_outputs, role="primary")
        self.btn_cancel_export = button("Cancel Export", self.cancel_export, role="danger")
        self.btn_cancel_export.setEnabled(False)
        controls.addWidget(self.btn_export_all)
        controls.addWidget(self.btn_cancel_export)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.edit_zones = QPushButton("Edit Analysis Zones")
        self.edit_zones.setEnabled(False)
        self.edit_zones.clicked.connect(self.open_analysis_zones)
        self.zone_export_hint = QLabel("Export CSV and raw ROI video to edit zones later.")
        self.zone_export_hint.setObjectName("muted")
        self.zone_export_hint.setWordWrap(True)
        self._zone_result = None
        self.range_time_label = QLabel()
        controls.insertWidget(1, self.range_time_label)
        controls.addWidget(self.progress)
        controls.addWidget(self.edit_zones)
        controls.addWidget(self.zone_export_hint)
        return panel(button("Back to controls", self.toggle_export, "prev"), box)

    def show_page(self, page):
        self.tabs.setCurrentWidget(page)
        self.pages.setCurrentWidget(self.tabs)

    def toggle_export(self):
        self.pages.setCurrentIndex(1 - self.pages.currentIndex())

    def sync_tools(self):
        page = self.tabs.currentWidget() if self.pages.currentWidget() == self.tabs else None
        if page is not self.zone_page:
            self.btn_region_create.setChecked(False)
        self.preview.set_edit_enabled(page is self.roi_page and self.confirmed_roi is None)

    def draw_zone(self):
        self.show_page(self.zone_page)
        self.chk_show_zones.setChecked(True)
        self.btn_region_create.click()

    def zoom(self, step):
        self.preview.set_zoom(self.preview.zoom + step if step else 1)
        self.fit.setText("Fit" if self.preview.zoom == 1 else f"{self.preview.zoom:.0%}")

    def get_standing_settings(self):
        return {"enabled": False}

    def update_play_button(self):
        name = "pause" if self.is_playing else "play"
        self.btn_play_pause.setIcon(icon(name, "#ffffff"))
        self.btn_play_pause.setToolTip(f"{name.title()} (Space)")
        self.btn_play_pause.setAccessibleName(name.title())

    def update_analysis_button(self):
        super().update_analysis_button()
        self.btn_toggle_analysis.setIcon(icon("pause" if self.analysis_active else "track"))

    def update_source_mode_ui(self):
        super().update_source_mode_ui()
        webcam = self.source_mode == "webcam"
        self.previous.setVisible(not webcam)
        self.next_frame.setVisible(not webcam)
        self.show_export.setText("Record" if webcam else "Export")
        name = "Webcam" if webcam else Path(self.video_path).name or "Open video…"
        self.file_button.setText(
            self.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, 215)
        )
        self.file_button.setToolTip(self.source_name or "Open video")
        self.file_button.setEnabled(not self.recording_active)

    def update_info_labels(self):
        webcam = self.source_mode == "webcam"
        loaded = self.cap is not None
        if loaded:
            self.video_info.setText(f"{self.frame_w} × {self.frame_h} px   {self.fps:g} fps")
            total = "" if webcam else f" / {self.total_frames:,}"
            self.frame_info.setText(f"Frame {self.current_frame + 1:,}{total}")
        self.current_time_label.setText(
            "LIVE" if webcam else fmt_time(self.current_frame / max(1, self.fps))
        )
        left, right = self.timeline.left_value, self.timeline.right_value
        self.range_time_label.setText(
            ""
            if webcam or not loaded
            else f"Frames {left + 1:,} to {right + 1:,}   ·   {right - left + 1:,} selected"
        )
        valid = self.analysis_active and self.state.center_raw is not None
        self.speed_label.setText(f"{self.state.speed_px_s:.1f} px/s" if valid else "")
        self.heading_label.setText(
            f"Heading {self.state.heading_deg:.1f}°"
            if valid and self.state.heading_deg is not None
            else ""
        )

    def toggle_analysis(self):
        was_active = self.analysis_active
        self.pause_playback_only()
        super().toggle_analysis()
        if not was_active and self.analysis_active:
            self.show_page(self.pose_page)

    def draw_analysis_overlay(self, disp, idx, t, kxy, kcf, bc, state=None):
        self.pose_detail.set_pose(
            disp, idx, kxy, kcf, self.kpt_conf_value, self.preview.arena_grid_offset
        )
        previous = self.state.records[-1] if self.state.records else None
        result = super().draw_analysis_overlay(disp, idx, t, kxy, kcf, bc, state)
        if self.source_mode == "video" and previous and previous.frame_idx == idx - 1:
            speed = (
                self.state.speed_px_s
                if previous.detected and self.state.center_raw is not None
                else None
            )
            self.timeline.record_speed(idx, speed)
        return result

    def refresh_current_frame_display(self):
        self.pose_detail.clear()
        if self.is_playing and self.analysis_active:
            self.pause_playback_only()
        super().refresh_current_frame_display()

    def on_live_inference_error(self, jid, text):
        if jid in (-1, self.analysis_job_id):
            self.pose_detail.clear()
        super().on_live_inference_error(jid, text)

    def open_model(self):
        model = self.model
        super().open_model()
        if self.model is not model:
            self.pause_playback_only()
            self.analysis_active = False
            self.update_analysis_button()
            self.timeline.clear_speeds()
            self.refresh_current_frame_display()

    def set_export_busy(self, busy):
        super().set_export_busy(busy)
        self.detection.setEnabled(not busy and not self.recording_active)
        self.keypoint.setEnabled(not busy and not self.recording_active)
        if busy and hasattr(self, "edit_zones"):
            self._zone_result = None
            self.edit_zones.setEnabled(False)
            self.zone_export_hint.setText(
                "Complete an export with CSV and Raw ROI Video to edit analysis zones."
            )

    def on_export_done(self, text):
        params = self.export_worker.params if self.export_worker is not None else {}
        if text.startswith("Export completed:"):
            video, csv_path = params.get("raw_output_path", ""), params.get("csv_output_path", "")
            ready = (
                params.get("export_raw")
                and params.get("export_csv")
                and Path(video).is_file()
                and Path(csv_path).is_file()
            )
            if ready:
                self._zone_result = dict(video_path=video, csv_path=csv_path)
                self.edit_zones.setEnabled(True)
                self.zone_export_hint.setText(
                    "Edit zones using saved tracking positions; no tracking rerun is needed."
                )
        super().on_export_done(text)

    def open_analysis_zones(self):
        if self._zone_result:
            if not all(Path(path).is_file() for path in self._zone_result.values()):
                self.show_error("The saved CSV or raw video is no longer available.")
                return
            self.ctx.handoff.send("zone_csv", self._zone_result)

    def setup_arena(self):
        import json

        from ...common.arena_dialog import ArenaDialog
        from ..zone_csv.view import zone_from_dict

        if self.cap is None or self.source_mode != "video":
            self.show_error("Load a video before setting up the arena grid.")
            return
        dialog = ArenaDialog(self, self.video_path, self.arena_calibration, fixed_video=True)
        if dialog.exec_():
            try:
                cal = Calibration(dialog.calibration).scaled((self.frame_w, self.frame_h))
                padding = cal.data.get("crop_padding")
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
                self.preview.zones = [zone_from_dict(z) for z in json.loads(cal.layout())["zones"]]
                self.preview._emit_zones_changed()
                self.grid_calibration = cal
                self.grid_spacing.setEnabled(True)
                self.show_arena_grid.setEnabled(True)
                self.show_arena_grid.setChecked(True)
                self.update_arena_grid()
                self.preview.update()
                self.log(
                    "Arena zones applied. Save the calibration in Arena Setup for Batch Predict physical measurements."
                )
                if crop is not None:
                    self.log(
                        f"Arena inference crop enabled with {padding:g}% padding per side. Applying a manual ROI overrides it."
                    )

    def log(self, text):
        self.ctx.log_line(str(text), "info")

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
        self.stop_export_worker()
        self.stop_live_worker()
        try:
            from .legacy import safe_release

            safe_release(self.cap)
        except Exception:
            pass
