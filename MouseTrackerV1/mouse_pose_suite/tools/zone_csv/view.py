from __future__ import annotations

import csv
import colorsys
import json
import math
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QBrush, QColor, QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDoubleSpinBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
    QColorDialog, QHeaderView, QLabel, QLineEdit, QListWidget, QMenu, QMessageBox, QPushButton,
    QShortcut, QSlider, QSplitter, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ...common.arena import Calibration, source_signature
from ...common.arena_dialog import ArenaDialog
from ..tracker.legacy import (
    AnalysisZone, RegionEditDialog, RoiVideoCanvas, ZoneLayerTree,
    classify_point_zone, effective_zone_label, dialog_exec, draw_zones_cv2, normalize_zone_shape_name,
    draw_pose, draw_trajectory, draw_heading_arrow, draw_status_badge,
    save_zone_reference_image,
)
from ..batch_predict.workers import VIDEO_EXTS
from .ezm import EzmLayout
from .ezm_dialog import EzmDialog
from .occupancy import measure_occupancy, save_occupancy


ZONE_COL = "zone"
ZONE_LAYOUT_COL = "zone_layout"
GROUP_ACCENTS = [
    "#6b9ee8", "#b37bd9", "#5fb895", "#d49a58", "#d56f83", "#64b5cd",
    "#b3b75c", "#8f83df", "#d88151", "#5fc3aa", "#c779c6", "#7fa85e",
]
ZONE_COLORS = [
    (255, 99, 132), (54, 162, 235), (255, 206, 86), (75, 192, 192),
    (153, 102, 255), (255, 159, 64), (46, 204, 113), (231, 76, 60),
    (52, 152, 219), (241, 196, 15), (26, 188, 156), (142, 68, 173),
]


def _canon(stem: str) -> str:
    s = str(stem)
    suffixes = [
        "_ANNOTATIONVIDEO", "_annotated", "_ROIVIDEO", "_SOURCE", "_CSV",
        "_PREDICTIONS", "_prediction", "_predictions",
    ]
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if s.lower().endswith(suffix.lower()):
                s = s[:-len(suffix)]
                changed = True
    return s.casefold()


@dataclass
class ZoneJob:
    name: str
    folder: Path
    video_path: Path
    csv_path: Path

    @property
    def zones_path(self) -> Path:
        return self.folder / f"{self.name}_ZONES.json"

    @property
    def zones_preview_path(self) -> Path:
        return self.folder / f"{self.name}_ZONES_PREVIEW.png"



def _collect_video_candidates(path_text: str, folder_mode: bool) -> List[Path]:
    p = Path(path_text)
    if folder_mode:
        if not p.is_dir():
            return []
        return sorted(
            [x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in VIDEO_EXTS],
            key=lambda x: str(x).lower(),
        )
    return [p] if p.is_file() and p.suffix.lower() in VIDEO_EXTS else []


def _collect_csv_candidates(path_text: str, folder_mode: bool) -> List[Path]:
    p = Path(path_text)
    if folder_mode:
        if not p.is_dir():
            return []
        return sorted(
            [
                x for x in p.rglob("*.csv")
                if x.is_file() and not x.name.endswith((".before_zones.csv", "_ZONE_SUMMARY.csv"))
            ],
            key=lambda x: str(x).lower(),
        )
    return (
        [p]
        if p.is_file() and p.suffix.lower() == ".csv"
        and not p.name.endswith((".before_zones.csv", "_ZONE_SUMMARY.csv"))
        else []
    )


def _video_preference(path: Path) -> Tuple[int, str]:
    s = path.stem.lower()
    # Raw ROI is the cleanest base for re-drawing CSV information. Annotated
    # video is only a fallback because drawing over it would duplicate overlays.
    return (
        0 if "roivideo" in s else
        2 if "annotationvideo" in s or "annotated" in s else
        1,
        str(path).lower(),
    )


def scan_zone_jobs(
    video_source: str,
    csv_source: str,
    video_folder: bool,
    csv_folder: bool,
) -> List[ZoneJob]:
    """Pair Video and CSV inputs by canonical source name.

    Inputs are independent:
      - single video OR video folder
      - single CSV OR CSV folder

    Folder inputs are scanned recursively. Names are paired after removing known
    output suffixes such as _CSV, _ANNOTATIONVIDEO and _ROIVIDEO.
    """
    videos = _collect_video_candidates(video_source, video_folder)
    csvs = _collect_csv_candidates(csv_source, csv_folder)
    if not videos or not csvs:
        return []

    if not video_folder and not csv_folder:
        return [ZoneJob(csvs[0].stem, csvs[0].parent, videos[0], csvs[0])]

    video_map: Dict[str, List[Path]] = {}
    for vp in videos:
        video_map.setdefault(_canon(vp.stem), []).append(vp)

    csv_map: Dict[str, List[Path]] = {}
    for cp in csvs:
        csv_map.setdefault(_canon(cp.stem), []).append(cp)

    out: List[ZoneJob] = []
    for key in sorted(set(video_map) & set(csv_map)):
        if not key:
            continue
        vp = sorted(video_map[key], key=_video_preference)[0]
        cp = sorted(csv_map[key], key=lambda x: str(x).lower())[0]
        display = cp.stem
        if display.lower().endswith("_csv"):
            display = display[:-4]
        out.append(ZoneJob(display or vp.stem, cp.parent, vp, cp))
    return out


def zone_to_dict(z: AnalysisZone) -> dict:
    return {
        "zone_id": z.zone_id,
        "label": z.label,
        "shape": z.shape,
        "bbox": list(z.bbox),
        "points": None if z.points is None else [[float(x), float(y)] for x, y in z.points],
        "color": list(z.color),
        "alpha": int(z.alpha),
        "enabled": bool(z.enabled),
        "group_id": z.group_id,
        "group_name": z.group_name,
    }


def zone_from_dict(d: dict) -> AnalysisZone:
    bbox = d.get("bbox") or [0, 0, 2, 2]
    return AnalysisZone(
        label=str(d.get("label") or "Zone"),
        shape=str(d.get("shape") or "rectangle"),
        bbox=tuple(int(v) for v in bbox[:4]),
        color=tuple(int(v) for v in (d.get("color") or [255, 82, 82])[:3]),
        alpha=int(d.get("alpha", 85)),
        enabled=bool(d.get("enabled", True)),
        points=d.get("points"),
        zone_id=str(d.get("zone_id") or ""),
        group_id=str(d.get("group_id") or ""),
        group_name=str(d.get("group_name") or ""),
    )


def encode_zone_layout(zones: List[AnalysisZone], ezm_layout: Optional[EzmLayout] = None) -> str:
    """Compact Zone/Group geometry stored inside the CSV itself."""
    payload = {
        "version": 1,
        "zones": [zone_to_dict(z) for z in (zones or [])],
    }
    if ezm_layout is not None:
        payload["ezm"] = ezm_layout.data
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _parse_zone_layout(text):
    text = str(text or "").strip()
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


def _zones_from_payload(data):
    try:
        if isinstance(data, list):
            raw_zones = data  # tolerate an early/list-only schema
        elif isinstance(data, dict):
            raw_zones = data.get("zones", []) or []
        else:
            return []
        zones = []
        for item in raw_zones:
            if isinstance(item, dict):
                zones.append(zone_from_dict(item))
        return zones
    except Exception:
        return []


def decode_zone_layout(text: str) -> List[AnalysisZone]:
    return _zones_from_payload(_parse_zone_layout(text))


def _read_zone_layout_text(csv_path: Path) -> str:
    """Load embedded Zone layout metadata from any non-empty CSV row.

    V20 writes metadata only to the first data row, but scanning until the first
    non-empty value also makes the loader tolerant of hand-edited CSV files.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return ""
    try:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            fields = set(reader.fieldnames or [])
            if ZONE_LAYOUT_COL not in fields:
                return ""
            for row in reader:
                value = str(row.get(ZONE_LAYOUT_COL, "") or "").strip()
                if value:
                    return value
    except Exception:
        return ""
    return ""


def load_zone_layout_from_csv(csv_path: Path) -> List[AnalysisZone]:
    return decode_zone_layout(_read_zone_layout_text(csv_path))


def zone_summary_path(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.stem + "_ZONE_SUMMARY.csv")


def apply_zones_to_csv(
    csv_path: Path, zones: List[AnalysisZone], output_path: Optional[Path] = None, *,
    fps: float, calibration: Optional[Calibration] = None, ezm_layout: Optional[EzmLayout] = None,
) -> Tuple[int, int]:
    """Update Zone labels/layout and write a matching ROI occupancy summary.

    An output_path writes a separate configuration without invalidating summaries.
    The CSV remains a normal frame-by-frame table. A single extra column,
    `zone_layout`, stores the complete Zone/Group geometry only in the first
    data row; all later rows keep that column blank. This avoids sidecar files
    while allowing the exact layout to be restored next time.
    The summary counts each row as one frame at fps, including Missing/Outside.
    Each CSV is replaced atomically; the two files are not a single transaction.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("A positive, finite video frame rate is required for ROI time totals.")
    if ezm_layout is not None:
        if output_path is None:
            raise ValueError("Save EZM zones to a separate CSV to preserve the original results.")
        zones = ezm_layout.zones()
    csv_path = Path(csv_path)
    destination = Path(output_path) if output_path is not None else csv_path
    if output_path is not None and (
        destination.resolve() == csv_path.resolve()
        or (destination.exists() and os.path.samefile(destination, csv_path))
    ):
        raise ValueError("Choose a different file to preserve the source CSV.")
    summary_path = zone_summary_path(destination)
    if summary_path.resolve() == csv_path.resolve() or (summary_path.exists() and os.path.samefile(summary_path, csv_path)):
        raise ValueError("The ROI summary would overwrite the source CSV; choose another destination.")
    counts = dict.fromkeys([effective_zone_label(z) for z in zones if z.enabled] + ["Outside", "Missing"], 0)
    fd, tmp_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".part", dir=destination.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    assigned = 0
    detected_rows = 0
    layout_text = encode_zone_layout(zones, ezm_layout)
    summary_tmp = None
    previous_frame = None

    try:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as src:
            reader = csv.DictReader(src)
            fields = list(reader.fieldnames or [])

            if "center_x" not in fields or "center_y" not in fields:
                raise RuntimeError(
                    f"CSV does not contain center_x / center_y: {csv_path}"
                )

            if calibration is not None and "zone_calibration" not in fields:
                fields.append("zone_calibration")
            if ZONE_COL not in fields:
                fields.append(ZONE_COL)
            if ZONE_LAYOUT_COL not in fields:
                fields.append(ZONE_LAYOUT_COL)

            with tmp.open(
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as dst:
                writer = csv.DictWriter(
                    dst,
                    fieldnames=fields,
                    extrasaction="ignore",
                )
                writer.writeheader()

                first_row = True
                for row in reader:
                    # Each row represents one video frame; gaps cannot be assigned to an ROI.
                    index_column = "clip_frame_idx" if "clip_frame_idx" in fields else "frame_idx"
                    if index_column in fields:
                        index = float(row[index_column])
                        if not math.isfinite(index) or index < 0 or not index.is_integer() or (previous_frame is not None and index != previous_frame + 1):
                            raise ValueError("ROI time totals require consecutive, nonnegative frame indices (one row per frame).")
                        previous_frame = index
                    # Store layout once. Clear stale copies from any later rows.
                    row[ZONE_LAYOUT_COL] = layout_text if first_row else ""
                    if calibration is not None:
                        row["zone_calibration"] = json.dumps(calibration.data) if first_row else ""
                    first_row = False

                    detected_text = str(
                        row.get("detected", "1")
                    ).strip().lower()
                    detected = detected_text not in {
                        "0", "false", "no", "missing", ""
                    }

                    if not detected:
                        row[ZONE_COL] = "Missing"
                    else:
                        try:
                            x = float(row.get("center_x", "nan"))
                            y = float(row.get("center_y", "nan"))
                        except Exception:
                            x = y = float("nan")

                        if not math.isfinite(x) or not math.isfinite(y):
                            row[ZONE_COL] = "Missing"
                        else:
                            detected_rows += 1
                            label = (ezm_layout.classify(x, y) if ezm_layout is not None
                                     else classify_point_zone((x, y), zones))
                            row[ZONE_COL] = label
                            if label not in {
                                "Outside", "Missing", ""
                            }:
                                assigned += 1

                    counts[row[ZONE_COL]] += 1
                    writer.writerow(row)

        total = sum(counts.values())
        valid = total - counts["Missing"]
        fd, summary_name = tempfile.mkstemp(prefix=summary_path.name + ".", suffix=".part", dir=summary_path.parent)
        os.close(fd)
        summary_tmp = Path(summary_name)
        with summary_tmp.open("w", newline="", encoding="utf-8-sig") as dst:
            writer = csv.DictWriter(dst, fieldnames=["zone", "frames", "time_sec", "percent_valid", "percent_analyzed"])
            writer.writeheader()
            for label, count in counts.items():
                writer.writerow(dict(zone=label, frames=count, time_sec=count / fps,
                                     percent_valid=100 * count / valid if valid and label != "Missing" else "",
                                     percent_analyzed=100 * count / total if total else ""))
        os.replace(tmp, destination)
        try:
            os.replace(summary_tmp, summary_path)
        except OSError as exc:
            raise RuntimeError(f"Tracking CSV saved to {destination}, but ROI time summary could not be saved to {summary_path}: {exc}") from exc
        if output_path is not None:
            return assigned, detected_rows
        # Manual zone changes invalidate calibrated summary totals.
        from ...common.arena import write_summary
        base = csv_path.stem.removesuffix('_CSV')
        summary = csv_path.parent / (base + '_ARENA_SUMMARY.csv')
        if summary.exists():
            with summary.open(encoding='utf-8') as f:
                previous = next(csv.DictReader(f), {})
            write_summary(summary, [dict(video=previous.get('video', base), status='Invalidated', reason='Zones edited in Zone CSV; rerun arena analysis.')])
        batch_summary = csv_path.parent / 'arena_batch_summary.csv'
        if batch_summary.exists():
            with batch_summary.open(encoding='utf-8') as f:
                summaries = list(csv.DictReader(f))
            for record in summaries:
                if Path(record.get('video', '')).stem == base:
                    for key in list(record):
                        if key not in ('video', 'status', 'reason'):
                            record[key] = ''
                    record.update(status='Invalidated', reason='Zones edited in Zone CSV; rerun arena analysis.')
            write_summary(batch_summary, summaries)
        return assigned, detected_rows

    except Exception:
        try:
            tmp.unlink(missing_ok=True)
            if summary_tmp is not None:
                summary_tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise




class CsvOverlayStore:
    """Compact per-frame CSV data used by the Zone CSV preview.

    Only the currently selected video's CSV is loaded. Numeric data uses numpy
    arrays rather than a list of Python dictionaries, keeping memory reasonable
    for long videos and making trajectory slices fast.
    """
    def __init__(self, csv_path: Path, frame_count: int = 0):
        self.csv_path = Path(csv_path)
        self.frame_count = max(0, int(frame_count))
        rows = []
        max_idx = -1
        self.has_keypoints = False

        with self.csv_path.open("r", newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            fields = set(reader.fieldnames or [])
            arena_fields = {"arena_x_cm", "arena_y_cm", "arena_calibration"}
            has_arena = bool(fields & arena_fields)
            self.complete_arena_fields = arena_fields <= fields
            self.calibration_json = ""
            self.zone_calibration_json = ""
            self.zone_layout_json = ""
            self.has_keypoints = all(
                f"kp{i}_x" in fields and f"kp{i}_y" in fields and f"kp{i}_conf" in fields
                for i in range(9)
            )
            for seq, row in enumerate(reader):
                if not self.zone_layout_json:
                    self.zone_layout_json = (row.get(ZONE_LAYOUT_COL) or "").strip()
                try:
                    idx = int(float(row.get("clip_frame_idx", row.get("frame_idx", seq))))
                except Exception:
                    idx = seq
                if idx < 0:
                    continue
                max_idx = max(max_idx, idx)
                det_text = str(row.get("detected", "1")).strip().lower()
                detected = det_text not in {"0", "false", "no", "missing", ""}

                def f(name, default=float("nan")):
                    try:
                        return float(row.get(name, default))
                    except Exception:
                        return float(default)

                arena_xy = (f("arena_x_cm"), f("arena_y_cm")) if has_arena else None
                if has_arena and not self.calibration_json:
                    self.calibration_json = row.get("arena_calibration") or ""
                if not self.zone_calibration_json:
                    self.zone_calibration_json = row.get("zone_calibration") or ""
                kp = None
                if self.has_keypoints:
                    kp = []
                    for j in range(9):
                        kp.append((f(f"kp{j}_x"), f(f"kp{j}_y"), f(f"kp{j}_conf")))
                rows.append((
                    idx, detected, f("center_x"), f("center_y"), f("heading_deg"),
                    f("speed_px_s", 0.0), f("box_conf", 0.0), str(row.get("zone", "") or ""), kp, arena_xy,
                ))

        n = max(self.frame_count, max_idx + 1, 1)
        self.detected = np.zeros((n,), dtype=np.bool_)
        self.center = np.full((n, 2), np.nan, dtype=np.float32)
        self.arena_center = np.full((n, 2), np.nan) if has_arena else None
        self.heading = np.full((n,), np.nan, dtype=np.float32)
        self.speed = np.full((n,), np.nan, dtype=np.float32)
        self.box_conf = np.full((n,), np.nan, dtype=np.float32)
        self.zone = [""] * n
        self.kxy = np.full((n, 9, 2), np.nan, dtype=np.float32) if self.has_keypoints else None
        self.kcf = np.full((n, 9), np.nan, dtype=np.float32) if self.has_keypoints else None

        for idx, detected, cx, cy, heading, speed, conf, zone, kp, arena_xy in rows:
            if idx >= n:
                continue
            self.detected[idx] = bool(detected)
            self.center[idx] = (cx, cy)
            if self.arena_center is not None:
                self.arena_center[idx] = arena_xy
            self.heading[idx] = heading
            self.speed[idx] = speed
            self.box_conf[idx] = conf
            self.zone[idx] = zone
            if self.has_keypoints and kp is not None:
                for j, (x, y, c) in enumerate(kp[:9]):
                    self.kxy[idx, j] = (x, y)
                    self.kcf[idx, j] = c
        del rows

    def available(self, idx: int) -> bool:
        return 0 <= int(idx) < len(self.detected)

    def trajectory(self, idx: int, max_len: int = 200):
        if not self.available(idx):
            return []
        lo = max(0, int(idx) - max(1, int(max_len)) + 1)
        hi = int(idx) + 1
        pts = []
        for i in range(lo, hi):
            x, y = self.center[i]
            if self.detected[i] and np.isfinite(x) and np.isfinite(y):
                pts.append((float(x), float(y)))
        return pts

    def occupancy(self, width, height, fps):
        if self.arena_center is None:
            return measure_occupancy(self.center, self.detected, width, height, fps, "px")
        if not self.complete_arena_fields:
            raise ValueError("Incomplete arena calibration columns in the tracking CSV.")
        try:
            calibration = Calibration(json.loads(self.calibration_json))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Missing or invalid arena calibration in the tracking CSV.") from exc
        return measure_occupancy(self.arena_center, self.detected, calibration.width,
                                 calibration.height, fps, "cm")

    def trajectory_figure(self, width: int, height: int):
        from matplotlib.figure import Figure

        x, y = self.center.T
        valid = self.detected & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        indices = np.flatnonzero(valid)
        if not len(indices):
            raise ValueError("No detected mouse centers fall inside the video frame.")

        # NaNs split the line at missing frames, including gaps in the CSV indices.
        fig = Figure(figsize=(7, 6), constrained_layout=True)
        ax = fig.subplots()
        ax.plot(np.where(valid, x, np.nan), np.where(valid, y, np.nan),
                color="#376091", linewidth=0.85, marker=".", markersize=1.5)
        first, last = indices[0], indices[-1]
        ax.plot(x[first], y[first], "o", markersize=9, fillstyle="none",
                color="#087e52", label="Start")
        ax.plot(x[last], y[last], "x", color="#a43926", label="End")
        ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal",
               xlabel="X (pixels)", ylabel="Y (pixels)", title=self.csv_path.stem)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
        return fig

    def pose(self, idx: int):
        if not self.has_keypoints or not self.available(idx):
            return None, None
        xy = self.kxy[int(idx)]
        cf = self.kcf[int(idx)]
        if not np.any(np.isfinite(xy)):
            return None, None
        return xy.copy(), cf.copy()


class ZoneCsvView(QWidget):
    """Post-export Zone editor for already-generated tracker/batch CSV files."""

    ROLE_KIND = int(Qt.UserRole) + 1
    ROLE_ZONE_ID = int(Qt.UserRole) + 2
    ROLE_GROUP_ID = int(Qt.UserRole) + 3

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.jobs: List[ZoneJob] = []
        self.job_index = -1
        self.cap = None
        self.frame_count = 0
        self.fps = 30.0
        self.current_frame = 0
        self.current_frame_bgr = None
        self.overlay: Optional[CsvOverlayStore] = None
        self._next_decode_idx = 0
        self.timer = QTimer(self); self.timer.timeout.connect(self._advance)
        self.selected_ids: Set[str] = set()
        self._tree_sync = False
        self._tree_refresh_pending = False
        self._suspend_tree_refresh = False
        self._cache = {}
        self._loaded_revision = None
        self.calibration = None
        self.ezm_layout = None
        self.default_alpha = 85
        self._build_ui()
        self.video_mode.setCurrentIndex(1)
        self._setup_shortcuts()
        self.show_grid.toggled.connect(self._update_grid)
        self.grid_spacing.valueChanged.connect(self._update_grid)
        self._update_grid()
        self._update_ezm()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        title = QLabel("Edit Analysis Zones")
        title.setObjectName("mainTitle")
        root.addWidget(title)
        description = QLabel(
            "Open a tracking CSV and its matching raw ROI video from any previous analysis. "
            "No model or new tracking run is needed. Edit the zones, then use Save Configuration As… "
            "to compare layouts while preserving the original results."
        )
        description.setWordWrap(True)
        root.addWidget(description)
        input_box = QGroupBox("Open Previously Analyzed Results")
        ig = QGridLayout(input_box)
        ig.setHorizontalSpacing(8)
        ig.setVerticalSpacing(8)

        self.video_mode = QComboBox()
        self.video_mode.addItems(["Video folder", "Single video"])
        self.video_mode.currentIndexChanged.connect(self._sync_mode_from_video)
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("Choose a folder of videos")
        self.video_browse = QPushButton("Browse")
        self.video_browse.clicked.connect(self._pick_video_input)

        self.csv_mode = QComboBox()
        self.csv_mode.addItems(["CSV folder", "Single CSV"])
        self.csv_mode.currentIndexChanged.connect(self._sync_mode_from_csv)
        self.csv_edit = QLineEdit()
        self.csv_edit.setPlaceholderText("Choose a folder of CSV files")
        self.csv_browse = QPushButton("Browse")
        self.csv_browse.clicked.connect(self._pick_csv_input)

        self.scan_btn = QPushButton("Scan / Pair by Name")
        self.scan_btn.setObjectName("primary")
        self.scan_btn.clicked.connect(self.scan)

        ig.addWidget(QLabel("Video Input"), 0, 0)
        ig.addWidget(self.video_mode, 0, 1)
        ig.addWidget(self.video_edit, 0, 2)
        ig.addWidget(self.video_browse, 0, 3)

        ig.addWidget(QLabel("CSV Input"), 1, 0)
        ig.addWidget(self.csv_mode, 1, 1)
        ig.addWidget(self.csv_edit, 1, 2)
        ig.addWidget(self.csv_browse, 1, 3)

        pair_hint = QLabel(
            "Single files are opened together regardless of filename; choose a CSV and raw ROI video "
            "from the same analysis, with matching coordinates and frames. Folder mode pairs files "
            "by name, ignoring suffixes such as _CSV and _ROIVIDEO."
        )
        pair_hint.setWordWrap(True)
        pair_hint.setStyleSheet("color:#8f9aa9;font-size:11px;")
        ig.addWidget(pair_hint, 2, 0, 1, 3)
        ig.addWidget(self.scan_btn, 2, 3)
        root.addWidget(input_box)

        split = QSplitter(Qt.Horizontal)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0,0,0,0)
        lv.addWidget(QLabel("Matched Video / CSV"))
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._job_changed)
        lv.addWidget(self.list, 1)
        self.job_info = QLabel("No pairs scanned")
        self.job_info.setWordWrap(True)
        lv.addWidget(self.job_info)
        arena = QGroupBox("OFT arena")
        controls = QVBoxLayout(arena)
        self.arena_setup = QPushButton("Arena Setup")
        self.arena_setup.clicked.connect(self._setup_arena)
        controls.addWidget(self.arena_setup)
        self.show_grid = QCheckBox("Show arena grid")
        controls.addWidget(self.show_grid)
        self.grid_spacing = QDoubleSpinBox()
        self.grid_spacing.setRange(0.01, 10000)
        self.grid_spacing.setValue(5)
        self.grid_spacing.setSuffix(" cm")
        spacing_label = QLabel("Cell size")
        spacing_label.setBuddy(self.grid_spacing)
        controls.addWidget(spacing_label)
        controls.addWidget(self.grid_spacing)
        self.arena_info = QLabel()
        self.arena_info.setWordWrap(True)
        controls.addWidget(self.arena_info)
        self.apply_center = QPushButton("Apply center zone")
        self.apply_center.clicked.connect(self._apply_center)
        controls.addWidget(self.apply_center)
        lv.addWidget(arena)
        ezm = QGroupBox("Elevated Zero Maze")
        ezm_controls = QVBoxLayout(ezm)
        self.ezm_setup = QPushButton("EZM Setup…")
        self.ezm_setup.clicked.connect(self._setup_ezm)
        ezm_controls.addWidget(self.ezm_setup)
        self.ezm_info = QLabel()
        self.ezm_info.setWordWrap(True)
        ezm_controls.addWidget(self.ezm_info)
        self.clear_ezm = QPushButton("Clear EZM Zones")
        self.clear_ezm.clicked.connect(self._clear_ezm)
        ezm_controls.addWidget(self.clear_ezm)
        lv.addWidget(ezm)
        split.addWidget(left)

        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0,0,0,0)
        self.canvas = RoiVideoCanvas()
        self.canvas.set_edit_enabled(False)
        self.canvas.zonesChanged.connect(self._zones_changed)
        self.canvas.zoneSelectionChanged.connect(self._canvas_selection_changed)
        self.canvas.zoneCreateFinished.connect(self._zone_created)
        cv.addWidget(self.canvas, 1)

        nav = QHBoxLayout()
        self.play = QPushButton("▶")
        self.play.clicked.connect(self._toggle_play)
        prev = QPushButton("←")
        prev.clicked.connect(lambda: self._step(-1))
        nxt = QPushButton("→")
        nxt.clicked.connect(lambda: self._step(1))
        self.frame_label = QLabel("Frame -/-")
        nav.addWidget(self.play)
        nav.addWidget(prev)
        nav.addWidget(nxt)
        nav.addWidget(self.frame_label)
        nav.addStretch(1)
        cv.addLayout(nav)

        self.csv_info = QLabel("CSV overlay: -")
        self.csv_info.setWordWrap(True)
        self.csv_info.setStyleSheet(
            "background:#151b22;color:#c9d4df;border:1px solid #303946;"
            "border-radius:8px;padding:6px 8px;font-size:12px;"
        )
        cv.addWidget(self.csv_info)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._slider_changed)
        cv.addWidget(self.slider)
        split.addWidget(center)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0,0,0,0)
        self.zone_box = QGroupBox("Zones")
        zv = QVBoxLayout(self.zone_box)

        tools = QHBoxLayout()
        self.shape = QComboBox()
        self.shape.addItems([
            "Rectangle","Square","Circle","Ellipse","Triangle","Polygon","Free-hand"
        ])
        self.new_zone = QPushButton("+ New Zone")
        self.new_zone.setCheckable(True)
        self.new_zone.toggled.connect(self._new_zone_toggled)
        clear = QPushButton("Clear All")
        clear.clicked.connect(self._clear_zones)
        tools.addWidget(self.shape, 1)
        tools.addWidget(self.new_zone)
        tools.addWidget(clear)
        zv.addLayout(tools)

        self.tree = ZoneLayerTree()
        self.tree.setMaximumHeight(360)
        self.tree.itemChanged.connect(self._tree_item_changed)
        self.tree.itemClicked.connect(self._tree_item_clicked)
        self.tree.itemDoubleClicked.connect(self._tree_double)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.structureChanged.connect(self._tree_structure_changed)
        zv.addWidget(self.tree)

        hint = QLabel(
            "Check/Ctrl-select Zones → right-click Group Selected. "
            "Delete removes the selected Zone/Group. Grouped Zones share one color "
            "and CSV writes the Group name. This page reads CSV directly; Keypoint JSON is optional."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8f9aa9;font-size:11px;")
        zv.addWidget(hint)
        rv.addWidget(self.zone_box)

        save_layout = QPushButton("Save Zone Preview")
        save_layout.clicked.connect(self._save_current_layout)
        self.apply_csv = QPushButton("Apply Zones → Current CSV")
        self.apply_csv.setToolTip("Replaces this CSV and invalidates matching arena summaries.")
        self.apply_csv.clicked.connect(self._apply_current_csv)
        save_config = QPushButton("Save Configuration As…")
        save_config.setObjectName("primary")
        save_config.clicked.connect(self._save_configuration_as)
        rv.addWidget(save_config)
        rv.addWidget(QLabel("Save revised zones and an ROI time summary; tracking is reused."))
        export_trace = QPushButton("Export trajectory PNG…")
        export_trace.clicked.connect(self._export_trajectory)
        rv.addWidget(export_trace)
        export_heatmap = QPushButton("Export occupancy heat map…")
        export_heatmap.clicked.connect(self._export_occupancy)
        rv.addWidget(export_heatmap)
        rv.addWidget(save_layout)
        rv.addWidget(self.apply_csv)
        rv.addStretch(1)
        split.addWidget(right)

        split.setSizes([280, 900, 390])
        root.addWidget(split, 1)

    # ---------- jobs/video ----------
    def _sync_mode_from_video(self, index):
        # Folder ↔ folder and single ↔ single. Keep both inputs consistent.
        self.scan_btn.setText("Open Results" if int(index) == 1 else "Scan / Pair by Name")
        self.csv_mode.blockSignals(True)
        self.csv_mode.setCurrentIndex(int(index))
        self.csv_mode.blockSignals(False)
        if int(index) == 0:
            self.video_edit.setPlaceholderText("Choose a folder of videos")
            self.csv_edit.setPlaceholderText("Choose a folder of CSV files")
        else:
            self.video_edit.setPlaceholderText("Choose one video")
            self.csv_edit.setPlaceholderText("Choose one CSV")

    def _sync_mode_from_csv(self, index):
        self.scan_btn.setText("Open Results" if int(index) == 1 else "Scan / Pair by Name")
        self.video_mode.blockSignals(True)
        self.video_mode.setCurrentIndex(int(index))
        self.video_mode.blockSignals(False)
        if int(index) == 0:
            self.video_edit.setPlaceholderText("Choose a folder of videos")
            self.csv_edit.setPlaceholderText("Choose a folder of CSV files")
        else:
            self.video_edit.setPlaceholderText("Choose one video")
            self.csv_edit.setPlaceholderText("Choose one CSV")

    def _pick_video_input(self):
        if self.video_mode.currentIndex() == 0:
            p = QFileDialog.getExistingDirectory(
                self, "Choose Video Folder", self.ctx.recent.get("zone_csv_video", "") or ""
            )
        else:
            p, _ = QFileDialog.getOpenFileName(
                self, "Choose Video", self.ctx.recent.get("zone_csv_video", "") or "",
                "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.wmv *.mpg *.mpeg);;All Files (*)",
            )
        if p:
            self.video_edit.setText(p)
            if self.video_mode.currentIndex() == 0 and not self.csv_edit.text().strip():
                # Batch outputs commonly keep videos/CSVs under one root.
                self.csv_edit.setText(p)
            elif self.video_mode.currentIndex() == 1 and not self.csv_edit.text().strip():
                vp = Path(p)
                candidates = [
                    vp.with_name(vp.stem + "_CSV.csv"),
                    vp.with_suffix(".csv"),
                ]
                match = next((q for q in candidates if q.is_file()), None)
                if match is not None:
                    self.csv_edit.setText(str(match))

    def _pick_csv_input(self):
        if self.csv_mode.currentIndex() == 0:
            p = QFileDialog.getExistingDirectory(
                self, "Choose CSV Folder", self.ctx.recent.get("zone_csv_csv", "") or ""
            )
        else:
            p, _ = QFileDialog.getOpenFileName(
                self, "Choose CSV", self.ctx.recent.get("zone_csv_csv", "") or "",
                "CSV (*.csv);;All Files (*)",
            )
        if p:
            self.csv_edit.setText(p)

    def scan(self):
        video_src = self.video_edit.text().strip()
        csv_src = self.csv_edit.text().strip()
        if not video_src or not Path(video_src).exists():
            QMessageBox.warning(self, "Video Input", "Choose a valid video or video folder.")
            return
        if not csv_src or not Path(csv_src).exists():
            QMessageBox.warning(self, "CSV Input", "Choose a valid CSV or CSV folder.")
            return

        self._stash_current()
        self.job_index = -1
        self.jobs = scan_zone_jobs(
            video_src,
            csv_src,
            video_folder=self.video_mode.currentIndex() == 0,
            csv_folder=self.csv_mode.currentIndex() == 0,
        )
        self.ctx.recent.remember_path("zone_csv_video", video_src)
        self.ctx.recent.remember_path("zone_csv_csv", csv_src)

        self.list.blockSignals(True)
        self.list.clear()
        for job in self.jobs:
            self.list.addItem(job.name)
        self.list.blockSignals(False)

        self.job_info.setText(f"Found {len(self.jobs)} matched pair(s).")
        self.list.setCurrentRow(0 if self.jobs else -1)

        if not self.jobs:
            self._close_video()
            QMessageBox.information(
                self,
                "No matching pairs",
                "No same-name Video / CSV pairs were found.",
            )

    @staticmethod
    def _pair_revision(job):
        try:
            files = (job.video_path.stat(), job.csv_path.stat())
        except OSError:
            return None
        return tuple((f.st_dev, f.st_ino, f.st_size, f.st_mtime_ns) for f in files)

    def _stash_current(self):
        job = self.current_job()
        if job is not None and self._loaded_revision is not None:
            self._cache[job.video_path, job.csv_path] = (
                self._loaded_revision, self.canvas.get_zones(), self.calibration, self.ezm_layout)

    def current_job(self) -> Optional[ZoneJob]:
        return self.jobs[self.job_index] if 0 <= self.job_index < len(self.jobs) else None

    def _job_changed(self, row):
        self._stash_current(); self._close_video(); self.job_index = int(row)
        job = self.current_job()
        if job is None: return
        self._loaded_revision = self._pair_revision(job)
        cached = self._cache.pop((job.video_path, job.csv_path), None)
        from_cache = cached and cached[0] == self._loaded_revision
        self._open_video(job.video_path)
        try:
            self.overlay = CsvOverlayStore(job.csv_path, self.frame_count)
        except Exception as exc:
            self.overlay = None
            self.ctx.log_line(f"Could not load CSV overlay {job.csv_path.name}: {exc}", "warning")
        payload = None
        if from_cache:
            _, zones, self.calibration, self.ezm_layout = cached
            zone_source = "session"
        else:
            text = self.overlay.zone_layout_json if self.overlay is not None else _read_zone_layout_text(job.csv_path)
            payload = _parse_zone_layout(text)
            zones = _zones_from_payload(payload)
            zone_source = "CSV" if zones else "none"

        self.canvas.zones = [z.clone() for z in zones]
        self.selected_ids = set(); self.canvas.set_zone_selection_ids(set(), -1, False)
        self._refresh_tree()
        self._show_frame(0)
        self._load_arena()
        self._load_ezm(payload)
        kp = "yes" if self.overlay is not None and self.overlay.has_keypoints else "no / legacy CSV"
        self.job_info.setText(
            f"Video: {job.video_path.name}\nCSV: {job.csv_path.name}\n"
            f"Zones: {len(self.canvas.zones)} ({zone_source})\nPose columns: {kp}"
        )

    def _load_ezm(self, payload):
        if isinstance(payload, dict) and "ezm" in payload:
            try:
                self.ezm_layout = EzmLayout(payload["ezm"])
                frame = self.current_frame_bgr
                if frame is None or not np.array_equal(self.ezm_layout.size, frame.shape[1::-1]):
                    self._replace_ezm_zones([])
                else:
                    self._replace_ezm_zones(self.ezm_layout.zones())
            except (ValueError, TypeError, KeyError, OverflowError, cv2.error) as exc:
                self.ezm_layout = None
                self._replace_ezm_zones([])
                self._update_ezm()
                self.ezm_info.setText(f"Review the saved layout in EZM Setup. {exc}")
                return
        self._update_ezm()

    def _ezm_approved(self, job):
        frame = self.current_frame_bgr
        if job is None or frame is None or not np.array_equal(self.ezm_layout.size, frame.shape[1::-1]):
            return False
        try:
            return self.ezm_layout.data.get("approved_source") == source_signature(job.video_path)
        except OSError:
            return False

    def _update_ezm(self):
        job = self.current_job()
        active = self.ezm_layout is not None
        self.ezm_setup.setEnabled(job is not None and self.current_frame_bgr is not None)
        self.clear_ezm.setVisible(active)
        self.zone_box.setEnabled(not active)
        self.canvas.setEnabled(not active)
        self.apply_csv.setEnabled(not active)
        self.apply_center.setEnabled(not active and self.calibration is not None)
        if active:
            message = "Review the layout in EZM Setup before scoring this video."
            if self._ezm_approved(job):
                message = "Layout approved. Use Save Configuration As to score this CSV."
            self.ezm_info.setText(message)
        else:
            self.ezm_info.clear()
        if self.current_frame_bgr is not None:
            self.canvas.set_frame(self._render_csv_overlay(self.current_frame_bgr, self.current_frame))

    def _replace_ezm_zones(self, zones):
        self.canvas.zones = zones
        self.selected_ids = set()
        self.canvas.set_zone_selection_ids(set(), -1, False)
        self._refresh_tree()
        self.canvas.update()

    def _setup_ezm(self):
        job = self.current_job()
        if job is None or self.current_frame_bgr is None:
            return
        self.new_zone.setChecked(False)
        self.timer.stop()
        self.play.setText("▶")
        dialog = EzmDialog(self, str(job.video_path), self.ezm_layout)
        if dialog.exec_():
            if self.ezm_layout is None and self.canvas.zones and QMessageBox.question(
                self, "Replace working zones?",
                "Replace the current working zones with the EZM sectors? The source CSV will be preserved.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) != QMessageBox.Yes:
                return
            self.ezm_layout = dialog.layout_result
            self._replace_ezm_zones(self.ezm_layout.zones())
            self.show_grid.setChecked(False)
            self._update_ezm()

    def _clear_ezm(self):
        if QMessageBox.question(
            self, "Clear EZM Zones", "Clear the working EZM layout for this item?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        self.ezm_layout = None
        self._replace_ezm_zones([])
        self._update_ezm()

    def _load_arena(self):
        if self.current_frame_bgr is None:
            return
        issue = ""
        if self.calibration is None and self.overlay:
            metadata = self.overlay.zone_calibration_json or self.overlay.calibration_json
            if metadata:
                try:
                    cal = Calibration(json.loads(metadata))
                    if not np.array_equal(cal.size, self.current_frame_bgr.shape[1::-1]):
                        raise ValueError("Saved dimensions differ from this video.")
                    self.calibration = cal
                except (KeyError, TypeError, ValueError, OverflowError, cv2.error) as exc:
                    issue = f"Review calibration in Arena Setup. {exc}"
        self.show_grid.setChecked(self.calibration is not None)
        self._update_grid()
        if issue:
            self.arena_info.setText(issue)

    def _setup_arena(self):
        job = self.current_job()
        if job is None or self.current_frame_bgr is None:
            return
        self.new_zone.setChecked(False)
        self.timer.stop()
        self.play.setText("▶")
        dialog = ArenaDialog(self, str(job.video_path), self.calibration.data if self.calibration else None,
                             fixed_video=True)
        if dialog.exec_():
            self.calibration = Calibration(dialog.calibration)
            self.show_grid.setChecked(True)
            self._update_grid()

    def _update_grid(self):
        cal = self.calibration
        self.arena_setup.setEnabled(self.current_frame_bgr is not None)
        self.apply_center.setEnabled(cal is not None and self.ezm_layout is None)
        self.show_grid.setEnabled(cal is not None)
        self.grid_spacing.setEnabled(cal is not None)
        self.canvas.arena_grid_label = ""
        self.canvas.arena_grid_segments = []
        self.canvas.arena_center_preview = None
        info = "Confirm floor dimensions and corners in Arena Setup."
        if cal is not None:
            info = (f"Arena {cal.width:g} × {cal.height:g} cm\n"
                    f"Center {cal.width - 2 * cal.border:g} × {cal.height - 2 * cal.border:g} cm\n"
                    f"Inset {cal.border:g} cm from each wall")
            if self.show_grid.isChecked():
                spacing = self.grid_spacing.value()
                try:
                    self.canvas.arena_grid_segments = cal.grid_segments(spacing)
                    self.canvas.arena_center_preview = cal.polygons()[0]
                    cols = math.ceil(cal.width / spacing)
                    rows = math.ceil(cal.height / spacing)
                    info += f"\nGrid {cols} columns × {rows} rows (edge cells may be smaller)"
                    self.canvas.arena_grid_label = f"Grid {spacing:g} cm | OFT center in green"
                except ValueError as exc:
                    info += f"\n{exc}"
        self.arena_info.setText(info)
        self.canvas.update()

    def _apply_center(self):
        if self.calibration is None or self.ezm_layout is not None:
            return
        self.new_zone.setChecked(False)
        center = decode_zone_layout(self.calibration.layout())[0]
        zones = self.canvas.zones
        zones[:] = [center] + [z for z in zones if z.zone_id != center.zone_id]
        self.selected_ids = {center.zone_id}
        self.canvas.set_zone_selection_ids(self.selected_ids, 0, False)
        self.canvas._emit_zones_changed()
        self.canvas.update()

    def _open_video(self, path: Path):
        self.fps = 0.0
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            QMessageBox.critical(self, "Video", f"Cannot open {path}"); self.cap = None; return
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(self.fps) or self.fps <= 0:
            QMessageBox.critical(self, "Video", "Video frame rate is unavailable; ROI time totals cannot be calculated.")
            self.cap.release(); self.cap = None; return
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.current_frame = 0
        self._next_decode_idx = 0
        self.slider.blockSignals(True); self.slider.setRange(0, max(0, self.frame_count - 1)); self.slider.setValue(0); self.slider.blockSignals(False)

    def _close_video(self):
        self.timer.stop(); self.play.setText("▶")
        self.current_frame_bgr = None
        self.canvas.frame_bgr = None
        self.calibration = None
        self.ezm_layout = None
        self.show_grid.setChecked(False)
        self._update_grid()
        self._update_ezm()
        self.overlay = None
        self._next_decode_idx = 0
        if self.cap is not None:
            self.cap.release(); self.cap = None

    def _render_csv_overlay(self, frame, idx):
        disp = frame.copy()
        store = self.overlay
        if store is None or not store.available(idx):
            self.csv_info.setText("CSV overlay: no row for this frame")
            return disp

        detected = bool(store.detected[idx])
        cx, cy = [float(v) for v in store.center[idx]]
        heading = float(store.heading[idx])
        speed = float(store.speed[idx])
        conf = float(store.box_conf[idx])
        zone = str(store.zone[idx] or "")
        kxy, kcf = store.pose(idx)

        if detected and kxy is not None:
            draw_pose(disp, kxy, kcf, 0.20, True, True, False)
        traj = store.trajectory(idx, 200)
        if traj:
            draw_trajectory(disp, traj, max_len=200)
        center = None
        if detected and math.isfinite(cx) and math.isfinite(cy):
            center = np.asarray([cx, cy], dtype=np.float32)
            cv2.circle(disp, (int(round(cx)), int(round(cy))), 6, (0,255,255), -1, cv2.LINE_AA)
            cv2.putText(disp, "center", (int(round(cx))+8, int(round(cy))-8),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,255), 2, cv2.LINE_AA)
        if center is not None and math.isfinite(heading):
            draw_heading_arrow(disp, center, heading, length=50)
        draw_status_badge(
            disp, detected=detected, box_conf=conf if math.isfinite(conf) else 0.0,
            metrics=None, standing_enabled=False, frame_idx=idx,
        )

        speed_text = f"{speed:.2f} px/s" if math.isfinite(speed) else "-"
        heading_text = f"{heading:.1f}°" if math.isfinite(heading) else "-"
        info = (f"CSV · detected={'yes' if detected else 'no'} · speed={speed_text} · "
                f"heading={heading_text} · zone={zone or '-'}")
        if self.ezm_layout is not None and np.array_equal(self.ezm_layout.size, frame.shape[1::-1]):
            label = self.ezm_layout.classify(cx, cy) if center is not None else "Missing"
            info += f" · EZM preview: {label}"
        self.csv_info.setText(info)
        return disp

    def _show_frame(self, idx):
        if self.cap is None: return
        idx = max(0, min(max(0, self.frame_count - 1), int(idx)))
        # Normal playback stays sequential and avoids expensive seek on every frame.
        if idx != self._next_decode_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if not ok: return
        self._next_decode_idx = idx + 1
        self.current_frame = idx; self.current_frame_bgr = frame
        disp = self._render_csv_overlay(frame, idx)
        self.canvas.set_frame(disp)
        self.canvas.set_edit_enabled(False)
        self.frame_label.setText(f"Frame {idx + 1}/{max(1, self.frame_count)}")
        self.slider.blockSignals(True); self.slider.setValue(idx); self.slider.blockSignals(False)

    def _slider_changed(self, value):
        self.timer.stop(); self.play.setText("▶"); self._show_frame(value)

    def _step(self, delta):
        self.timer.stop(); self.play.setText("▶"); self._show_frame(self.current_frame + int(delta))

    def _toggle_play(self):
        if self.cap is None: return
        if self.timer.isActive(): self.timer.stop(); self.play.setText("▶")
        else: self.timer.start(max(1, int(round(1000 / max(self.fps, 1.0))))); self.play.setText("⏸")

    def _advance(self):
        if self.current_frame + 1 >= self.frame_count:
            self.timer.stop(); self.play.setText("▶"); return
        self._show_frame(self.current_frame + 1)

    # ---------- Zone create/edit ----------
    def _next_zone_color(self):
        used = {tuple(z.color) for z in self.canvas.zones}
        for c in ZONE_COLORS:
            if tuple(c) not in used: return tuple(c)
        i = 0
        while True:
            h = (0.07 + i * 0.618033988749895) % 1.0
            c = tuple(int(round(x * 255)) for x in colorsys.hsv_to_rgb(h, .65, .95))
            if c not in used: return c
            i += 1

    def _new_zone_toggled(self, checked):
        if checked:
            if self.canvas.frame_bgr is None:
                self.new_zone.setChecked(False); return
            self.selected_ids = set(); self.canvas.select_zone(-1, False)
            self.canvas.set_zone_params(self.shape.currentText(), self.canvas.next_unique_zone_name(), self._next_zone_color(), self.default_alpha)
            self.canvas.set_zone_drawing_enabled(True)
        else:
            self.canvas.set_zone_drawing_enabled(False)

    def _zone_created(self):
        self.new_zone.blockSignals(True); self.new_zone.setChecked(False); self.new_zone.blockSignals(False)
        self.canvas.set_zone_drawing_enabled(False)
        idx = self.canvas.selected_zone_index()
        if 0 <= idx < len(self.canvas.zones):
            zone_id = str(self.canvas.zones[idx].zone_id)
            # Use immutable zone_id rather than a delayed list index. This fixes
            # a real crash path when the Layer tree refreshes/reorders before
            # the editor opens.
            QTimer.singleShot(0, lambda zid=zone_id: self._edit_zone(zid))

    def _clear_zones(self):
        if not self.canvas.zones: return
        if QMessageBox.question(self, "Clear Zones", "Delete all Zones for this item?") != QMessageBox.Yes: return
        self.canvas.clear_zones(); self.selected_ids = set(); self._refresh_tree()

    def _make_color_swatch_host(self, rgb, tooltip, callback):
        r, g, b = [int(c) for c in rgb]
        host = QWidget()
        host.setStyleSheet("background: transparent;")
        lay = QHBoxLayout(host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.setAlignment(Qt.AlignCenter)

        swatch = QPushButton("")
        swatch.setFixedSize(20, 20)
        swatch.setToolTip(tooltip)
        swatch.setFocusPolicy(Qt.NoFocus)
        try:
            host.setAttribute(Qt.WA_NoMousePropagation, True)
            swatch.setAttribute(Qt.WA_NoMousePropagation, True)
        except Exception:
            pass
        swatch.setStyleSheet(
            "QPushButton{"
            f"background:rgb({r},{g},{b});"
            "border:1px solid rgba(255,255,255,175);"
            "border-radius:5px;padding:0px;margin:0px;min-width:0px;"
            "}"
            "QPushButton:hover{border:2px solid #ffffff;}"
            "QPushButton:pressed{border:2px solid #9fd0ff;}"
        )
        swatch.clicked.connect(callback)
        lay.addWidget(swatch, 0, Qt.AlignCenter)
        return host

    def _change_zone_color(self, zone_id):
        idx = next(
            (i for i,z in enumerate(self.canvas.zones) if z.zone_id == zone_id),
            -1,
        )
        if idx < 0:
            return
        zone = self.canvas.zones[idx]
        r, g, b = [int(c) for c in zone.color]

        # Suspend Tree rebuild BEFORE entering QColorDialog. QColorDialog has a
        # nested event loop, so an older queued refresh could otherwise destroy
        # the swatch while this callback is still active.
        self._suspend_tree_refresh = True
        changed = False
        try:
            color = QColorDialog.getColor(
                QColor(r, g, b), self, "Choose Zone Color"
            )
            if not color.isValid():
                return
            rgb = (color.red(), color.green(), color.blue())
            if zone.group_id:
                for member in self.canvas.zones:
                    if member.group_id == zone.group_id:
                        member.color = rgb
            else:
                zone.color = rgb
            self.canvas._emit_zones_changed()
            changed = True
        finally:
            self._suspend_tree_refresh = False
            self._schedule_tree_refresh()

        if changed:
            self.canvas.update()

    def _change_group_color(self, gid):
        member = next(
            (z for z in self.canvas.zones if z.group_id == gid),
            None,
        )
        if member is not None:
            self._change_zone_color(member.zone_id)

    def _edit_zone(self, zone_id):
        idx = next((i for i,z in enumerate(self.canvas.zones) if z.zone_id == zone_id), -1)
        if idx < 0: return
        z = self.canvas.zones[idx]
        dlg = RegionEditDialog(z, self, "Edit Zone")
        if dialog_exec(dlg) == dlg.Accepted:
            vals = dlg.values(); self.default_alpha = int(vals["alpha"])
            self.canvas.update_zone(idx, **vals)
            # Editing a grouped Zone color updates the whole Group.
            z = self.canvas.zones[idx]
            if z.group_id:
                shared = tuple(z.color)
                for member in self.canvas.zones:
                    if member.group_id == z.group_id: member.color = shared
            self.canvas._emit_zones_changed(); self.canvas.update(); self._refresh_tree()

    def _zones_changed(self, _zones):
        if not self._tree_sync and not self._suspend_tree_refresh:
            self._schedule_tree_refresh()

    # ---------- flat Layer tree/group ----------
    def _group_members(self, gid):
        return {z.zone_id for z in self.canvas.zones if z.group_id == gid}

    def _group_name(self, gid):
        return next((z.group_name for z in self.canvas.zones if z.group_id == gid), "Group")

    def _group_rgb(self, gid):
        member = next(
            (z for z in self.canvas.zones if z.group_id == gid),
            None,
        )
        return tuple(member.color) if member is not None else (79, 140, 255)

    def _group_color(self, gid):
        r, g, b = self._group_rgb(gid)
        return "#{:02x}{:02x}{:02x}".format(r, g, b)

    def _row_bg(self, rgb, mix=.20):
        r, g, b = [int(max(0, min(255, c))) for c in rgb]
        base = (24, 30, 37)
        return QColor(
            int(base[0]*(1-mix)+r*mix),
            int(base[1]*(1-mix)+g*mix),
            int(base[2]*(1-mix)+b*mix),
        )

    def _group_bg(self, gid):
        return self._row_bg(self._group_rgb(gid))

    def _schedule_tree_refresh(self):
        """Defer tree rebuild until the current Qt item signal returns."""
        if self._tree_refresh_pending:
            return
        self._tree_refresh_pending = True
        QTimer.singleShot(0, self._run_scheduled_tree_refresh)

    def _run_scheduled_tree_refresh(self):
        # A color dialog runs a nested Qt event loop. If a refresh was already
        # queued before the swatch click, postpone it until the dialog/click
        # handler is finished so the clicked widget is never destroyed mid-event.
        if self._suspend_tree_refresh:
            QTimer.singleShot(0, self._run_scheduled_tree_refresh)
            return
        self._tree_refresh_pending = False
        if not self._tree_sync:
            self._refresh_tree()

    def _refresh_tree(self):
        self._tree_sync = True
        try:
            self.tree.clear()
            group_items = {}

            for z in self.canvas.zones:
                parent = None
                if z.group_id:
                    if z.group_id not in group_items:
                        g = QTreeWidgetItem()
                        g.setData(0, self.ROLE_KIND, "group")
                        g.setData(0, self.ROLE_GROUP_ID, z.group_id)
                        g.setFlags(
                            Qt.ItemIsEnabled
                            | Qt.ItemIsSelectable
                            | Qt.ItemIsUserCheckable
                            | Qt.ItemIsDragEnabled
                            | Qt.ItemIsDropEnabled
                        )
                        members = self._group_members(z.group_id)
                        g.setCheckState(
                            0,
                            Qt.Checked
                            if members and members.issubset(self.selected_ids)
                            else Qt.Unchecked,
                        )
                        g.setText(1, "  " + (z.group_name or "Group"))
                        g.setForeground(0, QBrush(QColor("#f2f5f8")))
                        g.setForeground(1, QBrush(QColor("#ffffff")))
                        font = g.font(1)
                        font.setBold(True)
                        g.setFont(1, font)

                        rgb = self._group_rgb(z.group_id)
                        row_bg = QBrush(self._group_bg(z.group_id))
                        for col in range(4):
                            g.setBackground(col, row_bg)

                        self.tree.addTopLevelItem(g)
                        swatch_host = self._make_color_swatch_host(
                            rgb,
                            "Change color for every Zone in this Group",
                            lambda _=False, gid=str(z.group_id):
                            self._change_group_color(gid),
                        )
                        self.tree.setItemWidget(g, 2, swatch_host)

                        edit = QPushButton("Edit")
                        edit.setMinimumWidth(74)
                        edit.setFixedHeight(32)
                        edit.setToolTip("Rename Group")
                        edit.setStyleSheet(
                            "QPushButton{"
                            "background:#252f3b;color:#f4f7fb;"
                            "border:1px solid #4b5a6d;border-radius:8px;"
                            "padding:4px 12px;min-width:0px;font-size:13px;font-weight:600;"
                            "}"
                            "QPushButton:hover{background:#303d4c;border-color:#6e8cb1;}"
                        )
                        edit.clicked.connect(
                            lambda _=False, gid=str(z.group_id): self._rename_group(gid)
                        )
                        self.tree.setItemWidget(g, 3, edit)
                        g.setExpanded(True)
                        group_items[z.group_id] = g
                    parent = group_items[z.group_id]

                item = QTreeWidgetItem(parent if parent is not None else self.tree)
                item.setData(0, self.ROLE_KIND, "zone")
                item.setData(0, self.ROLE_ZONE_ID, z.zone_id)
                item.setData(0, self.ROLE_GROUP_ID, z.group_id)
                item.setFlags(
                    Qt.ItemIsEnabled
                    | Qt.ItemIsSelectable
                    | Qt.ItemIsUserCheckable
                    | Qt.ItemIsDragEnabled
                )
                item.setCheckState(
                    0,
                    Qt.Checked if z.zone_id in self.selected_ids else Qt.Unchecked,
                )
                item.setText(1, "  " + z.label)
                item.setForeground(0, QBrush(QColor("#f2f5f8")))
                item.setForeground(1, QBrush(QColor("#f2f5f8")))

                rgb = self._group_rgb(z.group_id) if z.group_id else tuple(z.color)
                row_bg = QBrush(
                    self._group_bg(z.group_id) if z.group_id else self._row_bg(rgb)
                )
                for col in range(4):
                    item.setBackground(col, row_bg)

                swatch_host = self._make_color_swatch_host(
                    z.color,
                    "Change Group color" if z.group_id else "Change Zone color",
                    lambda _=False, zid=str(z.zone_id): self._change_zone_color(zid),
                )
                self.tree.setItemWidget(item, 2, swatch_host)

                edit = QPushButton("Edit")
                edit.setMinimumWidth(74)
                edit.setFixedHeight(32)
                edit.setStyleSheet(
                    "QPushButton{"
                    "background:#252f3b;color:#f4f7fb;"
                    "border:1px solid #4b5a6d;border-radius:8px;"
                    "padding:4px 12px;min-width:0px;font-size:13px;font-weight:600;"
                    "}"
                    "QPushButton:hover{background:#303d4c;border-color:#6e8cb1;}"
                )
                edit.clicked.connect(
                    lambda _=False, zid=str(z.zone_id): self._edit_zone(zid)
                )
                self.tree.setItemWidget(item, 3, edit)

            self.tree.expandAll()
        finally:
            self._tree_sync = False

    def _item_kind(self, item): return item.data(0, self.ROLE_KIND) if item else None
    def _item_zone_id(self, item): return str(item.data(0, self.ROLE_ZONE_ID) or "") if item else ""
    def _item_group_id(self, item): return str(item.data(0, self.ROLE_GROUP_ID) or "") if item else ""

    def _tree_item_changed(self, item, column):
        if self._tree_sync or column != 0: return
        checked = item.checkState(0) == Qt.Checked
        ids = self._group_members(self._item_group_id(item)) if self._item_kind(item) == "group" else {self._item_zone_id(item)}
        # Child checkbox inside a Group means the whole Group selection.
        if self._item_kind(item) == "zone":
            gid = self._item_group_id(item)
            if gid: ids = self._group_members(gid)
        if checked: self.selected_ids.update(ids)
        else: self.selected_ids.difference_update(ids)
        primary = next((i for i,z in enumerate(self.canvas.zones) if z.zone_id in ids), -1)
        self.canvas.set_zone_selection_ids(self.selected_ids, primary, False)
        self._schedule_tree_refresh()

    def _tree_item_clicked(self, item, column):
        if item is None: return
        # Checkbox column is already handled by itemChanged. Re-running the
        # click handler here would rebuild the tree twice in one Qt event.
        if column == 0:
            return
        mods = QApplication.keyboardModifiers()
        ids = self._group_members(self._item_group_id(item)) if self._item_kind(item) == "group" else {self._item_zone_id(item)}
        if self._item_kind(item) == "zone" and self._item_group_id(item): ids = self._group_members(self._item_group_id(item))
        if mods & Qt.ControlModifier:
            if ids.issubset(self.selected_ids): self.selected_ids.difference_update(ids)
            else: self.selected_ids.update(ids)
        else:
            self.selected_ids = set(ids)
        primary = next((i for i,z in enumerate(self.canvas.zones) if z.zone_id in ids), -1)
        self.canvas.set_zone_selection_ids(self.selected_ids, primary, False)
        self._schedule_tree_refresh()

    def _canvas_selection_changed(self, index):
        self.selected_ids = set(self.canvas.zone_selected_ids)
        if not self._suspend_tree_refresh:
            self._schedule_tree_refresh()

    def _next_group_name(self):
        used = {(z.group_name or "").casefold() for z in self.canvas.zones if z.group_name}
        n = 1
        while f"group {n:02d}" in used: n += 1
        return f"Group {n:02d}"

    def _group_selected(self):
        if self.ezm_layout is not None:
            return
        ids = set(self.selected_ids)
        if len(ids) < 2: return
        existing = []
        for z in self.canvas.zones:
            if z.zone_id in ids and z.group_id and z.group_id not in existing: existing.append(z.group_id)
        if existing:
            gid = existing[0]; name = self._group_name(gid)
            # Include all members of selected existing Groups.
            for egid in existing: ids.update(self._group_members(egid))
        else:
            gid = f"group_{uuid.uuid4().hex[:12]}"; name = self._next_group_name()
        top = next((z for z in self.canvas.zones if z.zone_id in ids and (z.group_id == gid or not existing)), None)
        if top is None: top = next((z for z in self.canvas.zones if z.zone_id in ids), None)
        shared = tuple(top.color) if top is not None else (255,82,82)
        for z in self.canvas.zones:
            if z.zone_id in ids:
                z.group_id = gid; z.group_name = name; z.color = shared
        self.selected_ids = ids; self.canvas.set_zone_selection_ids(ids, next((i for i,z in enumerate(self.canvas.zones) if z.zone_id in ids), -1), False)
        self.canvas._emit_zones_changed(); self.canvas.update(); self._refresh_tree()

    def _ungroup(self, gid):
        ids = self._group_members(gid)
        for z in self.canvas.zones:
            if z.group_id == gid: z.group_id = ""; z.group_name = ""
        self.selected_ids = ids; self.canvas._emit_zones_changed(); self.canvas.update(); self._refresh_tree()

    def _prompt_name(self, title, label, current):
        dlg = QDialog(self); dlg.setWindowTitle(title); dlg.setMinimumWidth(460)
        dlg.setStyleSheet("""
            QDialog { background:#171c23; color:#f2f5f8; }
            QLabel { color:#f2f5f8; }
            QLineEdit { background:#222a34; color:#ffffff; border:1px solid #536278; border-radius:8px; padding:8px 10px; font-size:14px; }
        """)
        root = QVBoxLayout(dlg); root.addWidget(QLabel(label))
        edit = QLineEdit(str(current or "")); edit.selectAll(); edit.setMinimumHeight(38); root.addWidget(edit)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept); buttons.rejected.connect(dlg.reject); root.addWidget(buttons)
        edit.setFocus()
        if dlg.exec_() != QDialog.Accepted: return None
        return edit.text().strip()

    def _rename_group(self, gid):
        old = self._group_name(gid)
        text = self._prompt_name("Rename Group", "Group name", old)
        if text is None or not text.strip(): return
        text = text.strip()
        for z in self.canvas.zones:
            if z.group_id == gid: z.group_name = text
        self.canvas._emit_zones_changed(); self._refresh_tree()

    def _tree_menu(self, pos):
        item = self.tree.itemAt(pos); menu = QMenu(self)
        if len(self.selected_ids) >= 2:
            a = menu.addAction("Group Selected"); a.triggered.connect(self._group_selected)
            menu.addSeparator()
        if item is not None and self._item_kind(item) == "group":
            gid = self._item_group_id(item)
            a = menu.addAction("Rename Group"); a.triggered.connect(lambda _=False,g=gid:self._rename_group(g))
            a = menu.addAction("Ungroup"); a.triggered.connect(lambda _=False,g=gid:self._ungroup(g))
            menu.addSeparator()
            group_ids = set(self._group_members(gid))
            a = menu.addAction("Delete Group Zones"); a.triggered.connect(lambda _=False, ids=group_ids: self._delete_zone_ids(ids))
        elif item is not None and self._item_kind(item) == "zone":
            zid = self._item_zone_id(item)
            a = menu.addAction("Edit Zone"); a.triggered.connect(lambda _=False,z=zid:self._edit_zone(z))
            gid = self._item_group_id(item)
            if gid:
                menu.addSeparator(); a = menu.addAction("Rename Group"); a.triggered.connect(lambda _=False,g=gid:self._rename_group(g))
                a = menu.addAction("Ungroup"); a.triggered.connect(lambda _=False,g=gid:self._ungroup(g))
            menu.addSeparator()
            a = menu.addAction("Delete Zone"); a.triggered.connect(lambda _=False, z=zid: self._delete_zone_ids({z}))
        if menu.actions(): menu.exec_(self.tree.viewport().mapToGlobal(pos))

    def _tree_double(self, item, column):
        if column != 1: return
        if self._item_kind(item) == "group": self._rename_group(self._item_group_id(item))
        elif self._item_kind(item) == "zone": self._edit_zone(self._item_zone_id(item))

    def _tree_structure_changed(self):
        if self._tree_sync: return
        by_id = {z.zone_id:z for z in self.canvas.zones}; order = []; seen = set()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if self._item_kind(top) == "group":
                gid = self._item_group_id(top); name = top.text(1).strip() or "Group"
                children = []
                def collect(item):
                    if self._item_kind(item) == "zone": children.append(self._item_zone_id(item)); return
                    for j in range(item.childCount()): collect(item.child(j))
                collect(top)
                shared = next((tuple(by_id[zid].color) for zid in children if zid in by_id), (255,82,82))
                for zid in children:
                    if zid in by_id and zid not in seen:
                        z = by_id[zid]; z.group_id = gid; z.group_name = name; z.color = shared; order.append(z); seen.add(zid)
            else:
                zid = self._item_zone_id(top)
                if zid in by_id and zid not in seen:
                    z = by_id[zid]; z.group_id = ""; z.group_name = ""; order.append(z); seen.add(zid)
        for z in self.canvas.zones:
            if z.zone_id not in seen: order.append(z)
        self.canvas.zones = order; self.canvas._emit_zones_changed(); self.canvas.update(); self._refresh_tree()

    def _delete_zone_ids(self, ids):
        ids = {str(zid) for zid in (ids or set()) if zid}
        if not ids:
            return
        self.canvas.zones = [
            z for z in self.canvas.zones if z.zone_id not in ids
        ]
        self.selected_ids.difference_update(ids)
        self.canvas.set_zone_selection_ids(self.selected_ids, -1, False)
        self.canvas._emit_zones_changed()
        self.canvas.update()
        self._schedule_tree_refresh()

    def _delete_selected_zones(self):
        """Delete the current Layer selection, matching Tracker's Delete key."""
        if self.ezm_layout is not None:
            return
        ids = set(self.selected_ids)
        if not ids:
            item = self.tree.currentItem()
            if item is not None:
                if self._item_kind(item) == "group":
                    ids = self._group_members(self._item_group_id(item))
                elif self._item_kind(item) == "zone":
                    zid = self._item_zone_id(item)
                    if zid:
                        ids = {zid}
        self._delete_zone_ids(ids)

    # ---------- save/apply ----------
    def _export_occupancy(self):
        job = self.current_job()
        title = "Export occupancy heat map"
        if job is None or self.overlay is None or self.cap is None:
            QMessageBox.warning(self, title, "Open a matching video and tracking CSV with a valid frame rate.")
            return
        try:
            result = self.overlay.occupancy(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                                            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT), self.fps)
            parent = QFileDialog.getExistingDirectory(self, "Choose output folder", str(job.csv_path.parent))
            if not parent:
                return
            recording = job.csv_path.stem.removesuffix("_CSV")
            base = f"{recording}_occupancy"
            destination = Path(parent) / base
            number = 1
            while destination.exists() or destination.is_symlink():
                number += 1
                destination = Path(parent) / f"{base}_{number}"
            if number > 1 and QMessageBox.question(
                self, title, f"{base} already exists. Save to {destination.name}?"
            ) != QMessageBox.Yes:
                return
            save_occupancy(result, recording, destination)
            QMessageBox.information(self, title, f"Saved heat map and cell values to {destination}")
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, title, str(exc))

    def _export_trajectory(self):
        job = self.current_job()
        if job is None or self.overlay is None or self.cap is None:
            QMessageBox.warning(self, "Trajectory", "Open a matching video and tracking CSV first.")
            return
        target = job.csv_path.with_name(f"{job.csv_path.stem}_trajectory.png")
        filename, _ = QFileDialog.getSaveFileName(self, "Export trajectory", str(target), "PNG (*.png)")
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".png":
            QMessageBox.warning(self, "Trajectory", "Choose a filename ending in .png.")
            return
        try:
            figure = self.overlay.trajectory_figure(int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                                    int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                figure.savefig(tmp_path, format="png", dpi=150)
                os.replace(tmp_path, path)
            finally:
                tmp_path.unlink(missing_ok=True)
            self.ctx.log_line(f"Saved trajectory to {path}", "info")
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.critical(self, "Export trajectory", str(exc))

    def _remove_legacy_zone_sidecars(self, job):
        """Delete sidecars produced by older versions that V18 no longer uses."""
        for path in (
            job.zones_path,
            job.csv_path.with_name(job.csv_path.stem + ".before_zones.csv"),
        ):
            try:
                Path(path).unlink(missing_ok=True)
            except Exception:
                pass

    def _save_current_layout(self):
        """Keep Zones in memory and save only the requested PNG reference."""
        job = self.current_job()
        if job is None:
            return

        zones = self.canvas.get_zones()
        if self.ezm_layout is None:
            self._remove_legacy_zone_sidecars(job)

        frame = (
            None
            if self.current_frame_bgr is None
            else self.current_frame_bgr.copy()
        )
        if frame is not None and zones:
            if save_zone_reference_image(
                job.zones_preview_path,
                frame,
                zones,
            ):
                self.ctx.log_line(
                    f"Saved Zone reference image: {job.zones_preview_path}",
                    "ok",
                )
            else:
                self.ctx.log_line(
                    "Could not save Zone reference image.",
                    "warning",
                )

    def _save_configuration_as(self):
        job = self.current_job()
        if job is None:
            return
        if self.ezm_layout is not None and not self._ezm_approved(job):
            QMessageBox.warning(self, "EZM Setup", "Review the layout in EZM Setup before scoring this video.")
            return
        if not self.canvas.zones:
            QMessageBox.warning(self, "Zones", "Create at least one Zone before saving a configuration.")
            return
        number = 1
        suggested = job.csv_path.with_name(f"{job.csv_path.stem}_zones_{number:02d}.csv")
        while suggested.exists():
            number += 1
            suggested = job.csv_path.with_name(f"{job.csv_path.stem}_zones_{number:02d}.csv")
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Configuration As", str(suggested), "CSV (*.csv)",
            options=QFileDialog.DontConfirmOverwrite,
        )
        if not filename:
            return
        destination = Path(filename)
        if destination.suffix.lower() != ".csv":
            destination = destination.with_suffix(".csv")
        if destination.resolve() == job.csv_path.resolve() or (destination.exists() and os.path.samefile(destination, job.csv_path)):
            QMessageBox.warning(self, "Save Configuration", "Choose a different file to preserve the source CSV.")
            return
        existing = [p.name for p in (destination, zone_summary_path(destination)) if p.exists()]
        if existing and QMessageBox.question(
            self, "Replace configuration?", f"Replace {', '.join(existing)}?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        if self.ezm_layout is not None and not self._ezm_approved(job):
            QMessageBox.warning(self, "EZM Setup", "The video changed. Review the layout again in EZM Setup.")
            return
        try:
            assigned, detected = apply_zones_to_csv(
                job.csv_path, self.canvas.get_zones(), destination, fps=self.fps,
                calibration=self.calibration, ezm_layout=self.ezm_layout,
            )
            self.ctx.log_line(f"Saved zone configuration: {destination} ({assigned}/{detected})", "ok")
            QMessageBox.information(self, "Configuration saved", f"Saved {destination}\nROI time summary: {zone_summary_path(destination).name}\nOriginal tracking results remain active.")
        except Exception as exc:
            QMessageBox.critical(self, "Save Configuration", str(exc))

    def _apply_current_csv(self):
        job = self.current_job()
        if job is None: return
        if self.ezm_layout is not None:
            return
        if not self.canvas.zones:
            QMessageBox.warning(self, "Zones", "Create at least one Zone before applying to CSV."); return
        try:
            self._save_current_layout()
            assigned, detected = apply_zones_to_csv(
                job.csv_path,
                self.canvas.get_zones(),
                fps=self.fps, calibration=self.calibration,
            )
            self._loaded_revision = self._pair_revision(job)
            try:
                self.overlay = CsvOverlayStore(job.csv_path, self.frame_count)
                self._show_frame(self.current_frame)
            except Exception as exc:
                self.ctx.log_line(
                    f"CSV updated, but preview overlay reload failed: {exc}",
                    "warning",
                )
            QMessageBox.information(
                self,
                "Completed",
                f"Updated {job.csv_path.name}\n"
                f"Assigned to Zone/Group: {assigned}/{detected} detected rows\n"
                f"ROI time summary: {zone_summary_path(job.csv_path).name}\n"
                f"Saved: {job.zones_preview_path.name}",
            )
            self.ctx.log_line(
                f"Zone CSV updated: {job.csv_path} ({assigned}/{detected})",
                "ok",
            )
        except Exception as e:
            QMessageBox.critical(self, "Apply Zones", str(e)); self.ctx.log_line(str(e), "error")

    def _setup_shortcuts(self):
        self._shortcuts = []
        def add(seq, fn):
            s = QShortcut(QKeySequence(seq), self); s.activated.connect(fn); self._shortcuts.append(s)
        add("Space", self._toggle_play); add("A", lambda:self._step(-1)); add("D", lambda:self._step(1)); add("Delete", self._delete_selected_zones); add("Ctrl+G", self._group_selected); add("Ctrl+S", self._save_current_layout)

    def receive_handoff(self, payload):
        data = getattr(payload, "data", {}) or {}
        video, csv_path = data.get("video_path"), data.get("csv_path")
        if video and csv_path:
            self.video_mode.setCurrentIndex(1)
            self.csv_mode.setCurrentIndex(1)
            self.video_edit.setText(str(video))
            self.csv_edit.setText(str(csv_path))
            self.scan()
            return
        if "pairs" in data:
            self._stash_current()
            self.job_index = -1
            self.jobs = [ZoneJob(Path(c).stem, Path(c).parent, Path(v), Path(c)) for v, c in data["pairs"]]
            self.list.blockSignals(True)
            self.list.clear()
            self.list.addItems([job.name for job in self.jobs])
            self.list.blockSignals(False)
            self.list.setCurrentRow(0 if self.jobs else -1)
            if not self.jobs:
                self._close_video()
            return
        root = data.get("output_dir") or data.get("batch_output")
        if root and Path(root).exists():
            self.video_mode.setCurrentIndex(0)
            self.csv_mode.setCurrentIndex(0)
            self.video_edit.setText(str(root))
            self.csv_edit.setText(str(root))
            self.scan()

    def shortcuts_help(self):
        return {"Edit Analysis Zones": [("A / D", "Previous / next frame"), ("Space", "Play / pause"), ("Ctrl+G", "Group selected Zones"), ("Ctrl+S", "Save Zone preview image")]}

    def cleanup(self):
        self._stash_current(); self._close_video()
