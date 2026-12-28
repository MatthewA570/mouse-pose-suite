#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Spawned multi-GPU worker for MouseTracker Batch Predict.

Architecture:
- one OS process per accelerator;
- one persistent YOLO model instance per process;
- each process dynamically pulls whole-video jobs from a shared queue;
- decode prefetch runs in a lightweight thread inside that process;
- annotated/raw encoding runs in background threads;
- JSON/CSV stream directly to disk.

This video-level scheduling is the only Batch scheduling mode in V15.
It avoids cross-process frame copies and segment merge/redecode overhead while
letting independent video decode/inference/encode pipelines run concurrently.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import queue
import shutil
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from mouse_pose_suite.common.arena import ArenaCrop, Calibration, Measurements, write_summary
from mouse_pose_suite.common.labels import require_supported_keypoints
from mouse_pose_suite.common.pose_csv import KPT_CSV_HEADER, keypoint_csv_values
from mouse_pose_suite.common.video import frame_rate


DEFAULT_IMGSZ = 1280
DEFAULT_DET_CONF = 0.25
DEFAULT_IOU = 0.70
DEFAULT_KPT_CONF = 0.20

LABELS = [
    "nose tip",
    "right ear",
    "left ear",
    "neck",
    "right side body",
    "left side body",
    "tail base",
    "middle tail",
    "end tail",
]
SKELETON_IDX = [
    (0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5),
    (4, 5), (4, 6), (5, 6), (6, 7), (7, 8),
]
POINT_COLORS = [
    (0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0),
    (0, 128, 255), (255, 0, 0), (0, 0, 255), (255, 255, 255),
    (180, 180, 180),
]
CENTER_IDXS = (3, 4, 5, 6)

BASE_CSV_HEADER = [
    "frame_idx", "time_sec", "time_label", "second_idx", "detected",
    "center_x", "center_y", "heading_deg", "speed_px_s", "box_conf", "zone",
]
CSV_HEADER = BASE_CSV_HEADER + KPT_CSV_HEADER


def _fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:05.2f}"
    return f"{m:02d}:{s:05.2f}"


def _safe_center(kxy, kcf, threshold: float):
    if kxy is None:
        return None
    pts = []
    for idx in CENTER_IDXS:
        ok = kcf is None or (idx < len(kcf) and float(kcf[idx]) >= threshold)
        if ok and idx < len(kxy):
            p = np.asarray(kxy[idx], dtype=np.float32)
            if p.shape[0] >= 2 and np.all(np.isfinite(p[:2])):
                pts.append(p[:2])
    if pts:
        return np.mean(np.asarray(pts, dtype=np.float32), axis=0).astype(np.float32)
    if kcf is None:
        return np.mean(np.asarray(kxy, dtype=np.float32), axis=0).astype(np.float32)
    mask = np.asarray(kcf) >= threshold
    if int(np.sum(mask)) == 0:
        return None
    return np.mean(np.asarray(kxy, dtype=np.float32)[mask], axis=0).astype(np.float32)


def _angle(p1, p2):
    if p1 is None or p2 is None:
        return None
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None
    return math.degrees(math.atan2(dy, dx))


def _heading(kxy, kcf, threshold: float):
    if kxy is None:
        return None

    def visible(idx):
        return kcf is None or (idx < len(kcf) and float(kcf[idx]) >= threshold)

    # neck -> nose
    if visible(0) and visible(3):
        return _angle(np.asarray(kxy[3]), np.asarray(kxy[0]))
    # tail base -> neck
    if visible(6) and visible(3):
        return _angle(np.asarray(kxy[6]), np.asarray(kxy[3]))
    return None


class _TrackerState:
    """Minimal sequential state matching Tracker's center smoothing/speed logic."""
    def __init__(self):
        self.center = None
        self.last_time = None
        self.speed = 0.0
        self.trajectory = deque(maxlen=200)

    def update(self, time_sec: float, kxy, kcf):
        raw = _safe_center(kxy, kcf, DEFAULT_KPT_CONF)
        if raw is None:
            new = self.center
        elif self.center is None:
            new = np.asarray(raw, dtype=np.float32)
        else:
            new = (0.75 * self.center + 0.25 * np.asarray(raw, dtype=np.float32)).astype(np.float32)

        if new is not None and self.center is not None and self.last_time is not None:
            dt = max(1e-6, float(time_sec) - float(self.last_time))
            self.speed = float(np.linalg.norm(new - self.center)) / dt
        else:
            self.speed = 0.0

        self.center = new
        self.last_time = float(time_sec)
        if new is not None:
            self.trajectory.append((float(new[0]), float(new[1])))
        return new


def _extract_single(result, arena=None, crop=None):
    if result is None:
        return None, None, 0.0
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None or getattr(keypoints, "xy", None) is None or len(keypoints.xy) == 0:
        return None, None, 0.0

    xy = keypoints.xy.detach().cpu().numpy()
    if crop is not None:
        xy = crop.to_source(xy)
    require_supported_keypoints(xy.shape[1])
    conf = (
        keypoints.conf.detach().cpu().numpy()
        if getattr(keypoints, "conf", None) is not None
        else None
    )
    boxes = getattr(result, "boxes", None)
    if (
        boxes is not None
        and getattr(boxes, "conf", None) is not None
        and len(boxes.conf) == len(xy)
    ):
        box_conf = boxes.conf.detach().cpu().numpy()
    else:
        box_conf = np.ones((len(xy),), dtype=np.float32)

    best_idx = -1
    best_score = -1e18
    for i in range(len(xy)):
        bc = float(box_conf[i])
        if bc < DEFAULT_DET_CONF:
            continue
        if arena is not None and not arena.contains(_safe_center(xy[i], None if conf is None else conf[i], DEFAULT_KPT_CONF)):
            continue
        if conf is not None:
            visible = int(np.sum(conf[i] >= DEFAULT_KPT_CONF))
            mean_kconf = (
                float(np.mean(conf[i][conf[i] >= DEFAULT_KPT_CONF]))
                if visible > 0
                else 0.0
            )
        else:
            visible = int(xy.shape[1])
            mean_kconf = 1.0
        score = bc * 100.0 + visible * 10.0 + mean_kconf
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx < 0:
        return None, None, 0.0
    out_xy = np.asarray(xy[best_idx], dtype=np.float32)
    out_cf = None if conf is None else np.asarray(conf[best_idx], dtype=np.float32)
    return out_xy, out_cf, float(box_conf[best_idx])


def _prediction_record(result, idx: int, t: float, crop=None):
    if result is None:
        return {"frame_index": int(idx), "time_sec": float(t), "detections": []}

    names = getattr(result, "names", {}) or {}
    boxes = getattr(result, "boxes", None)
    kpts = getattr(result, "keypoints", None)

    xyxy = (
        boxes.xyxy.detach().cpu().numpy()
        if boxes is not None and getattr(boxes, "xyxy", None) is not None
        else np.empty((0, 4), dtype=np.float32)
    )
    conf = (
        boxes.conf.detach().cpu().numpy()
        if boxes is not None and getattr(boxes, "conf", None) is not None
        else np.ones((len(xyxy),), dtype=np.float32)
    )
    cls = (
        boxes.cls.detach().cpu().numpy()
        if boxes is not None and getattr(boxes, "cls", None) is not None
        else np.zeros((len(xyxy),), dtype=np.float32)
    )
    kxy = (
        kpts.xy.detach().cpu().numpy()
        if kpts is not None and getattr(kpts, "xy", None) is not None
        else None
    )
    kcf = (
        kpts.conf.detach().cpu().numpy()
        if kpts is not None and getattr(kpts, "conf", None) is not None
        else None
    )
    if crop is not None and kxy is not None:
        kxy = crop.to_source(kxy)

    dets = []
    for i, b in enumerate(xyxy):
        if crop is not None:
            x1, y1, x2, y2 = b
            quad = crop.to_source([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            b = np.concatenate([quad.min(axis=0), quad.max(axis=0)])
        cid = int(cls[i]) if i < len(cls) else 0
        one = []
        if kxy is not None and i < len(kxy):
            for j, q in enumerate(kxy[i]):
                c = float(kcf[i, j]) if kcf is not None else 1.0
                one.append([float(q[0]), float(q[1]), c])
        dets.append(
            {
                "track_id": None,
                "class_id": cid,
                "class_name": str(names.get(cid, cid)) if isinstance(names, dict) else str(cid),
                "confidence": float(conf[i]) if i < len(conf) else 0.0,
                "box_xyxy": [float(v) for v in b],
                "keypoints_xyc": one,
            }
        )
    return {"frame_index": int(idx), "time_sec": float(t), "detections": dets}


def _draw_pose(frame, kxy, kcf):
    if kxy is None:
        return
    n = min(len(LABELS), len(kxy))
    ok = np.ones((n,), dtype=bool) if kcf is None else np.asarray(kcf[:n]) >= DEFAULT_KPT_CONF

    for a, b in SKELETON_IDX:
        if a >= n or b >= n or not ok[a] or not ok[b]:
            continue
        xa, ya = kxy[a]
        xb, yb = kxy[b]
        cv2.line(
            frame,
            (int(round(float(xa))), int(round(float(ya)))),
            (int(round(float(xb))), int(round(float(yb)))),
            (0, 90, 255),
            2,
            cv2.LINE_AA,
        )
    for i in range(n):
        if not ok[i]:
            continue
        x, y = kxy[i]
        cv2.circle(
            frame,
            (int(round(float(x))), int(round(float(y)))),
            4,
            POINT_COLORS[i],
            -1,
            cv2.LINE_AA,
        )


def _draw_trajectory(frame, trajectory):
    if len(trajectory) < 2:
        return
    pts = list(trajectory)
    for i in range(1, len(pts)):
        p0, p1 = pts[i - 1], pts[i]
        cv2.line(
            frame,
            (int(round(p0[0])), int(round(p0[1]))),
            (int(round(p1[0])), int(round(p1[1]))),
            (255, 200, 0),
            2,
            cv2.LINE_AA,
        )


def _draw_heading(frame, center, heading):
    if center is None or heading is None or not math.isfinite(float(heading)):
        return
    x0, y0 = float(center[0]), float(center[1])
    rad = math.radians(float(heading))
    x1 = x0 + math.cos(rad) * 50
    y1 = y0 + math.sin(rad) * 50
    cv2.arrowedLine(
        frame,
        (int(round(x0)), int(round(y0))),
        (int(round(x1)), int(round(y1))),
        (80, 255, 80),
        3,
        cv2.LINE_AA,
        tipLength=0.25,
    )


def _draw_status(frame, frame_idx: int, detected: bool, box_conf: float):
    text = f"F {int(frame_idx)}  |  " + (
        f"Det {float(box_conf):.2f}" if detected else "Missing"
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = 10, 10
    pad_x, pad_y = 8, 6
    bw = min(frame.shape[1] - x - 2, tw + pad_x * 2)
    bh = th + baseline + pad_y * 2
    roi = frame[y : y + bh, x : x + bw]
    overlay = np.zeros_like(roi)
    cv2.rectangle(overlay, (0, 0), (bw - 1, bh - 1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, roi, 0.42, 0, roi)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (x + pad_x, y + pad_y + th),
        font,
        scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )


class _JsonStreamWriter:
    def __init__(self, path: Path, header: Dict[str, Any]):
        self.path = Path(path)
        self.part = self.path.with_suffix(self.path.suffix + ".part")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.part.open("w", encoding="utf-8", buffering=1024 * 1024)
        prefix = json.dumps(header, ensure_ascii=False, separators=(",", ":"))
        self.fh.write(prefix[:-1])
        self.fh.write(',"frames":[')
        self.first = True

    def write(self, rec):
        if not self.first:
            self.fh.write(",")
        self.fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
        self.first = False

    def close(self, tail=None):
        self.fh.write("]")
        for k, v in (tail or {}).items():
            self.fh.write(",")
            self.fh.write(json.dumps(str(k)))
            self.fh.write(":")
            self.fh.write(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
        self.fh.write("}")
        self.fh.close()
        os.replace(self.part, self.path)

    def abort(self):
        try:
            self.fh.close()
        except Exception:
            pass
        try:
            self.part.unlink(missing_ok=True)
        except Exception:
            pass


class _FramePrefetcher:
    """One sequential decoder thread. Keeps GPU from waiting on VideoCapture.read()."""
    def __init__(self, video_path: str, max_frames: int):
        self.video_path = str(video_path)
        self.q = queue.Queue(maxsize=max(4, int(max_frames)))
        self.stop_event = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="decode-prefetch", daemon=True)
        self.thread.start()

    def _run(self):
        cap = cv2.VideoCapture(self.video_path)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {self.video_path}")
            idx = 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                while not self.stop_event.is_set():
                    try:
                        self.q.put((idx, frame), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                idx += 1
        except Exception as exc:
            self.error = exc
        finally:
            cap.release()
            while not self.stop_event.is_set():
                try:
                    self.q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def get_batch(self, count: int):
        frames, ids = [], []
        target = max(1, int(count))
        while len(frames) < target and not self.stop_event.is_set():
            try:
                item = self.q.get(timeout=0.2)
            except queue.Empty:
                if self.error is not None:
                    raise self.error
                if not self.thread.is_alive():
                    break
                continue
            if item is None:
                break
            idx, frame = item
            ids.append(int(idx))
            frames.append(frame)
        if self.error is not None and not frames:
            raise self.error
        return frames, ids

    def close(self):
        self.stop_event.set()
        try:
            self.thread.join(timeout=2.0)
        except Exception:
            pass


class _AsyncVideoWriter:
    """Bounded encode queue so VideoWriter runs while GPU handles next batch."""
    def __init__(self, path: Path, fps: float, size: Tuple[int, int], queue_size=12):
        self.path = Path(path)
        self.writer = cv2.VideoWriter(
            str(self.path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            tuple(int(x) for x in size),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot create video: {self.path}")
        self.q = queue.Queue(maxsize=max(4, int(queue_size)))
        self.error = None
        self.thread = threading.Thread(target=self._run, name="encode-writer", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while True:
                frame = self.q.get()
                if frame is None:
                    break
                self.writer.write(frame)
        except Exception as exc:
            self.error = exc
        finally:
            try:
                self.writer.release()
            except Exception:
                pass

    def write(self, frame):
        while True:
            if self.error is not None:
                raise self.error
            if not self.thread.is_alive():
                raise RuntimeError(f"Encoder stopped unexpectedly: {self.path}")
            try:
                self.q.put(frame, timeout=0.1)
                return
            except queue.Full:
                continue

    def close(self):
        while self.thread.is_alive():
            try:
                self.q.put(None, timeout=0.1)
                break
            except queue.Full:
                if self.error is not None:
                    break
        self.thread.join(timeout=20.0)
        if self.thread.is_alive():
            raise RuntimeError(f"Encoder did not stop cleanly: {self.path}")
        if self.error is not None:
            raise self.error


def _output_paths(output_dir: str, video_path: str):
    stem = Path(video_path).stem
    root = Path(output_dir)
    return {
        "json": root / f"{stem}_PREDICTIONS.json",
        "csv": root / f"{stem}_CSV.csv",
        "annotated": root / f"{stem}_ANNOTATIONVIDEO.mp4",
        "raw": root / f"{stem}_ROIVIDEO.mp4",
    }


def _is_oom(exc):
    msg = str(exc).lower()
    return any(
        x in msg
        for x in (
            "out of memory",
            "cuda out of memory",
            "cuda error: out of memory",
            "hip out of memory",
            "cublas_status_alloc_failed",
        )
    )


def _free_ratio(torch, device_index: int):
    try:
        with torch.cuda.device(int(device_index)):
            free, total = torch.cuda.mem_get_info()
        return float(free) / max(1.0, float(total))
    except Exception:
        return None


def _process_video(
    model,
    torch,
    device_spec: Dict[str, Any],
    task: Dict[str, Any],
    result_queue,
    worker_id: int,
    stop_event,
    batch_state: Dict[str, int],
):
    video_path = str(task["video"])
    output_dir = str(task["output_dir"])
    export_json = bool(task.get("export_json", True))
    export_csv = bool(task.get("export_csv", True))
    export_annotated = bool(task.get("export_annotated", True))
    export_raw = bool(task.get("export_raw", True))
    imgsz = int(task.get("imgsz", DEFAULT_IMGSZ))
    if imgsz <= 0:
        raise ValueError(f"Invalid inference size: {imgsz}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        fps = frame_rate(cap, video_path)
    finally:
        cap.release()

    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid video dimensions: {video_path}")

    paths = _output_paths(output_dir, video_path)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    csv_part = paths["csv"].with_suffix(paths["csv"].suffix + ".part")
    ann_part = paths["annotated"].with_name(paths["annotated"].stem + ".part.mp4")
    raw_part = paths["raw"].with_name(paths["raw"].stem + ".part.mp4")

    json_writer = None
    csv_fh = None
    csv_writer = None
    ann_writer = None
    raw_writer = None

    direct_raw_copy = export_raw and Path(video_path).suffix.lower() == ".mp4"
    state = _TrackerState()
    arena = Calibration(task['arena_calibration']) if task.get('arena_calibration') else None
    crop = (ArenaCrop(Calibration(task['crop_calibration']).scaled((w, h)), task['crop_padding'])
            if task.get('crop_calibration') else None)
    measurements = Measurements(arena, fps) if arena else None
    arena_layout = arena.layout() if arena else ''
    batch = max(1, int(batch_state["batch"]))
    max_batch = max(batch, int(batch_state["max_batch"]))
    success_streak = 0
    processed = 0
    started = time.perf_counter()
    last_progress = 0.0

    # Host-frame limit prevents large-resolution videos from consuming too much RAM.
    frame_bytes = max(1, w * h * 3)
    try:
        import psutil
        available = int(psutil.virtual_memory().available)
        host_budget = max(256 * 1024**2, min(1536 * 1024**2, available // 8))
    except Exception:
        host_budget = 1024 * 1024**2
    crop_bytes = math.prod(crop.size) * 3 if crop is not None else 0
    host_batch_cap = max(1, int(host_budget // (frame_bytes + crop_bytes)))
    batch = min(batch, host_batch_cap)

    # Keep a decoded batch ready while GPU works.
    prefetch_cap = max(
        4,
        min(
            256,
            max(batch * 2, 8),
            max(4, int((512 * 1024**2) // frame_bytes)),
        ),
    )
    prefetch = _FramePrefetcher(video_path, prefetch_cap)

    half = bool(device_spec.get("half", False))
    device = str(device_spec["device"])
    device_name = str(device_spec["name"])
    kind = str(device_spec["kind"])

    def predict_once(frames):
        if crop is not None:
            frames = [crop.apply(frame) for frame in frames]
        kwargs = dict(
            imgsz=imgsz,
            conf=DEFAULT_DET_CONF,
            iou=DEFAULT_IOU,
            verbose=False,
            device=device,
        )
        if half:
            kwargs["half"] = True
        try:
            rr = model.predict(frames, **kwargs)
        except TypeError:
            kwargs.pop("half", None)
            rr = model.predict(frames, **kwargs)
        return list(rr) if not isinstance(rr, list) else rr

    def infer_adaptive(frames):
        nonlocal batch, success_streak
        try:
            rr = predict_once(frames)
            if len(rr) != len(frames):
                raise RuntimeError(f"Model returned {len(rr)} results for {len(frames)} frames")
            success_streak += 1
            if kind == "cuda" and batch < max_batch and success_streak >= 3:
                ratio = _free_ratio(torch, int(device))
                if ratio is not None and ratio >= 0.50:
                    batch = min(max_batch, host_batch_cap, max(batch + 1, batch * 2))
                    success_streak = 0
                    result_queue.put(
                        (
                            "batch",
                            worker_id,
                            {
                                "video": video_path,
                                "batch": batch,
                                "message": f"{device_name}: auto batch increased to {batch}",
                            },
                        )
                    )
            return rr
        except Exception as exc:
            if _is_oom(exc) and len(frames) > 1:
                old = batch
                batch = max(1, min(batch // 2 or 1, len(frames) // 2 or 1))
                success_streak = 0
                if kind == "cuda":
                    try:
                        with torch.cuda.device(int(device)):
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                gc.collect()
                result_queue.put(
                    (
                        "batch",
                        worker_id,
                        {
                            "video": video_path,
                            "batch": batch,
                            "message": f"{device_name}: OOM, batch {old} → {batch}",
                        },
                    )
                )
                out = []
                for i in range(0, len(frames), batch):
                    out.extend(infer_adaptive(frames[i : i + batch]))
                return out
            raise

    try:
        if export_json:
            json_writer = _JsonStreamWriter(
                paths["json"],
                {
                    "schema_version": "1.4",
                    "type": "ultralytics_yolo_video_predictions",
                    "model_path": str(task["model_path"]),
                    "imgsz": imgsz,
                    **({'arena_crop': {'padding_percent': crop.padding_percent,
                                      'size': list(crop.size),
                                      'source_to_crop': crop.matrix.tolist()}} if crop is not None else {}),
                    "conf": DEFAULT_DET_CONF,
                    "iou": DEFAULT_IOU,
                    "source_video": video_path,
                    "video_name": Path(video_path).name,
                    "width": w,
                    "height": h,
                    "fps": fps,
                    "worker": {
                        "worker_id": worker_id,
                        "device": device,
                        "device_name": device_name,
                        "pid": os.getpid(),
                    },
                },
            )

        if export_csv:
            csv_fh = csv_part.open(
                "w",
                newline="",
                encoding="utf-8-sig",
                buffering=1024 * 1024,
            )
            csv_writer = csv.writer(csv_fh)
            csv_writer.writerow(CSV_HEADER + (['arena_x_cm', 'arena_y_cm', 'speed_cm_s', 'step_distance_cm', 'zone_layout', 'arena_calibration'] if arena else []))

        if export_annotated:
            ann_writer = _AsyncVideoWriter(ann_part, fps, (w, h), queue_size=16)

        if export_raw and not direct_raw_copy:
            raw_writer = _AsyncVideoWriter(raw_part, fps, (w, h), queue_size=16)

        while not stop_event.is_set():
            frames, ids = prefetch.get_batch(batch)
            if not frames:
                break
            results = infer_adaptive(frames)
            if len(results) != len(frames):
                raise RuntimeError("Inference/result length mismatch")

            if processed == 0:
                allocated_mb = 0.0
                reserved_mb = 0.0
                if kind == "cuda":
                    try:
                        allocated_mb = float(torch.cuda.memory_allocated(0)) / (1024 ** 2)
                        reserved_mb = float(torch.cuda.memory_reserved(0)) / (1024 ** 2)
                    except Exception:
                        pass
                result_queue.put(
                    (
                        "gpu_active",
                        worker_id,
                        {
                            "video": video_path,
                            "physical_device": device_spec.get("physical_device"),
                            "cuda_token": device_spec.get("cuda_token"),
                            "local_device": device,
                            "device_name": device_name,
                            "batch": len(frames),
                            "allocated_mb": allocated_mb,
                            "reserved_mb": reserved_mb,
                        },
                    )
                )

            for frame, idx, result in zip(frames, ids, results):
                if stop_event.is_set():
                    raise InterruptedError("Stopped")

                t_sec = idx / max(fps, 1e-9)
                if json_writer is not None:
                    json_writer.write(_prediction_record(result, idx, t_sec, crop))

                kxy, kcf, box_conf = _extract_single(result, arena, crop)
                previous_center = state.center
                center = state.update(t_sec, kxy, kcf)
                metric = measurements.update(_safe_center(kxy, kcf, DEFAULT_KPT_CONF) if kxy is not None else None) if measurements else None
                if arena:
                    if metric[4] == 'Missing':
                        state = _TrackerState()
                        center = None
                    else:
                        center = cv2.perspectiveTransform(np.float32([[[metric[0], metric[1]]]]), arena.inverse)[0,0]
                        state.speed = float(np.linalg.norm(center-previous_center))*fps if previous_center is not None else 0.
                        state.center = center
                        if state.trajectory:
                            state.trajectory[-1] = tuple(map(float, center))
                heading = _heading(kxy, kcf, DEFAULT_KPT_CONF)
                detected = int(kxy is not None)

                if csv_writer is not None:
                    csv_writer.writerow(
                        [
                            int(idx),
                            float(t_sec),
                            _fmt_time(t_sec),
                            int(math.floor(t_sec)),
                            detected,
                            float(center[0]) if center is not None else float("nan"),
                            float(center[1]) if center is not None else float("nan"),
                            float(heading) if heading is not None else float("nan"),
                            float(state.speed),
                            float(box_conf),
                            metric[4] if metric else ("Missing" if not detected else ""),
                            *keypoint_csv_values(kxy, kcf),
                            *([*metric[:4], arena_layout if idx == 0 else '', json.dumps(arena.data) if idx == 0 else ''] if arena else []),
                        ]
                    )

                if ann_writer is not None:
                    disp = frame.copy()
                    if arena:
                        arena.draw(disp)
                    if kxy is not None:
                        _draw_pose(disp, kxy, kcf)
                    _draw_trajectory(disp, state.trajectory)
                    if center is not None:
                        cx, cy = float(center[0]), float(center[1])
                        cv2.circle(
                            disp,
                            (int(round(cx)), int(round(cy))),
                            6,
                            (0, 255, 255),
                            -1,
                            cv2.LINE_AA,
                        )
                    _draw_heading(disp, center, heading)
                    _draw_status(disp, idx, bool(detected), box_conf)
                    ann_writer.write(disp)

                if raw_writer is not None:
                    raw_writer.write(frame)

                processed += 1
                now = time.perf_counter()
                if now - last_progress >= 0.20:
                    last_progress = now
                    result_queue.put(
                        (
                            "progress",
                            worker_id,
                            {
                                "video": video_path,
                                "done": processed,
                                "total": total_frames,
                                "batch": batch,
                                "device_name": device_name,
                            },
                        )
                    )

        if stop_event.is_set():
            raise InterruptedError("Stopped")

        prefetch.close()

        if ann_writer is not None:
            ann_writer.close()
            ann_writer = None
            os.replace(ann_part, paths["annotated"])

        if raw_writer is not None:
            raw_writer.close()
            raw_writer = None
            os.replace(raw_part, paths["raw"])

        if direct_raw_copy:
            shutil.copy2(video_path, raw_part)
            os.replace(raw_part, paths["raw"])

        if csv_fh is not None:
            csv_fh.flush()
            csv_fh.close()
            csv_fh = None
            os.replace(csv_part, paths["csv"])

        batch_state["batch"] = batch
        if json_writer is not None:
            json_writer.close(
                {
                    "total_frames": processed,
                    "final_batch": batch,
                    "elapsed_sec": time.perf_counter() - started,
                }
            )
            json_writer = None

        elapsed = max(1e-6, time.perf_counter() - started)
        arena_summary = None
        if arena:
            arena_summary = dict(video=video_path, status='Completed', **measurements.summary())
            base = Path(output_dir)/Path(video_path).stem
            write_summary(str(base)+'_ARENA_SUMMARY.csv', [arena_summary])
            Path(str(base)+'_ARENA.json').write_text(json.dumps(arena.data, indent=2))
            preview_cap = cv2.VideoCapture(video_path)
            ok, preview = preview_cap.read()
            preview_cap.release()
            if ok:
                cv2.imwrite(str(base)+'_ARENA_PREVIEW.png', arena.draw(preview))
        return {
            'arena_summary': arena_summary,
            "video": video_path,
            "processed": processed,
            "total": total_frames,
            "elapsed_sec": elapsed,
            "fps": processed / elapsed,
            "batch": batch,
            "outputs": {k: str(v) for k, v in paths.items()},
        }

    except Exception:
        try:
            prefetch.close()
        except Exception:
            pass
        if ann_writer is not None:
            try:
                ann_writer.close()
            except Exception:
                pass
        if raw_writer is not None:
            try:
                raw_writer.close()
            except Exception:
                pass
        if csv_fh is not None:
            try:
                csv_fh.close()
            except Exception:
                pass
        if json_writer is not None:
            json_writer.abort()

        for part in (csv_part, ann_part, raw_part):
            try:
                part.unlink(missing_ok=True)
            except Exception:
                pass
        raise




def gpu_process_main(
    worker_id: int,
    device_spec: Dict[str, Any],
    model_path: str,
    task_queue,
    result_queue,
    stop_event,
):
    """One persistent process pinned to exactly one accelerator."""
    try:
        # HARD GPU PINNING:
        # Configure CUDA visibility *before importing torch/Ultralytics*.
        # For CUDA, each spawned child sees exactly one physical GPU and all
        # model calls use local device 0. This prevents framework/device-index
        # ambiguity from sending multiple workers back to physical GPU0.
        physical_device = str(device_spec["device"])
        kind = str(device_spec["kind"])
        name = str(device_spec["name"])
        cuda_token = str(device_spec.get("cuda_token") or physical_device)

        if kind == "cuda":
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = cuda_token

        import torch
        from mouse_pose_suite.common.torch_compat import load_model as YOLO

        if kind == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"{name}: CUDA unavailable after hard pin token={cuda_token}"
                )
            visible_count = int(torch.cuda.device_count())
            if visible_count != 1:
                raise RuntimeError(
                    f"{name}: hard-pinned worker expected exactly 1 visible GPU, "
                    f"but torch sees {visible_count}; CUDA_VISIBLE_DEVICES={cuda_token}"
                )
            device = "0"  # local ordinal inside this isolated process
        else:
            device = str(device_spec["device"])

        initial_batch = max(1, int(device_spec["initial_batch"]))
        max_batch = max(initial_batch, int(device_spec["max_batch"]))

        # Avoid CPU oversubscription when many GPU processes run together.
        cpu_threads = max(1, int(device_spec.get("cpu_threads", 1)))
        try:
            torch.set_num_threads(cpu_threads)
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        try:
            cv2.setNumThreads(cpu_threads)
        except Exception:
            pass

        if kind == "cuda":
            torch.cuda.set_device(0)
            torch.backends.cudnn.benchmark = True
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
            except Exception:
                pass
            try:
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        model = YOLO(str(model_path))
        suffix = Path(model_path).suffix.lower()
        if suffix == ".pt":
            try:
                model.fuse()
            except Exception:
                pass
        half = bool(kind == "cuda" and suffix == ".pt")
        device_spec = dict(device_spec)
        device_spec["half"] = half
        device_spec["physical_device"] = physical_device
        device_spec["cuda_token"] = cuda_token
        device_spec["device"] = device

        # Warm-up on the actual assigned device at the selected inference size.
        imgsz = int(device_spec.get("imgsz", DEFAULT_IMGSZ))
        kwargs = dict(
            imgsz=imgsz,
            conf=DEFAULT_DET_CONF,
            iou=DEFAULT_IOU,
            verbose=False,
            device=device,
        )
        if half:
            kwargs["half"] = True
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        try:
            model.predict([dummy], **kwargs)
        except TypeError:
            kwargs.pop("half", None)
            model.predict([dummy], **kwargs)

        allocated_mb = 0.0
        if kind == "cuda":
            try:
                allocated_mb = float(torch.cuda.memory_allocated(int(device))) / (1024**2)
            except Exception:
                pass

        result_queue.put(
            (
                "ready",
                worker_id,
                {
                    "device": device,
                    "local_device": int(device) if kind == "cuda" else device,
                    "physical_device": physical_device,
                    "cuda_token": cuda_token,
                    "name": name,
                    "kind": kind,
                    "pid": os.getpid(),
                    "memory_gb": float(device_spec.get("memory_gb", 0.0)),
                    "initial_batch": initial_batch,
                    "max_batch": max_batch,
                    "allocated_mb": allocated_mb,
                    "half": half,
                    "cpu_threads": cpu_threads,
                },
            )
        )

        batch_state = {"batch": initial_batch, "max_batch": max_batch}

        while not stop_event.is_set():
            task = task_queue.get()
            if task is None:
                break
            video_path = str(task["video"])
            try:
                result_queue.put(
                    (
                        "started",
                        worker_id,
                        {
                            "video": video_path,
                            "device": device,
                            "local_device": int(device) if kind == "cuda" else device,
                            "physical_device": physical_device,
                            "cuda_token": cuda_token,
                            "device_name": name,
                            "pid": os.getpid(),
                        },
                    )
                )
                summary = _process_video(
                    model,
                    torch,
                    device_spec,
                    task,
                    result_queue,
                    worker_id,
                    stop_event,
                    batch_state,
                )
                result_queue.put(("video_done", worker_id, summary))
            except InterruptedError:
                result_queue.put(
                    (
                        "video_stopped",
                        worker_id,
                        {"video": video_path},
                    )
                )
                break
            except Exception:
                result_queue.put(
                    (
                        "video_error",
                        worker_id,
                        {
                            "video": video_path,
                            "traceback": traceback.format_exc(),
                        },
                    )
                )

    except Exception:
        try:
            result_queue.put(
                (
                    "fatal",
                    worker_id,
                    {
                        "traceback": traceback.format_exc(),
                        "pid": os.getpid(),
                    },
                )
            )
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit("Run run_tracker.py, not multi_gpu_worker.py")
