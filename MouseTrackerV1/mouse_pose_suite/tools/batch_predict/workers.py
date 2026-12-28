from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import subprocess
import time
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

# Stable, top-level spawn target. It lives next to run_tracker.py so Python
# multiprocessing can import it even though Mouse Pose Suite itself is loaded
# under a temporary package name by run_tracker.py.
from multi_gpu_worker import gpu_process_main

from ...common.video import frame_rate

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg", ".webm"}
MOUSE_SKELETON = [(0,1),(0,2),(1,3),(2,3),(3,4),(3,5),(4,5),(4,6),(5,6),(6,7),(7,8)]
KPT_COLORS = [(0,255,255),(255,0,255),(0,255,0),(255,255,0),(0,128,255),(255,0,0),(0,0,255),(255,255,255),(180,180,180)]

DEFAULT_IMGSZ = 1280
DEFAULT_DET_CONF = 0.25
DEFAULT_IOU = 0.70
DEFAULT_KPT_CONF = 0.20


def video_files(folder):
    p = Path(folder)
    if not p.exists() or not p.is_dir():
        return []
    return sorted(
        [str(x) for x in p.rglob("*") if x.is_file() and x.suffix.lower() in VIDEO_EXTS],
        key=lambda s: str(Path(s)).lower(),
    )


def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        return (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            frame_rate(cap, path),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        )
    finally:
        cap.release()


def result_record(result, idx, t):
    """Legacy helper retained for Replay APIs."""
    if result is None:
        return {"frame_index": int(idx), "time_sec": float(t), "detections": []}
    dets = []
    names = getattr(result, "names", {}) or {}
    boxes = getattr(result, "boxes", None)
    kpts = getattr(result, "keypoints", None)
    xyxy = boxes.xyxy.detach().cpu().numpy() if boxes is not None and boxes.xyxy is not None else np.empty((0, 4))
    conf = boxes.conf.detach().cpu().numpy() if boxes is not None and boxes.conf is not None else np.ones(len(xyxy))
    cls = boxes.cls.detach().cpu().numpy() if boxes is not None and boxes.cls is not None else np.zeros(len(xyxy))
    kxy = kpts.xy.detach().cpu().numpy() if kpts is not None and kpts.xy is not None else None
    kcf = kpts.conf.detach().cpu().numpy() if kpts is not None and kpts.conf is not None else None
    for i, b in enumerate(xyxy):
        cid = int(cls[i]) if i < len(cls) else 0
        one = []
        if kxy is not None and i < len(kxy):
            for j, q in enumerate(kxy[i]):
                one.append([
                    float(q[0]), float(q[1]),
                    float(kcf[i, j]) if kcf is not None else 1.0,
                ])
        dets.append({
            "track_id": None,
            "class_id": cid,
            "class_name": str(names.get(cid, cid)) if isinstance(names, dict) else str(cid),
            "confidence": float(conf[i]) if i < len(conf) else 0.0,
            "box_xyxy": [float(v) for v in b],
            "keypoints_xyc": one,
        })
    return {"frame_index": int(idx), "time_sec": float(t), "detections": dets}


def draw_record(frame, rec, kpt_conf=.25, boxes=True, keypoints=True, skeleton=True, labels=True):
    """Legacy JSON replay renderer."""
    for d in rec.get("detections", []) or []:
        color = (0, 220, 255)
        b = d.get("box_xyxy") or []
        if boxes and len(b) >= 4:
            x1, y1, x2, y2 = [int(round(float(x))) for x in b[:4]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            if labels:
                cv2.putText(
                    frame,
                    f"{d.get('class_name','obj')} {float(d.get('confidence',0)):.2f}",
                    (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    .5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        kp = d.get("keypoints_xyc") or []
        if skeleton:
            for a, bidx in MOUSE_SKELETON:
                if (
                    a < len(kp)
                    and bidx < len(kp)
                    and len(kp[a]) >= 3
                    and len(kp[bidx]) >= 3
                    and kp[a][0] is not None
                    and kp[bidx][0] is not None
                    and float(kp[a][2]) >= kpt_conf
                    and float(kp[bidx][2]) >= kpt_conf
                ):
                    cv2.line(
                        frame,
                        (int(kp[a][0]), int(kp[a][1])),
                        (int(kp[bidx][0]), int(kp[bidx][1])),
                        (0, 90, 255),
                        2,
                        cv2.LINE_AA,
                    )
        if keypoints:
            for j, q in enumerate(kp):
                if len(q) >= 3 and q[0] is not None and float(q[2]) >= kpt_conf:
                    cv2.circle(
                        frame,
                        (int(q[0]), int(q[1])),
                        4,
                        KPT_COLORS[j % len(KPT_COLORS)],
                        -1,
                        cv2.LINE_AA,
                    )
    return frame


@dataclass
class PredictConfig:
    model_path: str
    videos: List[str]
    output_dir: str
    export_json: bool = True
    export_csv: bool = True
    export_annotated: bool = True
    export_raw: bool = True
    arena_calibration: Optional[dict] = None
    imgsz: int = DEFAULT_IMGSZ
    crop_padding: Optional[float] = None
    approved_crop: Optional[dict] = None


@dataclass
class RuntimeDevice:
    device: str
    name: str
    kind: str
    memory_gb: float
    initial_batch: int
    max_batch: int
    cpu_threads: int = 1
    cuda_token: str = ""


def output_paths(output_dir: str, video_path: str) -> Dict[str, Path]:
    stem = Path(video_path).stem
    root = Path(output_dir)
    return {
        "json": root / f"{stem}_PREDICTIONS.json",
        "csv": root / f"{stem}_CSV.csv",
        "annotated": root / f"{stem}_ANNOTATIONVIDEO.mp4",
        "raw": root / f"{stem}_ROIVIDEO.mp4",
    }


def _batch_plan_for_memory(kind: str, memory_gb: float) -> Tuple[int, int]:
    # Safe initial point; each process automatically grows or halves its own batch.
    if kind == "cuda":
        m = float(memory_gb or 0.0)
        # H200/H100-class VRAM: start large enough to keep the GPU busy
        # without the long fill latency of immediately jumping to 128.
        if m >= 120: return 80, 128
        if m >= 75:  return 48, 96
        if m >= 45:  return 24, 64
        if m >= 28:  return 16, 48
        if m >= 20:  return 10, 32
        if m >= 12:  return 6, 20
        if m >= 8:   return 4, 12
        return 2, 8
    if kind == "mps":
        return 4, 16
    return 1, 4


def _physical_nvidia_count() -> Optional[int]:
    """Count physical NVIDIA GPUs independently of PyTorch visibility."""
    try:
        cp = subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            check=False,
        )
        if cp.returncode != 0:
            return None
        lines = [x for x in cp.stdout.splitlines() if x.strip().startswith("GPU ")]
        return len(lines)
    except Exception:
        return None


def _visible_cuda_tokens(count: int) -> List[str]:
    """Map PyTorch-visible ordinal -> CUDA_VISIBLE_DEVICES token.

    Example:
      parent CUDA_VISIBLE_DEVICES="2,3,5,7"
      torch device 0 corresponds to token "2".

    The token is passed to each spawned worker. The child then hides every
    other accelerator and uses local cuda:0, which hard-pins Ultralytics.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw and raw not in {"-1", "NoDevFiles"}:
        tokens = [x.strip() for x in raw.split(",") if x.strip()]
        if len(tokens) >= int(count):
            return tokens[: int(count)]
    return [str(i) for i in range(int(count))]


def discover_runtime_devices() -> Tuple[List[RuntimeDevice], Dict[str, Any]]:
    """Detect accelerators without loading YOLO in the Qt process."""
    meta = {
        "physical_nvidia": _physical_nvidia_count(),
        "torch_visible_cuda": 0,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            count = int(torch.cuda.device_count())
            meta["torch_visible_cuda"] = count
            cpu_count = max(1, int(os.cpu_count() or 4))
            cpu_threads = max(1, min(8, cpu_count // max(1, count * 2)))
            cuda_tokens = _visible_cuda_tokens(count)
            meta["visible_cuda_tokens"] = list(cuda_tokens)
            out = []
            for i in range(count):
                try:
                    prop = torch.cuda.get_device_properties(i)
                    mem = float(getattr(prop, "total_memory", 0)) / (1024 ** 3)
                    name = str(getattr(prop, "name", f"GPU {i}"))
                except Exception:
                    mem, name = 0.0, f"GPU {i}"
                start, ceiling = _batch_plan_for_memory("cuda", mem)
                out.append(
                    RuntimeDevice(
                        device=str(i),
                        name=name,
                        kind="cuda",
                        memory_gb=mem,
                        initial_batch=start,
                        max_batch=ceiling,
                        cpu_threads=cpu_threads,
                        cuda_token=str(cuda_tokens[i]),
                    )
                )
            return out, meta

        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and bool(mps.is_available()):
            start, ceiling = _batch_plan_for_memory("mps", 0.0)
            return [
                RuntimeDevice(
                    "mps",
                    "Apple MPS",
                    "mps",
                    0.0,
                    start,
                    ceiling,
                    max(1, min(4, (os.cpu_count() or 4) // 2)),
                )
            ], meta
    except Exception as exc:
        meta["torch_detection_error"] = str(exc)

    start, ceiling = _batch_plan_for_memory("cpu", 0.0)
    return [
        RuntimeDevice(
            "cpu",
            f"CPU ({os.cpu_count() or '?'} logical cores)",
            "cpu",
            0.0,
            start,
            ceiling,
            max(1, min(8, os.cpu_count() or 4)),
        )
    ], meta



class PredictWorker(QThread):
    """One-video-per-GPU process scheduler.

    Each active accelerator owns one isolated spawned process and one persistent
    YOLO model. A worker takes exactly one whole video at a time, processes that
    video's frames in large GPU batches, then immediately pulls the next video
    from the shared queue.

    This intentionally does NOT split one video across multiple GPUs. That keeps
    decode, center smoothing, speed, trajectory, CSV/JSON and annotation local
    to one chronological stream and avoids segment merge/redecode overhead.
    """

    progress = pyqtSignal(int, int, str)
    runtime = pyqtSignal(str)
    log = pyqtSignal(str, str)
    jobFinished = pyqtSignal(bool, str)

    def __init__(self, cfg: PredictConfig, model_registry=None):
        super().__init__()
        self.cfg = cfg
        self.completed_videos = []
        self.registry = model_registry
        self._stop_requested = False
        self._mp_stop_event = None
        self._processes = []
        self._ctx = None

    def stop(self):
        self._stop_requested = True
        if self._mp_stop_event is not None:
            try:
                self._mp_stop_event.set()
            except Exception:
                pass

    def force_terminate_children(self):
        self.stop()
        for proc in list(self._processes):
            try:
                if proc.is_alive():
                    proc.terminate()
            except Exception:
                pass

    def _join_children(self, timeout_per_process=10.0):
        for proc in list(self._processes):
            try:
                proc.join(timeout=timeout_per_process)
            except Exception:
                pass
        for proc in list(self._processes):
            try:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=3.0)
            except Exception:
                pass
        self._processes = []

    def _hardware_summary(self, ready_infos, meta, total_detected, mode):
        parts = []
        for wid in sorted(ready_infos):
            info = ready_infos[wid]
            mem = (
                f"{float(info.get('memory_gb', 0)):.0f}GB"
                if info.get("memory_gb", 0)
                else ""
            )
            parts.append(
                f"W{wid}=GPU{info.get('physical_device', info.get('device'))} "
                f"{info.get('name')} {mem} batch {info.get('initial_batch')} "
                f"PID {info.get('pid')} [hard-pinned local cuda:0]"
            )
        text = (
            f"{mode} · {len(ready_infos)}/{total_detected} worker(s) ready"
            + (" · " + " | ".join(parts) if parts else "")
        )
        physical = meta.get("physical_nvidia")
        visible = meta.get("torch_visible_cuda", 0)
        if physical is not None and physical > visible:
            text += (
                f" · GPU VISIBILITY WARNING: nvidia-smi={physical}, PyTorch={visible}, "
                f"CUDA_VISIBLE_DEVICES={meta.get('cuda_visible_devices') or '<not set>'}"
            )
        return text

    def _launch_processes(self, specs, meta, mode):
        self._ctx = mp.get_context("spawn")
        task_queue = self._ctx.Queue(maxsize=256)
        result_queue = self._ctx.Queue(maxsize=256)
        self._mp_stop_event = self._ctx.Event()
        self._processes = []

        for worker_id, spec in enumerate(specs):
            proc = self._ctx.Process(
                target=gpu_process_main,
                args=(
                    worker_id,
                    dict(asdict(spec), imgsz=self.cfg.imgsz),
                    self.cfg.model_path,
                    task_queue,
                    result_queue,
                    self._mp_stop_event,
                ),
                name=f"mouse-gpu-{worker_id}",
                daemon=False,
            )
            proc.start()
            self._processes.append(proc)

        ready_infos = {}
        failed_workers = set()
        deadline = time.monotonic() + 300.0
        while len(ready_infos) + len(failed_workers) < len(specs):
            if self._stop_requested:
                raise InterruptedError
            if time.monotonic() > deadline:
                raise RuntimeError("Timed out while loading accelerator workers.")
            try:
                kind, wid, payload = result_queue.get(timeout=0.25)
            except queue.Empty:
                for wid, proc in enumerate(self._processes):
                    if (
                        wid not in ready_infos
                        and wid not in failed_workers
                        and not proc.is_alive()
                    ):
                        failed_workers.add(wid)
                        self.log.emit(
                            f"Worker {wid} exited while loading the model.",
                            "error",
                        )
                continue

            wid = int(wid)
            if kind == "ready":
                ready_infos[wid] = dict(payload)
                self.log.emit(
                    f"Worker {wid} ready: physical GPU{payload.get('physical_device', payload.get('device'))} "
                    f"{payload.get('name')} · local cuda:{payload.get('local_device', 0)} · PID {payload.get('pid')} · "
                    f"batch {payload.get('initial_batch')} · FP16={payload.get('half')}",
                    "ok",
                )
                self.runtime.emit(
                    self._hardware_summary(
                        ready_infos, meta, len(specs), mode
                    )
                )
            elif kind == "fatal":
                failed_workers.add(wid)
                self.log.emit(
                    f"Worker {wid} failed to initialize:\n"
                    f"{payload.get('traceback', '')}",
                    "error",
                )

        if not ready_infos:
            raise RuntimeError("No accelerator worker successfully loaded the model.")

        return task_queue, result_queue, ready_infos

    def _run_whole_video_mode(
        self,
        valid_videos,
        infos,
        specs,
        meta,
        total_frames,
    ):
        # Never create more GPU model processes than there are concurrent
        # videos. With 4 GPUs + 100 videos -> 4 processes. With 4 GPUs + 2
        # videos -> 2 processes; the other GPUs intentionally stay idle rather
        # than splitting a chronological video across devices.
        active_specs = specs[: max(1, min(len(specs), len(valid_videos)))]
        mode_name = "One-video-per-GPU process mode"
        task_queue, result_queue, ready_infos = self._launch_processes(
            active_specs, meta, mode_name
        )

        # Tasks precede sentinels. Dynamic queue naturally load-balances
        # different video lengths across faster/slower GPUs.
        for v in valid_videos:
            task_queue.put(
                {
                    "video": v,
                    "model_path": self.cfg.model_path,
                    "output_dir": self.cfg.output_dir,
                    "export_json": bool(self.cfg.export_json),
                    "export_csv": bool(self.cfg.export_csv),
                    "export_annotated": bool(self.cfg.export_annotated),
                    "export_raw": bool(self.cfg.export_raw),
                    "arena_calibration": self._arena_by_video.get(v),
                    "crop_calibration": self._crop_by_video.get(v),
                    "crop_padding": self.cfg.crop_padding,
                    "imgsz": self.cfg.imgsz,
                }
            )
        for _ in ready_infos:
            task_queue.put(None)

        frame_done = {v: 0 for v in valid_videos}
        completed = set()
        failed = set()
        active = {}
        failures = []
        started = time.perf_counter()

        while len(completed) + len(failed) < len(valid_videos):
            if self._stop_requested:
                raise InterruptedError
            try:
                kind, wid, payload = result_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            wid = int(wid)
            if kind == "started":
                v = str(payload["video"])
                active[wid] = v
                self.log.emit(
                    f"W{wid} physical GPU{payload.get('physical_device', payload.get('device'))} "
                    f"{payload.get('device_name')} [local cuda:{payload.get('local_device', 0)}] "
                    f"→ {Path(v).name}",
                    "info",
                )

            elif kind == "progress":
                v = str(payload["video"])
                frame_done[v] = max(frame_done[v], int(payload.get("done", 0)))
                done = sum(
                    min(infos[path][3], count)
                    for path, count in frame_done.items()
                )
                active_text = " | ".join(
                    f"W{k}:{Path(vv).name}"
                    for k, vv in sorted(active.items())
                )
                self.progress.emit(
                    done,
                    max(1, total_frames),
                    f"{active_text} · batch {payload.get('batch')}",
                )

            elif kind == "gpu_active":
                self.log.emit(
                    f"ACTIVE W{wid} physical GPU{payload.get('physical_device')} "
                    f"{payload.get('device_name')} · batch {payload.get('batch')} · "
                    f"allocated {float(payload.get('allocated_mb', 0)):.0f} MiB · "
                    f"reserved {float(payload.get('reserved_mb', 0)):.0f} MiB",
                    "ok",
                )

            elif kind == "batch":
                self.log.emit(str(payload.get("message", "Auto batch updated")), "info")

            elif kind == "video_done":
                v = str(payload["video"])
                completed.add(v)
                if payload.get('arena_summary'):
                    self._arena_rows.append(payload['arena_summary'])
                elif self.cfg.crop_padding is not None:
                    self._arena_rows.append(dict(video=v, status='Completed'))
                active.pop(wid, None)
                frame_done[v] = infos[v][3]
                self.log.emit(
                    f"Completed {Path(v).name} on W{wid}: "
                    f"{float(payload.get('fps', 0)):.1f} frame/s · "
                    f"batch {payload.get('batch')}",
                    "ok",
                )
                self.progress.emit(
                    sum(frame_done.values()),
                    max(1, total_frames),
                    f"✓ {Path(v).name} completed",
                )

            elif kind == "video_error":
                v = str(payload.get("video", ""))
                failed.add(v)
                active.pop(wid, None)
                tb = str(payload.get("traceback", ""))
                failures.append(f"{Path(v).name}:\n{tb}")
                if self.cfg.arena_calibration or self.cfg.crop_padding is not None:
                    self._arena_rows.append(dict(video=v, status='Failed', reason=tb))
                self.log.emit(f"Failed {Path(v).name}:\n{tb}", "error")

            elif kind == "video_stopped":
                raise InterruptedError

            elif kind == "fatal":
                tb = str(payload.get("traceback", ""))
                current = active.pop(wid, None)
                if current and current not in completed:
                    failed.add(current)
                    failures.append(f"{Path(current).name}:\n{tb}")
                self.log.emit(f"Worker {wid} fatal error:\n{tb}", "error")

        elapsed = max(1e-6, time.perf_counter() - started)
        total_done = sum(frame_done.values())
        return completed, failures, total_done / elapsed, ready_infos

    def run(self):
        self._arena_by_video = {}
        self._crop_by_video = {}
        self._arena_rows = []
        completed = set()
        try:
            valid_videos = []
            infos = {}
            total_frames = 0

            for v in self.cfg.videos:
                if self._stop_requested:
                    raise InterruptedError
                path = str(Path(v))
                if not Path(path).is_file():
                    continue
                try:
                    info = video_info(path)
                    if self.cfg.arena_calibration or self.cfg.crop_padding is not None:
                        from ...common.arena import ArenaCrop, Calibration, background, crop_calibration_for_video, validate_video
                        try:
                            self.progress.emit(0, 1, f'Checking arena: {Path(path).name}')
                            samples = background(path, with_segments=True)
                            if self.cfg.arena_calibration:
                                cal, _ = validate_video(Calibration(self.cfg.arena_calibration), path, samples)
                                self._arena_by_video[path] = cal.data
                            if self.cfg.crop_padding is not None:
                                crop_cal = crop_calibration_for_video(path, self.cfg.approved_crop, samples)
                                ArenaCrop(crop_cal, self.cfg.crop_padding)
                                self._crop_by_video[path] = crop_cal.data
                        except ValueError as exc:
                            self._arena_rows.append(dict(video=path, status='Needs arena review', reason=str(exc)))
                            self.log.emit(f'Needs arena review: {Path(path).name}: {exc}', 'warning')
                            continue
                    infos[path] = info
                    valid_videos.append(path)
                    total_frames += max(0, int(info[3]))
                except Exception as exc:
                    self.log.emit(
                        f"Skipping unreadable video {Path(path).name}: {exc}",
                        "warning",
                    )

            if not valid_videos:
                self.jobFinished.emit(False, "No videos ready. Check the arena review list and logs.")
                return

            specs, meta = discover_runtime_devices()
            physical = meta.get("physical_nvidia")
            visible = meta.get("torch_visible_cuda", 0)

            if physical is not None and physical > visible:
                self.log.emit(
                    f"GPU visibility mismatch: nvidia-smi sees {physical}, "
                    f"PyTorch sees {visible}. "
                    f"CUDA_VISIBLE_DEVICES={meta.get('cuda_visible_devices') or '<not set>'}",
                    "warning",
                )

            active_workers = max(1, min(len(specs), len(valid_videos)))
            self.runtime.emit(
                f"Detected {len(specs)} accelerator(s) · "
                f"{len(valid_videos)} video(s) · "
                f"using {active_workers} one-video-per-GPU worker process(es)"
            )

            completed, failures, throughput, ready_infos = (
                self._run_whole_video_mode(
                    valid_videos,
                    infos,
                    specs,
                    meta,
                    total_frames,
                )
            )

            self.progress.emit(
                max(1, total_frames),
                max(1, total_frames),
                f"✓ Batch Predict completed · inference {throughput:.1f} frame/s",
            )

            self.completed_videos = sorted(completed)
            review_count = sum(r.get('status') == 'Needs arena review' for r in self._arena_rows)
            if failures or review_count:
                self.jobFinished.emit(
                    False,
                    f"Batch completed with {len(failures)} problem(s), {review_count} needing arena review.\n"
                    f"Successful videos: {len(completed)}/{len(valid_videos)}\n"
                    f"Output folder:\n{self.cfg.output_dir}",
                )
            else:
                self.jobFinished.emit(
                    True,
                    f"Batch Predict completed.\n"
                    f"Videos: {len(completed)}\n"
                    f"GPU inference throughput: {throughput:.1f} frame/s\n"
                    f"Workers used: {len(ready_infos)}\n"
                    f"Output folder:\n{self.cfg.output_dir}",
                )

        except InterruptedError:
            self.jobFinished.emit(False, "Prediction stopped.")
        except Exception:
            self.log.emit(traceback.format_exc(), "error")
            self.jobFinished.emit(
                False,
                "Prediction failed. See Logs for the full traceback.",
            )
        finally:
            self.stop()
            self._join_children(timeout_per_process=10.0)
            self._mp_stop_event = None
            self._ctx = None
            path = Path(self.cfg.output_dir) / 'arena_batch_summary.csv'
            checks_arena = self.cfg.arena_calibration or self.cfg.crop_padding is not None
            if checks_arena or (self.cfg.export_csv and completed and path.exists()):
                import csv
                from ...common.arena import write_summary
                try:
                    existing = []
                    if path.is_file():
                        with path.open(encoding='utf-8') as f:
                            existing = list(csv.DictReader(f))
                    current = {str(Path(v)) for v in self.cfg.videos} if checks_arena else completed
                    recorded = {r['video'] for r in self._arena_rows}
                    status = 'Incomplete' if checks_arena else 'Invalidated'
                    reason = 'No completed result; see logs.' if checks_arena else 'Rerun without arena analysis; prior arena totals no longer apply.'
                    self._arena_rows.extend(dict(video=v, status=status, reason=reason) for v in current-recorded)
                    rows = [r for r in existing if r.get('video') not in current] + self._arena_rows
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_summary(path, rows)
                    for row in self._arena_rows:
                        if row.get('status') != 'Completed' or not self.cfg.arena_calibration:
                            write_summary(path.parent/(Path(row['video']).stem+'_ARENA_SUMMARY.csv'), [row])
                except Exception:
                    self.log.emit('Could not write arena summary:\n'+traceback.format_exc(), 'error')

@dataclass
class ReplayPair:
    video_path: str
    json_path: str
    output_path: str


@dataclass
class ReplayConfig:
    pairs: List[ReplayPair]
    kpt_conf: float
    preview_every: int
    boxes: bool
    keypoints: bool
    skeleton: bool
    labels: bool


class ReplayWorker(QThread):
    progress = pyqtSignal(int, int, str)
    preview = pyqtSignal(object)
    log = pyqtSignal(str, str)
    finished = pyqtSignal(bool, str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            total = sum(max(0, video_info(p.video_path)[3]) for p in self.cfg.pairs)
            done = 0
            for pair in self.cfg.pairs:
                data = json.loads(Path(pair.json_path).read_text(encoding="utf-8"))
                fmap = {int(r.get("frame_index", i)): r for i, r in enumerate(data.get("frames", []) or [])}
                w, h, fps, n = video_info(pair.video_path)
                cap = cv2.VideoCapture(pair.video_path)
                Path(pair.output_path).parent.mkdir(parents=True, exist_ok=True)
                wr = cv2.VideoWriter(pair.output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                idx = 0
                if not wr.isOpened():
                    raise RuntimeError(f"Cannot create output video: {pair.output_path}")
                while True:
                    if self._stop:
                        cap.release(); wr.release(); self.finished.emit(False, "Replay stopped."); return
                    ok, f = cap.read()
                    if not ok:
                        break
                    draw_record(
                        f, fmap.get(idx, {"detections": []}), self.cfg.kpt_conf,
                        self.cfg.boxes, self.cfg.keypoints, self.cfg.skeleton, self.cfg.labels,
                    )
                    wr.write(f); idx += 1; done += 1
                    if idx % max(1, self.cfg.preview_every) == 0:
                        self.preview.emit(f.copy())
                    if done % 10 == 0:
                        self.progress.emit(done, max(1, total), f"{Path(pair.video_path).name} {idx}/{n or '?'}")
                cap.release(); wr.release(); self.log.emit(f"Saved {pair.output_path}", "ok")
            self.progress.emit(max(1, total), max(1, total), "Replay finished")
            self.finished.emit(True, "Replay finished. Annotated videos were saved.")
        except Exception:
            self.log.emit(traceback.format_exc(), "error")
            self.finished.emit(False, "Replay failed. See Logs for the full traceback.")
