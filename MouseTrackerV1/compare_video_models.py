"""Compare pose-model coverage on every video; save all frames untracked by the new model.

From the project root:
python MouseTrackerV1/compare_video_models.py --videos videos --device 0 \
    --old-model YOLOv26-x.pt \
    --new-model runs/epm_improvement_gpu_complete/train/weights/best.pt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import cv2
import numpy as np

from evaluate_open_field import DET_CONF, KPT_CONF, ROOT
from evaluate_open_field_video import REASONS, audit_video

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg", ".webm"}
PAIR_FIELDS = ("frame_index", "time_sec", "outcome", "old_status", "new_status",
               "old_box_conf", "new_box_conf", "center_disagreement_px", "new_missed_image")
OUTCOMES = ("recovered", "newly_untracked", "untracked_both", "tracked_both")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def add_rates(stats):
    frames = stats["frames"]
    for name in ("old", "new"):
        stats[f"{name}_untracked_pct"] = 100 * stats[f"{name}_untracked_frames"] / frames
        stats[f"{name}_coverage_pct"] = 100 - stats[f"{name}_untracked_pct"]
    stats["coverage_gain_percentage_points"] = stats["new_coverage_pct"] - stats["old_coverage_pct"]
    old = stats["old_untracked_frames"]
    stats["untracked_reduction_pct"] = 100 * (old - stats["new_untracked_frames"]) / old if old else None
    stats["recovered_of_old_untracked_pct"] = 100 * stats["recovered"] / old if old else None
    return stats


def compare_csv(old_path, new_path, output, fps):
    """Pair every frame, refusing mismatched/truncated audits rather than comparing totals."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame rate")
    stats = dict(frames=0, duration_sec=0., **dict.fromkeys(OUTCOMES, 0))
    for name in ("old", "new"):
        stats.update({f"{name}_untracked_frames": 0, f"{name}_untracked_sec": 0.,
            f"{name}_gap_count": 0, f"{name}_gaps_at_least_1sec": 0, f"{name}_longest_gap_sec": 0.})
        stats.update({f"{name}_{reason}": 0 for reason in REASONS})
    gaps = {"old": 0, "new": 0}
    distances = []

    def finish_gap(name):
        if gaps[name]:
            duration = gaps[name] / fps
            stats[f"{name}_gap_count"] += 1
            stats[f"{name}_gaps_at_least_1sec"] += int(duration >= 1)
            stats[f"{name}_longest_gap_sec"] = max(stats[f"{name}_longest_gap_sec"], duration)
            gaps[name] = 0

    with old_path.open(newline="") as old_file, new_path.open(newline="") as new_file, output.open("w", newline="") as paired:
        old_reader, new_reader = csv.DictReader(old_file), csv.DictReader(new_file)
        required = {"frame_index", "time_sec", "trackable", "status", "box_conf", "center_x", "center_y", "image"}
        if not required <= set(old_reader.fieldnames or []) or not required <= set(new_reader.fieldnames or []):
            raise ValueError("Audits lack the required frame-level columns")
        writer = csv.DictWriter(paired, fieldnames=PAIR_FIELDS); writer.writeheader()
        for index, pair in enumerate(zip_longest(old_reader, new_reader)):
            old, new = pair
            if old is None or new is None or int(old["frame_index"]) != index or int(new["frame_index"]) != index:
                raise ValueError("Audits have different lengths or nonconsecutive frame indices")
            if old["time_sec"] != new["time_sec"] or abs(float(old["time_sec"]) - index/fps) > .002:
                raise ValueError("Audits have different timestamps/frame rates")
            if old["trackable"] not in ("0", "1") or new["trackable"] not in ("0", "1"):
                raise ValueError("Invalid trackable flag")
            old_ok, new_ok = old["trackable"] == "1", new["trackable"] == "1"
            outcome = ("tracked_both" if old_ok else "recovered") if new_ok else ("newly_untracked" if old_ok else "untracked_both")
            stats[outcome] += 1; stats["frames"] += 1
            distance = ""
            if old_ok and new_ok:
                distance = math.hypot(float(old["center_x"])-float(new["center_x"]),
                                      float(old["center_y"])-float(new["center_y"]))
                if not math.isfinite(distance):
                    raise ValueError("Non-finite center in a trackable frame")
                distances.append(distance)
            for name, row, ok in (("old", old, old_ok), ("new", new, new_ok)):
                if ok:
                    if row["status"] != "detected":
                        raise ValueError("Trackable flag contradicts status")
                    finish_gap(name)
                else:
                    if row["status"] not in REASONS:
                        raise ValueError("Unrecognized untracked-frame reason")
                    stats[f"{name}_untracked_frames"] += 1
                    stats[f"{name}_{row['status']}"] += 1
                    gaps[name] += 1
            writer.writerow(dict(frame_index=index, time_sec=new["time_sec"], outcome=outcome,
                old_status=old["status"], new_status=new["status"], old_box_conf=old["box_conf"],
                new_box_conf=new["box_conf"], center_disagreement_px=distance,
                new_missed_image=str(Path("new") / new["image"]) if new["image"] else ""))
    if not stats["frames"]:
        raise ValueError("No video frames decoded")
    stats["duration_sec"] = stats["frames"] / fps
    for name in ("old", "new"):
        finish_gap(name)
        stats[f"{name}_untracked_sec"] = stats[f"{name}_untracked_frames"] / fps
    stats["center_disagreement_frames"] = len(distances)
    for label, percentile in (("median", 50), ("p95", 95)):
        stats[f"center_disagreement_{label}_px"] = float(np.percentile(distances, percentile)) if distances else None
    return add_rates(stats)


def aggregate(rows):
    """Frame-weighted totals; durations retain each recording's own FPS."""
    summed = ["frames", "duration_sec", *OUTCOMES]
    for name in ("old", "new"):
        summed.extend(f"{name}_{field}" for field in ("untracked_frames", "untracked_sec", "gap_count", "gaps_at_least_1sec", *REASONS))
    totals = {key: sum(row[key] for row in rows) for key in summed}
    totals["videos_compared"] = len(rows)
    for name in ("old", "new"):
        totals[f"{name}_longest_gap_sec"] = max(row[f"{name}_longest_gap_sec"] for row in rows)
        totals[f"{name}_audit_seconds"] = sum(row[f"{name}_audit_seconds"] for row in rows)
    return add_rates(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", type=Path, default=ROOT / "videos", help="Video folder, scanned recursively")
    parser.add_argument("--old-model", type=Path, default=ROOT / "YOLOv26-x.pt")
    parser.add_argument("--new-model", type=Path, default=ROOT / "runs/epm_improvement_gpu_complete/train/weights/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/model_video_comparison", help="Fresh output folder")
    parser.add_argument("--device", help="0 for NVIDIA, mps for Mac, cpu, or omit for auto")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--limit-frames", type=int, help="Smoke test: compare only this many frames per video")
    args = parser.parse_args()
    if args.imgsz <= 0 or args.batch <= 0 or (args.limit_frames is not None and args.limit_frames <= 0):
        parser.error("imgsz, batch, and limit-frames must be positive")
    if not args.videos.is_dir():
        parser.error(f"Video folder not found: {args.videos}")
    for path in (args.old_model, args.new_model):
        if not path.is_file():
            parser.error(f"Model not found: {path}")
    videos = sorted(p for p in args.videos.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if not videos:
        parser.error("No supported videos found")
    if args.output.exists():
        parser.error("Output folder already exists; choose a new --output to preserve previous results")
    from mouse_pose_suite.common.torch_compat import load_model as YOLO
    import ultralytics
    import torch
    models = {"old": YOLO(str(args.old_model)), "new": YOLO(str(args.new_model))}
    shapes = []
    for model in models.values():
        if model.task != "pose":
            parser.error("Both checkpoints must be pose models")
        shapes.append(list(model.model.model[-1].kpt_shape))
    if shapes[0] != shapes[1] or shapes[0][0] < 7:
        parser.error("Models must have matching keypoint shapes with the seven established body landmarks")
    args.output.mkdir(parents=True)
    metadata = dict(status="running", videos_root=str(args.videos.resolve()),
        old_model=str(args.old_model.resolve()), new_model=str(args.new_model.resolve()),
        old_model_sha256=sha(args.old_model), new_model_sha256=sha(args.new_model),
        settings=dict(imgsz=args.imgsz, batch=args.batch, requested_device=args.device,
            diagnostic_conf=.05, detection_conf=DET_CONF, keypoint_conf=KPT_CONF, iou=.70,
            limit_frames=args.limit_frames),
        versions=dict(torch=torch.__version__, ultralytics=ultralytics.__version__, opencv=cv2.__version__),
        videos=[str(p.relative_to(args.videos)) for p in videos])
    manifest = args.output / "run.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    summaries, errors = [], []
    for video in videos:
        relative = video.relative_to(args.videos)
        destination = args.output / "videos" / relative
        destination.mkdir(parents=True)
        try:
            initial = video.stat()
            capture = cv2.VideoCapture(str(video))
            try:
                if not capture.isOpened():
                    raise RuntimeError("Cannot open video")
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                advertised_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                capture.release()
            times = {}
            for name, model in models.items():
                print(f"{relative}: auditing {name} model", flush=True)
                started = time.perf_counter()
                audit_video(video, model, destination / name, args.imgsz, args.batch,
                    args.limit_frames, 0, args.device, save_all_untracked=name == "new")
                times[f"{name}_audit_seconds"] = time.perf_counter() - started
            final = video.stat()
            if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
                raise RuntimeError("Source video changed while auditing")
            stats = compare_csv(destination / "old/frames.csv", destination / "new/frames.csv", destination / "comparison.csv", fps)
            summary = dict(video=str(relative), fps=fps, width=width, height=height,
                source_bytes=initial.st_size, source_mtime_ns=initial.st_mtime_ns,
                advertised_frames=advertised_frames, **stats, **times,
                old_device=str(models["old"].device), new_device=str(models["new"].device))
            summaries.append(summary)
            write_csv(args.output / "summary.csv", summaries)
            print(f"{relative}: untracked {stats['old_untracked_frames']} -> {stats['new_untracked_frames']}; "
                  f"recovered {stats['recovered']}, newly untracked {stats['newly_untracked']}", flush=True)
        except Exception as error:
            errors.append(dict(video=str(relative), error=str(error)))
            print(f"FAILED {relative}: {error}", flush=True)
            write_csv(args.output / "errors.csv", errors)
    metadata.update(status="complete" if not errors else "completed_with_errors", compared=len(summaries), failed=len(errors))
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    if summaries:
        (args.output / "overall.json").write_text(json.dumps(aggregate(summaries), indent=2) + "\n")
    (args.output / "README.md").write_text(
        "# Old/new video comparison\n\n"
        "summary.csv contains per-video results; overall.json uses frame-weighted totals over successful comparisons. "
        "run.json records checkpoints, versions and settings; errors.csv lists failed videos when present.\n\n"
        "Each videos/<relative video filename>/ folder contains old/new frame and gap CSVs, paired comparison.csv, "
        "and new/untracked/ with every newly untrackable frame at source resolution (clean JPEGs, no overlays). "
        "The old model's missed images are not exported. Video filename extensions and subfolders prevent name collisions.\n\n"
        "Recovered = old untrackable, new trackable. Newly untracked = old trackable, new untrackable. "
        "Reduction may be negative; it is undefined when the old model has no untracked frames. "
        "center_disagreement_px compares model positions on frames both track; it is not positional error against ground truth.\n\n"
        "Trackable means a pose supplies a finite center at detection confidence 0.25/keypoint confidence 0.20. "
        "No-candidate means no candidate survived diagnostic confidence 0.05. Missing counts include empty scenes and fully hidden animals. "
        "Review recovered detections, newly missing frames, and large center disagreements before claiming accuracy or fewer false positives.\n\n"
        "Audit runtime includes decoding, inference, CSV writing, and (new model only) JPEG export. "
        "It is end-to-end job time, not a fair inference-speed benchmark. Stored per-frame poses allow later manual accuracy review. "
        "Partial smoke tests are identified by limit_frames in run.json. An advertised frame-count mismatch is reported, not silently padded.\n")
    print(f"Results: {args.output.resolve()} ({len(summaries)} compared, {len(errors)} failed)")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
