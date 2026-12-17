"""Find stretches where the OFT tracker cannot follow a mouse in a video."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from mouse_pose_suite.common.labels import SCHEMA_7
from evaluate_open_field import (
    DEFAULT_MODEL,
    DET_CONF,
    KPT_CONF,
    Prediction,
    pose_center,
    prediction_from_result,
    tracker_candidate,
)


ROOT = Path(__file__).resolve().parent.parent
NODE_NAMES = tuple(name.replace(" ", "_") for name in SCHEMA_7.labels)
FRAME_FIELDS = (
    "frame_index", "time_sec", "status", "production_detected", "trackable",
    "candidate_count", "production_candidate_count", "candidate_confidences",
    "selected_index", "box_conf", "box_x1", "box_y1", "box_x2", "box_y2",
    "center_x", "center_y", "image",
) + tuple(f"{name}_{axis}" for name in NODE_NAMES for axis in ("x", "y"))
INTERVAL_FIELDS = (
    "start_frame", "end_frame", "start_sec", "end_sec", "duration_sec",
    "frame_count", "no_candidate", "below_threshold", "no_pose", "no_center",
    "representative_frame", "image",
)
REASONS = ("no_candidate", "below_threshold", "no_pose", "no_center")


def classify_prediction(prediction: Prediction, frame_index: int, fps: float) -> dict:
    """Use the production thresholds and candidate ranking, retaining weak boxes."""
    confidences = prediction.box_conf
    eligible = int(np.count_nonzero(confidences >= DET_CONF))
    row = dict.fromkeys(FRAME_FIELDS, "")
    row.update(
        frame_index=frame_index,
        time_sec=round(frame_index / fps, 3),
        candidate_count=len(confidences),
        production_candidate_count=eligible,
        candidate_confidences=json.dumps([round(float(value), 4) for value in confidences]),
        production_detected=0,
        trackable=0,
    )
    if not len(confidences):
        row["status"] = "no_candidate"
        return row
    if not eligible:
        row["status"] = "below_threshold"
        return row

    has_pose = len(prediction.keypoints) == len(confidences) and prediction.keypoints.shape[1] > 0
    if not has_pose:
        row["status"] = "no_pose"
        return row
    selected = tracker_candidate(prediction)
    if selected is None:
        raise RuntimeError("No candidate selected despite an eligible box")
    row["selected_index"] = selected
    row["box_conf"] = round(float(confidences[selected]), 4)
    row.update(zip(("box_x1", "box_y1", "box_x2", "box_y2"),
                   (round(float(value), 2) for value in prediction.boxes[selected])))
    row["production_detected"] = 1
    confidence = None if prediction.keypoint_conf is None else prediction.keypoint_conf[selected]
    points = prediction.keypoints[selected]
    for index, name in enumerate(NODE_NAMES):
        if index < len(points) and (confidence is None or confidence[index] >= KPT_CONF) and np.isfinite(points[index]).all():
            row[f"{name}_x"], row[f"{name}_y"] = (round(float(value), 2) for value in points[index])
    center = pose_center(points, confidence)
    if center is None or not np.isfinite(center).all():
        row["status"] = "no_center"
    else:
        row.update(status="detected", trackable=1,
                   center_x=round(float(center[0]), 2), center_y=round(float(center[1]), 2))
    return row


def update_interval(intervals: list[dict], active: dict | None, row: dict, fps: float) -> dict | None:
    """Group consecutive untrackable frames without retaining all frame records."""
    if row["trackable"]:
        if active is not None:
            intervals.append(active)
        return None
    frame = row["frame_index"]
    if active is None:
        active = {field: 0 for field in REASONS}
        active.update(start_frame=frame, start_sec=round(frame / fps, 3), image="")
    active["end_frame"] = frame
    active["end_sec"] = round(frame / fps, 3)
    active["frame_count"] = frame - active["start_frame"] + 1
    active["duration_sec"] = round(active["frame_count"] / fps, 3)
    active["representative_frame"] = (active["start_frame"] + frame) // 2
    active[row["status"]] += 1
    return active


def save_interval_images(video: Path, intervals: list[dict], output: Path, top: int, fps: float) -> None:
    if top <= 0:
        return
    images = output / "images"
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot reopen video for review images: {video}")
    try:
        for interval in intervals[:top]:
            frame_index = interval["representative_frame"]
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                print(f"Warning: could not read review frame {frame_index} from {video}")
                continue
            images.mkdir(parents=True, exist_ok=True)
            name = f"frame_{frame_index:09d}.jpg"
            label = f"Missing {interval['duration_sec']:.2f}s at {frame_index / fps:.2f}s (frame {frame_index})"
            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            if not cv2.imwrite(str(images / name), frame):
                raise RuntimeError(f"Could not write {images / name}")
            interval["image"] = str(Path("images") / name)
    finally:
        capture.release()


def audit_video(video: Path, model, output: Path, imgsz: int, batch: int, limit_frames: int | None,
                top: int, device: str | None, save_all_untracked: bool = False) -> None:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise RuntimeError(f"Cannot determine frame rate: {video}")
    untracked_dir = output / "untracked"
    if save_all_untracked and untracked_dir.exists() and any(untracked_dir.iterdir()):
        capture.release()
        raise FileExistsError(f"Review frames already exist: {untracked_dir}. Choose a new --output directory.")
    output.mkdir(parents=True, exist_ok=True)
    intervals: list[dict] = []
    active = None
    frame_index = 0
    try:
        with (output / "frames.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FRAME_FIELDS)
            writer.writeheader()
            while limit_frames is None or frame_index < limit_frames:
                frames = []
                for _ in range(min(batch, limit_frames - frame_index) if limit_frames is not None else batch):
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(frame)
                if not frames:
                    break
                options = dict(imgsz=imgsz, conf=0.05, iou=0.70, verbose=False)
                if device is not None:
                    options["device"] = device
                results = model.predict(frames, **options)
                if len(results) != len(frames):
                    raise RuntimeError(f"Model returned {len(results)} predictions for {len(frames)} frames")
                for frame, result in zip(frames, results):
                    row = classify_prediction(prediction_from_result(result), frame_index, fps)
                    if save_all_untracked and not row["trackable"]:
                        untracked_dir.mkdir(exist_ok=True)
                        name = f"frame_{frame_index:09d}.jpg"
                        if not cv2.imwrite(str(untracked_dir / name), frame):
                            raise RuntimeError(f"Could not write {untracked_dir / name}")
                        row["image"] = str(Path("untracked") / name)
                    writer.writerow(row)
                    active = update_interval(intervals, active, row, fps)
                    frame_index += 1
                if frame_index // 1000 != (frame_index - len(frames)) // 1000:
                    print(f"{video.name}: {frame_index}/{total_frames or '?'} frames", flush=True)
                if len(frames) < batch:
                    break
    finally:
        capture.release()
    if active is not None:
        intervals.append(active)
    intervals.sort(key=lambda item: (-item["frame_count"], item["start_frame"]))
    save_interval_images(video, intervals, output, top, fps)
    with (output / "intervals.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=INTERVAL_FIELDS)
        writer.writeheader()
        writer.writerows(intervals)
    print(f"{video.name}: {frame_index} frames, {sum(item['frame_count'] for item in intervals)} untrackable, "
          f"{len(intervals)} intervals -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path, help="OFT video files to audit")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "open_field_video_audit")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference input size (default: OFT setting, 1280)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit-frames", type=int, help="Only read this many frames per video (smoke test)")
    parser.add_argument("--top", type=int, default=20, help="Save images for this many longest gaps")
    parser.add_argument("--save-all-untracked", action="store_true",
                        help="Save every untrackable frame at its original video resolution")
    parser.add_argument("--device", help="Ultralytics device, e.g. 0 or cpu (default: auto)")
    args = parser.parse_args()
    if args.imgsz <= 0 or args.batch <= 0 or args.top < 0 or (args.limit_frames is not None and args.limit_frames <= 0):
        parser.error("imgsz and batch must be positive; top must be nonnegative; limit-frames must be positive")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    for video in args.videos:
        if not video.is_file():
            parser.error(f"Video not found: {video}")
    from mouse_pose_suite.common.torch_compat import load_model as YOLO

    model = YOLO(str(args.model))
    for video in args.videos:
        audit_video(video, model, args.output / video.stem / f"imgsz_{args.imgsz}",
                    args.imgsz, args.batch, args.limit_frames, args.top, args.device,
                    args.save_all_untracked)


if __name__ == "__main__":
    main()
