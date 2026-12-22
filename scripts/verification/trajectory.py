"""A known trajectory and independent expectations for Tracker and Batch Predict."""

import csv
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

MARKER_X_PX = (48, 112, 176, None, 240, 272)
SMOOTHED_X_CM = (4, 8, 15, None, 52, 54)
FPS = 10
SIZE = (320, 240)
OFFSETS = ((16, 0), (10, 4), (10, -4), (8, 0), (0, 6), (0, -6), (-8, 0), (-14, 0), (-20, 0))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_clip(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, SIZE)
    try:
        require(writer.isOpened(), "OpenCV could not create the MJPG fixture")
        for x in MARKER_X_PX:
            image = np.zeros((240, 320, 3), np.uint8)
            if x is not None:
                cv2.circle(image, (x, 120), 10, (255, 255, 255), -1)
            writer.write(image)
    finally:
        writer.release()


class MarkerDetector:
    """Stand in only for YOLO. Locate the marker in actual decoded pixels."""

    def predict(self, frame, **kwargs):
        frames = frame if isinstance(frame, list) else [frame]
        return [self.detect(image) for image in frames]

    def detect(self, frame):
        from torch import tensor

        y, x = np.where(frame[:, :, 1] > 128)
        if not len(x):
            return SimpleNamespace(keypoints=None)
        cx, cy = round(x.mean()), round(y.mean())
        points = [[cx + dx, cy + dy] for dx, dy in OFFSETS]
        return SimpleNamespace(
            keypoints=SimpleNamespace(xy=tensor([points]), conf=tensor([[0.875] * 9])),
            boxes=SimpleNamespace(
                conf=tensor([0.95]), xyxy=tensor([[cx - 20, cy - 6, cx + 16, cy + 6]])
            ),
        )

    __call__ = predict


def marker_worker(*args):
    """Replace only model loading inside the spawned Batch Predict process."""
    from mouse_pose_suite.common import torch_compat
    from multi_gpu_worker import gpu_process_main

    with patch.object(torch_compat, "load_model", return_value=MarkerDetector()):
        gpu_process_main(*args)


def calibration():
    return dict(
        version=1,
        image_size=list(SIZE),
        width_cm=64,
        height_cm=48,
        border_cm=8,
        corners=[[32, 24], [288, 24], [288, 216], [32, 216]],
    )


def read_pose(row):
    return np.array(
        [[float(row[f"kp{k}_{field}"]) for field in ("x", "y", "conf")] for k in range(9)]
    )


def check_batch_markers(folder, rows):
    predictions = json.loads((folder / "markers_PREDICTIONS.json").read_text(encoding="utf-8"))
    require(
        predictions["total_frames"] == len(predictions["frames"]) == len(rows)
        and predictions["fps"] == FPS
        and (predictions["width"], predictions["height"]) == SIZE,
        "Invalid batch prediction metadata",
    )
    for i, (row, frame) in enumerate(zip(rows, predictions["frames"], strict=True)):
        x = MARKER_X_PX[i]
        cm = SMOOTHED_X_CM[i]
        require(
            frame["frame_index"] == i
            and math.isclose(frame["time_sec"], i / FPS)
            and len(frame["detections"]) == int(x is not None),
            f"Invalid batch predictions at frame {i}",
        )
        pose = read_pose(row)
        if x is None:
            require(np.isnan(pose).all(), f"Stale batch pose at frame {i}")
        else:
            np.testing.assert_allclose(pose[:, :2], np.array(OFFSETS) + [x, 120], rtol=0, atol=1e-5)
            np.testing.assert_allclose(pose[:, 2], 0.875)
            np.testing.assert_allclose(frame["detections"][0]["keypoints_xyc"], pose)
        expected_zone = ("Periphery", "Center", "Center", "Missing", "Center", "Center")[i]
        require(row["zone"] == expected_zone, f"Wrong batch zone at frame {i}")
        if cm is not None:
            np.testing.assert_allclose(
                [float(row["arena_x_cm"]), float(row["arena_y_cm"])], [cm, 24], atol=1e-5
            )


def check_batch(folder, fixture=False):
    with (folder / "markers_CSV.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (folder / "arena_batch_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        (summary,) = csv.DictReader(stream)
    require(summary["status"] == "Completed", "Batch did not finish")
    require([int(r["frame_idx"]) for r in rows] == list(range(len(MARKER_X_PX))), "Missing frames")
    zones = ("Center", "Periphery", "Missing")
    previous = None
    transitions = 0
    intervals = 0
    for i, row in enumerate(rows):
        zone = row["zone"]
        require(zone in zones, f"Unknown zone at frame {i}")
        require(
            math.isclose(float(row["time_sec"]), i / FPS, abs_tol=1e-6), f"Wrong time at frame {i}"
        )
        require(
            row["detected"] == ("0" if zone == "Missing" else "1"), f"Wrong detection at frame {i}"
        )
        x, y = float(row["arena_x_cm"]), float(row["arena_y_cm"])
        px, py = float(row["center_x"]), float(row["center_y"])
        step = 0.0
        speed = float(row["speed_cm_s"])
        if zone == "Missing" or previous is None:
            require(math.isnan(speed), f"Speed without an interval at frame {i}")
        if zone == "Missing":
            require(all(math.isnan(v) for v in (x, y, px, py)), f"Stale position at frame {i}")
            previous = None
        else:
            require(0 <= x <= 64 and 0 <= y <= 48, f"Outside arena at frame {i}")
            np.testing.assert_allclose([px, py], [32 + 4 * x, 24 + 4 * y], atol=1e-4)
            if previous is not None:
                intervals += 1
                step = math.dist(previous, (x, y))
                require(math.isclose(speed, step * FPS, abs_tol=1e-4), f"Wrong speed at frame {i}")
                transitions += int(zone != rows[i - 1]["zone"])
            previous = (x, y)
        recorded = float(row["step_distance_cm"])
        require(
            recorded >= 0 and math.isclose(recorded, step, abs_tol=1e-5),
            f"Wrong step at frame {i}",
        )
    if fixture:
        check_batch_markers(folder, rows)
    require(int(summary["transitions"]) == transitions, "Wrong batch transition count")
    for zone in zones:
        seconds = sum(row["zone"] == zone for row in rows) / FPS
        require(
            math.isclose(seconds, float(summary[zone.lower() + "_sec"]), abs_tol=1e-6),
            f"Batch {zone} time does not match CSV",
        )
    valid = sum(row["zone"] != "Missing" for row in rows) / FPS
    require(math.isclose(float(summary["valid_sec"]), valid), "Wrong tracked duration")
    total = sum(float(row["step_distance_cm"]) for row in rows)
    require(
        math.isclose(total, float(summary["distance_cm"]), abs_tol=1e-5),
        "Batch distance does not match CSV",
    )
    require(math.isclose(float(summary["analyzed_sec"]), len(rows) / FPS), "Wrong duration")
    for field, numerator, denominator in (
        ("mean_speed_cm_s", total, intervals / FPS),
        ("center_percent", 100 * float(summary["center_sec"]), valid),
        ("periphery_percent", 100 * float(summary["periphery_sec"]), valid),
    ):
        if denominator:
            require(
                math.isclose(float(summary[field]), numerator / denominator, abs_tol=1e-5),
                f"Incorrect batch {field}",
            )
        else:
            require(summary[field] == "", f"Unexpected batch {field}")
    return dict(frames=len(rows), distance_cm=total, status=summary["status"])


def check_csv(path, count, fps, fixture):
    from mouse_pose_suite.common.arena import Calibration, Measurements

    if fixture:
        require(count == len(MARKER_X_PX) and fps == FPS, "Fixture frame count or FPS changed")
        arena = Calibration(calibration())
        measurements = Measurements(arena, FPS)
    detections = 0
    rows = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            rows += 1
            require(
                i < count and int(row["frame_idx"]) == int(row["clip_frame_idx"]) == i,
                f"Unexpected frame index at row {i}",
            )
            require(
                math.isclose(float(row["time_sec"]), i / fps, abs_tol=1e-6),
                f"Incorrect timestamp at frame {i}",
            )
            require(row["detected"] in ("0", "1"), f"Invalid detection at frame {i}")
            detected = int(row["detected"])
            detections += detected
            pose = read_pose(row)
            if detected:
                require(
                    np.isfinite(pose).all() and np.all((0 <= pose[:, 2]) & (pose[:, 2] <= 1)),
                    f"Invalid nine-point pose at frame {i}",
                )
            else:
                require(np.isnan(pose).all(), f"Stale landmarks at frame {i}")
            if fixture:
                x = MARKER_X_PX[i]
                center = [float(row["center_x"]), float(row["center_y"])]
                require(detected == (x is not None), f"Incorrect detection at frame {i}")
                expected_speed = (0, 640, 640, 0, 0, 320)[i]
                require(
                    math.isclose(float(row["speed_px_s"]), expected_speed, abs_tol=1e-5),
                    f"Incorrect speed at frame {i}",
                )
                if x is not None:
                    np.testing.assert_allclose(center, [x, 120], rtol=0, atol=1e-5)
                    np.testing.assert_allclose(
                        pose[:, :2], np.array(OFFSETS) + center, rtol=0, atol=1e-5
                    )
                    np.testing.assert_allclose(pose[:, 2], 0.875)
                else:
                    require(np.isnan(center).all(), "Unsmoothed center persisted across gap")
                measured_x = measurements.update(center if detected else None)[0]
                expected_x = SMOOTHED_X_CM[i]
                if expected_x is None:
                    require(math.isnan(measured_x), "Arena position persisted across gap")
                else:
                    require(
                        math.isclose(measured_x, expected_x, abs_tol=1e-5),
                        f"Incorrect arena position at frame {i}",
                    )
    require(rows == count > 0, f"Expected {count} CSV rows, got {rows}")
    result: dict[str, object] = dict(frames=rows, detections=detections)
    if fixture:
        summary = measurements.summary()
        for key, expected in dict(
            distance_cm=13, center_sec=0.4, periphery_sec=0.1, missing_sec=0.1, transitions=1
        ).items():
            require(
                math.isclose(float(summary[key]), expected, abs_tol=1e-5),
                f"{key}: expected {expected}, got {summary[key]}",
            )
        result["arena"] = summary
    return result


def check_heatmap(folder):
    image = cv2.imread(str(folder / "markers_occupancy.png"))
    require(image is not None and image.std() > 0, "Missing or blank heat map")
    occupied = {(32, 96), (96, 96), (160, 96), (224, 96), (256, 96)}
    seen = set()
    seconds = 0.0
    with (folder / "markers_occupancy.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            cell = (float(row["x_min"]), float(row["y_min"]))
            expected = int(cell in occupied)
            require(
                row["unit"] == "px"
                and int(row["frame_count"]) == expected
                and math.isclose(float(row["dwell_seconds"]), expected / FPS),
                f"Unexpected occupancy at {cell}",
            )
            require(cell not in seen, f"Duplicate cell {cell}")
            seen.add(cell)
            seconds += float(row["dwell_seconds"])
    require(
        seen == {(x, y) for x in range(0, 320, 32) for y in range(0, 240, 32)},
        "Unexpected occupancy grid",
    )
    return seconds


def check_video(raw, annotated, count, fps, size, markers=False):
    source = cv2.VideoCapture(str(raw))
    overlay = cv2.VideoCapture(str(annotated))
    try:
        for cap, path in ((source, raw), (overlay, annotated)):
            require(cap.isOpened(), f"Cannot decode {path.name}")
            require(
                math.isclose(cap.get(cv2.CAP_PROP_FPS), fps, abs_tol=0.01),
                f"Wrong FPS in {path.name}",
            )
        for i in range(count):
            ok, image = source.read()
            annotated_ok, rendered = overlay.read()
            require(
                ok
                and annotated_ok
                and image.shape == rendered.shape
                and image.shape[1::-1] == size,
                f"Missing or mis-sized video frame {i}",
            )
            require(
                np.any(cv2.absdiff(image, rendered) > 32), f"No visible annotations at frame {i}"
            )
            if markers:
                y, x = np.where(image[:, :, 1] > 128)
                actual = (round(x.mean()), round(y.mean())) if len(x) else None
                expected = (MARKER_X_PX[i], 120) if MARKER_X_PX[i] is not None else None
                require(actual == expected, f"Wrong marker at frame {i} in {raw.name}")
        require(not source.read()[0] and not overlay.read()[0], "Extra exported frames")
    finally:
        source.release()
        overlay.release()
