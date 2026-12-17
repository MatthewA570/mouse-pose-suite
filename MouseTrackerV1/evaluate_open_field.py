"""Audit the current YOLO pose model on the repository's open-field images."""
from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path(__file__).resolve().parent / "YOLOv26-x.pt"
DEFAULT_DATA = ROOT / "data" / "yolo_dataset"
DEFAULT_OUTPUT = ROOT / "runs" / "open_field_audit"
DET_CONF = 0.25
KPT_CONF = 0.20
BODY_INDICES = (3, 4, 5, 6)
ALLOWED_SOURCES = {
    "MUJAN": {
        "Mujan_1280_MUJAN_1",
        "Mujan_1280_MUJAN_2",
        "Mujan_1280_MUJAN_5",
        "Mujan_1280_MUJAN_6",
    },
    "SAKINAH": {"MUJAN"},
    "YUJHEN": {
        "YU_1280_MUJAN_1",
        "YU_1280_MUJAN_2",
        "YU_1280_MUJAN_3",
        "YU_1280_MUJAN_4",
        "YU_1280_MUJAN_5",
        "YU_1280_MUJAN_7",
    },
}
STATUS_ORDER = {
    "missing_detection": 0,
    "wrong_box": 1,
    "missing_center": 2,
    "selection_error": 3,
    "ok": 4,
}


@dataclass(frozen=True)
class Annotation:
    box: np.ndarray  # normalized cx, cy, width, height
    keypoints: np.ndarray  # normalized x, y, visibility


@dataclass(frozen=True)
class Sample:
    dataset: str
    source: str
    split: str
    image: Path
    label: Path
    target: Annotation
    annotation_count: int
    excluded_annotations: int

    @property
    def role(self):
        return "held_out" if self.dataset == "SAKINAH" else "diagnostic"


@dataclass(frozen=True)
class Prediction:
    boxes: np.ndarray
    box_conf: np.ndarray
    keypoints: np.ndarray
    keypoint_conf: np.ndarray | None


def source_from_stem(stem: str) -> str:
    return stem.rsplit("_top_", 1)[0]


def frame_from_stem(stem: str) -> int | None:
    match = re.search(r"_top_(\d+)$", stem)
    return int(match.group(1)) if match else None


def parse_label(path: Path) -> tuple[list[Annotation], list[str]]:
    annotations, errors = [], []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            values = np.asarray([float(value) for value in line.split()], dtype=np.float32)
        except ValueError:
            errors.append(f"line {line_number}: non-numeric value")
            continue
        if not np.isfinite(values).all():
            errors.append(f"line {line_number}: non-finite value")
            continue
        if len(values) < 26 or (len(values) - 5) % 3 or int(values[0]) != 0:
            errors.append(f"line {line_number}: invalid YOLO-pose row ({len(values)} columns)")
            continue
        keypoints = values[5:].reshape(-1, 3)
        if len(keypoints) not in (7, 9):
            errors.append(f"line {line_number}: expected 7 or 9 keypoints, got {len(keypoints)}")
            continue
        if np.any(values[1:5] < 0) or np.any(values[1:5] > 1):
            errors.append(f"line {line_number}: box is outside normalized bounds")
            continue
        annotations.append(Annotation(values[1:5], keypoints))
    if not annotations and not errors:
        errors.append("empty label file")
    return annotations, errors


def edge_clearance(annotation: Annotation) -> float:
    cx, cy, width, height = annotation.box
    return float(min(cx - width / 2, cy - height / 2, 1 - cx - width / 2, 1 - cy - height / 2))


def scan_samples(data_root: Path) -> tuple[list[Sample], list[dict]]:
    samples, issues = [], []
    visibility = {}
    for dataset, allowed_sources in ALLOWED_SOURCES.items():
        for split in ("train", "val"):
            label_dir = data_root / dataset / "labels" / split
            for label in sorted(label_dir.glob("*.txt")):
                source = source_from_stem(label.stem)
                if source not in allowed_sources:
                    continue
                annotations, errors = parse_label(label)
                image = data_root / dataset / "images" / split / f"{label.stem}.jpg"
                for error in errors:
                    issues.append(_issue(dataset, source, split, image.name, "malformed_label", error))
                if not image.exists():
                    issues.append(_issue(dataset, source, split, image.name, "missing_image", str(image)))
                    continue
                if not annotations:
                    continue
                key = (dataset, source)
                counts = visibility.setdefault(key, np.zeros(4, dtype=np.int64))
                for annotation in annotations:
                    counts[0] += 1
                    if len(annotation.keypoints) >= 9:
                        counts[1] += 1
                        counts[2:] += annotation.keypoints[7:9, 2] > 0

                target = max(annotations, key=edge_clearance)
                excluded = len(annotations) - 1
                if excluded:
                    issue_type = "external_mouse_annotation" if dataset == "YUJHEN" and source == "YU_1280_MUJAN_4" else "multiple_annotations"
                    issues.append(_issue(dataset, source, split, image.name, issue_type, f"excluded {excluded} edge-most annotation(s)"))
                samples.append(Sample(dataset, source, split, image, label, target, len(annotations), excluded))

    for (dataset, source), counts in sorted(visibility.items()):
        if counts[0] == counts[1] and not counts[2:].any():
            issues.append(_issue(dataset, source, "all", "", "unused_keypoints_7_8", "schema declares 9 keypoints but only the first 7 are labeled"))
    return samples, issues


def _issue(dataset, source, split, image, issue, detail):
    return {"dataset": dataset, "source": source, "split": split, "image": image, "issue": issue, "detail": detail}


def normalized_box_to_pixels(box: np.ndarray, width: int, height: int) -> np.ndarray:
    cx, cy, bw, bh = box
    return np.asarray([(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height], dtype=np.float32)


def box_iou(left: np.ndarray, right: np.ndarray) -> float:
    x1, y1 = np.maximum(left[:2], right[:2])
    x2, y2 = np.minimum(left[2:], right[2:])
    intersection = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    left_area = max(0.0, float(left[2] - left[0])) * max(0.0, float(left[3] - left[1]))
    right_area = max(0.0, float(right[2] - right[0])) * max(0.0, float(right[3] - right[1]))
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def tracker_candidate(prediction: Prediction) -> int | None:
    best_index, best_score = None, -math.inf
    for index, confidence in enumerate(prediction.box_conf):
        if confidence < DET_CONF:
            continue
        if prediction.keypoint_conf is None:
            visible, mean_conf = len(prediction.keypoints[index]), 1.0
        else:
            shown = prediction.keypoint_conf[index] >= KPT_CONF
            visible = int(shown.sum())
            mean_conf = float(prediction.keypoint_conf[index][shown].mean()) if visible else 0.0
        score = float(confidence) * 100 + visible * 10 + mean_conf
        if score > best_score:
            best_index, best_score = index, score
    return best_index


def oracle_candidate(prediction: Prediction, target_box: np.ndarray) -> int | None:
    candidates = [index for index, confidence in enumerate(prediction.box_conf) if confidence >= DET_CONF]
    return max(candidates, key=lambda index: box_iou(target_box, prediction.boxes[index]), default=None)


def pose_center(keypoints: np.ndarray, confidence: np.ndarray | None = None) -> np.ndarray | None:
    indices = [index for index in BODY_INDICES if index < len(keypoints) and (confidence is None or confidence[index] >= KPT_CONF)]
    if not indices:
        if confidence is None:
            indices = list(range(len(keypoints)))
        else:
            indices = np.flatnonzero(confidence >= KPT_CONF).tolist()
    return np.mean(keypoints[indices], axis=0) if indices else None


def prediction_from_result(result) -> Prediction:
    boxes = result.boxes.xyxy.detach().cpu().numpy() if result.boxes is not None else np.empty((0, 4), dtype=np.float32)
    box_conf = result.boxes.conf.detach().cpu().numpy() if result.boxes is not None else np.empty(0, dtype=np.float32)
    keypoints = result.keypoints.xy.detach().cpu().numpy() if result.keypoints is not None else np.empty((0, 0, 2), dtype=np.float32)
    keypoint_conf = None if result.keypoints is None or result.keypoints.conf is None else result.keypoints.conf.detach().cpu().numpy()
    return Prediction(boxes, box_conf, keypoints, keypoint_conf)


def evaluate_sample(sample: Sample, prediction: Prediction, width: int, height: int) -> tuple[dict, dict]:
    target_box = normalized_box_to_pixels(sample.target.box, width, height)
    gt_keypoints = sample.target.keypoints[:, :2] * np.asarray([width, height])
    gt_visible = sample.target.keypoints[:, 2] > 0
    gt_center = pose_center(gt_keypoints, gt_visible.astype(np.float32))
    oracle = oracle_candidate(prediction, target_box)
    selected = tracker_candidate(prediction)

    def candidate_metrics(index):
        if index is None:
            return None, None, None, None
        conf = None if prediction.keypoint_conf is None else prediction.keypoint_conf[index]
        center = pose_center(prediction.keypoints[index], conf)
        error = None if center is None or gt_center is None else float(np.linalg.norm(center - gt_center))
        return float(prediction.box_conf[index]), box_iou(target_box, prediction.boxes[index]), center, error

    oracle_conf, oracle_iou, oracle_center, oracle_error = candidate_metrics(oracle)
    selected_conf, selected_iou, selected_center, selected_error = candidate_metrics(selected)
    if oracle is None or oracle_iou < 0.5:
        status = "missing_detection" if oracle is None else "wrong_box"
    elif selected is None or selected_iou < 0.5:
        status = "selection_error"
    elif selected_center is None:
        status = "missing_center"
    else:
        status = "ok"

    row = {
        "dataset": sample.dataset,
        "source": sample.source,
        "original_split": sample.split,
        "benchmark_role": sample.role,
        "image": str(sample.image),
        "frame_number": frame_from_stem(sample.image.stem),
        "width": width,
        "height": height,
        "annotation_count": sample.annotation_count,
        "excluded_annotations": sample.excluded_annotations,
        "candidate_count": int((prediction.box_conf >= DET_CONF).sum()),
        "status": status,
        "oracle_index": oracle,
        "tracker_index": selected,
        "tracker_matches_oracle": oracle == selected,
        "oracle_box_conf": oracle_conf,
        "tracker_box_conf": selected_conf,
        "oracle_iou": oracle_iou,
        "tracker_iou": selected_iou,
        "gt_center_x": None if gt_center is None else float(gt_center[0]),
        "gt_center_y": None if gt_center is None else float(gt_center[1]),
        "oracle_center_x": None if oracle_center is None else float(oracle_center[0]),
        "oracle_center_y": None if oracle_center is None else float(oracle_center[1]),
        "tracker_center_x": None if selected_center is None else float(selected_center[0]),
        "tracker_center_y": None if selected_center is None else float(selected_center[1]),
        "oracle_center_error_px": oracle_error,
        "oracle_center_error_pct_width": None if oracle_error is None else oracle_error / width * 100,
        "tracker_center_error_px": selected_error,
        "tracker_center_error_pct_width": None if selected_error is None else selected_error / width * 100,
    }
    for index in range(7):
        value = None
        if selected is not None and index < len(prediction.keypoints[selected]) and index < len(gt_keypoints) and gt_visible[index]:
            value = float(np.linalg.norm(prediction.keypoints[selected][index] - gt_keypoints[index]))
        row[f"tracker_kp{index}_error_px"] = value
    drawing = {"target_box": target_box, "gt_center": gt_center, "oracle": oracle, "selected": selected, "oracle_center": oracle_center, "selected_center": selected_center}
    return row, drawing


def rank_rows(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: (STATUS_ORDER[row["status"]], -(row["tracker_center_error_pct_width"] or 0), row["image"]))


def summarize(rows: list[dict]) -> list[dict]:
    groups = {("all", "all", "all"): rows}
    for row in rows:
        groups.setdefault((row["benchmark_role"], row["dataset"], row["source"]), []).append(row)
    summary = []
    for (role, dataset, source), group in sorted(groups.items()):
        errors = [row["tracker_center_error_px"] for row in group if row["tracker_center_error_px"] is not None]
        normalized_errors = [row["tracker_center_error_pct_width"] for row in group if row["tracker_center_error_pct_width"] is not None]
        oracle_errors = [row["oracle_center_error_px"] for row in group if row["oracle_center_error_px"] is not None]
        disagreements = sum(not row["tracker_matches_oracle"] for row in group)
        missing = sum(row["status"] == "missing_detection" for row in group)
        wrong = sum(row["status"] == "wrong_box" for row in group)
        selection = sum(row["status"] == "selection_error" for row in group)
        record = {
            "benchmark_role": role,
            "dataset": dataset,
            "source": source,
            "images": len(group),
            "missing_detections": missing,
            "missing_detection_rate": missing / len(group),
            "wrong_boxes": wrong,
            "wrong_box_rate": wrong / len(group),
            "missing_centers": sum(row["status"] == "missing_center" for row in group),
            "selection_errors": selection,
            "selection_error_rate": selection / len(group),
            "selection_disagreements": disagreements,
            "oracle_center_error_median_px": None if not oracle_errors else float(np.percentile(oracle_errors, 50)),
            "oracle_center_error_p95_px": None if not oracle_errors else float(np.percentile(oracle_errors, 95)),
        }
        for name, percentile in (("center_error_median_px", 50), ("center_error_p90_px", 90), ("center_error_p95_px", 95), ("center_error_max_px", 100)):
            record[name] = None if not errors else float(np.percentile(errors, percentile))
        record["center_error_median_pct_width"] = None if not normalized_errors else float(np.percentile(normalized_errors, 50))
        record["center_error_p95_pct_width"] = None if not normalized_errors else float(np.percentile(normalized_errors, 95))
        for index in range(7):
            values = [row[f"tracker_kp{index}_error_px"] for row in group if row[f"tracker_kp{index}_error_px"] is not None]
            record[f"kp{index}_median_error_px"] = None if not values else float(np.percentile(values, 50))
        summary.append(record)
    return summary


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def draw_overlay(sample: Sample, prediction: Prediction, drawing: dict, row: dict, output: Path):
    image = cv2.imread(str(sample.image))
    if image is None:
        return

    def box(box, color, thickness):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    def point(center, color):
        if center is not None:
            cv2.circle(image, tuple(np.rint(center).astype(int)), 6, color, -1, cv2.LINE_AA)

    box(drawing["target_box"], (0, 255, 0), 4)
    if drawing["oracle"] is not None:
        box(prediction.boxes[drawing["oracle"]], (255, 255, 0), 3)
    if drawing["selected"] is not None:
        box(prediction.boxes[drawing["selected"]], (0, 0, 255), 2)
    point(drawing["gt_center"], (0, 255, 0))
    point(drawing["oracle_center"], (255, 255, 0))
    point(drawing["selected_center"], (0, 0, 255))
    status = f"{row['status']} | center error: {row['tracker_center_error_px'] or 0:.1f}px"
    legend = "GT: green | oracle: cyan | tracker: red"
    for text, y in ((status, 28), (legend, 54)):
        cv2.putText(image, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(image, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(output), image)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    result.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--imgsz", type=int, default=640)
    result.add_argument("--top", type=int, default=50, help="number of worst-case overlays")
    result.add_argument("--limit", type=int, help="evaluate only the first N images (smoke tests)")
    return result


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if not args.model.is_file():
        raise SystemExit(f"Model not found: {args.model}")
    if not args.data_root.is_dir():
        raise SystemExit(f"Dataset root not found: {args.data_root}")
    samples, issues = scan_samples(args.data_root)
    if args.limit is not None:
        samples = samples[: max(0, args.limit)]
    if not samples:
        raise SystemExit("No open-field samples found")

    from mouse_pose_suite.common.torch_compat import load_model as YOLO

    model = YOLO(str(args.model))
    rows, artifacts = [], {}
    for start in range(0, len(samples), 4):
        batch = samples[start : start + 4]
        results = model.predict([str(sample.image) for sample in batch], imgsz=args.imgsz, conf=0.01, iou=0.7, batch=len(batch), verbose=False)
        for sample, result in zip(batch, results):
            image = cv2.imread(str(sample.image))
            if image is None:
                issues.append(_issue(sample.dataset, sample.source, sample.split, sample.image.name, "unreadable_image", str(sample.image)))
                continue
            prediction = prediction_from_result(result)
            row, drawing = evaluate_sample(sample, prediction, image.shape[1], image.shape[0])
            rows.append(row)
            artifacts[str(sample.image)] = (sample, prediction, drawing)

    ranked = rank_rows(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    overlays = args.output / "overlays"
    overlays.mkdir(exist_ok=True)
    write_csv(args.output / "frames.csv", ranked)
    write_csv(args.output / "summary.csv", summarize(rows))
    write_csv(args.output / "data_issues.csv", issues, ["dataset", "source", "split", "image", "issue", "detail"])
    for rank, row in enumerate(ranked[: max(0, args.top)], 1):
        sample, prediction, drawing = artifacts[row["image"]]
        draw_overlay(sample, prediction, drawing, row, overlays / f"{rank:03d}_{sample.dataset}_{sample.image.name}")

    total = summarize(rows)[0]
    print(f"Audited {total['images']} images at imgsz={args.imgsz}")
    print(f"Missing={total['missing_detections']} wrong_box={total['wrong_boxes']} selection_errors={total['selection_errors']}")
    def px(value):
        return "n/a" if value is None else f"{value:.2f}px"

    print(f"Center error: median={px(total['center_error_median_px'])} p95={px(total['center_error_p95_px'])} max={px(total['center_error_max_px'])}")
    print(f"Reports: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
