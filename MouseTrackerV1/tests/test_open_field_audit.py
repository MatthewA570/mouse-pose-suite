from pathlib import Path

import cv2
import numpy as np

from evaluate_open_field import (
    Annotation,
    Prediction,
    Sample,
    evaluate_sample,
    rank_rows,
    scan_samples,
    tracker_candidate,
)


def label(cx, cy, width=.1, height=.1):
    points = " ".join(f"{cx} {cy} 2" for _ in range(7)) + " 0 0 0 0 0 0"
    return f"0 {cx} {cy} {width} {height} {points}"


def add_sample(root: Path, dataset: str, split: str, stem: str, text: str):
    image_dir = root / dataset / "images" / split
    label_dir = root / dataset / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_dir / f"{stem}.jpg"), np.zeros((100, 100, 3), np.uint8))
    (label_dir / f"{stem}.txt").write_text(text, encoding="utf-8")


def test_open_field_filter_target_selection_and_metrics(tmp_path):
    add_sample(tmp_path, "SAKINAH", "val", "MUJAN_top_00001", label(.5, .5))
    add_sample(tmp_path, "YUJHEN", "train", "YU_1280_MUJAN_4_top_00002", label(.8, .2) + "\n" + label(.5, .98, .2, .04))
    add_sample(tmp_path, "YUJHEN", "train", "YU_1280_MUJAN_8_top_00003", label(.5, .5))
    add_sample(tmp_path, "MARS", "train", "MARS_top_00004", label(.5, .5))

    samples, issues = scan_samples(tmp_path)
    assert len(samples) == 2
    yujhen = next(sample for sample in samples if sample.dataset == "YUJHEN")
    assert yujhen.target.box[0] == np.float32(.8)
    assert yujhen.excluded_annotations == 1
    assert any(issue["issue"] == "external_mouse_annotation" for issue in issues)
    assert any(issue["issue"] == "unused_keypoints_7_8" for issue in issues)

    keypoints = np.asarray([[[50, 50]] * 9, [[80, 20]] * 9], dtype=np.float32)
    prediction = Prediction(
        boxes=np.asarray([[45, 45, 55, 55], [75, 15, 85, 25]], dtype=np.float32),
        box_conf=np.asarray([.95, .8], dtype=np.float32),
        keypoints=keypoints,
        keypoint_conf=np.ones((2, 9), dtype=np.float32),
    )
    assert tracker_candidate(prediction) == 0
    row, _ = evaluate_sample(yujhen, prediction, 100, 100)
    assert row["status"] == "selection_error"
    assert row["oracle_index"] == 1
    assert row["tracker_index"] == 0

    missing = dict(row, status="missing_detection", image="z", tracker_center_error_pct_width=None)
    assert rank_rows([row, missing])[0]["status"] == "missing_detection"
