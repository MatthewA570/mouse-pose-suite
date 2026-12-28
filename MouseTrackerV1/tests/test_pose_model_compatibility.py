import csv
import math
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox
from torch import tensor

from mouse_pose_suite.common.labels import model_keypoint_count, require_supported_keypoints
from mouse_pose_suite.tools.tracker import legacy
from mouse_pose_suite.tools.tracker.view import TrackerView


def detection(count):
    points = [[10.0 + 3 * i, 12.0 + 2 * i] for i in range(count)]
    return SimpleNamespace(
        keypoints=SimpleNamespace(xy=tensor([points]), conf=tensor([[0.9] * count])),
        boxes=SimpleNamespace(conf=tensor([0.9])),
    )


def export(tmp_path, monkeypatch, count):
    video = tmp_path / "mouse.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(legacy, "YOLO", lambda _: lambda *args, **kwargs: [detection(count)])
    worker = legacy.BatchExportWorker(
        dict(
            video_path=str(video),
            model_path="fixture",
            start_frame=0,
            end_frame=1,
            export_raw=False,
            export_annotated=True,
            export_csv=True,
            annotated_output_path=str(tmp_path / "annotated.mp4"),
            csv_output_path=str(tmp_path / "tracking.csv"),
            det_conf=0.5,
            kpt_conf=0.5,
            smoothing=False,
            show_points=True,
            show_skeleton=True,
            show_labels=True,
            show_traj=True,
            show_heading=True,
        )
    )
    worker.run()
    return worker


def test_seven_point_model_exports_csv_and_annotated_video(tmp_path, monkeypatch):
    worker = export(tmp_path, monkeypatch, 7)
    assert not worker.error
    assert (tmp_path / "annotated.mp4").stat().st_size > 0
    with (tmp_path / "tracking.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["detected"] for row in rows] == ["1", "1"]
    assert float(rows[0]["kp6_x"]) == pytest.approx(28.0)
    for column in ("kp7_x", "kp7_y", "kp7_conf", "kp8_x", "kp8_y", "kp8_conf"):
        assert math.isnan(float(rows[0][column]))


def test_tracker_export_rejects_other_keypoint_counts(tmp_path, monkeypatch):
    worker = export(tmp_path, monkeypatch, 17)
    assert not worker.message
    assert "predicts 17 keypoints" in worker.error
    assert not (tmp_path / "tracking.csv").exists()


def test_batch_selection_accepts_seven_points_and_rejects_others():
    from multi_gpu_worker import _extract_single

    points, confidence, box = _extract_single(detection(7))
    assert points is not None and confidence is not None
    assert points.shape == (7, 2) and confidence.shape == (7,)
    assert box == pytest.approx(0.9)
    with pytest.raises(ValueError, match="predicts 17 keypoints"):
        _extract_single(detection(17))


def test_declared_keypoint_count():
    assert model_keypoint_count(SimpleNamespace(model=SimpleNamespace(kpt_shape=[7, 3]))) == 7
    assert model_keypoint_count(SimpleNamespace(model="exported.onnx")) is None
    for count in (7, 9):
        require_supported_keypoints(count)
    with pytest.raises(ValueError, match="7 or 9 keypoints"):
        require_supported_keypoints(8)


def test_tracker_preview_draws_a_seven_point_detection():
    app = QApplication.instance() or QApplication([])
    view = TrackerView(SimpleNamespace(log_line=lambda *args: None))
    try:
        view.frame_w, view.frame_h, view.fps = 64, 48, 10.0
        view.analysis_active = True
        for option in (view.chk_points, view.chk_skeleton, view.chk_labels, view.chk_heading):
            option.setChecked(True)
        points = np.array([[10.0 + 3 * i, 12.0 + 2 * i] for i in range(7)], dtype=np.float32)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        shown = view.draw_analysis_overlay(frame, 0, 0.0, points, np.full(7, 0.9), 0.9)
        view.preview.set_frame(shown)
        view.update_info_labels()
        assert shown.any()
    finally:
        view.cleanup()
        view.close()
        app.processEvents()


def test_tracker_refuses_to_load_an_unsupported_pose_model(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    view = TrackerView(SimpleNamespace(log_line=lambda *args: None))
    try:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("human.pt", ""))
        human = SimpleNamespace(model=SimpleNamespace(kpt_shape=[17, 3]), fuse=lambda: None)
        monkeypatch.setattr(legacy, "YOLO", lambda _: human)
        with patch.object(QMessageBox, "critical") as dialog:
            view.open_model()
        assert "predicts 17 keypoints" in dialog.call_args.args[2]
        assert view.model is None and view.model_path == ""

        mouse = SimpleNamespace(model=SimpleNamespace(kpt_shape=[7, 3]), fuse=lambda: None)
        monkeypatch.setattr(legacy, "YOLO", lambda _: mouse)
        view.open_model()
        assert view.model is mouse and view.model_path == "human.pt"
    finally:
        view.cleanup()
        view.close()
        app.processEvents()
