import csv
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from mouse_pose_suite.tools.tracker import legacy
from mouse_pose_suite.tools.zone_csv.view import CsvOverlayStore
from torch import tensor


def test_tracker_exports_keypoints_for_each_frame_in_the_roi(tmp_path, monkeypatch):
    source = tmp_path / "mouse.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    points = [[5.0, 6.0], *([[8.0, 10.0]] * 7), [15.0, 16.0]]
    detection = SimpleNamespace(
        keypoints=SimpleNamespace(xy=tensor([points]), conf=tensor([[0.75] * 8 + [0.25]])),
        boxes=SimpleNamespace(conf=tensor([0.9])),
    )
    results = iter([detection, SimpleNamespace(keypoints=None)])

    def predict(crop, **kwargs):
        assert crop.shape == (30, 40, 3)
        return [next(results)]

    monkeypatch.setattr(legacy, "YOLO", lambda _: predict)
    output = tmp_path / "mouse_CSV.csv"
    worker = legacy.BatchExportWorker({
        "video_path": str(source), "model_path": "stub", "start_frame": 1, "end_frame": 2,
        "confirmed_roi": (10, 10, 50, 40), "export_csv": True, "export_raw": False,
        "export_annotated": False, "det_conf": 0.5, "kpt_conf": 0.5, "smoothing": True,
        "csv_output_path": str(output),
    })
    worker._run_export()

    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["frame_idx"] for row in rows] == ["1", "2"]
    assert [row["clip_frame_idx"] for row in rows] == ["0", "1"]
    assert [row["detected"] for row in rows] == ["1", "0"]
    assert float(rows[0]["time_sec"]) == pytest.approx(0.1)

    overlay = CsvOverlayStore(output)
    assert overlay.has_keypoints
    np.testing.assert_array_equal(overlay.kxy[0], points)
    np.testing.assert_array_equal(overlay.kcf[0], [0.75] * 8 + [0.25])
    assert np.isnan(overlay.kxy[1]).all()
    assert np.isnan(overlay.kcf[1]).all()
