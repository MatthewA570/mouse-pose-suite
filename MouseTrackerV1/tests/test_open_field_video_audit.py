import csv

import cv2
import numpy as np
import pytest

from evaluate_open_field import Prediction
import evaluate_open_field_video as audit
from evaluate_open_field_video import classify_prediction, update_interval


def test_video_statuses_and_consecutive_gaps():
    boxes = np.asarray([[10, 10, 20, 20]], dtype=np.float32)
    points = np.full((1, 9, 2), 15, dtype=np.float32)

    def prediction(confidence, pose=True, visible=True):
        count = 0 if confidence is None else 1
        return Prediction(boxes[:count], np.asarray([] if confidence is None else [confidence]),
                          points if pose and count else np.empty((0, 0, 2), dtype=np.float32),
                          np.full((1, 9), 0.9 if visible else 0.1) if pose and count else None)

    inputs = [prediction(None), prediction(0.2), prediction(0.9, pose=False),
              prediction(0.9, visible=False), prediction(0.9), prediction(None)]
    rows = [classify_prediction(value, index, 10) for index, value in enumerate(inputs)]
    assert [row["status"] for row in rows] == [
        "no_candidate", "below_threshold", "no_pose", "no_center", "detected", "no_candidate"
    ]
    assert [row["production_detected"] for row in rows] == [0, 0, 0, 1, 1, 0]
    assert rows[4]["center_x"] == 15
    assert rows[4]["nose_tip_x"] == 15
    assert rows[4]["tail_base_y"] == 15
    assert rows[3]["nose_tip_x"] == ""
    assert rows[0]["nose_tip_x"] == ""
    two_mice = Prediction(np.vstack((boxes, boxes)), np.array([0.3, 0.9]),
                          np.stack((np.full((9, 2), 30), np.full((9, 2), 15))),
                          np.stack((np.full(9, 0.9), np.array([0.1] + [0.9] * 8))))
    chosen = classify_prediction(two_mice, 6, 10)
    assert chosen["selected_index"] == 1
    assert chosen["nose_tip_x"] == ""
    assert chosen["right_ear_x"] == 15
    intervals, active = [], None
    for row in rows:
        active = update_interval(intervals, active, row, 10)
    if active:
        intervals.append(active)
    assert [(item["start_frame"], item["end_frame"], item["duration_sec"])
            for item in intervals] == [(0, 3, 0.4), (5, 5, 0.1)]
    assert intervals[0]["below_threshold"] == 1


def test_export_all_untracked_frames(tmp_path, monkeypatch):
    video = tmp_path / 'sample.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
    assert writer.isOpened()
    for value in (20, 80, 140):
        writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    writer.release()

    empty = Prediction(np.empty((0, 4)), np.empty(0), np.empty((0, 0, 2)), None)
    found = Prediction(np.array([[10, 10, 20, 20]]), np.array([0.9]),
                       np.full((1, 9, 2), 15), np.full((1, 9), 0.9))
    monkeypatch.setattr(audit, 'prediction_from_result', lambda result: result)

    class Model:
        index = 0

        def predict(self, frames, **kwargs):
            results = [empty, found, empty][self.index:self.index + len(frames)]
            self.index += len(frames)
            return results

    output = tmp_path / 'audit'
    audit.audit_video(video, Model(), output, 1280, 2, None, 0, 'cpu', True)
    with (output / 'frames.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert [row['status'] for row in rows] == ['no_candidate', 'detected', 'no_candidate']
    assert [row['image'] for row in rows] == [
        'untracked/frame_000000000.jpg', '', 'untracked/frame_000000002.jpg']
    assert rows[1]['nose_tip_x'] == '15.0'
    assert rows[1]['tail_base_y'] == '15.0'
    assert rows[0]['nose_tip_x'] == ''
    assert all((output / row['image']).is_file() for row in rows if row['image'])
    with pytest.raises(FileExistsError):
        audit.audit_video(video, Model(), output, 1280, 2, None, 0, 'cpu', True)
