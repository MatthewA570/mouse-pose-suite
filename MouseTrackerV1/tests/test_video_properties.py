import queue
import threading
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from mouse_pose_suite.common.video import frame_rate
from mouse_pose_suite.tools.batch_predict.workers import video_info
from mouse_pose_suite.tools.tracker.view import TrackerView


def clip(path, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, size)
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    writer.release()
    return path


def without_frame_rate(monkeypatch):
    open_capture = cv2.VideoCapture

    def silent(path):
        capture = open_capture(path)
        return SimpleNamespace(
            isOpened=capture.isOpened,
            get=lambda prop: 0.0 if prop == cv2.CAP_PROP_FPS else capture.get(prop),
            set=capture.set,
            read=capture.read,
            release=capture.release,
        )

    monkeypatch.setattr(cv2, "VideoCapture", silent)


@pytest.mark.parametrize("reported", [0.0, -5.0, float("nan"), float("inf")])
def test_unusable_frame_rate_is_rejected(reported):
    capture = SimpleNamespace(get=lambda prop: reported)
    with pytest.raises(ValueError, match="clip.mp4 does not report a frame rate"):
        frame_rate(capture, "recordings/clip.mp4")


def test_reported_frame_rate_is_returned(tmp_path):
    capture = cv2.VideoCapture(str(clip(tmp_path / "clip.avi")))
    assert frame_rate(capture, tmp_path / "clip.avi") == pytest.approx(10)
    capture.release()


def test_batch_predict_does_not_assume_a_frame_rate(tmp_path, monkeypatch):
    from multi_gpu_worker import _process_video

    video = clip(tmp_path / "clip.avi")
    assert video_info(str(video))[2] == pytest.approx(10)
    without_frame_rate(monkeypatch)
    with pytest.raises(ValueError, match="does not report a frame rate"):
        video_info(str(video))
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="does not report a frame rate"):
        _process_video(
            None,
            None,
            dict(device="cpu", name="CPU", kind="cpu"),
            dict(video=str(video), output_dir=str(output)),
            queue.Queue(),
            0,
            threading.Event(),
            dict(batch=1, max_batch=1),
        )
    assert not output.exists()


def test_tracker_keeps_the_loaded_video_when_the_next_has_no_frame_rate(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    first = clip(tmp_path / "first.avi")
    second = clip(tmp_path / "second.avi", (80, 60))
    view = TrackerView(SimpleNamespace(log_line=lambda *args: None))
    try:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(first), ""))
        view.open_video()
        assert view.fps == pytest.approx(10)

        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(second), ""))
        without_frame_rate(monkeypatch)
        with patch.object(QMessageBox, "critical") as dialog:
            view.open_video()
        assert "second.avi does not report a frame rate" in dialog.call_args.args[2]
        assert view.video_path == str(first)
        assert (view.frame_w, view.frame_h) == (64, 48)
        assert view.fps == pytest.approx(10)
        assert view.read_frame_exact(1) is not None
    finally:
        view.cleanup()
        view.close()
        app.processEvents()
