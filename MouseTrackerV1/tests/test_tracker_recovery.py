import csv
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from mouse_pose_suite.tools.tracker import legacy


@pytest.mark.parametrize("failure", ["cancel", "read", "inference"])
def test_interrupted_export_preserves_csv_and_can_retry(tmp_path, monkeypatch, failure):
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    output = tmp_path / "tracking.csv"
    output.write_bytes(b"previous export")
    params = dict(
        video_path=str(video),
        start_frame=0,
        end_frame=2,
        export_raw=False,
        export_annotated=False,
        export_csv=True,
        csv_output_path=str(output),
        model_path="fixture",
        det_conf=0.5,
        kpt_conf=0.5,
        smoothing=False,
    )

    def predict(*args, **kwargs):
        return [SimpleNamespace(keypoints=None)]

    monkeypatch.setattr(legacy, "YOLO", lambda _: predict)
    worker = legacy.BatchExportWorker(params)
    with monkeypatch.context() as patch:
        if failure == "read":
            capture = cv2.VideoCapture(str(video))
            frames = iter([capture.read(), (False, None)])
            patch.setattr(
                legacy.cv2,
                "VideoCapture",
                lambda _: SimpleNamespace(
                    isOpened=capture.isOpened,
                    get=capture.get,
                    set=capture.set,
                    read=lambda: next(frames),
                    release=capture.release,
                ),
            )
        elif failure == "cancel":
            worker.progressChanged.connect(lambda percent: worker.cancel())
        else:

            def interrupted(*args, **kwargs):
                raise RuntimeError("inference interrupted")

            patch.setattr(legacy, "YOLO", lambda _: interrupted)
        worker.run()
    if failure == "cancel":
        assert "canceled" in worker.message and not worker.error
    else:
        assert worker.error and not worker.message
    assert output.read_bytes() == b"previous export"
    retry = legacy.BatchExportWorker(params)
    retry.run()
    assert not retry.error
    with output.open(encoding="utf-8-sig", newline="") as stream:
        assert [row["frame_idx"] for row in csv.DictReader(stream)] == ["0", "1", "2"]


def clip(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return path


def no_detection(*args, **kwargs):
    return [SimpleNamespace(keypoints=None)]


@pytest.mark.parametrize("blocked", ["raw", "annotated"])
def test_export_reports_a_video_that_cannot_be_created(tmp_path, monkeypatch, blocked):
    video = clip(tmp_path / "source.avi")
    outputs = dict(raw=tmp_path / "roi.mp4", annotated=tmp_path / "annotated.mp4")
    outputs[blocked].mkdir()
    monkeypatch.setattr(legacy, "YOLO", lambda _: no_detection)
    worker = legacy.BatchExportWorker(
        dict(
            video_path=str(video),
            start_frame=0,
            end_frame=2,
            export_raw=True,
            export_annotated=True,
            export_csv=False,
            raw_output_path=str(outputs["raw"]),
            annotated_output_path=str(outputs["annotated"]),
            model_path="fixture",
            det_conf=0.5,
            kpt_conf=0.5,
            smoothing=False,
        )
    )
    worker.run()
    assert not worker.message
    assert f"Cannot create output video: {outputs[blocked]}" in worker.error


def test_export_requires_a_reported_frame_rate(tmp_path, monkeypatch):
    video = clip(tmp_path / "source.avi")
    output = tmp_path / "tracking.csv"
    output.write_bytes(b"previous export")
    capture = cv2.VideoCapture(str(video))
    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda _: SimpleNamespace(
            isOpened=capture.isOpened,
            get=lambda prop: 0.0 if prop == cv2.CAP_PROP_FPS else capture.get(prop),
            set=capture.set,
            read=capture.read,
            release=capture.release,
        ),
    )
    monkeypatch.setattr(legacy, "YOLO", lambda _: no_detection)
    worker = legacy.BatchExportWorker(
        dict(
            video_path=str(video),
            start_frame=0,
            end_frame=2,
            export_raw=False,
            export_annotated=False,
            export_csv=True,
            csv_output_path=str(output),
            model_path="fixture",
            det_conf=0.5,
            kpt_conf=0.5,
            smoothing=False,
        )
    )
    worker.run()
    assert not worker.message
    assert "source.avi does not report a frame rate" in worker.error
    assert output.read_bytes() == b"previous export"
