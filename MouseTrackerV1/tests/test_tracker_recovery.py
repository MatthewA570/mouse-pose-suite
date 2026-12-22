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
