"""Use MPS_STRESS=1 to exercise an hour of video and a 200-clip replay batch."""

import errno
import os
import random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import cv2
import numpy as np
import psutil
import pytest

from mouse_pose_suite.tools.batch_predict.workers import ReplayConfig, ReplayPair, ReplayWorker
from mouse_pose_suite.tools.label_editor.mujan_io import atomic_save_annotations, load_annotations
from mouse_pose_suite.tools.zone_csv.view import apply_zones_to_csv, zone_summary_path

EXTENDED = os.getenv("MPS_STRESS") == "1"


@pytest.mark.parametrize("failure", [OSError(errno.ENOSPC, "Disk full"), InterruptedError()])
def test_interrupted_save_keeps_last_complete_revision(tmp_path, monkeypatch, failure):
    path = tmp_path / "annotations.json"
    original = [{"filename": "frame.png", "coords": {"mouse1": {"x": [1.25, None]}}}]
    atomic_save_annotations(path, original)

    def interrupt(fd):
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", interrupt)
        with pytest.raises(type(failure)) as exc:
            atomic_save_annotations(path, [])
        assert exc.value is failure
    assert load_annotations(path) == original
    assert list(tmp_path.iterdir()) == [path]
    atomic_save_annotations(path, [])
    assert load_annotations(path) == []


def test_concurrent_annotation_saves_are_complete_snapshots(tmp_path):
    path = tmp_path / "annotations.json"
    revisions = [
        [
            {"filename": f"{frame}.png", "coords": {"mouse1": {"x": [index, None]}}}
            for frame in range(30)
        ]
        for index in range(4)
    ]
    atomic_save_annotations(path, revisions[0])
    start = Barrier(len(revisions), timeout=30)

    def save(records):
        start.wait()
        for _ in range(10 if EXTENDED else 2):
            atomic_save_annotations(path, records)
            assert load_annotations(path) in revisions

    with ThreadPoolExecutor(max_workers=len(revisions)) as pool:
        list(pool.map(save, revisions))
    assert list(tmp_path.iterdir()) == [path]


def test_damaged_data_never_replaces_source(tmp_path):
    rng = random.Random(317)
    annotations = tmp_path / "frames.json"
    positions = tmp_path / "positions.csv"
    for _ in range(100 if EXTENDED else 8):
        invalid = rng.randbytes(12).hex()
        annotations.write_text('[{"filename":"' + invalid)
        with pytest.raises(ValueError):
            load_annotations(annotations)
        positions.write_text("frame_idx,center_x,center_y\n0,2,4\ninvalid" + invalid + ",5,6\n")
        before = positions.read_bytes()
        with pytest.raises(ValueError):
            apply_zones_to_csv(positions, [], fps=30)
        assert positions.read_bytes() == before
        assert not zone_summary_path(positions).exists()
        assert not list(tmp_path.glob("*.part"))


def make_video(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30, (64, 48))
    try:
        assert writer.isOpened()
        for i in range(frames):
            writer.write(np.full((48, 64, 3), 180 if i % 2 else 20, dtype=np.uint8))
    finally:
        writer.release()


def test_replay_endurance_and_batch_integrity(tmp_path, request):
    count, length = (200, 108000) if EXTENDED else (3, 60)
    labels = tmp_path / "predictions.json"
    labels.write_text('{"frames":[{"detections":[{"box_xyxy":[6,6,35,30]}]}]}')
    pairs = []
    for i in range(count):
        video = tmp_path / f"input-{i}.avi"
        make_video(video, length if i == 0 else 2)
        pairs.append(ReplayPair(str(video), str(labels), str(tmp_path / f"output-{i}.mp4")))
    runner = ReplayWorker(ReplayConfig(pairs, 0.25, 300, True, False, False, False))
    results = []
    runner.finished.connect(lambda ok, message: results.append((ok, message)))
    process = psutil.Process()
    memory = []
    runner.preview.connect(lambda _: memory.append(process.memory_info().rss))
    runner.run()
    assert len(results) == 1 and results[0][0], results
    if memory:
        request.node.user_properties.append(("replay_rss_growth_bytes", memory[-1] - memory[0]))
    for i, pair in enumerate(pairs):
        cap = cv2.VideoCapture(pair.output_path)
        try:
            assert cap.isOpened()
            for index in range(length if i == 0 else 2):
                ok, frame = cap.read()
                assert ok and frame.shape == (48, 64, 3)
                assert abs(float(frame[40, 50].mean()) - (180 if index % 2 else 20)) < 15
                if index == 0:
                    assert frame[6, 6, 1] > 100
            assert not cap.read()[0]
        finally:
            cap.release()


@pytest.mark.parametrize("bad_file", ["video", "labels"])
def test_invalid_replay_input_never_reports_success(tmp_path, bad_file):
    video, labels = tmp_path / "bad.avi", tmp_path / "bad.json"
    output = tmp_path / "render.mp4"
    if bad_file == "video":
        video.write_bytes(b"broken")
        labels.write_text('{"frames":[]}')
    else:
        make_video(video, 2)
        labels.write_text("{")
    pair = ReplayPair(str(video), str(labels), str(output))
    worker = ReplayWorker(ReplayConfig([pair], 0.25, 1, True, False, False, False))
    result = []
    worker.finished.connect(lambda ok, message: result.append(ok))
    worker.run()
    assert result == [False]
    assert not output.exists()
