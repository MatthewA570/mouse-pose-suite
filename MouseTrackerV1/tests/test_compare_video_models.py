import csv
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import compare_video_models as comparison
import evaluate_open_field_video as video_audit
from compare_video_models import aggregate, compare_csv
from evaluate_open_field import Prediction


def audit(path, flags, fps, centers=None):
    fields = ("frame_index", "time_sec", "trackable", "status", "box_conf", "center_x", "center_y", "image")
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader()
        for i, flag in enumerate(flags):
            x, y = (centers or {}).get(i, (10, 20))
            writer.writerow(dict(frame_index=i, time_sec=round(i/fps, 3), trackable=int(flag),
                status="detected" if flag else "no_candidate", box_conf=.9 if flag else "",
                center_x=x if flag else "", center_y=y if flag else "",
                image="" if flag else f"untracked/frame_{i:09d}.jpg"))


def test_paired_recovery_regression_gaps_and_center_disagreement(tmp_path):
    old, new, paired = (tmp_path / name for name in ("old.csv", "new.csv", "paired.csv"))
    audit(old, [False, True, False, True], 2)
    audit(new, [True, False, False, True], 2, {3: (13, 24)})
    result = compare_csv(old, new, paired, 2)
    assert [result[k] for k in ("recovered", "newly_untracked", "untracked_both", "tracked_both")] == [1, 1, 1, 1]
    assert result["old_gap_count"] == 2 and result["new_gap_count"] == 1
    assert result["old_longest_gap_sec"] == .5 and result["new_longest_gap_sec"] == 1
    assert result["new_gaps_at_least_1sec"] == 1
    assert result["old_untracked_sec"] == result["new_untracked_sec"] == 1
    assert result["center_disagreement_p95_px"] == 5
    assert result["coverage_gain_percentage_points"] == 0
    with paired.open() as file:
        rows = list(csv.DictReader(file))
    assert rows[1]["new_missed_image"] == "new/untracked/frame_000000001.jpg"
    assert rows[0]["new_missed_image"] == ""
    # Different FPS: totals must sum seconds and frames, not average video percentages.
    other = dict(result, frames=100, old_untracked_frames=0, new_untracked_frames=10,
                 old_untracked_sec=0, new_untracked_sec=1, old_audit_seconds=1, new_audit_seconds=1)
    total = aggregate([dict(result, old_audit_seconds=1, new_audit_seconds=1), other])
    assert total["new_untracked_pct"] == pytest.approx(100*12/104)
    assert total["new_untracked_sec"] == 2


def test_no_old_misses_and_mismatched_or_empty_audits(tmp_path):
    old, new, paired = (tmp_path / name for name in ("old.csv", "new.csv", "paired.csv"))
    audit(old, [True, True], 10); audit(new, [False, False], 10)
    result = compare_csv(old, new, paired, 10)
    assert result["untracked_reduction_pct"] is None
    assert result["new_longest_gap_sec"] == .2  # Gap closes at EOF.
    assert result["newly_untracked"] == 2
    audit(new, [True], 10)
    with pytest.raises(ValueError, match="different lengths"):
        compare_csv(old, new, paired, 10)

    audit(new, [True, True], 20)
    with pytest.raises(ValueError, match="timestamps"):
        compare_csv(old, new, paired, 10)
    audit(old, [], 10); audit(new, [], 10)
    with pytest.raises(ValueError, match="No video frames"):
        compare_csv(old, new, paired, 10)


def test_folder_cli_exports_only_new_misses_and_keeps_duplicate_stems(tmp_path, monkeypatch):
    from mouse_pose_suite.common import torch_compat
    videos = tmp_path / "videos"; (videos / "nested").mkdir(parents=True)
    for path in (videos / "clip.mp4", videos / "nested/clip.mp4"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        assert writer.isOpened()
        for value in (0, 100):
            writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
        writer.release()
    old, new = tmp_path / "old.pt", tmp_path / "new.pt"
    old.write_bytes(b"old"); new.write_bytes(b"new")
    empty = Prediction(np.empty((0, 4)), np.empty(0), np.empty((0, 0, 2)), None)
    found = Prediction(np.array([[10, 10, 20, 20]]), np.array([.9]),
        np.full((1, 9, 2), 15), np.full((1, 9), .9))

    class Model:
        task = "pose"
        device = "cpu"
        model = SimpleNamespace(model=[SimpleNamespace(kpt_shape=[9, 3])])

        def __init__(self, path):
            self.new = path.endswith("new.pt")

        def predict(self, frames, **kwargs):
            return [found if (frame.mean() > 50) != self.new else empty for frame in frames]

    monkeypatch.setattr(torch_compat, "load_model", Model)
    monkeypatch.setattr(video_audit, "prediction_from_result", lambda result: result)
    output = tmp_path / "comparison"
    monkeypatch.setattr(sys, "argv", ["compare_video_models.py", "--videos", str(videos),
        "--old-model", str(old), "--new-model", str(new), "--output", str(output), "--device", "cpu"])
    comparison.main()
    for relative in ("clip.mp4", "nested/clip.mp4"):
        destination = output / "videos" / relative
        assert (destination / "new/untracked/frame_000000001.jpg").is_file()
        assert not (destination / "old/untracked").exists()
        assert not (destination / "new/untracked/frame_000000000.jpg").exists()
        assert cv2.imread(str(destination / "new/untracked/frame_000000001.jpg")).shape == (48, 64, 3)
    total = json.loads((output / "overall.json").read_text())
    assert total["videos_compared"] == 2 and total["recovered"] == total["newly_untracked"] == 2
    assert json.loads((output / "run.json").read_text())["status"] == "complete"
    with pytest.raises(SystemExit):
        comparison.main()  # Existing results cannot be overwritten.
