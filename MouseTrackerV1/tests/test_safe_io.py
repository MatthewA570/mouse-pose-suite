import csv
import json

import pytest

from mouse_pose_suite.common import torch_compat
from mouse_pose_suite.common.arena import write_summary
from mouse_pose_suite.tools.dataset_merge.merge import MergeConfig, merge_project, _scale_record
from mouse_pose_suite.tools.label_editor.project import LabelProject
from mouse_pose_suite.tools.quality_check.convert import ExportSample, export_yolo_pose


def test_require_local_checkpoint_and_check_release_hash(tmp_path, monkeypatch):
    path = tmp_path / "best.pt"
    monkeypatch.setattr(torch_compat, "RELEASE_MODEL", path)
    with pytest.raises(FileNotFoundError):
        torch_compat.load_model(path)
    path.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="checksum"):
        torch_compat.load_model(path)


def test_reject_unrestricted_loader(tmp_path, monkeypatch):
    from ultralytics.nn import tasks
    path = tmp_path / "custom.pt"
    path.touch()
    monkeypatch.setattr(tasks, "SAFE_LOAD", False)
    with pytest.raises(RuntimeError, match="restart"):
        torch_compat.load_model(path)


@pytest.mark.parametrize("name", ["../other.jpg", r"..\other.jpg", "/other.jpg", "C:other.jpg", "linked.jpg"])
def test_editor_and_merge_reject_outside_frames(tmp_path, name):
    item = tmp_path / "items" / "one"
    frames = item / "frames"
    frames.mkdir(parents=True)
    (item / "other.jpg").touch()
    if name == "linked.jpg":
        (frames / name).symlink_to(item / "other.jpg")
    (item / "annotations.json").write_text(json.dumps([{"image": name}]))
    with pytest.raises(ValueError):
        LabelProject(tmp_path)
    with pytest.raises(ValueError):
        merge_project(MergeConfig(str(tmp_path), str(tmp_path / "out")))


def test_invalid_annotations_cannot_be_saved_as_empty(tmp_path):
    (tmp_path / "frames").mkdir()
    path = tmp_path / "annotations.json"
    path.write_text("[null]")
    with pytest.raises(ValueError):
        LabelProject(tmp_path).save_all()
    assert path.read_text() == "[null]"


def test_summary_keeps_numeric_values_and_ignores_old_temp_link(tmp_path):
    path = tmp_path / "summary.csv"
    other = tmp_path / "other"
    other.write_text("original")
    (tmp_path / "summary.csv.part").symlink_to(other)
    write_summary(path, [dict(video="=1+1", reason="@text", speed="-1.3")])
    assert other.read_text() == "original"
    with path.open() as f:
        assert next(csv.DictReader(f)) == dict(video="'=1+1", reason="'@text", speed="-1.3")


def test_resized_boxes_and_distinct_labels(tmp_path):
    record = {"coords": {"mouse1": {"bbox": [2, 2, 8, 8]}}}
    scaled = _scale_record(record, .5, .25, 5, 3)
    assert scaled["coords"]["mouse1"]["bbox"] == [1, .5, 4, 2]
    samples = []
    for suffix in ("jpg", "png"):
        path = tmp_path / f"frame.{suffix}"
        path.touch()
        samples.append(ExportSample(path, {"split": "train"}))
    export_yolo_pose(samples, tmp_path, skip_empty=False)
    assert len(list((tmp_path / "labels/train").glob("*.txt"))) == 2
