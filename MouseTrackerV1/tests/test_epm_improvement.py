import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication

from epm_improvement import comparison, reviewed_line, sample_frames, validate_splits
import epm_improvement
from mouse_pose_suite.common.labels import SCHEMA_9
from mouse_pose_suite.tools.label_editor.mujan_io import (
    atomic_save_annotations, get_bbox, load_annotations, set_bbox, set_point, set_visibility,
)
from mouse_pose_suite.tools.label_editor.project import LabelProject
from mouse_pose_suite.tools.label_editor.view import LabelEditorView
from mouse_pose_suite.tools.quality_check.convert import ExportSample, _yolo_line, export_yolo_pose


def record():
    return dict(filename="rat.jpg", width=100, height=100, labels=list(SCHEMA_9.labels),
        coords={"mouse1": dict(x=[30, 32, 28, 30, 35, 25, 30, None, None],
                               y=[20, 22, 22, 30, 40, 40, 50, None, None])},
        observation="partial", reviewed=True, split="train")


def test_box_visibility_roundtrip_and_export(tmp_path):
    rec = record()
    set_bbox(rec, "mouse1", [10, 10, 80, 80])
    set_visibility(rec, "mouse1", 3, 1)
    set_visibility(rec, "mouse1", 2, 0)
    path = tmp_path / "annotations.json"
    atomic_save_annotations(path, [rec])
    saved = load_annotations(path)[0]
    assert saved == rec
    values = list(map(float, reviewed_line(saved).split()))
    assert values[1:5] == [.45, .45, .7, .7]  # Manual body box, not sparse-point bounds.
    assert values[5 + 3*3:8 + 3*3] == [.3, .3, 1]
    assert values[5 + 2*3:8 + 2*3] == [0, 0, 0]
    assert values[-6:] == [0] * 6
    assert len(values) == 32


def test_export_preserves_recording_splits_and_only_confirmed_backgrounds(tmp_path):
    samples = []
    for split in ("train", "val", "test"):
        image = tmp_path / f"{split}.jpg"; image.write_bytes(b"test-image")
        rec = record(); rec["split"] = split
        set_bbox(rec, "mouse1", [10, 10, 80, 80])
        samples.append(ExportSample(image, rec))
    absent = dict(record(), coords={}, observation="absent", split="val")
    image = tmp_path / "empty.jpg"; image.write_bytes(b"empty")
    samples.append(ExportSample(image, absent))
    hidden = dict(absent, observation="hidden", split="test")
    samples.append(ExportSample(image, hidden))
    out = tmp_path / "export"
    result = export_yolo_pose(samples, out, keypoint_count=9, skip_empty=False)
    assert result["counts"] == {"train": 1, "val": 2, "test": 1}
    assert (out / "labels/val/empty.txt").read_text() == ""
    assert not (out / "labels/test/empty.txt").exists()
    assert (out / "labels/test/test.txt").exists()


def test_unreviewed_and_bad_labels_cannot_be_used_as_negatives():
    rec = record()
    with pytest.raises(ValueError, match="not been reviewed"):
        reviewed_line(dict(rec, reviewed=False))
    with pytest.raises(ValueError, match="still has"):
        reviewed_line(dict(rec, observation="absent"))
    with pytest.raises(ValueError, match="explicit body box"):
        reviewed_line(rec)
    with pytest.raises(ValueError):
        set_bbox(rec, "mouse1", [20, 20, 10, 10])
    set_bbox(rec, "mouse1", [10, 10, 80, 80])
    rec["coords"]["mouse1"]["x"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        _yolo_line(rec, "mouse1", 9, 0)
    assert reviewed_line(dict(rec, observation="hidden")) is None


def test_temporal_sampling_and_cross_recording_leakage_guards():
    rows = [dict(frame_index=str(i), time_sec=str(i/30), trackable="0" if i < 30 or 120 <= i < 150 else "1") for i in range(300)]
    selected = sample_frames(rows, 12)
    assert len(selected) == len({r["frame_index"] for r, _ in selected}) == 12
    assert len([r for r, _ in selected if r["trackable"] == "0"]) <= 6
    train = dict(split="train", source="session1", image_sha256="a", rat="rat1")
    validate_splits([train, dict(train, source="session2", split="test", image_sha256="b", rat="rat7")])
    for bad in (dict(train, split="test"), dict(train, source="session2", split="test"), dict(train, rat="rat7")):
        with pytest.raises(ValueError):
            validate_splits([train, bad])


def good(name, error=10):
    return dict(filename=name, status="ok", tracker_center_error_px=error,
        **{f"tracker_kp{i}_error_px": error for i in range(7)})


def test_gates_do_not_hide_regression_or_unscored_accuracy():
    before = [good("a"), good("b"), dict(good("c"), status="missing_detection"),
              dict(filename="empty", status="background", false_positive=0)]
    after = [good("a"), good("b"), good("c"), before[-1]]
    assert comparison(before, after)["passed"]
    after[0] = good("a", 30)
    assert not comparison(before, after)["passed"]
    after[0] = good("a")
    after[-1] = dict(before[-1], false_positive=1)
    assert not comparison(before, after)["passed"]
    with pytest.raises(ValueError, match="match exactly"):
        comparison(before, after[:-1])
    assert not comparison([dict(good("a"), tracker_center_error_px=None)], [dict(good("a"), tracker_center_error_px=None)])["passed"]


def test_editor_box_visibility_undo_copy_and_save(tmp_path):
    app = QApplication.instance() or QApplication([])
    item = tmp_path / "items/event"
    (item / "frames").mkdir(parents=True)
    image = QImage(100, 100, QImage.Format_RGB32); image.fill(Qt.white)
    assert image.save(str(item / "frames/rat.jpg"))
    rec = record()
    (item / "annotations.json").write_text(json.dumps([rec, copy.deepcopy(rec)]))
    view = LabelEditorView(SimpleNamespace(log_line=lambda *args: None))
    view.project = LabelProject(tmp_path); view.item_index=0; view._load_frame()
    view._start_box()
    view._canvas_click(int(Qt.LeftButton), 10, 10)
    view._canvas_click(int(Qt.LeftButton), 80, 80)
    assert get_bbox(view.current_record(), "mouse1") == (10, 10, 80, 80)
    assert not view.current_record()["reviewed"]
    view.undo.undo(); assert get_bbox(view.current_record(), "mouse1") is None
    view.undo.redo()
    view.selected_kpt = 3; view._visibility_changed(1)
    assert view.current_record()["coords"]["mouse1"]["visibility"][3] == 1
    view.undo.undo()
    assert "visibility" not in view.current_record()["coords"]["mouse1"]
    view.undo.redo()
    view.frame_index=1; view.copy_previous()
    view._review_changed(True); view.save_all()
    saved = load_annotations(item / "annotations.json")
    assert saved[0]["coords"] == saved[1]["coords"]
    assert saved[1]["reviewed"]
    view.cleanup()


def test_build_requires_review_and_creates_portable_dataset(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    sources = []
    counter = 1
    for alias, split, rat in (("EPMD33", "train", "rat1"), ("RAT1EPMD84", "val", "rat1"),
                              ("RAT7EPMD77", "test", "rat7"), ("RAT7EPMD84", "test", "rat7")):
        item = tmp_path / "label_project/items" / alias
        (item / "frames").mkdir(parents=True)
        rec = record()
        rec.update(filename=f"{alias}.jpg", split=split, source=alias, rat=rat, condition="EPM")
        set_bbox(rec, "mouse1", [10, 10, 80, 80])
        image = QImage(100, 100, QImage.Format_RGB32); image.fill(counter * 0x202020); counter += 1
        assert image.save(str(item / "frames" / rec["filename"]))
        rec["image_sha256"] = epm_improvement.sha(item / "frames" / rec["filename"])
        atomic_save_annotations(item / "annotations.json", [rec])
        epm_improvement.write_json(item / "source.json", dict(video_sha256=alias))
        sources.append(dict(alias=alias, split=split, rat=rat, condition="EPM"))
    epm_improvement.write_json(tmp_path / "sources.json", sources)
    historical = []
    for dataset, split in (("MUJAN", "train"), ("SAKINAH", "val")):
        image_path = tmp_path / f"{dataset}.jpg"
        image.fill(counter * 0x202020); counter += 1; assert image.save(str(image_path))
        label_path = image_path.with_suffix(".txt")
        rec = record(); set_bbox(rec, "mouse1", [10, 10, 80, 80])
        label_path.write_text(reviewed_line(rec))
        annotations, _ = epm_improvement.parse_label(label_path)
        historical.append(epm_improvement.Sample(dataset, dataset, split, image_path, label_path, annotations[0], 1, 0))
    monkeypatch.setattr(epm_improvement, "scan_samples", lambda _: (historical, []))
    first = tmp_path / "label_project/items/EPMD33/annotations.json"
    rec = load_annotations(first)[0]; rec["reviewed"] = False
    atomic_save_annotations(first, [rec])
    with pytest.raises(ValueError, match="not been reviewed"):
        epm_improvement.build(tmp_path)
    assert not (tmp_path / "dataset").exists()
    rec["reviewed"] = True; atomic_save_annotations(first, [rec])
    epm_improvement.build(tmp_path)
    manifest = json.loads((tmp_path / "dataset/manifest.json").read_text())
    assert len(manifest) == 6
    assert sum(r["kind"] == "replay" for r in manifest) == 1
    assert sum(r["kind"] == "regression" for r in manifest) == 1
    from ultralytics.data.utils import check_det_dataset
    data = check_det_dataset(str(tmp_path / "dataset/data.yaml"), autodownload=False)
    assert data["path"] == tmp_path / "dataset"
    assert data["kpt_shape"] == [9, 3]
    assert Path(data["train"]).is_dir()
