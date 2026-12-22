"""Check annotation handoffs and reject damaged export files."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from PyQt5.QtWidgets import QApplication, QMessageBox, QPushButton

from mouse_pose_suite.context import AppContext
from mouse_pose_suite.tools.label_editor.project import LabelProject
from mouse_pose_suite.tools.label_editor.view import LabelEditorView
from mouse_pose_suite.tools.quality_check.view import QualityCheckView


@pytest.mark.parametrize(
    "view_class,button,target",
    [
        (LabelEditorView, "Send to Quality Check", "quality_check"),
        (QualityCheckView, "Send to Dataset Merge", "dataset_merge"),
    ],
)
def test_handoff_only_after_successful_save(tmp_path, view_class, button, target):
    app = QApplication.instance() or QApplication([])
    (tmp_path / "frames").mkdir()
    annotations = tmp_path / "annotations.json"
    original = [{"filename": "frame.png", "reviewed": False}]
    annotations.write_text(json.dumps(original))
    project = LabelProject(tmp_path)
    project.items[0].records[0]["reviewed"] = True
    ctx = AppContext()
    received = []
    ctx.handoff.requested.connect(received.append)
    view = view_class(ctx)
    assert view.save_all() is False
    assert not received
    view.project = project
    send = next(b for b in view.findChildren(QPushButton) if b.text() == button)
    with (
        patch("os.replace", side_effect=OSError("write failed")),
        patch.object(QMessageBox, "critical") as dialog,
    ):
        send.click()
        assert dialog.called
    assert not received
    assert json.loads(annotations.read_text()) == original

    send.click()
    (payload,) = received
    assert payload.target_tool == target
    assert payload.data["project_dir"] == str(tmp_path.resolve())
    assert json.loads(annotations.read_text()) == [{"filename": "frame.png", "reviewed": True}]
    view.close()
    app.processEvents()


def test_editor_shutdown_preserves_review_after_handoff(tmp_path):
    app = QApplication.instance() or QApplication([])
    (tmp_path / "frames").mkdir()
    annotations = tmp_path / "annotations.json"
    annotations.write_text('[{"filename": "frame.png", "reviewed": false}]')
    editor = LabelEditorView(AppContext())
    editor.project = LabelProject(tmp_path)
    editor.item_index = 0
    editor.autosave.start()
    editor.send_quality_check()
    reviewed = [{"filename": "frame.png", "reviewed": True}]
    annotations.write_text(json.dumps(reviewed))
    editor.cleanup()
    assert json.loads(annotations.read_text()) == reviewed
    editor.close()
    app.processEvents()


def test_corrupt_annotation_exports(tmp_path, monkeypatch):
    from mouse_pose_suite.tools.dataset_merge.merge import MergeConfig, merge_project
    from mouse_pose_suite.tools.quality_check.convert import ExportSample, export_yolo_pose

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/verification"))
    from annotations import check_merge, check_yolo, make_project

    root = tmp_path / "project"
    records = make_project(root)
    item = root / "items/markers"
    (item / "annotations.json").write_text(json.dumps(records))
    samples = [ExportSample(item / "frames" / r["filename"], r) for r in records]
    yolo = tmp_path / "yolo"
    export_yolo_pose(samples, yolo, keypoint_count=9)
    check_yolo(yolo, records)
    label = yolo / "labels/train/train.txt"
    original = label.read_text().split()
    for index in (1, 5, 31):
        fields = original.copy()
        fields[index] = "0"
        label.write_text(" ".join(fields))
        with pytest.raises(AssertionError):
            check_yolo(yolo, records)

    merged = tmp_path / "merged"
    merge_project(MergeConfig(str(root), str(merged), resize_long_edge=160))
    check_merge(merged, records)
    split = merged / "test.txt"
    previous = split.read_text()
    split.write_text(previous + "images/train.png\n")
    with pytest.raises(ValueError):
        check_merge(merged, records)
    split.write_text(previous)
    annotations = merged / "annotations.json"
    damaged = json.loads(annotations.read_text())
    damaged[0]["coords"]["mouse1"]["x"][0] *= 2
    annotations.write_text(json.dumps(damaged))
    with pytest.raises(ValueError):
        check_merge(merged, records)
