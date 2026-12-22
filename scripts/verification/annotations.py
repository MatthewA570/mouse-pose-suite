"""Follow a corrected pose through review, YOLO export and a resized merge."""

import json
from unittest.mock import patch

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QFileDialog, QPushButton, QTabWidget

from mouse_pose_suite.tools.dataset_merge.view import DatasetMergeView
from mouse_pose_suite.tools.label_editor.view import LabelEditorView
from mouse_pose_suite.tools.quality_check.view import QualityCheckView
from trajectory import require


def make_project(root):
    """Write the original records and return the expected result after the nose edit."""
    item = root / "items" / "markers"
    frames = item / "frames"
    frames.mkdir(parents=True)
    records = []
    for shift, split in [(0, "train"), (160, "val")]:
        name = f"{split}.png"
        image = QImage(320, 240, QImage.Format_RGB32)
        image.fill(Qt.GlobalColor.white if shift else Qt.GlobalColor.black)
        require(image.save(str(frames / name)), f"Cannot create {name}")
        records.append(
            dict(
                filename=name,
                width=320,
                height=240,
                labels=[f"keypoint {i}" for i in range(9)],
                coords={
                    "mouse1": {
                        "x": [x + shift for x in (80, 72, 72, 64, 54, 54, 40, 26, 10)],
                        "y": [120, 116, 124, 120, 112, 128, 120, 118, 116],
                    }
                },
                observation="visible",
                reviewed=True,
                split=split,
            )
        )
    (item / "annotations.json").write_text(json.dumps(records), encoding="utf-8")
    records[0]["coords"]["mouse1"]["x"][0] = 86
    return records


def check_image(path, size):
    image = QImage(str(path))
    require((image.width(), image.height()) == size, f"Wrong image size for {path}")
    expected = 0 if path.stem == "train" else 255
    require(image.pixelColor(0, 0).red() == expected, f"Wrong frame for {path}")


def check_yolo(folder, records):
    """Expect a box around the first seven keypoints with eight pixels of padding."""
    for record in records:
        split = record["split"]
        check_image(folder / "images" / split / record["filename"], (320, 240))
        label = folder / "labels" / split / f"{split}.txt"
        values = [float(v) for v in label.read_text().split()]
        pose = record["coords"]["mouse1"]
        left, right = (32, 94) if split == "train" else (192, 248)
        expected = [0, (left + right) / 640, 0.5, (right - left) / 320, 32 / 240]
        for x, y in zip(pose["x"], pose["y"], strict=True):
            expected.extend([x / 320, y / 240, 2])
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-8)
    require(len(list((folder / "labels").glob("*/*.txt"))) == len(records), "Extra labels")
    require(len(list((folder / "images").glob("*/*"))) == len(records), "Extra images")


def check_merge(folder, records):
    merged = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
    names = sorted(record["filename"] for record in records)
    require(sorted(r["filename"] for r in merged) == names, "Missing or duplicate annotations")
    require(sorted(p.name for p in (folder / "images").iterdir()) == names, "Wrong merged images")
    paths = []
    for split in ("train", "val", "test"):
        paths.extend((folder / f"{split}.txt").read_text().splitlines())
    require(sorted(paths) == [f"images/{name}" for name in names], "Wrong merged split lists")
    for record in records:
        name = record["filename"]
        result = next(r for r in merged if r["filename"] == name)
        check_image(folder / "images" / name, (160, 120))
        require((result["width"], result["height"]) == (160, 120), f"Wrong dimensions for {name}")
        for axis in ("x", "y"):
            expected = [v / 2 for v in record["coords"]["mouse1"][axis]]
            require(result["coords"]["mouse1"][axis] == expected, f"Wrong scaled {axis} for {name}")


def verify_annotations(window, out, click, wait_for, capture):
    def press(view, text):
        click(next(b for b in view.findChildren(QPushButton) if b.text() == text))

    def inspect(view, title):
        tabs = view.findChild(QTabWidget)
        tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == title))

    root = out / "label-project"
    expected = make_project(root)
    press(window.tabs, "Label Editor")
    editor = window.stack.currentWidget()
    if not isinstance(editor, LabelEditorView):
        raise RuntimeError("Missing Label Editor")

    with (
        patch.object(window.ctx.recent, "remember_path"),
        patch.object(QFileDialog, "getExistingDirectory", return_value=str(root)),
    ):
        press(editor, "Open Project")
        press(editor, "Toggle edit mode")
        editor.canvas.imageClicked.emit(int(Qt.MouseButton.LeftButton), 86.0, 120.0)
        editor.undo.undo()
        original = editor.current_record()
        require(
            original is not None and original["coords"]["mouse1"]["x"][0] == 80,
            "Undo lost the original landmark",
        )
        editor.undo.redo()
        inspect(editor, "Frame")
        require(not editor.review_checkbox.isChecked(), "Edit did not clear review")
        click(editor.review_checkbox)
        press(editor, "Save All")
        press(editor, "Open Project")
        require(editor.current_record() == expected[0], "Edited frame did not reopen correctly")
        capture("annotation-edited")
        press(editor, "Send to Quality Check")

    quality = window.stack.currentWidget()
    if not isinstance(quality, QualityCheckView) or not quality.project:
        raise RuntimeError("Quality Check did not load the project")
    require(quality.project.items[0].records == expected, "Wrong annotations in Quality Check")
    inspect(quality, "Outliers")
    press(quality, "Run Outlier Check")
    flagged = [
        i
        for i in range(quality.list.count())
        if (item := quality.list.item(i)) is not None and "Outlier" in item.toolTip()
    ]
    require(flagged == [1], f"Expected only the second frame to be flagged, got {flagged}")
    capture("annotation-outliers")
    inspect(quality, "Export")
    quality.kpt_count.setCurrentText("9")
    yolo = out / "yolo"
    with patch.object(QFileDialog, "getExistingDirectory", return_value=str(yolo)):
        press(quality, "Choose Output")
    press(quality, "Export YOLO-Pose")
    check_yolo(yolo, expected)
    capture("annotation-export")
    press(quality, "Send to Dataset Merge")

    merge = window.stack.currentWidget()
    if not isinstance(merge, DatasetMergeView) or merge.project.text() != str(root.resolve()):
        raise RuntimeError("Dataset Merge did not receive the edited project")
    destination = out / "merged"
    merge.output.setText(str(destination))
    merge.long_edge.setValue(160)
    click(merge.start)
    wait_for(lambda: merge.worker is None, "dataset merge")
    require(merge.status.text() == "Completed", "Dataset Merge failed")
    check_merge(destination, expected)
    capture("annotation-merged")
    return dict(frames=len(expected), outliers=flagged, keypoints=9, merged=len(expected))
