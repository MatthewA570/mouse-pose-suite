import csv
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from mouse_pose_suite.tools.zone_csv import view


def maze_frame():
    frame = np.full((180, 240, 3), 220, np.uint8)
    cv2.ellipse(frame, (120, 90), (75, 60), 0, 0, 360, (25, 25, 25), -1)
    cv2.ellipse(frame, (120, 90), (50, 40), 0, 0, 360, (220, 220, 220), -1)
    return frame


def test_detect_maze_requires_one_complete_ring():
    from mouse_pose_suite.tools.zone_csv.ezm import detect_ring

    frame = maze_frame()
    ring = detect_ring(frame, (240, 180))
    np.testing.assert_allclose(ring.center, [120, 90], atol=2)
    np.testing.assert_allclose(sorted(ring.outer), [60, 75], atol=2)
    np.testing.assert_allclose(sorted(ring.inner), [40, 50], atol=2)
    assert len(ring.boundaries) == 0
    for invalid in (frame[:, :170], np.hstack([frame, frame]), np.zeros_like(frame)):
        with pytest.raises(ValueError, match="manually"):
            detect_ring(invalid, invalid.shape[1::-1])


def test_curved_edges_classify_subpixel_centers():
    layout = view.EzmLayout(dict(version=1, image_size=[240, 180], center=[120, 90],
                                 inner=[50, 35], outer=[75, 60], rotation=32,
                                 boundaries=[350, 80, 170, 260]))
    # Construct points independently in the ellipse's local axes.
    theta, rotation = np.deg2rad([1, 32])
    transform = np.array([[np.cos(rotation), -np.sin(rotation)],
                          [np.sin(rotation), np.cos(rotation)]])
    for axes, factor, label in [((50, 35), .9999, "Outside"), ((50, 35), 1, "Open"),
                                ((75, 60), .99999, "Open"), ((75, 60), 1.0001, "Outside")]:
        point = [120, 90] + transform @ (factor * np.array(axes) * [np.cos(theta), np.sin(theta)])
        assert layout.classify(*point) == label


def test_ezm_dialog_scores_tracks_and_reopens_approved_layout(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    # Quadrants in clockwise order from the rightmost boundary. The final
    # samples exercise both sides of the ring and a missed detection.
    tracks = [(160, 126, 1), (80, 126, 1), (80, 54, 1), (160, 54, 1),
              (182, 90, 1), (120, 145, 1), (60, 90, 1), (120, 35, 1),
              (120, 90, 1), (205, 90, 1), (160, 126, 0), ("nan", 126, 1)]
    video = tmp_path / "maze.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (240, 180))
    assert writer.isOpened()
    for _ in tracks:
        writer.write(maze_frame())
    writer.release()
    source = tmp_path / "tracks.csv"
    with source.open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["clip_frame_idx", "center_x", "center_y", "detected", "zone"])
        rows.writerows((frame, *point, "Previous") for frame, point in enumerate(tracks))
    original = source.read_bytes()
    output = tmp_path / "scored.csv"
    template = tmp_path / "maze.json"
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: errors.append(text))
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, text: pytest.fail(text))
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    monkeypatch.setattr(view, "draw_pose", lambda *args, **kwargs: pytest.fail("No pose required"))
    editor = view.ZoneCsvView(SimpleNamespace(
        log_line=lambda *args: None, recent=SimpleNamespace(remember_path=lambda *args: None),
    ))

    def open_csv(video_path, csv_path):
        editor.receive_handoff(SimpleNamespace(data={"video_path": str(video_path), "csv_path": str(csv_path)}))

    def configure(dialog):
        assert dialog.loader.wait(5000)
        app.processEvents()
        dialog.center_x.setValue(120)
        dialog.center_y.setValue(90)
        dialog.outer_x.setValue(75)
        dialog.outer_y.setValue(60)
        dialog.inner_x.setValue(50)
        dialog.inner_y.setValue(40)
        dialog.canvas.points = [(182, 90), (60, 90), (120, 145), (120, 35)]
        dialog.refresh()
        assert not dialog.confirm_button.isEnabled()
        dialog.canvas.points = [(182, 90), (120, 145), (60, 90), (120, 35)]
        dialog.refresh()
        assert dialog.confirm_button.isEnabled()
        dialog.save_layout()
        dialog.confirm_button.click()
        return dialog.result()

    try:
        open_csv(video, source)
        monkeypatch.setattr(view.EzmDialog, "exec_", configure)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(template), "JSON"))
        manual = view.AnalysisZone("Manual ROI", "rectangle", (4, 4, 10, 10))
        editor.canvas.zones = [manual]
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.No)
        editor.ezm_setup.click()
        assert editor.ezm_layout is None and editor.canvas.zones == [manual]
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
        editor.ezm_setup.click()
        assert editor.ezm_layout is not None
        assert len(editor.canvas.zones) == 4
        editor.show()
        app.processEvents()
        canvas = editor.canvas
        before = canvas.get_zones()
        for kind, x in [(QEvent.MouseButtonPress, 160), (QEvent.MouseMove, 180),
                        (QEvent.MouseButtonRelease, 180)]:
            pos = QPoint(*map(round, canvas.img_to_view(x, 126)))
            app.sendEvent(canvas, QMouseEvent(kind, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        assert canvas.get_zones() == before
        assert editor.arena_setup.isEnabled()
        assert "zone=Previous" in editor.csv_info.text()
        assert "EZM preview: Open" in editor.csv_info.text()
        editor._show_frame(len(tracks) - 1)
        assert "EZM preview: Missing" in editor.csv_info.text()
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(output), "CSV"))
        editor._save_configuration_as()
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["zone"] for row in rows] == [
            "Open", "Closed", "Open", "Closed", "Open", "Open", "Closed", "Open",
            "Outside", "Outside", "Missing", "Missing",
        ]
        assert source.read_bytes() == original
        with view.zone_summary_path(output).open(encoding="utf-8-sig", newline="") as stream:
            summary = list(csv.DictReader(stream))
        assert {row["zone"]: (int(row["frames"]), float(row["time_sec"])) for row in summary} == {
            "Open": (5, .5), "Closed": (3, .3), "Outside": (2, .2), "Missing": (2, .2),
        }
        assert json.loads(rows[0]["zone_layout"])["ezm"]["boundaries"] == [0, 90, 180, 270]
        assert template.is_file()

        open_csv(video, output)
        assert editor.ezm_layout is not None
        assert "approved" in editor.ezm_info.text().lower()
        assert len(editor.canvas.zones) == 4

        edited = tmp_path / "edited-scored.csv"
        rows[1]["zone_layout"] = rows[0]["zone_layout"]
        rows[0]["zone_layout"] = "   "
        with edited.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        open_csv(video, edited)
        assert "approved" in editor.ezm_info.text().lower()

        alternate = tmp_path / "alternate.avi"
        alternate.write_bytes(video.read_bytes())
        open_csv(alternate, output)
        assert "review" in editor.ezm_info.text().lower()
        assert "EZM preview" in editor.csv_info.text()
        editor._save_configuration_as()
        assert len(errors) == 1 and "review" in errors[0].lower()

        mismatch = tmp_path / "cropped.avi"
        writer = cv2.VideoWriter(str(mismatch), cv2.VideoWriter_fourcc(*"MJPG"), 10, (180, 180))
        assert writer.isOpened()
        for _ in tracks:
            writer.write(maze_frame()[:, 30:210].copy())
        writer.release()
        open_csv(mismatch, output)
        assert not editor.canvas.zones
        assert "review" in editor.ezm_info.text().lower()
        assert "EZM preview" not in editor.csv_info.text()

        # The crop removes 30 pixels from the left. Shift both the tracked
        # centers and the reviewed geometry into that same coordinate system.
        crop_csv = tmp_path / "crop-tracks.csv"
        with crop_csv.open("w", newline="") as stream:
            csv_writer = csv.writer(stream)
            csv_writer.writerow(["clip_frame_idx", "center_x", "center_y", "detected"])
            csv_writer.writerows((i, float(x) - 30, y, detected)
                                 for i, (x, y, detected) in enumerate(tracks))
        def configure_crop(dialog):
            assert dialog.loader.wait(5000)
            app.processEvents()
            dialog.detect_maze()
            np.testing.assert_allclose(dialog.ring().center, [90, 90], atol=2)
            dialog.canvas.points = [(152, 90), (90, 145), (30, 90), (90, 35)]
            dialog.refresh()
            dialog.confirm_button.click()
            return dialog.result()

        open_csv(mismatch, crop_csv)
        monkeypatch.setattr(view.EzmDialog, "exec_", configure_crop)
        editor.ezm_setup.click()
        crop_output = tmp_path / "crop-scored.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(crop_output), "CSV"))
        editor._save_configuration_as()
        with crop_output.open(newline="") as stream:
            crop_rows = list(csv.DictReader(stream))
        # Detected center is subpixel-fitted; only compare non-divider points.
        for i in [0, 1, 2, 3, 8, 9, 10, 11]:
            assert crop_rows[i]["zone"] == rows[i]["zone"]

        open_csv(alternate, source)
        def reuse(dialog):
            assert dialog.loader.wait(5000)
            app.processEvents()
            dialog.load_layout()
            assert dialog.confirm_button.isEnabled()
            dialog.confirm_button.click()
            return dialog.result()

        monkeypatch.setattr(view.EzmDialog, "exec_", reuse)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(template), "JSON"))
        editor.ezm_setup.click()
        assert "approved" in editor.ezm_info.text().lower()
        assert len(editor.canvas.zones) == 4

        corrupt = tmp_path / "invalid-layout.csv"
        with corrupt.open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(["center_x", "center_y", "zone_layout"])
            rows.writerow([160, 126, json.dumps({"ezm": {}, "zones": [view.zone_to_dict(manual)]})])
        open_csv(video, corrupt)
        assert editor.ezm_setup.isEnabled()
        assert editor.ezm_layout is None and not editor.canvas.zones
        assert "review" in editor.ezm_info.text().lower()
    finally:
        editor.cleanup()
        editor.deleteLater()
