import csv
import json

import cv2
import numpy as np
import pytest

from mouse_pose_suite.tools.zone_csv.occupancy import occupancy_figure, save_occupancy
from mouse_pose_suite.tools.zone_csv.view import CsvOverlayStore


def load_track(tmp_path, rows, frames):
    path = tmp_path / "mouse_CSV.csv"
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return CsvOverlayStore(path, frames)


def test_crop_timing_geometry_and_export(tmp_path):
    # Original frame numbers refer to the source video. The crop starts at local frame 0.
    rows = [dict(frame_idx=i + 100, clip_frame_idx=i, center_x=x, center_y=y, detected=d)
            for i, x, y, d in [(0, 1, 1, 1), (1, 1, 1, 1), (2, 1, 1, 1), (3, 31, 31, 1),
                              (5, 32, 32, 1), (6, 39, 38, 1), (7, 39, 38, 1),
                              (8, 40, 38, 1), (9, 1, 1, 0)]]
    store = load_track(tmp_path, rows, 10)
    result = store.occupancy(40, 39, 10)
    assert result.unit == "px"
    np.testing.assert_equal(result.counts, [[4, 0], [0, 3]])
    np.testing.assert_equal(result.seconds, [[.4, 0], [0, .3]])
    assert (result.mapped_seconds, result.analyzed_seconds, result.coverage) == (.7, 1, .7)
    ax = occupancy_figure(result, "mouse").axes[0]
    assert ax.get_ylim() == (39, 0)
    mesh = ax.collections[0]
    np.testing.assert_equal(mesh.get_array().reshape(2, 2), result.seconds)
    np.testing.assert_equal(mesh.get_coordinates()[0, :, 0], [0, 32, 40])
    destination = tmp_path / "mouse_occupancy"
    save_occupancy(result, "mouse", destination)
    assert cv2.imread(str(destination / "mouse_occupancy.png")) is not None
    with (destination / "mouse_occupancy.csv").open() as fh:
        cells = list(csv.DictReader(fh))
    assert [float(cell['dwell_seconds']) for cell in cells] == [.4, 0, 0, .3]
    assert cells[-1] == dict(x_min="32", x_max="40", y_min="32", y_max="39",
                             unit="px", frame_count="3", dwell_seconds="0.3")
    with pytest.raises(FileExistsError):
        save_occupancy(result, "mouse", destination)
    with pytest.raises(ValueError, match="frame rate"):
        store.occupancy(40, 39, 0)
    store.detected[:] = False
    with pytest.raises(ValueError, match="No detected"):
        store.occupancy(40, 39, 10)


def test_arena_edges_and_incomplete_calibration(tmp_path):
    calibration = dict(version=1, image_size=[100, 100], width_cm=12, height_cm=8,
                       border_cm=1, corners=[[0, 0], [99, 0], [99, 99], [0, 99]])
    rows = [dict(frame_idx=i, center_x=50, center_y=50, arena_x_cm=x, arena_y_cm=y,
                 arena_calibration=json.dumps(calibration) if i == 0 else "")
            for i, (x, y) in enumerate([(0, 0), (12, 8), (12.1, 8), ("nan", 1)])]
    store = load_track(tmp_path, rows, 4)
    result = store.occupancy(100, 100, 2)
    assert result.unit == "cm"
    np.testing.assert_equal(result.x_edges, [0, 5, 10, 12])
    np.testing.assert_equal(result.y_edges, [0, 5, 8])
    np.testing.assert_equal(result.counts, [[1, 0, 0], [0, 0, 1]])
    for row in rows:
        del row["arena_y_cm"]
    with pytest.raises(ValueError, match="Incomplete arena"):
        load_track(tmp_path, rows, 4).occupancy(100, 100, 2)
