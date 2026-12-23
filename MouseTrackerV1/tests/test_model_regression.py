import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mouse_pose_suite.common.pose_csv import KPT_CSV_HEADER, keypoint_csv_values

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/model_regression.py"


def frame(index, x, condition="normal"):
    points = [[x + k, 5] for k in range(9)] if x is not None else None
    row = dict(
        frame_idx=index,
        time_sec=index / 10,
        detected=int(x is not None),
        center_x=x if x is not None else "nan",
        center_y=5 if x is not None else "nan",
        zone="Center" if x is not None else "Missing",
        condition=condition,
    )
    return row | dict(zip(KPT_CSV_HEADER, keypoint_csv_values(points, None), strict=True))


def run(tmp_path, labels, candidate, baseline=None, expect=0):
    command = [sys.executable, str(SCRIPT)]
    for name, data in (
        ("labels", labels),
        ("baseline", labels if baseline is None else baseline),
        ("candidate", candidate),
    ):
        path = tmp_path / f"{name}.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=frame(0, 1))
            writer.writeheader()
            writer.writerows(data)
        command.extend([f"--{name}", str(path)])
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=20)
    assert result.returncode == expect, result.stderr + result.stdout
    report = json.loads((tmp_path / "output/monitoring/model.json").read_text())
    assert json.loads(result.stdout) == report
    return report


def test_pose_errors_and_misses_are_separate(tmp_path):
    labels = [frame(i, x) for i, x in enumerate([1, 4, 8, 10, 20, None])]
    labels[1]["condition"] = "dim"
    candidate = [frame(i, x) for i, x in enumerate([1, 6, None, None, 20, 8])]
    candidate[1]["zone"] = "Periphery"
    report = run(tmp_path, labels, candidate)
    assert report["status"] == "warn"
    scored = report["metrics"]
    assert scored["matched_steps"] == 1
    assert scored["distance_error_px"] == 2
    assert scored["center_error_px"] == pytest.approx(2 / 3)
    assert scored["keypoint_error_px"] == pytest.approx(2 / 3)
    assert scored["longest_gap_frames"] == scored["missed_frames"] == 2
    assert scored["detection_rate"] == 0.6
    assert scored["false_positives"] == 1
    assert scored["zone_errors"] == 4
    assert scored["occupancy_error_frames"] == 2
    assert report["groups"]["condition=dim"]["candidate"]["center_error_px"] == 2


def test_condition_does_not_bridge_gaps_and_tail_error_can_regress_in_isolation(tmp_path):
    labels = [frame(i, i + 5, "occluded" if i % 2 else "normal") for i in range(6)]
    candidate = [row.copy() for row in labels]
    assert run(tmp_path, labels, candidate)["status"] == "pass"
    candidate[2]["kp8_y"] = 59
    report = run(tmp_path, labels, candidate)
    assert report["status"] == "warn"
    assert report["metrics"]["keypoint_error_px"] == 1
    candidate[1] = frame(1, None)
    candidate[3] = frame(3, None)
    result = run(tmp_path, labels, candidate)["groups"]["condition=occluded"]["candidate"]
    assert result["longest_gap_frames"] == 1
    assert "distance_error_px" not in result


def test_improvements_and_unscorable_distance(tmp_path):
    labels = [frame(i, i) for i in range(4)]
    baseline = [frame(0, 10), frame(1, 10), frame(2, None), frame(3, None)]
    assert run(tmp_path, labels, labels, baseline)["status"] == "pass"
    absent = [frame(i, None) for i in range(4)]
    report = run(tmp_path, labels, absent, absent)
    assert report["status"] == "warn"
    assert "center_error_px" not in report["metrics"]
    assert "distance_error_px" not in report["metrics"]


@pytest.mark.parametrize(
    "change",
    [
        {"frame_idx": 0},
        {"time_sec": 0.11},
        {"center_x": "nan"},
        {"kp1_y": "inf"},
        {"kp0_conf": 1.1},
        {"detected": 0},
        {"zone": ""},
        {"detected": 2},
    ],
)
def test_reject_damaged_rows(tmp_path, change):
    labels = [frame(0, 3), frame(1, 5)]
    report = run(tmp_path, labels, [labels[0], labels[1] | change], expect=2)
    assert report["status"] == "fail" and not report["metrics"]


def test_reject_truncated_or_empty_comparisons(tmp_path):
    labels = [frame(0, 3), frame(1, 5)]
    assert run(tmp_path, labels, labels[:1], expect=2)["status"] == "fail"
    assert run(tmp_path, [], [], expect=2)["status"] == "fail"
    assert run(tmp_path, labels, labels, baseline=[], expect=2)["status"] == "fail"


def test_condition_regression_survives_equal_overall_errors(tmp_path):
    labels = [frame(i, i + 1, "dim" if i < 2 else "bright") for i in range(4)]
    labels[1]["kp1_conf"] = 0
    baseline = [row.copy() for row in labels]
    candidate = [row.copy() for row in labels]
    baseline[3]["kp0_y"] = 40
    candidate[1]["kp0_y"] = 40
    candidate[1]["kp1_y"] = 905
    report = run(tmp_path, labels, candidate, baseline)
    assert report["groups"]["all"]["baseline"] == report["metrics"]
    assert report["metrics"]["keypoint_error_px"] == 1
    assert report["status"] == "warn"
    assert all("condition=dim" in message for message in report["findings"])


def test_confidence_loss_is_visible_even_with_perfect_coordinates(tmp_path):
    labels = [frame(0, 3), frame(1, 5)]
    candidate = [row | {"kp1_conf": 0, "kp2_conf": 0.20} for row in labels]
    report = run(tmp_path, labels, candidate)
    assert report["status"] == "warn"
    assert report["metrics"]["low_confidence_landmarks"] == 2
    assert report["metrics"]["keypoint_error_px"] == 0


def test_recovery_does_not_mask_new_miss_or_shared_frame_regression(tmp_path):
    truth = [frame(i, i) for i in range(6)]
    old = [r.copy() for r in truth]
    old[0]["kp8_x"] = 108
    old[5] = frame(5, None)
    new = [r.copy() for r in truth]
    new[0] = frame(0, None)
    new[2]["kp8_x"] = 20
    report = run(tmp_path, truth, new, old)
    assert report["status"] == "warn"
    comparison = report["groups"]["all"]
    assert comparison["newly_missed"] == [0]
    assert comparison["recovered"] == [5]
    assert comparison["shared"]["candidate"]["keypoint_error_px"] == pytest.approx(10 / 36)
    assert any("keypoint_error_px increased on shared" in note for note in report["findings"])
