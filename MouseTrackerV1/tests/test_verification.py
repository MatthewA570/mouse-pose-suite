"""Run the desktop verification command in a clean process."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "docs" / "verification"
CONTROL = ROOT / "scripts" / "verification" / "control.py"


@pytest.fixture(scope="module")
def verified_report(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("desktop")
    run = subprocess.run(
        [sys.executable, str(CONTROL), "all", "--output", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr + run.stdout
    report = json.loads(run.stdout)
    evidence = Path(report["evidence"])
    assert evidence.parent == tmp_path
    assert json.loads((evidence / "report.json").read_text(encoding="utf-8")) == report
    assert report["ok"]
    return report


def test_verification_journey(verified_report):
    report = verified_report
    evidence = Path(report["evidence"])
    assert report["results"]["mapped_seconds"] == pytest.approx(0.5)
    assert report["results"]["arena"]["distance_cm"] == pytest.approx(13)
    assert report["batch"] == {"frames": 6, "distance_cm": pytest.approx(13), "status": "Completed"}
    assert report["annotations"] == {"frames": 2, "outliers": [1], "keypoints": 9, "merged": 2}
    assert report["calibration"] == "Approved: 64 × 48 cm; border 8 cm"
    mapped = {p.stem for p in FEATURES.glob("*.md") if p.name != "README.md"}
    assert mapped == set(report["tabs"])
    for tab in report["tabs"]:
        assert (evidence / f"{tab}.png").stat().st_size > 0
        assert (FEATURES / f"{tab}.md").is_file()
    for name in (
        "arena",
        "approved",
        "completed",
        "batch-handoff",
        "annotation-edited",
        "annotation-outliers",
        "annotation-export",
        "annotation-merged",
        "loaded",
        "analysis",
        "playback",
        "before-export",
        "export",
        "handoff",
    ):
        assert (evidence / f"{name}.png").stat().st_size > 0


def test_corrupt_exports(verified_report, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CONTROL.parent))
    from trajectory import check_csv, check_video

    evidence = Path(verified_report["evidence"])
    with (evidence / "markers_CSV.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for field, value in [
        ("center_x", "113"),
        ("detected", "0"),
        ("kp8_y", "0"),
        ("time_sec", "0.2"),
        ("clip_frame_idx", "2"),
    ]:
        damaged = tmp_path / f"{field}.csv"
        with damaged.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows([rows[0], {**rows[1], field: value}, *rows[2:]])
        with pytest.raises((AssertionError, ValueError)):
            check_csv(damaged, 6, 10, True)
    raw = evidence / "markers_ROIVIDEO.mp4"
    with pytest.raises(ValueError):
        check_video(raw, raw, 6, 10, (320, 240), markers=True)


@pytest.fixture
def batch_exports(verified_report, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CONTROL.parent))
    source = Path(verified_report["evidence"]) / "batch-output"
    for name in ("markers_CSV.csv", "markers_PREDICTIONS.json", "arena_batch_summary.csv"):
        shutil.copyfile(source / name, tmp_path / name)
    return tmp_path


@pytest.mark.parametrize(
    "name,index,field,value",
    [
        ("markers_CSV.csv", 1, "frame_idx", "0"),
        ("markers_CSV.csv", 1, "time_sec", "0.2"),
        ("markers_CSV.csv", 1, "zone", "Typo"),
        ("markers_CSV.csv", 1, "detected", "0"),
        ("markers_CSV.csv", 1, "step_distance_cm", "-1"),
        ("markers_CSV.csv", 1, "arena_x_cm", "inf"),
        ("markers_CSV.csv", 1, "speed_cm_s", "0"),
        ("markers_CSV.csv", 4, "speed_cm_s", "100"),
        ("markers_CSV.csv", 1, "center_x", "180"),
        ("markers_CSV.csv", 3, "center_y", "120"),
        ("markers_CSV.csv", 3, "kp0_x", "64"),
        ("arena_batch_summary.csv", 0, "distance_cm", "14"),
        ("arena_batch_summary.csv", 0, "center_percent", "70"),
        ("arena_batch_summary.csv", 0, "periphery_percent", "30"),
        ("arena_batch_summary.csv", 0, "mean_speed_cm_s", "26"),
        ("arena_batch_summary.csv", 0, "center_sec", "0.3"),
        ("arena_batch_summary.csv", 0, "valid_sec", "0.6"),
        ("arena_batch_summary.csv", 0, "transitions", "2"),
    ],
)
def test_corrupt_batch_csv(batch_exports, name, index, field, value):
    from trajectory import check_batch

    path = batch_exports / name
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[index][field] = value
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises((AssertionError, ValueError)):
        check_batch(batch_exports, fixture=True)


def test_corrupt_batch_predictions(batch_exports):
    from trajectory import check_batch

    predictions = batch_exports / "markers_PREDICTIONS.json"
    data = json.loads(predictions.read_text())
    data["frames"][1]["detections"][0]["keypoints_xyc"][8][0] += 10
    predictions.write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        check_batch(batch_exports, fixture=True)


def test_batch_rejects_unrecognized_zones_even_if_summary_omits_them(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CONTROL.parent))
    from trajectory import check_batch

    path = tmp_path / "markers_CSV.csv"
    header = "frame_idx,time_sec,zone,detected,step_distance_cm,speed_cm_s,arena_x_cm,arena_y_cm,center_x,center_y\n"
    rows = "".join(f"{i},{i / 10},Missing,0,0,nan,nan,nan,nan,nan\n" for i in range(6))
    path.write_text(header + rows)
    summary = tmp_path / "arena_batch_summary.csv"
    columns = "status,analyzed_sec,valid_sec,center_sec,periphery_sec,missing_sec,distance_cm,transitions,mean_speed_cm_s,center_percent,periphery_percent\n"
    summary.write_text(columns + "Completed,0.6,0,0,0,0.6,0,0,,,\n")
    assert check_batch(tmp_path)["distance_cm"] == 0
    path.write_text(header + rows.replace("Missing", "Typo", 1))
    summary.write_text(columns + "Completed,0.6,0,0,0,0.5,0,0,,,\n")
    with pytest.raises(ValueError):
        check_batch(tmp_path)


@pytest.mark.parametrize("command", ["tracker", "batch"])
def test_missing_model_never_falls_back_to_fixture(tmp_path, command):
    run = subprocess.run(
        [
            sys.executable,
            str(CONTROL),
            command,
            "--model",
            "missing.pt",
            "--output",
            str(tmp_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        timeout=10,
    )
    assert run.returncode == 2
    assert not list(tmp_path.iterdir())
