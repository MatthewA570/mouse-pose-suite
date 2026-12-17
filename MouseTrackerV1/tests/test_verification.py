"""Exercise the same offscreen command an agent runs in a clean process."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[2] / ".agents" / "skills" / "verify-mouse-pose"
CONTROL = SKILL / "scripts" / "control.py"


def test_verification_journey(tmp_path, monkeypatch):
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
    assert report["ok"] and report["results"]["mapped_seconds"] == pytest.approx(0.5)
    assert report["results"]["arena"]["distance_cm"] == pytest.approx(13)
    assert report["calibration"] == "Approved: 64 × 48 cm; border 8 cm"
    mapped = {p.stem for p in (SKILL / "features").glob("*.md") if p.name != "README.md"}
    assert mapped == set(report["tabs"])
    for tab in report["tabs"]:
        assert (evidence / f"{tab}.png").stat().st_size > 0
        assert (SKILL / "features" / f"{tab}.md").is_file()
    for name in (
        "arena",
        "approved",
        "loaded",
        "analysis",
        "playback",
        "before-export",
        "export",
        "handoff",
    ):
        assert (evidence / f"{name}.png").stat().st_size > 0

    check_corrupt_exports(evidence, tmp_path, monkeypatch)


def check_corrupt_exports(evidence, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CONTROL.parent))
    from trajectory import check_csv, check_video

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


def test_batch_summary_must_match_exported_frames(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CONTROL.parent))
    from trajectory import check_batch

    (tmp_path / "markers_CSV.csv").write_text(
        "frame_idx,zone,step_distance_cm\n"
        "0,Periphery,0\n1,Center,4\n2,Center,7\n3,Missing,0\n4,Center,0\n5,Center,2\n"
    )
    summary = tmp_path / "arena_batch_summary.csv"
    header = "status,analyzed_sec,center_sec,periphery_sec,missing_sec,distance_cm\n"
    summary.write_text(header + "Completed,0.6,0.4,0.1,0.1,13\n")
    assert check_batch(tmp_path)["distance_cm"] == 13
    for totals in ("0.4,0.1,0.1,14", "0.3,0.2,0.1,13"):
        summary.write_text(header + f"Completed,0.6,{totals}\n")
        with pytest.raises(ValueError):
            check_batch(tmp_path)


def test_missing_model_never_falls_back_to_fixture(tmp_path):
    run = subprocess.run(
        [
            sys.executable,
            str(CONTROL),
            "tracker",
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
