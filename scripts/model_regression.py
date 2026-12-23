"""Compare two pose CSV exports with independent labels for one constant-rate recording.

Use the same clip, crop, smoothing and zone configuration for all three files.
Each needs frame_idx, time_sec, detected (0/1), center_x, center_y, zone and
kp0_x, kp0_y, kp0_conf through kp8_conf. In labels, confidence zero masks a
landmark. Use zone Missing and NaN landmarks for background frames. An optional
condition column in labels separates lighting or occlusion groups. Increases in
error are advisory. Distance compares total pixels across pairs of consecutive
matched frames. Invalid comparisons return exit code 2.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MouseTrackerV1"))

from mouse_pose_suite.common.files import atomic_text
from mouse_pose_suite.common.pose_csv import KPT_CSV_HEADER

REQUIRED = {"frame_idx", "time_sec", "detected", "center_x", "center_y", "zone", *KPT_CSV_HEADER}


@dataclass(frozen=True)
class Frame:
    index: int
    time: float
    center: tuple[float, float] | None
    zone: str
    points: list[float]
    condition: str


def parse_row(row):
    if None in row or None in row.values() or row["detected"] not in ("0", "1"):
        raise ValueError("Invalid column count or detected flag")
    index, time = int(row["frame_idx"]), float(row["time_sec"])
    if index < 0 or not math.isfinite(time) or time < 0:
        raise ValueError("Invalid frame or timestamp")
    zone = row["zone"].strip()
    points = [float(row[field]) for field in KPT_CSV_HEADER]
    center = float(row["center_x"]), float(row["center_y"])
    if row["detected"] == "0":
        if not (all(map(math.isnan, center)) or all(map(math.isfinite, center))):
            raise ValueError("Invalid retained center")
        if zone != "Missing" or not all(map(math.isnan, points)):
            raise ValueError("Expected Missing and NaN landmarks on an undetected frame")
        center = None
    else:
        if not zone or zone == "Missing" or not all(map(math.isfinite, (*center, *points))):
            raise ValueError("Missing zone or nonfinite pose")
        if not any(points[2::3]) or any(not 0 <= score <= 1 for score in points[2::3]):
            raise ValueError("Invalid landmark confidence")
    return Frame(index, time, center, zone, points, row.get("condition", "").strip())


def frames(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        header = rows.fieldnames or []
        if not REQUIRED.issubset(header) or len(header) != len(set(header)):
            raise ValueError(f"{path.name}: missing or duplicate columns")
        for row in rows:
            try:
                yield parse_row(row)
            except ValueError as exc:
                raise ValueError(f"{path.name}, row {rows.line_num}: {exc}") from exc


def score(pairs):
    errors: dict[str, float] = defaultdict(int)
    occupancy = Counter()
    hits = visible = gap = steps = 0
    previous = None
    last_index = None
    distance = expected_distance = 0.0
    for truth, pose in pairs:
        if last_index != truth.index - 1:
            gap = 0
            previous = None
        last_index = truth.index
        occupancy[truth.zone] += 1
        occupancy[pose.zone] -= 1
        errors["zone_errors"] += truth.zone != pose.zone
        missed = truth.center is not None and pose.center is None
        errors["missed_frames"] += missed
        errors["false_positives"] += truth.center is None and pose.center is not None
        gap = gap + 1 if missed else 0
        errors["longest_gap_frames"] = max(gap, errors["longest_gap_frames"])
        if truth.center is None or pose.center is None:
            previous = None
            continue
        hits += 1
        errors["center_error_px"] += math.dist(truth.center, pose.center)
        for i in range(0, len(truth.points), 3):
            if truth.points[i + 2] > 0:
                visible += 1
                errors["low_confidence_landmarks"] += pose.points[i + 2] < 0.20
                errors["keypoint_error_px"] += math.dist(
                    truth.points[i : i + 2], pose.points[i : i + 2]
                )
        if previous:
            steps += 1
            expected_distance += math.dist(previous[0].center, truth.center)
            distance += math.dist(previous[1].center, pose.center)
        previous = truth, pose
    errors["occupancy_error_frames"] = sum(abs(n) for n in occupancy.values()) // 2
    if steps:
        errors["distance_error_px"] = abs(expected_distance - distance)
    if hits:
        errors["center_error_px"] /= hits
    if visible:
        errors["keypoint_error_px"] /= visible
    support: dict[str, float] = dict(
        matched_frames=hits, matched_steps=steps, visible_points=visible
    )
    if hits or errors["missed_frames"]:
        support["detection_rate"] = hits / (hits + errors["missed_frames"])
    return dict(errors), support


def compare(labels, baseline, candidate):
    groups = defaultdict(list)
    prior = None
    interval = None
    for truth, old, new in zip(frames(labels), frames(baseline), frames(candidate), strict=True):
        if any(p.index != truth.index or abs(p.time - truth.time) > 1e-6 for p in (old, new)):
            raise ValueError(f"Mismatched prediction at frame {truth.index}")
        if prior:
            delta = truth.time - prior.time
            if (
                prior.index + 1 != truth.index
                or delta <= 0
                or not math.isclose(delta, interval or delta, abs_tol=1e-6)
            ):
                raise ValueError(f"Invalid frame sequence at frame {truth.index}")
            interval = interval or delta
        prior = truth
        groups["all"].append((truth, old, new))
        if truth.condition:
            groups[f"condition={truth.condition}"].append((truth, old, new))
    if not any(row[0].center for row in groups["all"]):
        raise ValueError("No labeled mouse frames")
    findings = []
    results = {}
    for group, rows in groups.items():
        old_errors, old_counts = score((t, b) for t, b, _ in rows)
        new_errors, new_counts = score((t, c) for t, _, c in rows)
        newly_missed = [t.index for t, b, c in rows if t.center and b.center and not c.center]
        recovered = [t.index for t, b, c in rows if t.center and c.center and not b.center]
        if newly_missed:
            findings.append(f"{group} missed {len(newly_missed)} previously detected frames")
        shared = [(t, b, c) for t, b, c in rows if t.center and b.center and c.center]
        shared_old, _ = score((t, b) for t, b, _ in shared)
        shared_new, _ = score((t, c) for t, _, c in shared)
        if newly_missed or recovered:
            for metric, value in shared_new.items():
                if value > shared_old[metric] + 1e-9:
                    findings.append(f"{group} {metric} increased on shared frames")
        for metric, value in new_errors.items():
            if metric in old_errors and value > old_errors[metric] + 1e-9:
                findings.append(
                    f"{group} {metric} increased from {old_errors[metric]:g} to {value:g}"
                )
        for key, count in new_counts.items():
            if count < old_counts[key]:
                findings.append(f"{group} {key} decreased from {old_counts[key]} to {count}")
        if "detection_rate" in new_counts and not new_counts["matched_frames"]:
            findings.append(f"{group} no candidate poses could be scored")
        results[group] = dict(
            frames=len(rows),
            baseline=old_errors | old_counts,
            candidate=new_errors | new_counts,
            newly_missed=newly_missed,
            recovered=recovered,
            shared=dict(frames=len(shared), baseline=shared_old, candidate=shared_new),
        )
    overall = results["all"]
    for role in ("baseline", "candidate"):
        if not overall[role]["matched_steps"]:
            findings.append(f"No consecutive matched frames for {role} distance")
    return dict(
        status="warn" if findings else "pass",
        metrics=overall["candidate"],
        findings=findings,
        groups=results,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("labels", "baseline", "candidate"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/monitoring/model.json"))
    args = parser.parse_args()
    files = args.labels, args.baseline, args.candidate
    if args.output.resolve() in {p.resolve() for p in files}:
        parser.error("Output would replace input data")
    try:
        if len({path.resolve() for path in files}) != len(files):
            raise ValueError("Use distinct label, baseline and candidate files")
        report = compare(*files)
        text = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        report = dict(status="fail", metrics={}, findings=[str(exc)])
        text = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(args.output) as stream:
        stream.write(text + "\n")
    print(text)
    return 2 if report["status"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
