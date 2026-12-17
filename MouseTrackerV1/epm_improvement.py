"""Prepare reviewed EPM data, fine-tune, and compare at production thresholds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from evaluate_open_field import (
    DEFAULT_MODEL, DET_CONF, KPT_CONF, ROOT, Sample, evaluate_sample,
    parse_label, prediction_from_result, scan_samples,
)
from mouse_pose_suite.common.labels import SCHEMA_9
from mouse_pose_suite.tools.label_editor.mujan_io import frame_path, get_bbox, mouse_keys
from mouse_pose_suite.tools.label_editor.project import LabelProject
from mouse_pose_suite.tools.quality_check.convert import _yolo_line

SEED = 24

DEFAULT_OUTPUT = ROOT / "runs/epm_improvement"
# Recording assignments are fixed before frames are selected. Rat 7 is test-only.
SOURCES = [
    ("EPMD33", "Rat 1 EPM D33TBI 2026-08-03 10-42-31.mp4", "rat1", "EPM", "train", 160),
    ("EPMD63", "Rat 1 EPM D63TBI 2026-09-02 10-58-41.mp4", "rat1", "EPM", "train", 40),
    ("vid6", "6.mp4", "unknown-vid6", "OFT", "val", 20),
    ("vid9", "Rat 1 OFT D33TBI 2026-08-03 10-10-09.mp4", "rat1", "OFT", "train", 20),
    ("vid10", "Rat 1 OFT D63TBI 2026-09-02 10-24-35.mp4", "rat1", "OFT", "train", 20),
    ("RAT1EPMD84", "RAT1 EPM D84TBI 2026-09-23 12-06-31.mp4", "rat1", "EPM", "val", 40),
    ("RAT7EPMD84", "RAT 7 EPM D84TBI 2026-09-23 14-41-17.mp4", "rat7", "EPM", "test", 80),
    ("RAT7EPMD77", "RAT 7 EPM D77TBI 2026-09-16 14-02-53.mp4", "rat7", "EPM", "test", 20),
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as file:
        return list(csv.DictReader(file))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def sample_frames(rows, count):
    """Spread misses across episodes, then fill with temporally spaced successes."""
    events, event = [], []
    for row in rows:
        if row["trackable"] == "0":
            event.append(row)
        elif event:
            events.append(event); event = []
    if event:
        events.append(event)
    rng = random.Random(SEED)
    rng.shuffle(events)
    chosen = []
    for position in (.5, 0., 1.):
        for number, event in enumerate(events):
            row = event[round((len(event)-1)*position)]
            if any(int(old["frame_index"]) == int(row["frame_index"]) for old, _ in chosen):
                continue
            chosen.append((row, f"gap_{number:04d}"))
            if len(chosen) >= count * 2 // 3:
                break
        if len(chosen) >= count * 2 // 3:
            break
    successes = [r for r in rows if r["trackable"] == "1"]
    rng.shuffle(successes)
    if len(rows) > 1:
        step = max(1, round(.5 / (float(rows[1]["time_sec"]) - float(rows[0]["time_sec"]))))
        transitions = []
        for event in events:
            for index in (int(event[0]["frame_index"])-step, int(event[-1]["frame_index"])+step):
                if 0 <= index < len(rows) and rows[index]["trackable"] == "1":
                    transitions.append(rows[index])
        successes = transitions[:(count-len(chosen))//2] + successes
    for row in successes:
        if len(chosen) >= count:
            break
        if all(abs(float(row["time_sec"])-float(old["time_sec"])) >= .5 for old, _ in chosen):
            chosen.append((row, "successful"))
    return sorted(chosen, key=lambda item: int(item[0]["frame_index"]))


def prepare(out, sources):
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(sources.read_text()) if sources else [dict(
        alias=a, video=str(ROOT / "video" / v), rat=r, condition=c, split=s, count=n
    ) for a, v, r, c, s, n in SOURCES]
    if len({s["alias"] for s in config}) != len(config):
        raise ValueError("Duplicate source aliases")
    if any(not isinstance(s["count"], int) or s["count"] < 1 for s in config) or sum(s["count"] for s in config) > 400:
        raise ValueError("Select positive frame quotas totaling at most 400")
    missing = []
    for source in config:
        alias = source["alias"]
        if alias in (".", "..") or Path(alias).name != alias or source["split"] not in ("train", "val", "test"):
            raise ValueError("Invalid source alias or split")
        if source["rat"] == "rat7" and source["split"] != "test":
            raise ValueError("Rat 7 must remain test-only")
        video = Path(source["video"])
        audit = ROOT / "results" / alias / "imgsz_1280/frames.csv"
        if not video.is_file() or not audit.is_file():
            missing.append(source); continue
        item = out / "label_project/items" / alias
        if item.exists():
            saved = json.loads((item / "source.json").read_text())
            if any(saved[k] != source[k] for k in source) or saved["audit_sha256"] != sha(audit) or saved["video_sha256"] != sha(video):
                raise ValueError(f"Source changed for existing project: {alias}; choose a fresh output")
            print(f"Keeping existing labels: {alias}", flush=True); continue
        rows = read_csv(audit)
        if [int(r["frame_index"]) for r in rows] != list(range(len(rows))):
            raise ValueError(f"Audit frames are not consecutive: {alias}")
        capture = cv2.VideoCapture(str(video))
        try:
            advertised = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not np.isfinite(fps) or fps <= 0 or advertised - len(rows) not in (0, 1):
                raise ValueError(f"Video/audit length mismatch: {alias}")
            if any(abs(float(r["time_sec"]) - int(r["frame_index"])/fps) > .002 for r in rows):
                raise ValueError(f"Video/audit timing mismatch: {alias}")
            selected = sample_frames(rows, source["count"])
            records = []
            # Publish only a complete item; failed extraction cannot look ready on rerun.
            with tempfile.TemporaryDirectory(dir=out) as scratch:
                work = Path(scratch) / alias
                (work / "frames").mkdir(parents=True)
                for row, event in selected:
                    index = int(row["frame_index"])
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Cannot extract {alias} frame {index}")
                    filename = f"{alias}_frame_{index:09d}.jpg"
                    image = work / "frames" / filename
                    if not cv2.imwrite(str(image), frame):
                        raise RuntimeError(f"Cannot write {image}")
                    h, w = frame.shape[:2]
                    records.append(dict(filename=filename, width=w, height=h,
                        labels=list(SCHEMA_9.labels), coords={}, observation="uncertain", reviewed=False,
                        split=source["split"], source=alias, rat=source["rat"], condition=source["condition"],
                        frame_index=index, time_sec=index/fps, event=event, audit_status=row["status"],
                        image_sha256=sha(image)))
                write_json(work / "annotations.json", records)
                write_json(work / "source.json", dict(source, video_sha256=sha(video), audit_sha256=sha(audit), fps=fps))
                item.parent.mkdir(parents=True, exist_ok=True)
                work.rename(item)
            print(f"Prepared {alias}: {len(records)} {source['split']} frames", flush=True)
        finally:
            capture.release()
    write_json(out / "sources.json", config)
    write_json(out / "preparation.json", dict(missing_sources=missing,
        selected_frames=sum(len(item.records) for item in LabelProject(out / "label_project").items)))
    print(f"Label project: {out / 'label_project'}; missing sources: {len(missing)}")


def reviewed_line(record):
    if not record.get("reviewed"):
        raise ValueError(f"Frame has not been reviewed: {record['filename']}")
    observation = record.get("observation")
    if observation in ("hidden", "uncertain"):
        return None
    keys = mouse_keys(record)
    if observation == "absent":
        if keys:
            raise ValueError("Absent frame still has an animal annotation")
        return ""
    if observation not in ("visible", "partial") or len(keys) != 1 or record["labels"] != list(SCHEMA_9.labels):
        raise ValueError("Visible/partial frame needs exactly one nine-point animal")
    mouse = record["coords"][keys[0]]
    if len(mouse["x"]) != 9 or len(mouse["y"]) != 9 or get_bbox(record, keys[0]) is None:
        raise ValueError("Review all nine slots and draw an explicit body box")
    line = _yolo_line(record, keys[0], 9, 0)
    if list(map(float, line.split()))[-6:] != [0.] * 6:
        raise ValueError("The two unused tail slots must remain unknown")
    return line


def validate_splits(rows):
    hashes, recordings = {}, {}
    for row in rows:
        split = row["split"]
        for table, value in ((hashes, row["image_sha256"]), (recordings, row.get("video_sha256", row["source"]))):
            if value in table and table[value] != split:
                raise ValueError(f"Cross-split leakage: {value}")
            table[value] = split
        if row.get("rat") == "rat7" and split != "test":
            raise ValueError("Rat 7 leaked into model selection")


def validate_label(path, allow_empty=False):
    text = Path(path).read_text()
    if not text.strip():
        if allow_empty:
            return
        raise ValueError(f"Positive frame has an empty label: {path}")
    for line in text.splitlines():
        if not line.strip():
            continue
        values = np.asarray([float(v) for v in line.split()])
        if len(values) != 32 or not np.isfinite(values).all() or values[0] != 0:
            raise ValueError(f"Invalid nine-keypoint label: {path}")
        points = values[5:].reshape(9, 3)
        if not ((0 <= values[1:5]) & (values[1:5] <= 1)).all() or not (values[3:5] > 0).all():
            raise ValueError(f"Invalid normalized box: {path}")
        if not ((0 <= points[:, :2]) & (points[:, :2] <= 1)).all() or not np.isin(points[:, 2], [0, 1, 2]).all():
            raise ValueError(f"Invalid normalized keypoints or visibility: {path}")


def build(out):
    destination = out / "dataset"
    if destination.exists():
        raise FileExistsError("Dataset already exists; use a fresh output for revised labels")
    project = LabelProject(out / "label_project")
    manifest, additions = [], []
    expected = {s["alias"]: s for s in json.loads((out / "sources.json").read_text())}
    if set(expected) != {item.item_id for item in project.items}:
        raise ValueError("Source recordings are missing; finish preparation before building")
    for item in project.items:
        identity = json.loads((item.path / "source.json").read_text())
        for record in item.records:
            source = expected[item.item_id]
            if any(record[k] != source[k] for k in ("split", "rat", "condition")) or record["source"] != item.item_id:
                raise ValueError("Recording assignment changed in annotations")
            image = frame_path(item.frames_dir, record)
            if sha(image) != record["image_sha256"]:
                raise ValueError(f"Prepared frame changed: {image}")
            line = reviewed_line(record)
            if line is None:
                continue
            row = dict(record, image=str(image.resolve()), label_sha256=hashlib.sha256(line.encode()).hexdigest(), kind="new")
            row.pop("coords"); row.pop("labels")
            row["video_sha256"] = identity["video_sha256"]
            manifest.append(row); additions.append((image, line, row))
    if not all(any(r["split"] == s and r["observation"] in ("visible", "partial") for r in manifest) for s in ("train", "val", "test")):
        raise ValueError("Every split needs reviewed, visible/partial positive frames")
    if not {"RAT7EPMD77", "RAT7EPMD84"} <= {r["source"] for r in manifest if r["split"] == "test"}:
        raise ValueError("Both Rat 7 test recordings need reviewed samples")
    count = sum(r["split"] == "train" for r in manifest)
    samples, _ = scan_samples(ROOT / "data/yolo_dataset")
    replay = [s for s in samples if s.dataset == "MUJAN" and s.split == "train"]
    rng = random.Random(SEED); rng.shuffle(replay)
    reserved = {r["image_sha256"] for r in manifest}
    regression = [s for s in samples if s.dataset == "SAKINAH"]
    reserved.update(sha(s.image) for s in regression)
    added = 0
    for sample in replay:
        digest = sha(sample.image)
        if digest in reserved:
            continue
        row = dict(filename=f"replay_{sample.image.name}", split="train", source=sample.source,
            rat="historical-unknown", condition="OFT", observation="visible", kind="replay",
            image=str(sample.image), image_sha256=digest, label_sha256=sha(sample.label))
        additions.append((sample.image, sample.label.read_text(), row)); manifest.append(row)
        reserved.add(digest); added += 1
        if added == count:
            break
    if added != count:
        raise ValueError("Insufficient independent ordinary training examples")
    for sample in regression:
        row = dict(filename=f"regression_{sample.image.name}", split="regression", source=sample.source,
            rat="historical-unknown", condition="OFT", observation="visible", kind="regression",
            image=str(sample.image), image_sha256=sha(sample.image), label_sha256=sha(sample.label))
        additions.append((sample.image, sample.label.read_text(), row)); manifest.append(row)
    validate_splits(manifest)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        work = Path(scratch) / "dataset"
        for image, line, row in additions:
            label_path = work / "labels" / row["split"] / (Path(row["filename"]).stem + ".txt")
            image_path = work / "images" / row["split"] / row["filename"]
            label_path.parent.mkdir(parents=True, exist_ok=True); image_path.parent.mkdir(parents=True, exist_ok=True)
            if image_path.exists():
                raise ValueError("Duplicate output filename")
            shutil.copy2(image, image_path)
            label_path.write_text(line.rstrip() + ("\n" if line.strip() else ""))
            validate_label(label_path, allow_empty=row["observation"] == "absent")
            row["export_label_sha256"] = sha(label_path)
        write_json(work / "manifest.json", manifest)
        (work / "data.yaml").write_text(yaml.safe_dump(dict(
            train="images/train", val="images/val", test="images/test", kpt_shape=[9, 3],
            names={0: "mouse"}, flip_idx=[0, 2, 1, 3, 5, 4, 6, 7, 8])))
        work.rename(destination)
    print(f"Built {destination}: {len(manifest)} frames including {added} replay and {len(regression)} regression frames")


def device(requested=None):
    import torch
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def evaluate(out, model_path, split, name, requested_device=None, batch=2):
    from mouse_pose_suite.common.torch_compat import load_model as YOLO
    import torch
    import ultralytics
    destination = out / "evaluations" / name
    if destination.exists():
        raise FileExistsError(f"Evaluation already exists: {destination}")
    dataset = out / "dataset"
    manifest = [r for r in json.loads((dataset / "manifest.json").read_text()) if r["split"] == split]
    if not manifest:
        raise ValueError(f"No samples in {split}")
    selected_device = device(requested_device)
    model = YOLO(str(model_path))
    if list(model.model.model[-1].kpt_shape) != [9, 3]:
        raise ValueError("Expected the existing nine-keypoint pose model")
    started = time.monotonic(); rows = []
    if selected_device not in ("cpu", "mps"):
        torch.cuda.reset_peak_memory_stats()
    for start in range(0, len(manifest), batch):
        group = manifest[start:start+batch]
        images = [dataset / "images" / split / r["filename"] for r in group]
        for image, record in zip(images, group):
            label = dataset / "labels" / split / (image.stem + ".txt")
            if sha(image) != record["image_sha256"] or sha(label) != record["export_label_sha256"]:
                raise ValueError(f"Dataset changed since build: {image}")
        results = model.predict([str(p) for p in images], imgsz=1280, conf=.05, iou=.7,
            device=selected_device, batch=batch, verbose=False)
        if len(results) != len(group):
            raise RuntimeError("Inference returned the wrong number of frames")
        for record, image, result in zip(group, images, results):
            prediction = prediction_from_result(result)
            if record["observation"] == "absent":
                row = dict(status="background", false_positive=int(np.any(prediction.box_conf >= DET_CONF)))
            else:
                label = dataset / "labels" / split / (image.stem + ".txt")
                annotations, errors = parse_label(label)
                if errors or len(annotations) != 1:
                    raise ValueError(f"Benchmark requires one reviewed target per positive: {label}")
                sample = Sample(record["kind"], record["source"], split, image, label, annotations[0], 1, 0)
                h, w = result.orig_shape
                row, _ = evaluate_sample(sample, prediction, w, h)
            row.update(filename=record["filename"], condition=record["condition"],
                observation=record["observation"], source=record["source"])
            rows.append(row)
        if start % 50 == 0:
            print(f"{name}: {len(rows)}/{len(manifest)}", flush=True)
    groups = {"all": rows}
    for row in rows:
        for field in ("source", "condition", "observation"):
            groups.setdefault(f"{field}:{row[field]}", []).append(row)
    destination.mkdir(parents=True)
    write_json(destination / "frames.json", rows)
    write_json(destination / "report.json", dict(model=str(model_path.resolve()), model_sha256=sha(model_path),
        manifest_sha256=sha(dataset / "manifest.json"), split=split, groups={k: metrics(v) for k, v in groups.items()},
        runtime_sec=time.monotonic()-started, torch=torch.__version__, ultralytics=ultralytics.__version__,
        device=selected_device, batch=batch, imgsz=1280, diagnostic_conf=.05, detection_conf=DET_CONF, keypoint_conf=KPT_CONF,
        peak_memory_bytes=torch.cuda.max_memory_allocated() if selected_device not in ("cpu", "mps") else None,
        memory_note="Peak accelerator memory unavailable for CPU/MPS" if selected_device in ("cpu", "mps") else None))
    return rows


def metrics(rows):
    positives = [r for r in rows if r["status"] != "background"]
    good = [r for r in positives if r["status"] == "ok"]
    centers = [r["tracker_center_error_px"] for r in good if r.get("tracker_center_error_px") is not None]
    keypoints = [r[f"tracker_kp{i}_error_px"] for r in good for i in range(7) if r.get(f"tracker_kp{i}_error_px") is not None]
    result = dict(positives=len(positives), failures=len(positives)-len(good),
        failure_rate=(len(positives)-len(good))/len(positives) if positives else None,
        backgrounds=len(rows)-len(positives), false_positives=sum(r.get("false_positive", 0) for r in rows),
        scored_centers=len(centers), scored_keypoints=len(keypoints))
    for name, values in (("center", centers), ("keypoint", keypoints)):
        for suffix, q in (("median", 50), ("p95", 95)):
            result[f"{name}_{suffix}_px"] = float(np.percentile(values, q)) if values else None
    return result


def comparison(before, after, require_recovery=True):
    left = {r["filename"]: r for r in before}; right = {r["filename"]: r for r in after}
    if len(left) != len(before) or len(right) != len(after) or left.keys() != right.keys():
        raise ValueError("Before/after samples must match exactly")
    matched = [(left[k], right[k]) for k in left if left[k]["status"] == right[k]["status"] == "ok"]
    b, a = metrics(before), metrics(after)
    pb, pa = metrics([x for x, _ in matched]), metrics([y for _, y in matched])
    checks = dict(recovery=a["failures"] <= b["failures"] * (.5 if require_recovery else 1.),
        false_positives=a["false_positives"] <= b["false_positives"])
    for name in ("center_median_px", "center_p95_px", "keypoint_median_px", "keypoint_p95_px"):
        # Accuracy must be measurable; an unscored result cannot pass silently.
        checks[name] = all(x[name] is not None and y[name] is not None and y[name] <= x[name]*1.1
            for x, y in ((b, a), (pb, pa)))
    return dict(before=b, after=a, paired_before=pb, paired_after=pa, checks=checks, passed=all(checks.values()))


def train(out, requested_device, batch, epochs):
    from mouse_pose_suite.common.torch_compat import load_model as YOLO
    import torch
    import ultralytics
    selected_device = device(requested_device)
    if selected_device == "cpu" and requested_device != "cpu":
        raise RuntimeError("No accelerator detected. Run on MPS/CUDA or explicitly pass --device cpu for a smoke test")
    if (out / "train").exists():
        raise FileExistsError("Training run already exists; choose a fresh experiment output")
    if not (out / "dataset/data.yaml").is_file():
        raise ValueError("Build the reviewed dataset before training")
    manifest = json.loads((out / "dataset/manifest.json").read_text())
    validate_splits(manifest)
    for row in manifest:
        image = out / "dataset/images" / row["split"] / row["filename"]
        label = out / "dataset/labels" / row["split"] / (Path(row["filename"]).stem + ".txt")
        if sha(image) != row["image_sha256"] or sha(label) != row["export_label_sha256"]:
            raise ValueError("Dataset changed since build")
        validate_label(label, allow_empty=row["observation"] == "absent")
    write_json(out / "training_environment.json", dict(model_sha256=sha(DEFAULT_MODEL),
        manifest_sha256=sha(out / "dataset/manifest.json"), torch=torch.__version__,
        ultralytics=ultralytics.__version__, device=selected_device, seed=SEED))
    model = YOLO(str(DEFAULT_MODEL))
    model.train(data=str(out / "dataset/data.yaml"), project=str(out.resolve()), name="train",
        exist_ok=False, epochs=epochs, patience=7, imgsz=1280, batch=batch, device=selected_device,
        workers=0, optimizer="AdamW", lr0=.00001, freeze=0, warmup_epochs=1,
        mosaic=0, mixup=0, cutmix=0, fliplr=0, flipud=0, degrees=0, translate=0,
        scale=0, shear=0, perspective=0, hsv_h=0, hsv_s=0, hsv_v=0, close_mosaic=0,
        seed=SEED, amp=selected_device != "mps")


def select(out, requested_device, batch):
    if (out / "selection.json").exists():
        raise FileExistsError("Selection already recorded; use a fresh experiment for further tuning")
    reports = []
    for split in ("val", "regression"):
        baseline = out / f"evaluations/baseline_{split}/report.json"
        if baseline.exists():
            report = json.loads(baseline.read_text())
            if report["model_sha256"] != sha(DEFAULT_MODEL) or report["manifest_sha256"] != sha(out / "dataset/manifest.json"):
                raise ValueError("Baseline does not match this experiment")
            if report["device"] != device(requested_device) or report.get("batch") != batch:
                raise ValueError("Baseline device/batch differs; move evaluations aside and repeat comparisons consistently")
        else:
            evaluate(out, DEFAULT_MODEL, split, f"baseline_{split}", requested_device, batch)
    for name in ("best", "last"):
        checkpoint = out / f"train/weights/{name}.pt"
        details = {}
        for split in ("val", "regression"):
            after = evaluate(out, checkpoint, split, f"{name}_{split}", requested_device, batch)
            before = json.loads((out / f"evaluations/baseline_{split}/frames.json").read_text())
            details[split] = comparison(before, after, require_recovery=split == "val")
            if split == "val":
                oft_before = [r for r in before if r["condition"] == "OFT"]
                oft_after = [r for r in after if r["condition"] == "OFT"]
                epm_before = [r for r in before if r["condition"] == "EPM"]
                epm_after = [r for r in after if r["condition"] == "EPM"]
                details["val"] = comparison(epm_before, epm_after)
                details["ordinary"] = comparison(oft_before, oft_after, require_recovery=False)
                details["ordinary"]["checks"]["reviewed_backgrounds"] = metrics(oft_before)["backgrounds"] > 0
                details["ordinary"]["passed"] = all(details["ordinary"]["checks"].values())
        reports.append(dict(checkpoint=str(checkpoint.resolve()), sha256=sha(checkpoint), details=details,
            eligible=all(value["passed"] for value in details.values())))
    eligible = [r for r in reports if r["eligible"]]
    winner = min(eligible, key=lambda r: (r["details"]["val"]["after"]["failure_rate"],
        r["details"]["val"]["after"]["center_median_px"]), default=None)
    write_json(out / "selection.json", dict(candidates=reports, selected=winner, baseline_sha256=sha(DEFAULT_MODEL)))
    print("Selected " + winner["checkpoint"] if winner else "No candidate passed validation; retain original")


def test(out, requested_device, batch):
    decision = json.loads((out / "selection.json").read_text())
    selection = decision["selected"]
    if sha(DEFAULT_MODEL) != decision["baseline_sha256"]:
        raise ValueError("Original checkpoint changed since model selection")
    if not selection:
        raise ValueError("No validation-approved candidate; test set remains untouched")
    if (out / "test_attempt.json").exists():
        raise FileExistsError("Test already attempted; do not tune against Rat 7 results")
    checkpoint = Path(selection["checkpoint"])
    if sha(checkpoint) != selection["sha256"]:
        raise ValueError("Selected checkpoint changed")
    write_json(out / "test_attempt.json", selection)
    before = evaluate(out, DEFAULT_MODEL, "test", "baseline_test", requested_device, batch)
    after = evaluate(out, checkpoint, "test", "candidate_test", requested_device, batch)
    result = comparison(before, after)
    result["selected_checkpoint"] = str(checkpoint)
    result["deployment_ready"] = False  # Full-sequence/manual review remains a separate gate.
    write_json(out / "test_comparison.json", result)
    print(f"Held-out sample gate passed: {result['passed']}. Original remains active pending sequence review.")


def sequences(out, requested_device, batch):
    from mouse_pose_suite.common.torch_compat import load_model as YOLO
    from evaluate_open_field_video import audit_video
    test_report = json.loads((out / "test_comparison.json").read_text())
    if not test_report["passed"]:
        raise ValueError("Held-out sample gate failed; retain original")
    checkpoint = Path(test_report["selected_checkpoint"])
    decision = json.loads((out / "selection.json").read_text())
    selected = decision["selected"]
    if sha(DEFAULT_MODEL) != decision["baseline_sha256"]:
        raise ValueError("Original checkpoint changed since model selection")
    if sha(checkpoint) != selected["sha256"]:
        raise ValueError("Selected checkpoint changed")
    output = out / "sequences"
    if output.exists():
        raise FileExistsError("Sequence review already attempted; do not reuse it for tuning")
    output.mkdir()
    summaries = []
    sources = json.loads((out / "sources.json").read_text())
    for name, weights in (("baseline", DEFAULT_MODEL), ("candidate", checkpoint)):
        model = YOLO(str(weights))
        for source in sources:
            video = Path(source["video"])
            identity = json.loads((out / "label_project/items" / source["alias"] / "source.json").read_text())
            if sha(video) != identity["video_sha256"]:
                raise ValueError("Source video changed")
            destination = output / name / source["alias"]
            started = time.monotonic()
            audit_video(video, model, destination, 1280, batch, None, 0, device(requested_device))
            frames = read_csv(destination / "frames.csv")
            intervals = read_csv(destination / "intervals.csv")
            summaries.append(dict(model=name, model_sha256=sha(weights), source=source["alias"],
                condition=source["condition"], frames=len(frames),
                untracked=sum(r["trackable"] == "0" for r in frames), gaps=len(intervals),
                longest_gap_sec=max((float(r["duration_sec"]) for r in intervals), default=0),
                missing_duration_sec=sum(float(r["duration_sec"]) for r in intervals),
                runtime_sec=time.monotonic()-started))
        del model
    write_json(output / "coverage.json", dict(summaries=summaries, accuracy_validated=False,
        note="Review recovered/new misses and apparently successful frames against source videos; hidden/absent intervals are not visible-rat failures."))
    print(f"Coverage written to {output}. Manual sequence/accuracy review is required before adoption.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "build", "evaluate", "train", "select", "test", "sequences"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sources", type=Path, help="JSON recording list; see generated sources.json")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=("val", "regression"), default="val")
    parser.add_argument("--name", help="Evaluation directory name (default: baseline_<split>)")
    parser.add_argument("--device")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1:
        parser.error("Batch and epochs must be positive")
    out = args.output.resolve()
    if args.action == "prepare": prepare(out, args.sources)
    elif args.action == "build": build(out)
    elif args.action == "evaluate": evaluate(out, args.model, args.split, args.name or f"baseline_{args.split}", args.device, args.batch)
    elif args.action == "train": train(out, args.device, args.batch, args.epochs)
    elif args.action == "select": select(out, args.device, args.batch)
    elif args.action == "test": test(out, args.device, args.batch)
    else: sequences(out, args.device, args.batch)


if __name__ == "__main__":
    main()
