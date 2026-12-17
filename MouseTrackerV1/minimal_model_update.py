"""Reproducible one-epoch staged-label update; Sakinah is evaluation-only."""
from pathlib import Path
import hashlib
import json
import random
import shutil
import subprocess

import numpy as np
import torch
import yaml
from mouse_pose_suite.common.torch_compat import load_model as YOLO
import ultralytics
from evaluate_open_field import (ROOT, DEFAULT_MODEL, DEFAULT_DATA, scan_samples,
    evaluate_sample, prediction_from_result, summarize, write_csv, parse_label)

OUT = ROOT / 'runs/minimal_update_20260924'
SEED = 24


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    staged = subprocess.check_output(['git', 'diff', '--cached', '--name-only',
        '--diff-filter=AM', '--', 'data/yolo_dataset/MARS/labels',
        'data/yolo_dataset/YUJHEN/labels'], cwd=ROOT, text=True).splitlines()
    rng = random.Random(SEED)
    manifest = []
    selected = {}
    for split, count in [('train', 128), ('val', 32)]:
        selected[split] = []
        for dataset in ['MARS', 'YUJHEN']:
            labels = sorted(ROOT / p for p in staged if f'/{dataset}/labels/{split}/' in p)
            assert len(labels) >= count, (dataset, split, len(labels))
            for label in sorted(rng.sample(labels, count)):
                # Read the index version: "staged" must not silently mean later working edits.
                indexed = subprocess.check_output(['git', 'show', ':' + str(label.relative_to(ROOT))], cwd=ROOT)
                assert indexed == label.read_bytes(), f'Staged/working mismatch: {label}'
                annotations, errors = parse_label(label)
                assert annotations and not errors, (label, errors)
                for ann in annotations:
                    assert ann.keypoints.shape == (9, 3)
                    assert np.isfinite(ann.keypoints).all()
                    assert ((ann.keypoints[:, :2] >= 0) & (ann.keypoints[:, :2] <= 1)).all()
                    assert np.isin(ann.keypoints[:, 2], [0, 1, 2]).all()
                image = DEFAULT_DATA / dataset / 'images' / split / (label.stem + '.jpg')
                assert image.is_file(), image
                # Local copies of labels keep Ultralytics caches out of the original dataset.
                image_dest = OUT / 'dataset/images' / split / image.name
                label_dest = OUT / 'dataset/labels' / split / label.name
                image_dest.parent.mkdir(parents=True, exist_ok=True)
                label_dest.parent.mkdir(parents=True, exist_ok=True)
                if not image_dest.exists():
                    image_dest.symlink_to(image)
                shutil.copyfile(label, label_dest)
                selected[split].append(sha(image))
                manifest.append(dict(dataset=dataset, split=split, image=str(image),
                    label=str(label), image_sha256=sha(image), label_sha256=sha(label)))
    samples, _ = scan_samples(DEFAULT_DATA)
    heldout = [s for s in samples if s.dataset == 'SAKINAH']
    assert len(heldout) == 593
    heldout_hashes = {sha(s.image) for s in heldout}
    assert not set(selected['train']) & set(selected['val']), 'Train/validation duplicate images'
    assert not (set(selected['train']) | set(selected['val'])) & heldout_hashes, 'Held-out leakage'
    write_csv(OUT / 'training_manifest.csv', manifest)
    write_csv(OUT / 'heldout_manifest.csv', [dict(image=str(s.image), label=str(s.label),
        image_sha256=sha(s.image), label_sha256=sha(s.label)) for s in heldout])
    (OUT / 'data.yaml').write_text(yaml.safe_dump(dict(path=str(OUT / 'dataset'),
        train='images/train', val='images/val', names={0: 'mouse'}, kpt_shape=[9, 3])))
    return heldout


def evaluate(checkpoint, samples, name):
    model = YOLO(str(checkpoint))
    rows = []
    for start in range(0, len(samples), 4):
        batch = samples[start:start + 4]
        results = model.predict([str(s.image) for s in batch], imgsz=640,
            conf=.01, iou=.7, batch=len(batch), device='mps', verbose=False)
        for sample, result in zip(batch, results):
            height, width = result.orig_shape
            row, _ = evaluate_sample(sample, prediction_from_result(result), width, height)
            rows.append(row)
        if start % 100 == 0:
            print(f'{name}: {len(rows)}/{len(samples)}', flush=True)
    assert len(rows) == len(samples)
    write_csv(OUT / f'{name}_frames.csv', rows)
    write_csv(OUT / f'{name}_summary.csv', summarize(rows))
    del model
    torch.mps.empty_cache()
    return rows


def metrics(rows):
    good = [r for r in rows if r['status'] == 'ok']
    errors = [r[f'tracker_kp{k}_error_px'] for r in good for k in range(7)
              if r[f'tracker_kp{k}_error_px'] is not None]
    return dict(images=len(rows), valid_pose_frames=len(good),
        missing_detections=sum(r['status'] == 'missing_detection' for r in rows),
        wrong_boxes=sum(r['status'] == 'wrong_box' for r in rows),
        selection_errors=sum(r['status'] == 'selection_error' for r in rows),
        missing_centers=sum(r['status'] == 'missing_center' for r in rows),
        mean_keypoint_error_px=float(np.mean(errors)), median_keypoint_error_px=float(np.median(errors)),
        p95_keypoint_error_px=float(np.percentile(errors, 95)),
        median_center_error_px=float(np.median([r['tracker_center_error_px'] for r in good])),
        p95_center_error_px=float(np.percentile([r['tracker_center_error_px'] for r in good], 95)))


def main():
    assert torch.backends.mps.is_available(), 'Run with access to Apple GPU'
    torch.set_num_threads(4)
    samples = prepare()
    before = evaluate(DEFAULT_MODEL, samples, 'before')
    model = YOLO(str(DEFAULT_MODEL))
    model.train(data=str(OUT / 'data.yaml'), epochs=1, imgsz=640, batch=4,
        device='mps', workers=0, freeze=23, optimizer='SGD', lr0=.0001,
        lrf=1., momentum=.9, weight_decay=.0005, warmup_epochs=0., nbs=4,
        mosaic=0., mixup=0., fliplr=0., flipud=0., degrees=0., translate=0.,
        scale=0., hsv_h=0., hsv_s=0., hsv_v=0., close_mosaic=0,
        seed=SEED, deterministic=True, amp=False, plots=False, save=True,
        project=str(OUT), name='train', exist_ok=False)
    candidate = Path(model.trainer.best)
    assert candidate.is_file()
    del model
    torch.mps.empty_cache()
    after = evaluate(candidate, samples, 'after')
    b, a = metrics(before), metrics(after)
    paired = [(x, y) for x, y in zip(before, after) if x['status'] == y['status'] == 'ok']
    assert all(x['image'] == y['image'] for x, y in zip(before, after))
    pb, pa = metrics([x for x, _ in paired]), metrics([y for _, y in paired])
    new_failures = [y['image'] for x, y in zip(before, after) if x['status'] == 'ok' and y['status'] != 'ok']
    improved = pa['mean_keypoint_error_px'] < pb['mean_keypoint_error_px']
    promote = improved and not new_failures and a['valid_pose_frames'] >= b['valid_pose_frames']
    winner = candidate if promote else DEFAULT_MODEL
    shutil.copy2(winner, OUT / 'best.pt')
    report = dict(environment=dict(torch=torch.__version__, ultralytics=ultralytics.__version__, device='mps'),
        before=b, after=a, paired_before=pb, paired_after=pa,
        pose_improved=improved, new_failure_frames=new_failures, updated_model_selected=promote,
        selected_source=str(winner), selected_sha256=sha(OUT / 'best.pt'),
        baseline_sha256=sha(DEFAULT_MODEL), candidate_sha256=sha(candidate),
        training=dict(seed=SEED, epochs=1, train_per_dataset=128, val_per_dataset=32,
            imgsz=640, frozen_layers=23, learning_rate=.0001),
        evaluation=dict(imgsz=640, detection_confidence=.25, match_iou=.5,
            keypoint_indices=list(range(7)), heldout_frames=len(samples)))
    (OUT / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# Minimal model update', '',
        'One epoch; 128 staged training frames and 32 validation frames each from MARS and YUJHEN; seed 24. '
        'Only the final head was unfrozen. SGD learning rate 0.0001; batch 4; no augmentation.', '',
        'Evaluation: all 593 Sakinah frames (both repository splits, designated held out by the existing audit), '
        'imgsz 640, detection confidence 0.25, box IoU ≥ 0.5. '
        'Pose error is Euclidean distance in original-image pixels over labeled keypoints 0–6 on correctly tracked frames.', '',
        '| Metric | Before | After |', '|---|---:|---:|']
    for key, value in b.items():
        lines.append(f'| {key} | {value:.2f} | {a[key]:.2f} |' if isinstance(value, float)
                     else f'| {key} | {value} | {a[key]} |')
    lines += ['', f'Pose error improved: **{improved}**. New detection/tracking failures: **{len(new_failures)}**. '
        f'Selected checkpoint: **{"updated" if promote else "original"}**, saved as `best.pt`.', '',
        'The candidate remains at `train/weights/best.pt`. Full per-frame results, source hashes, and sampled '
        'training/validation manifests accompany this report. No sampled training/validation image exactly duplicates '
        'a Sakinah image. Original checkpoint training provenance is limited to its recorded YUandMUJAN data path; '
        'historical leakage cannot be ruled out. Selection uses this held-out comparison, so this is not an untouched '
        'test estimate for future model selection. MPS reported a nondeterministic gradient operation despite the fixed seed. Results apply to this small update and 640-pixel inference only.']
    (OUT / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
