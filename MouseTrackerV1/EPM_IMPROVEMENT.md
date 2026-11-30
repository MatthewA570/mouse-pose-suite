# EPM improvement experiment

The original model stays active. This workflow prepares 400 clean frames and requires real review before training. Run commands from the repository root with the existing `.venv`.

## Label the prepared project

```sh
.venv/bin/python MouseTrackerV1/epm_improvement.py prepare
.venv/bin/python MouseTrackerV1/run_tracker.py
```

In **Label Editor → Open Project**, choose `runs/epm_improvement/label_project`.

The project contains 240 training frames (Rat 1 EPM D33/D63 and OFT D33/D63), 60 validation frames (40 Rat 1 EPM D84, 20 OFT video 6), and 100 test frames (80 Rat 7 EPM D84, 20 Rat 7 EPM D77). Video 6 includes empty-arena examples for independent false-positive validation. The rat identity in video 6 is unknown; its complete recording remains in validation. Source/audit hashes, timestamps, frame numbers, and recording assignments are retained. Re-running preparation preserves existing labels and rejects changed sources.

For each frame:

1. Set **Rat visibility in frame**: `visible`, `partial`, `hidden`, `absent`, or `uncertain`. Inspect the source video when the still is ambiguous. Fully hidden/uncertain frames are excluded, not treated as negatives.
2. Use **Place Mouse Wizard** (`M`) to place the seven body landmarks. Space skips unknown landmarks. Leave middle-tail and tail-end unknown; the nine-slot format preserves model compatibility.
3. Set each placed point to **Visible** or **Occluded, locatable**. Unknown clears its coordinates. Never guess hidden anatomy. Moving an occluded point preserves its visibility; a newly placed point defaults to visible.
4. Click **Draw Body Box**, then two opposite corners enclosing the reliably identifiable body, excluding extended tail. Redraw to replace it; Escape cancels. A sparse set of visible points must not determine the box.
5. For `absent`, remove animal objects with **Delete Mouse**. Only a confirmed absent frame can have an empty training label.
6. Check **Annotations reviewed**, then **Save All**. Editing resets review. Boxes and visibility participate in undo, copying, and saving. Quality Check also persists review marks in annotation JSON.

Do not edit recording splits. Quality Check honors explicit splits; its default seven-point setting is unsuitable here. Use the experiment builder below to obtain the required nine-point export, replay data, and regression benchmark. Ordinary legacy projects still support random splitting and point-derived boxes.

## Build, baseline, and train

```sh
.venv/bin/python MouseTrackerV1/epm_improvement.py build
.venv/bin/python MouseTrackerV1/epm_improvement.py evaluate --split val
.venv/bin/python MouseTrackerV1/epm_improvement.py evaluate --split regression
.venv/bin/python MouseTrackerV1/epm_improvement.py train
.venv/bin/python MouseTrackerV1/epm_improvement.py select
```

Build refuses unreviewed frames, missing sources, invalid labels, or cross-split image/recording hashes. All splits need reviewed positive examples, and both Rat 7 recordings must be represented. It adds an equal number of ordinary MUJAN training examples to the included new training frames, deduplicates replay, and excludes all SAKINAH from training. SAKINAH is a historical regression set, not proof of unseen-animal accuracy. Anonymous historical training images cannot establish original animal identity or historical exposure.

The training defaults are 1280 input, batch 2, AdamW at 0.00001, no frozen layers, 30 epochs maximum, patience 7, seed 24, and no color/geometric/mosaic/mixup augmentation. Run outputs never replace the original weights. `args.yaml`, training environment, source identities, and dataset manifest record the experiment. MPS can be nondeterministic despite the seed.

Training selects MPS, then CUDA, and refuses an automatic CPU fallback. On the lab machine, copy `MouseTrackerV1`, the original checkpoint, and the prepared experiment folder; the built dataset is self-contained and its YAML resolves paths beside itself. Use `--output PATH --device 0` on commands there. Use `--batch 1` if memory is insufficient; retain 1280 input. Explicit `--device cpu --epochs 1 --batch 1` is supported for a smoke test, but a smoke run must have its own output folder and reviewed dataset.

Selection compares best/last checkpoints on validation only. It requires at least 50% fewer EPM failures, no additional ordinary/regression failures or background detections, and no more than 10% worse median/p95 center/keypoint errors. Accuracy gates apply both to all valid predictions and matching frames valid before and after. Validation must contain reviewed backgrounds. A result with no measurable pose/center errors cannot silently pass.

## Held-out test and sequence review

```sh
.venv/bin/python MouseTrackerV1/epm_improvement.py test
.venv/bin/python MouseTrackerV1/epm_improvement.py sequences
```

Test requires a validation-approved checkpoint and records a single test attempt. Do not adjust labels, thresholds, training settings, or candidate selection using Rat 7 results. A failed/interrupted attempt remains recorded; investigate it before any recovery, rather than opening another tuning loop on the same test set.

Before/after inference uses 1280, diagnostic confidence 0.05, operational detection confidence 0.25, keypoint confidence 0.20, and IoU 0.70. Evaluation reports source/condition/visibility groups, incorrect boxes/selections, paired accuracy, backgrounds, runtime, environment, and CUDA peak memory. CPU/MPS peak accelerator memory is reported as unavailable.

The sequence command processes the eight complete recordings for baseline and candidate and writes per-frame CSVs, missed intervals, missing duration, gap count, and longest gap. These are automatic coverage measures, not validated accuracy. Review recovered frames, new misses, every substantial gap, and random apparently successful segments against the videos. Separate absent and fully hidden intervals from genuine visible-rat misses. Verify center/heading and maze occupancy before adopting the candidate; no command promotes weights automatically.

If a gate fails, retain the original and collect a new diverse training/validation set. Use an independent test set for the next experiment. Prioritize additional labels over architecture changes or filling long occlusions with invented positions.

## Checks

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 QT_QPA_PLATFORM=offscreen PYTHONPATH=MouseTrackerV1 \
  .venv/bin/python -m pytest MouseTrackerV1/tests -q
```

Plugin autoload is disabled because the existing environment has an unrelated Dash/Werkzeug pytest plugin incompatibility. No dependency changes are required.
