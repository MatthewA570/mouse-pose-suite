---
name: verify-mouse-pose
description: Drive Mouse Pose Suite's PyQt5 desktop app offscreen to check tool startup, Tracker analysis, Batch Predict, calibration, CSV and video exports, the zone editor handoff and occupancy. Use for reproductions and regression checks in this repository.
---

# Verify Mouse Pose Suite

## Launch

Run from the checkout root with the [app requirements](../../../MouseTrackerV1/mouse_pose_suite/requirements.txt) available. Use the project's Python 3.10 environment when available. Each command creates its own offscreen application, shows the production MainWindow and closes it on exit. It does not attach to a running session.

## Doctor

```sh
python .agents/skills/verify-mouse-pose/scripts/control.py doctor
```

Require exit 0, `"ok": true`, the intended checkout in `source`, and Mouse Pose Suite in `ready`. Doctor checks the Tracker view and controls without loading a model or writing evidence. If imports fail, check the selected interpreter. A successful doctor does not exercise video codecs or inference.

## Drive

Read the matching [feature map entry](features/README.md). Choose the smallest applicable command.

```sh
python .agents/skills/verify-mouse-pose/scripts/control.py tabs
python .agents/skills/verify-mouse-pose/scripts/control.py tracker
python .agents/skills/verify-mouse-pose/scripts/control.py batch
python .agents/skills/verify-mouse-pose/scripts/control.py all
```

- `tabs` clicks every tool, records visible button labels and saves screenshots.
- `tracker` clicks Load Model, Open Video, Start Analysis, play, Start Export and Edit Analysis Zones. It exports a heat map in the deterministic run. The driver supplies file choices and records message boxes. It bypasses native dialog interaction.
- `batch` loads and confirms a known calibration on a generated clip. Add `--model MouseTrackerV1/best.pt` for a trusted local model run through the Batch Predict worker, CSV reconciliation and zone editor handoff.
- `all` runs tabs, batch calibration and Tracker. Any model or video options here apply only to Tracker. Run the separate pytest suite for broader regression coverage.

By default a marker detector replaces YOLO at the model loader. The [fixture](scripts/trajectory.py) draws a known trajectory, reads back the exported files, and checks the nine landmarks, timing, speed, missing data and dwell cells. It feeds CSV centers into the arena measurement code with a known calibration. This checks the math independently of the Batch Predict interface.

For a separate integration check use `tracker --model MouseTrackerV1/best.pt` with trusted local weights. Add `--video path/to/short-test-clip.mp4` to supply a recording. Without a clip the input is still synthetic. This mode exercises the actual loader and inference workers, checks the export structure and handoff, and skips known-coordinate and heat map checks. Even zero detections can pass. Assess accuracy only against independently labeled recordings.

## Evidence

Read stdout as JSON and diagnostics on stderr. Require exit 0 and `ok`. Open `report.json` under the reported evidence directory, normally `output/verification/<unique-run>/`. Inspect relevant screenshots and exported files. Cite the action, inputs, observed result and skipped paths. Verify changed interactions separately if the script does not reach them.

## Cleanup

The process closes its window and cleans temporary working and configuration files on exit. Each run creates a fresh evidence directory, including with `--output`. Evidence persists and can contain paths and copies of video data. Keep it local. Use short test clips. The default worker wait is 120 seconds per step, adjustable with `--timeout`.

## Helpers

Run `python .agents/skills/verify-mouse-pose/scripts/control.py --help` for options. When controls or journeys change, update the matching map entry and rerun the affected command. Use pstack's maintain-verification-skill for a broader review when available.
