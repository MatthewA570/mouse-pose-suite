# Tracker

Analyze a clip, export a matched pair and reopen it in the zone editor.

## Sub-features

Load Model, Open Video, Start Analysis, playback, raw and annotated ROI video, CSV export.

## How to get to it (user POV)

Tracker opens on launch. Use its top tab to return.

## Driving it with control.py

Preconditions: The generated six-frame clip needs no checkpoint. Use a trusted local model for the separate integration run.

Run `python .agents/skills/verify-mouse-pose/scripts/control.py tracker`. Compare loaded.png with analysis.png and playback.png. Check before-export.png for all three selections and export.png for completion. The report must show five detections, one missing frame and 13 cm after arena smoothing. Check handoff.png for the same clip and CSV.

## Gotchas

The harness disables Smooth Center Point to check raw coordinates. The arena calculation separately applies the suite's smoothing. Webcam, manual crops and trimmed ranges need separate checks. Run `python -m pytest tests/test_tracker_pose_csv.py` from MouseTrackerV1 for crop and trim coverage.
