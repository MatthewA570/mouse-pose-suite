# Edit Analysis Zones

Review tracking positions and export spatial occupancy without rerunning inference.

## Sub-features

Pair a CSV and raw video, inspect an overlay, export a heat map, or apply zones.

## How to get to it (user POV)

Use Edit Analysis Zones on the top bar, after a Tracker export, or from Batch Predict results.

## Driving it with control.py

Preconditions: Use the matching raw clip when the source was cropped or trimmed.

Run `python .agents/skills/verify-mouse-pose/scripts/control.py tracker`. The Tracker button opens the exported pair. Inspect handoff.png and markers_occupancy/markers_occupancy.png. The CSV must have 80 cells, five with 0.1 seconds each. For direct tab access run the tabs check. From MouseTrackerV1 run `python -m pytest tests/test_occupancy.py tests/test_zone_configurations.py`.

## Gotchas

The fixture uses 32 px cells. Calibrated results use 5 cm cells. Batch handoff, manual pairing and zone edits need separate UI checks. Apply Zones can modify the chosen CSV.
