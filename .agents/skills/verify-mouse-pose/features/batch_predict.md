# Batch Predict

Process recordings with one model and optional arena measurements.

## Sub-features

Choose inputs, configure arena, run prediction, inspect results.

## How to get to it (user POV)

Select Batch Predict in the top bar. Choose Set Up / Load Arena for calibration.

## Driving it with control.py

Preconditions: Calibration runs without weights. Full prediction requires trusted local weights. The command generates a six-frame marker clip and fresh input and output folders.

Run `python .agents/skills/verify-mouse-pose/scripts/control.py batch`. Inspect arena.png and approved.png. The loaded floor measures 64 by 48 cm with an 8 cm border.

Add `--model MouseTrackerV1/best.pt` to run prediction. Inspect completed.png and batch-handoff.png. The command compares frame indices, elapsed time, zone totals and distance in batch-output/markers_CSV.csv with arena_batch_summary.csv.

## Gotchas

The real model may detect the white marker. Reconciliation checks consistency, not tracking accuracy. Manual corner placement, automatic detection and other recordings need separate checks.
