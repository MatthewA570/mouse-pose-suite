# Quality Check

Inspect annotation outliers and export YOLO pose labels.

## Sub-features

Open Project, Run Outlier Check, Choose Output, Export YOLO-Pose.

## How to get to it (user POV)

Use the Quality Check tab or Send to Quality Check in Label Editor.

## Driving it with control.py

Preconditions: Use a disposable labeled project and fresh export directory.

Run the tabs check and inspect quality_check.png for Run Outlier Check and Export YOLO-Pose. From MouseTrackerV1 run `python -m pytest tests/test_quality_check_export_box.py`. For live export, choose an output, export and compare the saved box and nine landmarks with the selected annotation.

## Gotchas

The review box excludes tail points. The tab check does not cover handoff or export.
