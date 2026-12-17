# Mouse Pose Suite feature map

Run the [desktop checks](../../README.md#verify-the-desktop-app) from the repository root. The tabs check is `python scripts/verification/control.py tabs`. It opens each tool through its top button, checks the loaded view, and records its controls and screenshot. The map follows the six top tabs.

- [Tracker](tracker.md) Analyze a clip, export a matched pair and reopen it in the zone editor.
- [Edit Analysis Zones](zone_csv.md) Review tracking positions and export spatial occupancy without rerunning inference.
- [Batch Predict](batch_predict.md) Process recordings with one model and optional arena measurements.
- [Label Editor](label_editor.md) Correct pose annotations in a project.
- [Quality Check](quality_check.md) Inspect annotation outliers and export YOLO pose labels.
- [Dataset Merge](dataset_merge.md) Combine project items into a flat dataset.

Tracker, Batch Predict and their handoffs to Edit Analysis Zones have scripted journeys. Other tabs have launch checks and separate recipes. Report which entry points ran and what prevented any remaining checks. For headless pytest runs set `QT_QPA_PLATFORM=offscreen` in the test process.
