# Open-field arena analysis

In **Batch Predict**, choose a video folder and open **Set Up / Load Arena**. Select a
representative video, click **Detect Arena**, and inspect the four corners of
the walkable floor. Drag corners to correct reflections or wall edges. If
detection fails, click **Place Corners**, then click top-left, top-right,
bottom-right, bottom-left. Width runs from corner 1 to 2; height runs from 2 to 3.

Enter the lab's actual arena width, height, and periphery width in centimeters.
These values intentionally start at zero: no experimental zone definition is
assumed. Review the center/periphery overlay, **Save** the calibration JSON and
PNG preview, and **Confirm**. Enable **Arena Analysis**, select the mouse model
and output folder, then **Start**. Model keypoints must use the suite's 7- or
9-point mouse schema. Arena setup itself requires no model.

Other recordings must match the saved floor layout (90% polygon overlap and
corners within 2% of the image diagonal). Proportional resolution changes are
supported. A manually confirmed reference is bound to its path, size, and
modification time so it can be processed even if automatic detection fails.
Moved files require review again. Nonmatching videos appear in
`arena_batch_summary.csv` as **Needs arena review**; matching videos continue.
Use **Review flagged videos**, correct the selected video's calibration, save
it, and click **Start** to rerun that single video. Other summary rows remain.

Outputs include per-frame calibrated positions and speeds in the existing CSV,
`*_ARENA_SUMMARY.csv`, `*_ARENA.json`, `*_ARENA_PREVIEW.png`, and the combined
`arena_batch_summary.csv`. Physical positions and zones use a perspective
transform of the floor. Inference and exported video remain in camera pixels.
No video crop or image warp is applied to the mouse model.

Occupancy uses the smoothed body center. Center includes its boundary; all
other valid floor positions are periphery. Missing detections are timed
separately, excluded from zone percentages, and break the trajectory for
distance/transition measurement. Speed is averaged over consecutive valid
frame intervals. Times use the video's reported FPS, consistent with existing
Tracker exports. Above-floor body position under an angled camera remains an
approximation. Calibration does not validate model accuracy or rearing.

**Tracker → Arena Setup** provides the same editor and applies the generated
zones in full-frame coordinates. Physical summaries are produced by Batch
Predict. Save the layout in Arena Setup to reuse it there. Zone CSV can reopen
the embedded zone layout; editing zones marks corresponding arena summaries
invalid and requires rerunning analysis.

Tests from the repository root (the existing environment has an unrelated
Dash/Werkzeug pytest-plugin incompatibility, so disable plugin autoload):

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=MouseTrackerV2 QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest MouseTrackerV2/tests/test_arena.py -q
```
