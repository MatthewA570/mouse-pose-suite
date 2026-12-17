# Mouse Pose Suite security changelog

December 16, 2026 — Unreleased changes since `ca423c2`

## Security fixes

| Area | Problem | Change |
| --- | --- | --- |
| Annotation imports | Project records could point to files outside the frames folder. | Label Editor, Quality Check, Dataset Merge and EPM preparation now validate frame filenames and reject linked paths that redirect file access. |
| Zone CSV preview | A single large frame index could cause excessive memory allocation. | The preview rejects frame ranges that require more than one million extra slots beyond the accepted row count. Smaller offsets remain supported for older clips. |
| Spreadsheet exports | Spreadsheet software could interpret zone names, filenames and error messages as formulas. | Tracker, Zone CSV and arena exports now prefix potentially active text with an apostrophe while preserving signed numeric values. |
| File writes | Predictable temporary files and linked destinations could redirect writes. Interrupted writes could leave incomplete manifests. | Arena summaries, annotations, split lists, labels and dataset YAML now use unique temporary files and atomic replacement. Merge and export also check image destinations for links. |
| Model loading | Opening a checkpoint could trigger unrestricted Python object loading or package installation. | The shared loader requires local files, enforces restricted PyTorch loading and disables automatic package installation. It verifies the release hash at `MouseTrackerV1/best.pt`. Custom models receive no automatic publisher verification. |

## Dependencies and test environment

The runtime requirements now include PyYAML and set minimum versions of Torch 2.6 and Ultralytics 8.4.123. An unrelated Dash plugin prevented pytest from collecting tests in the audit environment. The test run disabled external plugin autoload without changing shared packages.

## Data integrity fixes

- **Label Editor** now stops when annotations fail to load, preventing a later save from replacing unreadable records with an empty list.
- **Dataset Merge** now scales bounding boxes alongside keypoints when resizing images. It also stops if OpenCV fails to write a resized frame.
- **Quality Check** now checks both image and label filenames before exporting. Images such as `frame.jpg` and `frame.png` receive distinct label files.

## Verification

- All 86 tests passed, including 12 new regression cases.
- The released model matched its SHA-256 fingerprint and completed CPU inference with Ultralytics 8.4.123 and 8.4.152.
- Ruff syntax and undefined-name checks passed. The security scan reported 69 warnings outside tests, down from 71 on the base revision.
- The iteration did not include a dependency vulnerability database scan, GPU training or a full desktop workflow test.
