# Mouse Pose Suite engineering

Use the [review skill](.agents/skills/review-mouse-pose/SKILL.md) before review or commit. Run `python scripts/quality.py` for uncommitted changes or pass `--base` with the intended revision for the full branch. Review new comments in context.

For desktop changes, use the repository's [verify-mouse-pose skill](.agents/skills/verify-mouse-pose/SKILL.md). Start with the affected user workflow and identify an observable result before editing. Run the matching journey and regression tests after the change. Keep the [feature map](.agents/skills/verify-mouse-pose/features/README.md) in sync with changed controls.

Report which detector and input you used. Distinguish synthetic checks, real model integration and accuracy against labeled data. Keep recordings, checkpoints and generated evidence out of Git.

From the repo root with the app and development requirements available, run `QT_QPA_PLATFORM=offscreen python -m pytest -q` on macOS or Linux.
