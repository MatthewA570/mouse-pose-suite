# Source preparation checks — November 13, 2026

- All 54 existing application tests passed in both the original workspace and the clean source copy, using Python 3.10 and the recorded [development environment](tested-environment.txt).
- The clean-copy application window started and closed using Qt's offscreen platform.
- The copied checkpoint loaded with one mouse class and nine keypoints, and completed a 1280-input CPU prediction on a synthetic frame. This is a runtime smoke check, not an accuracy evaluation.
- All local Markdown links in the clean source copy resolved. Copied evaluation files matched their recorded SHA-256 hashes, and the 15-video totals matched the per-video CSV.
- Python source/test behavior was preserved; only existing trailing whitespace in `cheatsheet.py` and an extra final blank line in `run_tracker.py` were cleaned. The two research MARS YAML files had their obsolete absolute dataset paths removed. Local arena calibrations, caches, and IDE files were excluded. CSV evidence retains its original line endings and hashes through the repository attributes.

Pytest's automatic third-party plugin loading was disabled because an unrelated installed Dash plugin fails against the development environment's Werkzeug version. The application's tests passed without that plugin. Matplotlib emitted twelve existing Pyparsing deprecation warnings.

A fresh dependency installation, visible end-to-end GUI/video export trial, standalone installer, and other operating systems were not checked. No independent scientific validation or new model benchmark was run. No GitHub repository or release was published.
