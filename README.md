# Mouse Tracker / Mouse Pose Suite

A local Python desktop application for mouse pose tracking, batch video prediction, arena calibration, analysis zones, and annotation editing. See the [application guide](MouseTrackerV1/README.md) for controls and limitations, and the [model record](docs/model/README.md) for checkpoint identity and evaluation evidence.

## Run from source

Use Python 3.10 to reproduce the environment checked during repository preparation:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r MouseTrackerV1/mouse_pose_suite/requirements.txt
python MouseTrackerV1/run_tracker.py
```

On Windows, activate with `.venv\Scripts\activate`. Installation and GUI behavior still need checking on each release platform. [Tested package versions](docs/tested-environment.txt) record the existing development environment; the dependency list is currently unpinned.

Download `best.pt` from the project's release assets once published and place it in `MouseTrackerV1/`. Select it with **Load Model** in Tracker or the Batch Predict model picker. A verified local copy is already present in this prepared workspace but is ignored by Git. Use 1280 model input for OFT/EPM.

## Development checks

Install `pytest`, then run from this directory:

```sh
QT_QPA_PLATFORM=offscreen PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=MouseTrackerV1 python -m pytest MouseTrackerV1/tests -q
```

The environment variables above use POSIX shell syntax. The tests create their own small fixtures; research datasets and cloud exports are not needed. Disabling automatic plugin loading avoids unrelated pytest plugins installed in the development environment.

## Repository and release scope

This folder contains the current source and tests with fresh Git history. Videos, datasets, local arena calibrations, cloud exports, previous Git history, and research runs remain outside it. The `evaluate_*`, `compare_video_models.py`, fine-tuning scripts, and `MARS` YAML files are research utilities; supply their datasets and model paths explicitly. The example MARS configuration has seven keypoints and must be reviewed before training a model for the nine-point Tracker.

Before publishing, choose a project license, verify dependency/model distribution terms, test installation on the intended platforms, and upload the matching `best.pt` release asset. This preparation does not create an installer, publish a GitHub repository, or validate scientific behavioral measurements.
