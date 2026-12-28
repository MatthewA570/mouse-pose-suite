# Mouse Pose Suite

Mouse Pose Suite is a desktop app for analyzing video of a single mouse. It uses a YOLO pose model to estimate body landmarks and exports annotated video and per-frame tracking data. For open-field experiments, Batch Predict can use a calibrated arena to measure distance in centimeters and time spent in the center and periphery.

## Quick start

You'll need Python 3.12, a video of a single mouse, and a YOLO pose model that predicts the suite's seven or nine mouse landmarks. Download `best.pt` from the [v0.4.0 release](https://github.com/MatthewA570/mouse-pose-suite/releases/tag/v0.4.0) or bring your own compatible model. The [model record](docs/model/README.md) documents the released checkpoint and its evaluation.

### Install and launch

Clone the repository.

```sh
git clone https://github.com/MatthewA570/mouse-pose-suite.git
cd mouse-pose-suite
```

Create and activate a virtual environment on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows, use PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

From the repository root, install the dependencies and launch the app.

```sh
python -m pip install -r MouseTrackerV1/mouse_pose_suite/requirements.txt -c constraints.txt
python MouseTrackerV1/run_tracker.py
```

`constraints.txt` pins every package to the versions the automated checks run against. The pins cover macOS 14 or later on Apple silicon, Linux x86-64 and Windows x86-64.

**Before opening a third-party model, read [how to verify it and what the loader protects](docs/security-review.md).**

Use trusted local model files. The suite checks the [published SHA-256](docs/model/README.md) for `MouseTrackerV1/best.pt`. Save custom checkpoints elsewhere and verify them with their provider. Restricted PyTorch loading is enabled and Ultralytics package auto-installation is disabled. For `train.py`, place `yolo26x-pose.pt` in the working directory before starting training.

### Analyze your first video

1. In **Tracker**, click **Load Model** and select your weights. Click **Open Video** and select a recording.
2. Click **Start Analysis**, then press play. Check that the landmarks follow the mouse as it moves and turns.
3. Use **Set as In** and **Set as Out** to choose the export interval. Select **Export Annotated ROI Video** and **Export CSV**, then click **Start Export** and choose a new output folder. Keep **Export Raw ROI Video** selected if you want to open the matching clip in **Edit Analysis Zones** later.

## Tools

| Tool | What you can do |
| --- | --- |
| **Tracker** | Analyze a video and export annotated MP4 and per-frame pose CSV. Crop the region of interest or straighten the tabletop before inference. |
| **Batch Predict** | Process a folder of videos with one model. Check **Enable Arena Analysis** for calibrated distance and Center/Periphery occupancy. |
| **Edit Analysis Zones** | Pair a tracking CSV with its matching video, redraw zones, and export a trajectory PNG or occupancy heat map. Use the exported raw clip for cropped or trimmed recordings. |
| **Label Editor** | Correct keypoints in an existing frame annotation project. |
| **Quality Check** | Review annotation outliers and export frames and labels in YOLO pose format. |
| **Dataset Merge** | Combine the items in an annotation project into a flat image dataset with combined annotations and split lists. |

For open-field measurements, choose **Set Up / Load Arena** in **Batch Predict**. Mark the floor corners and enter the periphery width. The **Lab arena** preset uses the outer corners of the full black square and defaults to 91 × 91 cm. Use **Custom** for other dimensions. The [arena calibration guide](MouseTrackerV1/README.md#arena-analysis) covers setup and review.

In **Edit Analysis Zones**, **Export trajectory PNG…** plots the tracked path in video pixels, with gaps for missing detections. **Export occupancy heat map…** saves a PNG and a CSV with frame counts and time in seconds per cell. The heat map uses 5 cm cells for calibrated results and 32 px cells for other recordings.

## Verify the desktop app

With the app environment active, run these commands from the repository root.

```sh
python scripts/verification/control.py doctor
python scripts/verification/control.py all
```

The offscreen check opens all six tools, confirms a Batch Predict calibration, tracks a synthetic marker, verifies CSV and video exports, and checks the zone editor's heat map. It needs no model download. The JSON report points to screenshots and outputs under `output/verification/`. The [feature map](docs/verification/README.md) describes coverage for each tool.

To test the model loader and inference workers, use a trusted checkpoint and a short recording.

```sh
python scripts/verification/control.py tracker --model path/to/model.pt --video path/to/clip.mp4
```

This check can pass with zero detections. Use independently labeled recordings to measure accuracy.

For development, install the quality tools in the same environment and run the checks against the intended base.

```sh
python -m pip install -r requirements-dev.txt -c constraints.txt
python scripts/quality.py --base origin/main
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

After changing either requirements file, regenerate the pins with the `uv pip compile` command recorded at the top of `constraints.txt`.

## Documentation and support

- [Application guide](MouseTrackerV1/README.md) for controls, workflows, file formats, and development.
- [Troubleshooting](MouseTrackerV1/README.md#troubleshooting) for installation, model, video, and export problems.
- [Tested environment](docs/tested-environment.txt) for the Python and library versions the test suite last passed with.
- [GitHub Issues](https://github.com/MatthewA570/mouse-pose-suite/issues) for bug reports and feature requests.

## License

Mouse Pose Suite is released under the [MIT License](LICENSE).
