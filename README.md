# Mouse Pose Suite

Mouse Pose Suite is a desktop app for studying how a mouse moves through an arena. It estimates body landmarks from video and exports an annotated recording and a CSV of the mouse’s position over time. For open-field experiments, you can calibrate the arena floor to measure distance in centimeters and time spent in the center and periphery.

## Getting started

To analyze a recording, you’ll need a video of a single mouse and YOLO pose weights with the nine mouse landmarks Tracker expects. Supply your own compatible model for now. The [model record](docs/model/README.md) describes the project checkpoint and its evaluation.

Clone the repository and open its directory:

```sh
git clone https://github.com/MatthewA570/mouse-pose-suite.git
cd mouse-pose-suite
```

Create a Python 3.10 environment. On macOS or Linux:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
```

On Windows with PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and launch the app:

```sh
python -m pip install -r MouseTrackerV1/mouse_pose_suite/requirements.txt
python MouseTrackerV1/run_tracker.py
```

## Analyze your first video

1. In **Tracker**, choose **Load Model** and select your pose weights. Choose **Open Video** and select a recording.
2. Click **Start Analysis**, then press play. Check that the landmarks follow the mouse as it moves and turns.
3. Select a time interval, choose the annotated video and CSV outputs, and click **Start Export**. Choose a new output folder for the results.

## Other workflows

- **Analyze a folder of videos.** Use **Batch Predict** to process recordings with the same model. For open-field measurements, enable Arena Analysis, mark the four outer corners of the full black square, and enter the periphery width. The **Lab arena** preset defaults to 91 × 91 cm. Choose **Custom** for other dimensions.
- **Export a trajectory.** In **Edit Analysis Zones**, open the tracking CSV and matching video (use the exported crop for cropped recordings). Choose **Export trajectory PNG…** for a full-recording path in video pixels. The circle marks the first detection, the cross marks the last, and gaps indicate missing tracking.
- **Export an occupancy heat map.** With the same video and CSV selected, choose **Export occupancy heat map…** and select a destination. The new recording folder contains a PNG and a CSV with frame counts and seconds for every cell. Calibrated arenas use 5 cm cells. Other recordings use 32-pixel cells over the matching video or crop. Coverage is the fraction of recording frames with a detected position inside the plotted area.
- **Revisit zone assignments.** Open a matching video and tracking CSV in **Edit Analysis Zones** to redraw boundaries and update which zone the mouse occupied in each frame.
- **Score an elevated zero maze.** In **Edit Analysis Zones**, open a tracking CSV and its matching overhead video or crop. Choose **EZM Setup…**, fit or detect the inner and outer edges of the walkway, and mark the four wall boundaries clockwise. Set whether the sector from marker 1 to marker 2 is open or closed, then confirm. **Save Configuration As…** writes Open, Closed, Outside, and Missing times to a separate summary and preserves the original tracking CSV. Use **Save Layout…** in EZM Setup to reuse the geometry and review its alignment on another recording.
- **Prepare training data.** Use **Label Editor** to correct body landmarks, then **Quality Check** to review outliers and export labeled frames in YOLO pose format.

The [application guide](MouseTrackerV1/README.md) covers calibration, file formats, keyboard controls, and troubleshooting. The [development environment](docs/tested-environment.txt) lists the package versions used with the project.
