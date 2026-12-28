# Mouse Tracker / Mouse Pose Suite

End-user and developer guide to the current implementation.

## Contents

[Updates to the existing program](#updates-to-the-existing-program) documents the 1280 model input, ROI analysis, and arena matrix additions. The remaining sections describe the broader application.

1. [Overview and capabilities](#overview-and-capabilities)
2. [Quick start](#quick-start)
3. [Installation and setup](#installation-and-setup)
4. [Application controls](#application-controls)
5. [Tracker](#tracker)
6. [Zones and groups](#zones-and-groups)
7. [Batch Predict](#batch-predict)
8. [Edit Analysis Zones](#edit-analysis-zones-zone-csv)
9. [Label Editor](#label-editor)
10. [Quality Check](#quality-check)
11. [Dataset Merge](#dataset-merge)
12. [Arena Analysis](#arena-analysis)
13. [File formats and storage](#file-formats-and-storage)
14. [Tracking and model behavior](#tracking-and-model-behavior)
15. [Configuration reference](#configuration-reference)
16. [Developer guide](#developer-guide)
17. [Troubleshooting](#troubleshooting)
18. [Known limitations](#known-limitations)
19. [Source map](#source-map)

## Updates to the existing program

These changes extend the existing Mouse Tracker program in `MouseTrackerV1`.

### 1280 model input size

Tracker and Batch Predict now default to **1280 (OFT recommended)** under **Model Input Size**, with **640 (faster)** available as an alternative. The selected size is used for Tracker preview inference, annotated/CSV export, webcam recording inference, and Batch prediction.

For high-resolution source frames or crops, 1280 reduces the downscaling of small animals and keypoints compared with 640. It can require more processing time and memory; it does not guarantee better detections. This changes the model's inference input size, not its trained weights, source-video resolution, or exported-video dimensions. With an applied Tracker ROI, the cropped image is the input resized for inference.

### ROI analysis in Tracker

The region-of-interest (ROI) workflow lets analysis focus on a selected part of the video. Resize or move the preview rectangle, click **Apply ROI**, then start analysis. The crop is applied **before inference**, so the model analyzes the selected region rather than analyzing the full frame and hiding the outside area afterward. Tracker preview and exports use the cropped frame; exported video retains the crop's pixel dimensions.

Pose and center coordinates in Tracker CSV are relative to the manual ROI's upper-left corner. **Cancel ROI** or **Full-frame ROI** removes the manual ROI. Changing the ROI clears analysis zones, so define zones after applying the crop.

### Straighten the tabletop for prediction

- In **Tracker**, open a video and select **Auto-crop and straighten**. Tracker detects the table, applies 10% padding per side by default and shows a preview. Use **Adjust crop** to change the padding or correct a boundary. The corner editor also opens when automatic detection needs review. A manual ROI takes priority until you clear it.
- For a fixed camera, open **Adjust crop** on a representative video, check the outline, select **Remember this tabletop for this camera**, and confirm. Tracker and Batch Predict can then use the saved position and size to distinguish the table from other dark objects. The reference persists on this computer. To clear it, uncheck the option and confirm a crop.
- In **Batch Predict**, enable **Auto-crop and straighten for prediction**. Batch checks each video's tabletop independently. Use **Review flagged videos** to adjust ambiguous corners and rerun one video. If the arena moves during the recording, split the recording at the camera move and review each segment separately.

The crop corrects rotation and perspective before the model runs. The lab preset straightens the tabletop to a square. Predictions are mapped back before drawing overlays or writing coordinates, and the raw and annotated videos stay in their existing display space. Start at 1280 for visual review and compare against 640 on representative footage before relying on a speed gain.

### Real-distance arena matrix

A magenta matrix (grid) now maps a rectangular open-field floor inside the Tracker window. Its spacing represents real distances in centimeters, using the existing four-corner perspective calibration.

1. Open a video and click **Arena Setup** in the Source controls.
2. Use **Detect Arena** or **Place Corners**. In **Lab arena**, mark the full black square, including any area beyond the plexiglass. Start at the top left and go clockwise. Drag to correct the outline before confirming.
3. **Lab arena** defaults to 91 × 91 cm and locks both dimensions. Saved calibrations keep their recorded dimensions. Enter a positive **Periphery width (cm)** measured inward from those edges, smaller than half the shorter side. **Custom** allows other dimensions. Switching to Lab arena clears the markers so you can check the boundary on video.
4. Click **Confirm**. This resets the ROI to the full frame, applies Center/Periphery zones, and enables the grid. Apply a smaller ROI afterward if needed.
5. Adjust **Cell size (cm)**, which defaults to **5 cm**, or toggle **Show arena grid**. The preview legend displays spacing and arena dimensions.

The grid starts at the calibrated top-left corner, accounts for camera perspective, and stays aligned through playback, window resizing, and ROI changes. Edge cells may be smaller when the floor dimensions are not divisible by the selected spacing. Settings that would produce more than 1,000 lines hide the grid and request a larger cell size.

The matrix is a Tracker display overlay only: it is not drawn into exported videos and does not add centimeter measurements to Tracker CSV. Grid visibility is independent of zone visibility. Opening another video or switching to webcam clears its calibration; confirm the new video's floor in Arena Setup before displaying the grid again. **Save** and **Load** in Arena Setup reuse the existing calibration JSON; grid spacing and visibility remain session settings. Changed camera placement requires reviewing the corners again.

## Overview and capabilities

Mouse Pose Suite is a local Python desktop application for analyzing mouse pose in video, assigning positions to spatial zones, editing frame annotations, and preparing training datasets. The window title is **Mouse Pose Suite**; the direct launcher is `run_tracker.py`.

| Tool | Implemented purpose | Main inputs | Main outputs |
|---|---|---|---|
| Tracker | Video preview, ROI cropping, single-mouse pose analysis, zones and range export | Video; compatible YOLO pose weights | Raw/annotated MP4, per-frame pose CSV, zone preview PNG |
| Batch Predict | Automatic whole-video prediction across one or more accelerators | Video folder or individual video; model file | Optional predictions JSON, CSV, annotated MP4, raw video; calibrated arena results |
| Edit Analysis Zones | Add/edit zone assignments without rerunning the model | Matching video and center-coordinate CSV | Updated CSV with embedded layout; preview PNG |
| Label Editor | Correct image-based mouse keypoints | Project containing frames and annotations | Updated `annotations.json` |
| Quality Check | Review/edit annotations, flag geometric outliers, export YOLO pose data | Same annotation project | Saved annotations; YOLO image/label splits and `data.yaml` |
| Dataset Merge | Flatten project items, optionally resize, and make split lists | Project with `items/` | `images/`, combined annotation JSON, split text files |

The software does not implement persistent multi-animal identity tracking. Prediction JSON can contain multiple detections, but tracking CSV and the Batch annotated video select one mouse per frame. Optional **Arena Analysis** in Batch Predict adds a four-corner floor calibration, centimeter-based motion and Center/Periphery occupancy summaries. Standard Tracker outputs remain pixel-based. There is no 3D reconstruction.

**Model compatibility:** Tracker, Batch Predict, Label Editor and Quality Check support the suite's seven- and nine-point schemas; the included training YAML specifies seven. Tracker and Batch Predict reject a pose model with any other keypoint count. With a seven-point model, the two tail keypoints (`kp7`, `kp8`) are not drawn and are empty in CSV output. A model file being loadable does not establish that its keypoints have the required mouse anatomy or order.

## Quick start

### Analyze one video

1. Install the requirements below and start the suite.
2. In **Tracker**, click **Load Model** and select a compatible mouse pose model. Use the button; entering a path in the text field alone does not load it.
3. Click **Open Video**. Resize the ROI rectangle with its handles if needed, then click **Apply ROI**. Do this before drawing zones, because changing the ROI clears existing zones.
4. Click **Start Analysis**, then **▶**. Inspect pose points, center, trajectory and heading.
5. Choose the desired interval using the timeline handles or **Set as In / Set as Out**.
6. Select the desired outputs and click **Start Export**. Choose a new output folder to avoid replacing earlier results.

### Analyze a folder and add zones afterward

1. Open **Batch Predict**, choose **Video folder**, then select source folder, output folder and model.
2. Leave CSV and raw video enabled if you plan to use Zone CSV. Select the other outputs you need and click **Start**.
3. Open **Edit Analysis Zones**. Select the exported raw ROI video and CSV, then click **Open Results**. You can do this in a later app session. For a batch folder, switch both inputs to folder mode and use **Scan / Pair by Name**.
4. Select a pair, draw zones, optionally group them, and click **Apply Zones → Current CSV**.
5. Repeat for each pair. Applying zones updates only the selected CSV.

### Correct labels and prepare training data

Open an existing `items/<item>/frames` + `annotations.json` project in **Label Editor**, edit and **Save All**, then **Send to Quality Check →**. Review and export YOLO-Pose there. Batch predictions do **not** automatically create this annotation project structure.

## Installation and setup

### Requirements

The checked-in `mouse_pose_suite/requirements.txt` declares the direct runtime packages. `constraints.txt` at the repository root pins them and everything they depend on.

| Package | Use in this source |
|---|---|
| `PyQt5` | Desktop widgets, painting, signals, worker threads, settings |
| `opencv-python` | Video/camera decoding, MP4 writing, image resizing and geometry |
| `numpy` | Coordinates, numerical arrays and CSV overlay storage |
| `ultralytics` | YOLO model loading, prediction and training |
| `torch` | Model runtime and accelerator discovery |
| `matplotlib` | Trajectory and occupancy heat map images in Edit Analysis Zones |
| `PyYAML` | Dataset YAML in the model evaluation scripts |
| `filelock`, `Pillow` | Not imported directly; minimum versions for packages the libraries above depend on |

`psutil` is an optional import in the Batch worker. If unavailable, the worker uses a fixed host-memory budget instead. `nvidia-smi` is optional and used to compare physical NVIDIA GPU count with PyTorch visibility. Neither is required by the requirements file.

The suite is installed and tested on Python 3.12. Python 3.10 cannot install the declared `filelock` version. The pins in `constraints.txt` cover macOS 14 or later on Apple silicon, Linux x86-64 and Windows x86-64; other platforms need their own package selection. Codecs and model backends must still be checked on the target machine. The suite imports PyQt5 directly; the legacy Tracker's PyQt6 fallback does not make the unified suite a PyQt6 application.

### Create an environment

From the directory containing `run_tracker.py`:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r mouse_pose_suite/requirements.txt -c ../constraints.txt
python run_tracker.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\activate`. Pull requests run the test suite from this installation on Linux; a scheduled check installs it on macOS and Windows and confirms packages, Qt startup, codecs and compute devices.

An equivalent launch from that same directory is:

```sh
python -m mouse_pose_suite
```



The project is launched from source: no package installer, console entry point, or application bundle is defined in the inspected program directory. Keep `multi_gpu_worker.py` beside the launcher; Batch Predict imports it by its top-level module name.

### Models, data and hardware

Use **`best.pt`** in this directory for general OFT/EPM analysis. It is the retained October 22 checkpoint, with one mouse class and nine keypoints. Select it through **Load Model** in Tracker or the model picker in Batch Predict; use 1280 input.

SHA-256: `fa5843c4f91d083282b29e118fbeec92d44ee39eeebde9b9b40aa5b6af3737c6`.

The preserved [model record and evaluation summaries](../docs/model/README.md) explain the selection: 730 untracked frames versus 1,399 for the previous model across 522,359 frames, and 151/151 regression matches with usable centers versus 139/151 for the newer fine-tune. Coverage and usable centers do not establish anatomical or behavioral accuracy; head-fallback center shifts remain a known limitation. The separate side-view beam-walk pilot is not a general replacement.

Previous checkpoints and research datasets remain in the original research workspace. Model binaries are ignored by Git; distribute `best.pt` as a release asset and place it in `MouseTrackerV1` when installing from source.

- Tracker's model picker offers `.pt` and `.onnx`; Batch's offers `.pt`, `.onnx` and `.engine`. These filters are not a guarantee that all formats run on every selected device. Additional backend dependencies are not specified by this repository.
- Select weights trained for the mouse keypoint order in this guide. The separate `train.py` references `yolo26x-pose.pt` as its training initializer.
- Video decoding and encoding use the installed OpenCV build. Generated videos use `mp4v`; source filenames alone do not prove codec compatibility.
- Batch device discovery prefers visible CUDA devices, then Apple MPS, then CPU. Tracker's background preview worker explicitly selects CUDA device 0 if available, otherwise CPU; it does not explicitly select MPS.
- Training's supplied script requests `device="0"`; it is not an automatic CPU/MPS training launcher.
- The `MARS/` directory contains two seven-keypoint dataset YAML files; dataset paths resolve relative to those files. The expected `images/train`, `images/val`, `images/test` data are not present within that directory in the reviewed checkout. Supply a dataset and correct the path before training.

## Application controls

The six tabs are ordered Tracker, Batch Predict, Edit Analysis Zones, Label Editor, Quality Check, Dataset Merge. Tools are loaded lazily on first selection. A failed tool import produces a placeholder with a traceback and writes to the shared Logs panel.

| Shortcut | Implemented action |
|---|---|
| `Ctrl+1` through `Ctrl+6` | Select tool by current position |
| `Ctrl+Tab` / `Ctrl+Shift+Tab` | Next / previous tool |
| `F1` | Open shortcut help |
| `Ctrl+L` | Expand and focus Logs |
| ``Ctrl+` `` | Toggle Logs expansion |
| `Ctrl+Q` | Close the suite |

The help text is incomplete: it says `Ctrl+1 .. Ctrl+5`, although six shortcuts are registered. It also advertises a global Escape cancel action that the shell does not register. Use each tool's actual buttons/shortcuts below. Key bindings are coded as `Ctrl`; there is no explicit macOS Command-key remapping in these registrations. Qt focus and shortcut context can affect which binding receives a keystroke.

Logs offer **Errors only**, **Popup on error** (initially enabled), **Copy all**, and **Clear**. Copy all copies the current displayed text, so an active filter affects what gets copied. The retained log buffer stores up to 2,000 messages; it is not an automatically saved log file. Some Tracker failures are forwarded at info level, so the Errors only filter is not a complete view of all problems.

## Tracker

### Source and playback

Click **Load Model**, then **Open Video**. **Load Model** rejects a pose model that declares a keypoint count other than seven or nine. **Open Video** rejects a file that reports no frame rate and keeps the current video loaded. Video opening resets analysis, tracking state, ROI and zones. **Use Webcam** is disabled in this version and labeled **Not functional**.

Video playback and inference are separate controls:

- **Start Analysis / Pause Analysis** toggles prediction overlays.
- **▶ / ⏸** starts or pauses playback.
- **■** returns to frame zero.
- The timeline displays thumbnails, interval handles and a scrub/playhead control.
- **Set as In / Set as Out** set interval bounds at the current frame. Video export includes both endpoints.
- Analysis playback advances after inference results return; it may run below the video's nominal frame rate.

| Shortcut | Action |
|---|---|
| `Space` | Play/pause |
| `A` / `D` | Previous/next frame |
| `Shift+A` / `Shift+D` | Back/forward ten frames |
| `I` / `O` | Set In/Out |
| `R` | Reset to full-frame ROI |
| `Delete` | Delete selected zones/groups |
| `Ctrl+G` / `Ctrl+Shift+G` | Group/ungroup selection |

`N` and `1..9` appear in the Tracker help text, but no corresponding Tracker shortcuts are registered. Use **+ New Zone** and the layer tree.

### Region of interest (ROI)

The initial crop rectangle covers the frame. Drag its handles to resize and its interior to move it. When the crop does not cover the whole preview, dragging elsewhere can start a new crop. Available aspect modes are **Free**, **Lock Current Aspect Ratio**, and **Square**.

**Apply ROI** locks the selected crop and changes analysis/display coordinates to the cropped image. **Cancel ROI** returns to full-image analysis and makes the crop editable. **Full-frame ROI** clears the applied crop and resets its rectangle. Applying, cancelling or resetting an ROI clears zones because their coordinate system changes.

ROI coordinates use original-frame pixels, represented internally as `(x1, y1, x2, y2)` for array slicing. After applying the ROI, pose/center/zone coordinates are pixels relative to its upper-left corner. Export does not add the original crop offset back into CSV coordinates. Custom output-size controls and image adjustments are absent; `apply_adjust()` returns the frame unchanged.

### Analysis and display controls

**Smooth Center Point** is enabled initially. Display options are **Show Keypoints**, **Show Skeleton**, **Show Keypoint Labels**, **Show Trajectory**, and **Show Heading Arrow**. All except labels start enabled. **Show Zones** controls zone visibility, independently of whether zones are used for CSV classification.

The status area reports frame/time, ROI status, speed in pixels/second and heading in degrees. Preview state is reset during video scrubbing/refreshes, so preview speed and trajectory after a seek are not a continuous historical analysis of the file.

The unified suite hides the legacy **Standing / Rearing** panel. Its enable checkbox defaults off. Standing heuristics remain in the source, but they are not an exposed, enabled feature of the normal suite workflow.

### Arena Setup in Tracker

**Arena Setup** in Source opens the shared floor-calibration dialog. After confirmation, with a source loaded, Tracker resets to full-frame ROI and replaces current zones with the calibrated **Center** and **Periphery** polygons. Save the calibration from the dialog for later use in Batch Predict. This button does not add centimeter columns or arena summary export to Tracker, and it does not turn webcam capture into calibrated physical analysis. See [Arena Analysis](#arena-analysis) for the dialog workflow.

For a loaded video, confirmation also enables the magenta **Show arena grid** overlay with adjustable **Cell size (cm)**, initially 5 cm. See [Real-distance arena matrix](#real-distance-arena-matrix) for setup and display behavior.

### Video export

Select any combination of **Export Raw ROI Video**, **Export Annotated ROI Video**, and **Export CSV**, then **Start Export** and choose a folder. All three are enabled initially.

- Raw-only export does not require a model.
- Annotated video or CSV requires a loaded model and reruns inference over the selected interval.
- Outputs are `<stem>_ROIVIDEO.mp4`, `<stem>_ANNOTATIONVIDEO.mp4`, and `<stem>_CSV.csv`.
- If zones exist, starting export also attempts `<stem>_ZONES_PREVIEW.png` from the current frame.
- Encoded output uses the source FPS and crop dimensions. No audio track is copied by this export path.
- Export stops with an error when the source reports no frame rate or an output video cannot be created.
- CSV frame indices/timestamps retain original source-frame numbering, even when exporting a subrange.
- CSV includes per-frame x/y coordinates and confidence for all nine keypoints, using the same column names as Batch Predict. The two tail keypoints are empty for a seven-point model.
- **Cancel Export** can leave partial videos. CSV rows are accumulated and written only after the loop completes; cancellation returns before that write. The UI completion handler can still show 100% with an “Export canceled” message, so read the message.

Existing output names are reused without a versioned naming scheme. Export to separate folders when preserving earlier results.

### Webcam recording

**Use Webcam** is disabled in this version, so recording cannot be started from the interface. The rest of this section describes the recording code that remains in the source.

After **Use Webcam**, the export button becomes **Start Recording**. Choose outputs and an output folder, then record. Use the enabled **Stop Recording** control in the cancellation-button position to finish; the main export button is disabled while recording.

Output names are fixed: `webcam_capture_ROIVIDEO.mp4`, `webcam_capture_ANNOTATIONVIDEO.mp4`, `webcam_capture_CSV.csv`, and a zone preview when applicable. Reusing a directory can replace earlier captures.

Recording uses the confirmed ROI, or the current crop rectangle if none is confirmed. Apply the ROI before recording and keep geometry/source settings stable: writer dimensions are chosen once at recording start. Recording with CSV/annotations performs synchronous inference, even if preview analysis is off. Pause stops reading new camera frames. CSV is held in memory until recording stops normally; timestamps are captured-frame count divided by nominal FPS, not wall-clock timestamps. Long or slow captures can therefore differ from elapsed real time.

## Zones and groups

Tracker and Zone CSV share the same zone canvas and geometry helpers.

### Draw and edit

1. Choose the draw method before pressing **+ New Zone**.
2. For **Rectangle**, **Square**, **Circle**, **Ellipse**, or **Triangle**, drag across the preview and release. Triangle geometry is generated from its bounding rectangle.
3. For **Polygon**, left-click vertices, then double-click to close; at least three points are needed.
4. For **Free-hand**, hold the left button, draw a closed outline and release. The code closes and simplifies the point path.
5. Select the zone to move it, resize using handles, or edit polygon/free-hand vertices. Dragging a grouped zone moves its group.

Very small dragged shapes (less than six pixels in either dimension at creation) are discarded. **Clear All** removes all current zones. Toggle the New Zone button off to leave drawing mode; there is no registered universal Escape cancel for zone creation.

The **Edit** dialog changes name, shape, color, transparency and **Enabled**. The slider actually stores an alpha value from 20 to 180: higher values mean a more opaque fill. Initial alpha is 85. Disabled zones do not classify points. Changing a shape uses the existing geometry/bounds rather than rerunning any model.

### Layers and grouping

Layer-tree checkboxes are for selection, not the zone Enabled property. Ctrl-click/check multiple items, then **Ctrl+G** or the right-click grouping action. Use the context menu to rename, ungroup or delete; name-column double-clicks also rename. Color swatches edit colors. Drag layers to reorder or change group membership; disclosure arrows expand/collapse groups.

Groups are flat. Zone + Zone creates a group; adding zones to a selected group extends it; grouping groups merges their members into an existing group. Nested hierarchy is flattened. Group members share a color. Group names replace child zone names in CSV classifications.

### Classification rules

- Classification tests the **center point**, not body overlap, nose position or bounding-box area.
- The first enabled matching zone in stored layer order wins when zones overlap. Reordering can change the result.
- Boundaries count as inside.
- A valid center in no zone yields `Outside`.
- Missing/non-finite position, or a CSV row marked undetected, yields `Missing`.
- Grouped zones yield their group name; ungrouped zones yield their individual name.

Tracker video exports embed the initial zone geometry in the first CSV row using `zone_layout`. Zone CSV can reopen that layout and save revised configurations without rerunning tracking.

## Batch Predict

### Run a job

1. Select **Video folder** (default) or **Single video**.
2. Browse to the source, output directory and YOLO model file.
3. Select JSON, CSV, annotated video and/or raw video exports. All start enabled; JSON can be disabled despite the source comment saying it is always produced.
4. Click **Start** and watch the hardware report, progress and completion badge.
5. Click **Stop** to request cancellation after the active inference work returns. Review Logs for skipped files or failures.

Folder scanning is recursive and accepts `.mp4`, `.avi`, `.mov`, `.mkv`, `.m4v`, `.wmv`, `.mpg`, `.mpeg`, and `.webm`. Duplicate source stems are rejected case-insensitively because outputs share a flat folder. Avoid placing earlier output videos within an input tree: the recursive scanner does not exclude generated videos.

The output names match Tracker, with optional `<stem>_PREDICTIONS.json` added. In Batch Predict, “ROI Video” means the full input frame. Auto-crop changes the model input and maps results back to full-frame pixels. When enabled, the prediction JSON header records the crop dimensions, padding and source-to-crop transform.

Even raw-only output still runs the prediction pipeline and requires a valid model. No “at least one output” guard is implemented, so leave a desired export enabled.

### Hardware and performance behavior

The active scheduler assigns **one whole video at a time per worker process**. Each process loads a persistent model, draws another video from a shared queue when done, prefetches decoded frames, and encodes videos in background threads. Worker count is limited to the smaller of discovered devices and readable videos. A single video does not use several GPUs concurrently. The UI text claiming that several GPUs process batches from the same video is stale.

CUDA workers mask themselves to one visible GPU and use local device `0`. CUDA `.pt` models request FP16. Device discovery falls back to MPS/CPU when CUDA is unavailable; it does not guarantee fallback after a model fails to initialize on the chosen accelerator.

**Model Input Size** defaults to 1280, with 640 available for faster inference. Detection confidence remains fixed at 0.25, IoU at 0.70, and keypoint visibility threshold at 0.20. Batch size starts from a VRAM-based plan, is capped by estimated host memory, and can grow after successful CUDA batches with sufficient free GPU memory. Recognized out-of-memory errors halve the batch and retry smaller chunks; failure at one frame still fails the video.

| CUDA VRAM, GiB | Initial batch | Maximum batch |
|---|---:|---:|
| 120 or more | 80 | 128 |
| 75 to under 120 | 48 | 96 |
| 45 to under 75 | 24 | 64 |
| 28 to under 45 | 16 | 48 |
| 20 to under 28 | 10 | 32 |
| 12 to under 20 | 6 | 20 |
| 8 to under 12 | 4 | 12 |
| Under 8 / unknown | 2 | 8 |
| MPS | 4 | 16 |
| CPU | 1 | 4 |

MPS/CPU plans include ceilings, but automatic growth is coded only for CUDA. The displayed “GPU inference throughput” is derived from job progress/timing and is not an isolated model benchmark.

### Output and stop behavior

JSON/CSV stream through `.part` files; generated videos use `.part.mp4`. On success, files are renamed to final paths. For MP4 input, raw output is copied directly after inference completes, preserving the original file contents; other raw formats are re-encoded as MP4 without explicit audio copying. Annotated video is always generated from frames.

On ordinary cancellation/error, temporary outputs are cleaned up where possible. Completed videos remain. A hard termination can leave temporary files. Publishing the output set is not one transaction: some final files may already exist if a later finalization step fails. Old final files can remain after a failed rerun; do not infer success solely from their presence.

Batch's help lists `Ctrl+Enter` and `Ctrl+.` but its view does not register those shortcuts. Use **Start** and **Stop**.

## Edit Analysis Zones (Zone CSV)

This tool reads existing CSV data and video; it does not perform model inference or require prediction JSON.

After a successful Tracker video export or Batch Predict run, click **Edit Analysis Zones** to open the completed results here. Export both **CSV** and **Raw ROI Video** to enable this shortcut. For a batch, only videos completed in that run are included. Changing source/output fields afterward does not change which results the shortcut opens.

### Pair and preview

Open **Edit Analysis Zones** directly, even after restarting the app. Under **Open Previously Analyzed Results**, select the raw ROI video and CSV exported by the same analysis, then click **Open Results**. No model or analysis in the current session is required. Single-file input is the default. For multiple results, switch to folder mode and click **Scan / Pair by Name**; both mode selectors stay synchronized.

Matching is case-insensitive after repeatedly stripping known suffixes: `_ANNOTATIONVIDEO`, `_annotated`, `_ROIVIDEO`, `_SOURCE`, `_CSV`, `_PREDICTIONS`, `_prediction`, `_predictions`. In folders, raw ROI video is preferred over original video, then annotated video. For duplicate canonical CSV names, the first sorted path wins. Explicit single-file inputs are paired regardless of filename, allowing saved zone configurations to be reopened with their original raw video.

Select a matched pair, then use play/pause, the slider or frame buttons. CSV overlays can show center, trajectory, heading and status. Pose reconstruction requires all nine `kp0`–`kp8` x/y/conf column triplets. Current Tracker and Batch Predict exports include these columns. Annotated input may already contain burned-in overlays; prefer matching raw output.

Video frames and CSV coordinates must share the same size, origin and numbering. The viewer indexes rows by `clip_frame_idx` when available, otherwise by `frame_idx` (or row sequence if unavailable). New Tracker video exports include `clip_frame_idx`, starting at zero, while retaining source frame indices and timestamps. Older trimmed exports without this column can still have misaligned previews; zone reassignment operates on stored row coordinates.

### ROI time summary

Both **Save Configuration As…** and **Apply Zones → Current CSV** create a matching
`<CSV-stem>_ZONE_SUMMARY.csv`. Open this file in Excel for one row per enabled ROI
(or group), plus Outside and Missing. Unvisited enabled ROIs have zero time.

- `frames`: number of video frames assigned to the ROI/group.
- `time_sec`: frames divided by the matching raw video's FPS.
- `percent_valid`: percent of frames with a valid detected center, including Outside
  in the denominator and excluding Missing. Blank for Missing or no valid frames.
- `percent_analyzed`: percent of all analyzed frames, including Missing.

Each tracking row represents one frame, including the final frame. Missing
observations are counted as Missing, never assigned to a previous ROI. Overlapping
zones follow the existing first-zone priority; grouped zones share one total.
Time totals require positive, finite video FPS and consecutive frame indices when
present; invalid/gapped indices are rejected before replacing results. Legacy CSVs
without indices are assumed to contain one row per video frame. Use the raw video
from the same export, not a video with a different frame rate. Summary CSVs are
excluded from folder pairing.

Saving a new configuration preserves the source CSV and original arena summaries.
The new summary describes the revised ROI labels; it does not recalculate physical
speed/distance or overwrite the arena summary. Replacing an existing configuration
also replaces its matching time summary, with a confirmation prompt. The two output
CSVs are individually atomic; if writing the summary fails after the tracking CSV
is saved, the error reports this partial save. Retry before using the summary.

### Save versus apply

Draw/edit zones using the common controls above.

- **Save Configuration As…**: writes a separate CSV with recalculated zone labels and embedded geometry, plus a matching `<saved-stem>_ZONE_SUMMARY.csv` with time spent in each ROI, suggesting `<original-stem>_zones_01.csv` and the next available number. Tracking columns and original files/summaries are preserved; original results remain active for the next configuration. The source CSV cannot be overwritten with this action. Other existing destinations require confirmation.
- **Save Zone Preview** / `Ctrl+S`: caches the geometry for this session and writes `<name>_ZONES_PREVIEW.png` beside the CSV when a frame and zones exist. It does **not** persist geometry into the CSV.
- **Apply Zones → Current CSV**: requires at least one zone, saves the preview, recalculates every row's `zone`, embeds the layout in `zone_layout`, and replaces the current CSV via a temporary `.part` file.
- Switching pairs keeps unsaved geometry in an in-memory cache. Closing the application does not persist that cache. Use Save Configuration As or Apply before closing if you need to reopen an edited layout.

Both save/apply call cleanup that attempts to delete older `<name>_ZONES.json` and `<csv-stem>.before_zones.csv` sidecars. Applying manual zones also invalidates matching arena summary files, as described under Arena Analysis. No new backup CSV is created. Make your own copy before applying if the earlier CSV or legacy sidecars need preservation.

`Ctrl+G` groups; `Delete` removes selected zones/groups; `A`/`D` step; `Space` plays/pauses. Ungroup and rename are available through the context menu. There is no Apply All action and no exported replacement video from this tab. Clearing every zone cannot be applied through the current UI because Apply rejects an empty layout.

## Label Editor

### Accepted project layout

```text
project/
  items/
    item-001/
      frames/
        frame_000001.png
      annotations.json
    item-002/
      frames/
      annotations.json
```

The editor also accepts a single item folder directly if it contains `frames/` and `annotations.json`. Items are sorted by name; frames follow annotation-record order. Supported fallback image suffixes are JPG/JPEG, PNG, BMP, TIF/TIFF and WebP.

Click **Open Project**, choose an item on the left and a frame on the timeline. Select a mouse object and keypoint on the right. The editor is for existing frame images and annotation records: it does not extract frames from Batch JSON or create a new project from video.

### Edit workflow and controls

- `Tab` toggles VIEW/EDIT. In EDIT, left-click sets the selected point; right-click removes it by storing `null` x/y. Points are placed by clicks, not dragged.
- **Place Mouse Wizard** / `M` creates the next available `mouseN` object and places points in label order. Click once per point, `Space` skips, `Backspace` steps back and undoes, and `Esc` leaves the wizard. Cancelling does not automatically remove the partly created mouse.
- **Delete Mouse** removes the selected object's coordinate entry.
- **Copy Previous** / `V` copies the previous record's entire `coords` object, including all mice, onto the current record.
- **Ghost** / `G` overlays previous-frame points for comparison.
- **Revert Current Frame** / `R` restores the coordinate snapshot recorded when that frame was first loaded during the current item visit. It is not a permanent version-history restore.
- Mouse wheel zooms (0.25–8 times fit scale); middle-button drag pans; `F` resets fit and pan.

| Shortcut | Action |
|---|---|
| `A` / `D`; `Shift+A` / `Shift+D` | Step one / ten records |
| `Q` / `E` | Previous/next item |
| `1` through `9` | Select keypoint |
| `Ctrl+S` | Save current item |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo/redo coordinate changes |

Edits schedule an 800 ms single-shot autosave. Each edited item stays marked as unsaved until it is written, so an edit made just before switching items is saved to the item it was made in. **Save All** writes every loaded item's records. Switching items clears the undo stack and the in-memory revert snapshots. If a save fails, the edit stays pending and is retried after the next edit, on **Save All** and when the tool closes. Opening another project is refused while pending edits cannot be saved.

Saving atomically replaces each `annotations.json` with a top-level record list. Wrapper-level metadata from a loaded `{ "records": [...] }`-style payload is not preserved. There is no automatic backup/version history. **Send to Quality Check →** saves all and opens the same project in Quality Check.

## Quality Check

Open the same project structure, or use the Label Editor handoff. Frames from all items are listed together.

### Review and correction

- **Reviewed** marks the current image in local Qt settings, keyed by its absolute image path. Review state is not written to annotation JSON or used to filter export.
- Toggle **Show Bounding Box**, **Show Skeleton**, **Show HUD**, **Show Labels** and **Edit Mode**.
- With Edit Mode enabled, choose **Edit Keypoint** and left-click the image. This edits only the **first mouse** returned by the sorted mouse-key list; use Label Editor for explicit multi-mouse selection.
- `Delete` asks to delete the current JSON record. It does not delete its image/video file. **Save JSON** / `Ctrl+S` persists edits/deletions.
- This tool has no edit autosave or save-on-close implementation and no undo stack.

Navigation: `A`/`D`, arrows or Page Up/Down step one image; Home/End jump to first/last; `G` opens a one-based Go To dialog. `Space` toggles Reviewed; `B`, `S`, `H`, `L`, `E` toggle boxes, skeleton, HUD, labels and edit mode.

### Outlier detector

**Run Outlier Check** flags records with missing geometry, bounding-box area outside thresholds, excessive center movement from the preceding record, or excessive deviation from the midpoint of adjacent-record centers. Checks run separately for each item.

Defaults are jump distance 120 px, minimum area 25 px², maximum area 1,000,000,000 px², and frame anomaly 180 px. The center is the mean of all available points across all mice, and the box spans those points. It is a geometric review aid, not a learned error detector or a per-animal motion model. Flags do not automatically remove records or exclude them from export.

### Export YOLO-Pose

1. Select **7** or **9** keypoints.
2. Set bounding-box padding (default 8 px) and **Skip Empty Frames** (initially on).
3. Adjust Train/Validation/Test ratios (initially 0.70/0.20/0.10; the UI adjusts related values).
4. **Choose Output**, then **Export YOLO-Pose**.

Each existing image is copied into `images/<split>/`; matching `.txt` labels go into `labels/<split>/`. `data.yaml` names class 0 as `mouse` and records `kpt_shape: [7, 3]` or `[9, 3]`. Boxes are computed separately for each mouse from available points plus padding and clipped to the record dimensions. Missing points become `0 0 0`; present points become normalized x/y with visibility `2`.

The exporter takes the first N points in existing order, padding missing entries when increasing the count. It does not map label names, infer tail anatomy, or validate the semantic order. Positive record `width` and `height` are required to generate labels. Missing images are skipped. Turning Skip Empty off allows images with empty label files.

Splits are shuffled at **image level** with seed 42, using rounded train/validation counts and assigning the remainder to test. They are not separated by animal, recording session or source video; adjacent frames may enter different splits. Reviewed status and outlier flags do not filter samples. Reusing an output directory adds renamed image copies and rewrites YAML rather than cleaning the dataset.

**Send to Dataset Merge →** saves JSON and supplies the project root, not the YOLO export directory.

## Dataset Merge

This tool requires a project root with `items/`. Unlike Label Editor, it does not accept a lone item folder.

1. Choose **Project Folder** and **Output Folder**.
2. Set **Resize Long Edge**: 0 means keep original; a positive size proportionally resizes both images and x/y coordinates. Upscaling is allowed.
3. Optionally enable **Skip Empty Frames** (off by default) or **Allow Existing Output** (off).
4. Choose whether to write split files (on initially) and set ratios (0.80/0.10/0.10).
5. Click **Start Merge** or `Ctrl+Enter`; wait for completion before closing the app.

Output is a flat `images/` directory, a top-level `annotations.json`, and optionally `train.txt`, `val.txt`, `test.txt` listing `images/<filename>`. It is **not** YOLO label conversion. Use Quality Check for YOLO-Pose export.

Records with missing source images are skipped. “Empty” here means no mouse dictionary entries, not necessarily no visible points. Name collisions receive item-ID and numeric suffixes. Splits normalize nonnegative ratios and shuffle with seed 42; all-zero ratios put the remaining records into test.

Allow Existing Output preserves old image files but writes a new annotation list and split lists for the current run. It does not append existing annotations into the new list. There is no cancel button, and shutdown waits only briefly for this worker. A failure can leave partial output. The merged `images/` layout is not directly reopenable by Label Editor/Quality Check, which expect `frames/`.

## Arena Analysis

Arena Analysis is an optional Batch Predict workflow for a rectangular, planar open field. It uses a perspective transform from four floor corners to dimensions in centimeters. It is off until enabled or a setup is confirmed.

### Set up and approve a floor

1. Select the Batch source first, then click **Set Up / Load Arena**. Folder mode initially uses the first sorted video as reference. Tracker has an **Arena Setup** button for the same dialog.
2. Use **Choose Video** if needed. The background is a median of up to 25 evenly sampled frames, reduced to a maximum long edge of 960 pixels for detection/editing.
3. Use **Detect Arena** or **Place Corners**. In **Lab arena**, mark the full black square, including any area beyond the plexiglass. Start at the top left and go clockwise. Drag to correct the outline before confirming.
4. **Lab arena** defaults to 91 × 91 cm and locks both dimensions. Saved calibrations keep their recorded dimensions. Enter a positive **Periphery width (cm)** measured inward from those edges, smaller than half the shorter side. **Custom** allows other dimensions. Switching to Lab arena clears the markers so you can check the boundary on video.
5. Use **Load** for an existing calibration JSON. Use **Save** to write calibration JSON and a same-stem PNG reference image. **Confirm** accepts the current geometry into the calling tool; it does not itself save a user-selected calibration file.
6. In Batch, confirm a calibration and check **Enable Arena Analysis** to export physical measurements. Auto-crop can run independently.

Four corners must form a finite, convex boundary inside the image. A saved calibration includes version 1, `image_size` as width/height, original-image `corners`, `width_cm`, `height_cm`, `border_cm`, detector metadata, and (when a video is selected) `approved_source` containing resolved path, byte size and modification time. Approval is local geometry confirmation, not a model-quality certification.

Detection is a heuristic: grayscale blur, inverse Otsu threshold, morphological closing, convex four-corner contour selection and ambiguity checks. It is not an ML arena detector. Dark/bright backgrounds, multiple similar regions, floor/wall ambiguity or a boundary touching the image edge can defeat automatic detection; manually inspect corners.

### Per-video validation and review

Before inference, each video is checked against the selected calibration. The calibration scales with image size, but a relative aspect-ratio difference over 0.002 is rejected. An exact approved-source signature bypasses boundary redetection after scaling. Other videos must have an automatically detected floor with overlap of at least 0.90 and maximum corresponding-corner displacement no more than 0.02 times the image diagonal. These thresholds are fixed in validation code; editing detector metadata in JSON does not change the validation constants.

A failed geometry check records **Needs arena review** and skips that video. Use **Review flagged videos** after the run, choose a flagged source, correct and confirm its calibration, then click **Start** for the prepared single-video rerun. The review button does not start inference itself. General unreadable-video exceptions are logged and may not appear in this geometry-review list.

The review list comes from `arena_batch_summary.csv` in the current output directory. Each run updates rows for its input videos and preserves other rows, so a corrected single-video rerun replaces that video's result without discarding the rest of the batch. A run with review-needed videos can show Failed even though other videos succeeded. If no video passes, the message says no videos are ready.

### Physical measurements

Only pose candidates whose unsmoothed center is inside the calibrated floor are eligible for the single-mouse result. Prediction JSON is written before this selection and still preserves the model's detections, including candidates outside the floor.

The selected raw center is transformed to centimeters, then smoothed as `0.75 × previous + 0.25 × current` in the physical plane. The inset rectangle defined by border width is **Center**, including its boundary; the remaining valid floor is **Periphery**. Outside/unavailable centers are **Missing**. Missing samples reset measurement continuity: distance and transitions are not bridged across gaps.

Each frame contributes `1/FPS` seconds to Center, Periphery or Missing. Step distance is the Euclidean displacement between consecutive valid smoothed physical centers; speed is step distance divided by `1/FPS`. The first valid sample after a reset has zero step distance and NaN speed. There is no maximum-speed rejection or movement threshold.

CSV gains these six fields when Arena Analysis is enabled:

| Field | Meaning |
|---|---|
| `arena_x_cm`, `arena_y_cm` | Smoothed coordinates in the calibrated floor plane |
| `speed_cm_s` | Physical step speed; NaN without a preceding valid sample |
| `step_distance_cm` | Physical displacement this step; zero on first/missing samples |
| `zone_layout` | Center/Periphery polygon layout JSON, only at frame index 0 |
| `arena_calibration` | Full calibration JSON, only at frame index 0 |

The existing `center_x`/`center_y` are inverse-mapped from the smoothed physical center in this mode. The existing `speed_px_s` and trajectory are still produced by the separate pixel tracker and are not a simple scaled equivalent of `speed_cm_s`, particularly with perspective. Use the physical fields for physical measurements. Annotated videos show the arena outlines; raw video remains full-frame.

### Arena outputs and summary definitions

On a successful arena video, the worker additionally writes:

- `<stem>_ARENA_SUMMARY.csv`: one video summary.
- `<stem>_ARENA.json`: the per-video scaled calibration.
- `<stem>_ARENA_PREVIEW.png`: floor/center outlines on the first readable frame, if available.
- `arena_batch_summary.csv`: collected completed, review-needed and failed rows for the run.

These additional arena files are produced even if standard CSV/JSON/video export checkboxes are off. The frame-level centimeter fields require **Export CSV**. Additional arena files are not committed as one transaction with standard prediction outputs.

Completed summary fields are `video`, `status`, `analyzed_sec`, `valid_sec`, `missing_sec`, `center_sec`, `periphery_sec`, `center_percent`, `periphery_percent`, `transitions`, `distance_cm`, and `mean_speed_cm_s`. Error/review rows can include `reason`.

`valid_sec` is Center + Periphery; percentages use valid time only, excluding Missing. `transitions` counts changes between Center and Periphery across consecutive valid samples. `mean_speed_cm_s` divides total distance by intervals with a previous valid sample, including stationary intervals; despite the internal variable name `moving_duration`, it is not an average restricted to movement. Empty denominators produce blank summary values.

Manual **Apply Zones → Current CSV** in Zone CSV replaces zone labels/layout and marks matching arena summaries **Invalidated** with a rerun reason. It does not recalculate or clear existing centimeter columns or `arena_calibration` in the frame CSV. Treat those retained physical values as belonging to the prior calibration and rerun Arena Analysis when updated physical summaries are required. Since CSV replacement occurs before summary invalidation, a later summary-write error can report failure after the CSV has already changed.

The calibration assumes a planar rectangular floor and correct dimensions/corner correspondence. It has no lens-distortion correction, 3D height correction or accuracy validation. Use one carefully reviewed camera setup at a time; changing angle, position, aspect ratio or floor boundary can require a new calibration.

## File formats and storage

### CSV fields

Tracker exports a UTF-8-with-BOM table with one row per analyzed frame:

| Field | Meaning |
|---|---|
| `frame_idx` | Zero-based source index; webcam recording starts at 0 |
| `time_sec` | Frame-derived seconds |
| `time_label` | Formatted minute/second label |
| `second_idx` | Floor of `time_sec` |
| `detected` | 1 when a selected pose exists, otherwise 0 |
| `center_x`, `center_y` | Center in current full-frame or ROI pixel coordinates |
| `heading_deg` | Image-plane heading; NaN if unavailable |
| `speed_px_s` | Center displacement divided by frame-derived elapsed seconds |
| `box_conf` | Selected detection confidence |
| `zone` | Tracker includes this only when zones exist; Batch always includes it |

Tracker and Batch Predict include 27 keypoint columns, from `kp0_x`, `kp0_y`, `kp0_conf` through `kp8_x`, `kp8_y`, `kp8_conf`. Absent points are NaN. Tracker writes pixels relative to the analyzed crop, and Batch Predict writes whole-frame pixels. Keypoint confidence is distinct from `box_conf`. Low-confidence raw keypoint coordinates may still be present in output. Without Arena Analysis, before zone assignment Batch uses an empty zone string on detected rows and `Missing` on undetected rows. Arena Analysis instead writes `Center`, `Periphery` or `Missing` directly.

Do not treat a finite center as proof of a current detection: smoothing can retain the previous center on missing frames. Check `detected` and point confidence.

Legacy standing export, if explicitly enabled outside the normal suite UI, adds `nose_neck_dist_px`, `neck_pelvis_dist_px`, `pelvis_tail_dist_px`, `max_bend_angle_deg`, `standing_score`, `standing_probability_percent`, `standing`, and `posture`. Those are heuristic fields, not a validated probabilistic classifier.

### Embedded zone layout

Zone CSV requires `center_x` and `center_y`. If `detected` is absent, it assumes detection; the values `0`, `false`, `no`, `missing`, or blank indicate missing when that column is present.

Apply adds/replaces `zone` and `zone_layout`. Only the first data row receives compact layout JSON; later rows have an empty layout cell. Existing other columns are retained through CSV parsing/writing, although quoting/formatting may change. A header-only CSV has nowhere to persist the layout.

The layout object is `{"version":1,"zones":[...]}`. Each zone contains `zone_id`, `label`, `shape`, `bbox`, `points`, RGB `color`, `alpha`, `enabled`, `group_id` and `group_name`. Loading scans for the first nonempty layout cell; malformed layout JSON is silently treated as no layout. Legacy `_ZONES.json` files are not the active load path.

### Batch prediction JSON

The top-level schema is version `"1.4"`, type `"ultralytics_yolo_video_predictions"`. It includes model/source paths, image size and confidence settings, video name/dimensions/FPS, worker details, `frames`, and completion metadata (`total_frames`, `final_batch`, `elapsed_sec`).

Each frame has `frame_index`, `time_sec`, and `detections`. Each detection contains:

```text
track_id: null
class_id: integer
class_name: string
confidence: number
box_xyxy: [x1, y1, x2, y2]
keypoints_xyc: [[x, y, confidence], ...]
```

Coordinates are pixels in the input video. JSON preserves model detections rather than only the single pose selected for CSV. `track_id` remains null: it is not an identity association. Stored absolute paths and process/device metadata travel with the JSON if shared.

### Annotation JSON used by the editors

A schematic seven-point record looks like this; numbers are illustrative, not measured results:

```json
[
  {
    "filename": "frame_000001.png",
    "width": 640,
    "height": 480,
    "labels": ["nose tip", "right ear", "left ear", "neck", "right side body", "left side body", "tail base"],
    "coords": {
      "mouse1": {
        "x": [100, 95, 105, 100, 90, 110, null],
        "y": [100, 110, 110, 125, 145, 145, null]
      }
    }
  }
]
```

The loader accepts a top-level list or lists under `annotations`, `records`, `items`, or `frames`. Filenames can come from `filename`, `image`, or `file_name`. Editing expects `coords.<mouse>.x` and `.y` arrays; a few schema-detection helpers recognize alternate coordinate names, but this is not a complete alternate-format importer.

If the named image is absent, the editor falls back to an image from the sorted directory by record index. This can display a different image than intended; repair filenames instead of relying on the fallback. Parse failures during project loading become empty record lists, so do not save over an unexpectedly empty item until its source JSON is checked.

### Persistence and file safety

| Item | Persistence behavior |
|---|---|
| Tracker preview state / ROI / editable zones | Preview state and crop are in memory; video CSV exports embed analysis zones |
| Tracker CSV/video exports | Fixed names; videos written directly; CSV at end |
| Batch results | Per-file temporary writes/rename; no cross-file transaction |
| Zone CSV layout | Persisted by Save Configuration As or Apply, inside CSV |
| Zone preview | PNG reference, not a reloadable geometry document |
| Annotation edits | Atomic per-item JSON replacement; no backup history |
| Quality Reviewed flags | `QSettings("MousePoseSuite", "QualityCheck")`, keyed by image path |
| Recent project/input paths | `QSettings("MousePoseSuite", "MousePoseSuite")` under `recent/` |
| Logs | In-memory display/buffer; copy manually if needed |
| Arena calibration | User-saved JSON and PNG; per-video `_ARENA.json`, preview and summary on success |
| Merge / YOLO export | Direct filesystem writes; directories are not cleaned automatically |

Settings storage uses Qt's platform-dependent location; the app does not define a portable settings file. Moving images can make their Reviewed flags appear lost because paths are the keys. The suite's application code uses local files and does not define a cloud sync/upload workflow. Ultralytics/PyTorch behavior, downloads and caches are dependency behavior; this guide does not assert the entire dependency stack is offline or telemetry-free.

## Tracking and model behavior

### Expected anatomy

| Zero-based index | Label |
|---:|---|
| 0 | nose tip |
| 1 | right ear |
| 2 | left ear |
| 3 | neck |
| 4 | right side body |
| 5 | left side body |
| 6 | tail base |
| 7 | middle tail (nine-point schema) |
| 8 | end tail (nine-point schema) |

No code remaps arbitrary model labels into this order. Human pose weights or differently ordered mouse weights are not semantically interchangeable.

### Single-pose selection and metrics

For candidates at or above detection confidence 0.25, selection maximizes:

```text
100 × box confidence
+ 10 × number of points above keypoint threshold
+ mean confidence of those visible points
```

There is no continuity, nearest-neighbor identity or class-name filter in this selector. With Batch Arena Analysis enabled, candidates whose raw center lies outside the calibrated floor are excluded first. The selected mouse may switch between animals from one frame to the next.

In the standard tracking path, the center is the mean of visible neck, right body, left body and tail-base points; if none qualify, it falls back to the mean of all visible points. With smoothing, the new center is `0.75 × previous + 0.25 × current`. Missing measurements retain the previous center. Tracker offers a smoothing toggle; Batch always uses this smoothing.

Speed is displacement of the resulting center divided by the timestamp difference. These standard speed fields use pixels/second. Arena Analysis separately computes `speed_cm_s` in the calibrated plane. Heading is the angle from neck to nose when both are visible, otherwise tail base to neck. It uses `atan2(dy, dx)` in image coordinates: x increases rightward, y downward, so positive angles turn toward the bottom of the image. Trajectories retain up to 200 center positions.

Prediction and motion metrics do not establish scientific accuracy. No evaluation scores, validated posture probabilities or representative tracking benchmark are supplied by this implementation. Arena calibration provides a geometric conversion, not an accuracy validation.

## Configuration reference

Arena calibration is a separate JSON document; there is no unified configuration file or implemented command-line analysis-options parser. Use the GUI for exposed controls; the following remaining settings are code constants or training-script arguments.

| Setting | Current value / location |
|---|---|
| Tracker detection / keypoint threshold | 0.25 / 0.20 in `legacy.MainWindow.__init__` |
| Tracker inference image size | 1280 by default; selectable 640; used for preview, export and webcam inference |
| Batch detection / keypoint / IoU | 0.25 / 0.20 / 0.70 in workers |
| Batch image size | 1280 by default; selectable 640 |
| Smoothing / trajectory | 0.75 previous-center weight; 200 positions |
| Webcam | Disabled in the interface; the retained code uses index 0 |
| Video frame rate | Required; Tracker, Batch Predict and Edit Analysis Zones reject a video that reports none |
| Label autosave | 800 ms after edits |
| QC YOLO export | 7 points initially; padding 8; skip empty on; split 70/20/10 |
| Merge | No resize; skip empty off; existing output off; split 80/10/10 |
| Dataset random seed | 42 in QC export and merge configuration |
| Training | `yolo26x-pose.pt`; `MARS/mouse-pose.yaml`; 200 epochs; 640; device 0; batch 16; workers 4 |

`CUDA_VISIBLE_DEVICES` affects Batch's visible device selection. Children set their own visibility and `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The legacy Tracker module also removes several Qt plugin-related environment variables during import; custom Qt plugin environment settings may therefore not survive loading that tool.

## Developer guide

### Project structure

```text
MouseTrackerV1/
  run_tracker.py                  Direct GUI launcher
  train.py                        Fixed-argument Ultralytics training entry
  multi_gpu_worker.py             Spawn-safe accelerator worker and streaming outputs
  best.pt                         Released checkpoint; downloaded separately, not tracked in Git
  MARS/
    mouse-pose.yaml               Training dataset configuration
    data.yaml                    Additional seven-point dataset configuration
  mouse_pose_suite/
    __main__.py / app.py           Package launcher and QApplication creation
    main_window.py                Six-tab shell, lazy loading, shortcuts, cleanup
    context.py                    Logging, recent paths, model registry, handoff bus
    requirements.txt              Direct runtime dependencies; pinned by constraints.txt at the repository root
    common/
      arena.py                    Floor calibration, validation, physical measurements
      arena_dialog.py             Shared floor-corner and dimension editor
      video.py                    Frame-rate and video-writer checks
      ...                         Drawing, schemas, Qt compatibility, log UI, helpers
    tools/
      tracker/legacy.py           ROI, zone canvas/tree, tracking, webcam and export
      tracker/view.py             Suite adapter; hides standing and local log panels
      batch_predict/view.py      Folder/single-video GUI
      batch_predict/workers.py   Qt coordinator, device discovery, process queues
      zone_csv/view.py            Pairing, CSV overlay, embedded zone layout updates
      label_editor/              Project I/O, canvas, undo commands, timeline, view
      quality_check/             Review view, canvas, outlier logic, YOLO conversion
      dataset_merge/             Merge configuration/algorithm and worker UI
  tests/                          Pytest suite for the tools, shared modules and project tooling
  ARENA_ANALYSIS.md                Companion arena notes
```

### Runtime architecture

`run_tracker.py` puts its directory on the import path and calls `mouse_pose_suite.app.main()`. The app applies its Torch safe-globals shim, creates QApplication and AppContext, styles the UI and shows the main window. `main_window.TOOLS` is the authoritative tab registry.

`AppContext` provides a signal-based log hub, `HandoffBus`, recent-path settings, and a path-keyed `SharedModelRegistry`. The registry exists but is not a shared cross-process GPU model cache. Tracker creates its own models; Batch child processes load independent persistent models. Do not assume that choosing a model in one tab automatically configures another.

Tracker uses a QThread for live inference with a one-slot queue and job IDs to reject stale results. Video export runs in a separate `BatchExportWorker`; webcam recording inference runs synchronously in its recording path. Batch uses a Qt coordinator thread plus Python `spawn` multiprocessing, bounded queues and a stop event. Each child owns model inference, video prefetch and asynchronous encoding.

Label Editor stores mutable records and coordinate snapshots in `QUndoStack`. Quality Check and YOLO export operate directly on loaded records; YOLO export runs synchronously from its UI handler. Dataset Merge runs in its own QThread. Zone CSV classification rewrites synchronously from its Apply handler.

### Actual handoffs

- Label Editor → Quality Check: save all, send project path, open that project.
- Quality Check → Dataset Merge: save all, populate project path and a default merge destination when blank.
- Tracker and Batch Predict send completed video/CSV results to Zone CSV through Edit Analysis Zones. Batch Predict’s own receiver remains a no-op.
- Batch JSON → Label Editor project conversion is not implemented. The JSON schemas and required frame directories are different.

### Training

Run from the program directory after supplying the dataset and correcting the YAML path:

```sh
python train.py
```

The script constructs `YOLO("yolo26x-pose.pt")` and calls `.train(...)` with the fixed settings listed above. It has no CLI argument parser, resume UI, model manager, or explicit output-directory setting. Output placement and additional training defaults are delegated to the installed Ultralytics version. `train_results` is assigned but not subsequently processed by the script.

The supplied dataset YAML has no `flip_idx` mapping. Do not assume left/right keypoint augmentation semantics are defined by this repository. Tracker and Batch Predict accept the resulting seven-point weights; the two tail keypoints are then absent from overlays and empty in CSV output.

### Extension points and invariants

- Add tabs through `ToolSpec`/`TOOLS`; optional tool methods include `shortcuts_help`, `receive_handoff`, and `cleanup`.
- Route logs through `ctx.log_line(text, level)`; valid UI styling levels include info, warning, error and ok.
- Keep multiprocessing targets top-level and importable; preserve the guarded entry point.
- Keep coordinate origins consistent across ROI, raw video, CSV, zone geometry and annotated output. Store explicit crop/range metadata if extending those formats.
- Changes to pose schemas must cover `common/labels.py`, legacy Tracker indices/drawing, `multi_gpu_worker.py`, Batch CSV columns and Zone CSV's nine-column-triplet loader. A change in only one file is insufficient.
- Preserve `detected` semantics when changing smoothing; retained coordinates must not silently imply a current observation.
- Keep prediction JSON distinct from annotation-project JSON unless adding a deliberate conversion step.
- Label Editor saves are bound to the edited item through `LabelEditorView.unsaved`. Keep that binding when changing autosave or save-on-close, and avoid replacing malformed input with an empty list.

### Verification and maintenance

The `tests/` directory holds the pytest suite. It covers arena calibration and measurement, Tracker export, recovery and pose CSV, model keypoint compatibility, video frame-rate handling, annotation saving and autosave, zone configurations, occupancy, safe file writing, and the quality, monitoring and verification tooling. Models in these tests are stubs; the tests do not establish real-model tracking accuracy. `pytest` and the other test tools are declared in the repository's `requirements-dev.txt`, not in the runtime requirements file.

From the repository root, with `requirements-dev.txt` installed, run:

```sh
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

The environment-variable syntax above is for POSIX shells; the offscreen platform allows the Qt tests to run without a visible desktop. Every pull request runs this suite on Python 3.12.

For a future code change, use small disposable fixtures to check the affected paths: launcher/tool imports; seven- and nine-point Tracker models and range export; batch output agreement; zone overlap/group priority and layout reload; annotation save/undo; YOLO label dimensions and split totals; merge coordinate scaling. Test cancellation on separate output folders.

## Troubleshooting

| Symptom | Code-grounded checks / response |
|---|---|
| Package import fails or a tab shows a traceback | Launch from `MouseTrackerV1` in the environment where requirements were installed. Open Logs and inspect the first missing dependency. |
| `multi_gpu_worker` cannot be imported | Keep the worker beside `run_tracker.py`; use that launcher or run the package from its parent directory. |
| Model path appears but analysis says load a model | Use **Load Model**. Typing into the Tracker field does not update its loaded-model state. |
| Requirements fail to install | Use Python 3.12 and pass `-c constraints.txt` as shown in Installation. Python 3.10 cannot install the declared `filelock` version. |
| Model is rejected for its keypoint count | Tracker and Batch Predict need a mouse pose model with seven or nine keypoints in the suite order. Check the model's keypoint count and anatomical order. |
| No video or first frame cannot be read | Confirm path, readable file and OpenCV codec support. The UI reports open/first-frame failures. |
| **Use Webcam** cannot be clicked | The button is disabled in this version. Record with another application, then use **Open Video**. |
| Video “does not report a frame rate” | Times and speeds cannot be measured without one. Re-encode the recording at its true, constant frame rate and open the new file. Batch Predict skips such a video and logs it. |
| Preview is slow | Analysis playback waits for inference. Batch and Tracker choose devices differently; inspect logs rather than assuming MPS or multiple GPUs are active. |
| Only one GPU is busy for one video | This is expected: Batch schedules whole videos, with at most one worker per video. |
| GPU count differs from expectation | Compare runtime/log reports of physical and PyTorch-visible devices and `CUDA_VISIBLE_DEVICES`. |
| CUDA out of memory | Batch retries smaller batches until one frame; the model/input may still exceed available memory. Tracker lacks this adaptive-batch path. |
| Batch skips a file or ends Failed | Read per-video log errors. Some other videos may have completed. Model initialization has a 300-second coordinator timeout. |
| No Zone CSV pair is found | Ensure both modes agree and normalized names match; folder scans are recursive. Backup `.before_zones.csv` files are excluded. |
| Zones vanished after reopening | Use Save Configuration As or Apply, not only Save Zone Preview. Tracker video exports persist initial geometry; use Save Configuration As or Apply for edits. |
| Zone result is unexpected | Check center coordinates, detected flag, ROI origin, enabled state and layer order; groups output the group name. |
| Zone CSV skeleton is missing | Legacy Tracker CSV contains summary fields only. Pose overlay requires all nine keypoint triplets. |
| Zone CSV preview is temporally shifted | Trimmed Tracker video starts at clip frame 0 while its CSV keeps source frame indices; automatic offset correction is absent. |
| Label Editor shows the wrong frame | Repair filename references; absent images can trigger index-based fallback. |
| Annotation item appears empty | Check JSON parse/schema errors before saving; loader can turn parsing failures into an empty record list. |
| QC changes disappear | Save JSON explicitly. Reviewed flags persist separately from coordinates. |
| YOLO export has few/no samples | Check image existence, positive width/height, usable points and Skip Empty. Export does not infer dimensions from the image. |
| Merge rejects a directory | Choose a root containing `items/`, and an empty output unless Allow Existing Output is intended. |
| Output video is empty/unplayable | Check completion, codec support and crop dimensions. Tracker and Batch Predict report an error when an output video cannot be created; a canceled Tracker export can still leave a partial file. |
| Arena says Needs arena review | Inspect floor corners, reference dimensions, image aspect ratio and camera placement; use Review flagged videos, confirm, then rerun. |
| Arena summary is Invalidated | Zone CSV has changed zones; rerun arena prediction. Stored centimeter fields are not recomputed by that tab. |
| Training fails on dataset/device | Correct the YAML absolute path, supply missing images/labels and adjust the fixed `device="0"` if the environment differs. |

## Known limitations

These are visible constraints or risks in the current source, not claims from runtime testing:

- Tracker and Batch Predict accept only the suite's seven- and nine-point schemas. A matching keypoint count does not verify that a model's keypoints follow the suite's anatomical order.
- Single-mouse metrics may switch subjects; there are no persistent IDs, identity correction or multi-mouse trajectory exports. Physical calibration applies only to the optional Batch arena measurement path.
- Several help/UI claims are stale: number of tab shortcuts, universal Escape, Tracker N/number shortcuts, Batch shortcuts, and Batch scheduling text.
- No integrated project builder connects Batch prediction JSON to the image-based annotation editor.
- Tracker CSV does not carry crop offsets for reconstructing original-frame coordinates. New video exports carry `clip_frame_idx` for alignment with their raw clips; older exports may be misaligned.
- Standing/rearing is hidden and disabled in the normal suite. No validated behavioral classifier is exposed.
- CSV/video writers reuse filenames. Zone CSV edits CSV in place and removes named legacy sidecars. Most workflows provide no automatic backup.
- Tracker export and webcam CSV buffer rows in memory. Editors load project annotations, and Zone CSV loads current-file arrays; memory use still grows with data size.
- Batch cancellation cleanup is best-effort, and result files are committed individually. Model-init failures do not automatically trigger a different backend.
- Quality Check has no coordinate autosave or close-time save prompt.
- Random dataset splits are frame-level; they do not prevent related frames from entering different subsets.
- Dataset Merge is not a YOLO exporter, and its output layout is not directly accepted by the editors.
- Some worker shutdown paths use short timed waits; stop/finish long-running operations before closing instead of assuming every task has completed.
- Arena detection and calibration are geometric heuristics, with fixed validation tolerances. Batch review summaries are overwritten per run, and manual zone edits do not recompute physical columns.
- Dependencies are pinned for Python 3.12 on macOS 14 or later (Apple silicon), Linux x86-64 and Windows x86-64 only. The automated tests do not cover every control or verify real-model accuracy.

## Source map

All paths below are relative to `MouseTrackerV1/`. Symbols identify the implementation supporting each section; line locations can change with later edits.

| Documentation topic | Primary implementation |
|---|---|
| Launch and tabs | `run_tracker.py`; `mouse_pose_suite/app.py`; `main_window.py`: `TOOLS`, `MainWindow` |
| Settings, logs, handoffs | `mouse_pose_suite/context.py`; `common/log_dock.py`; `common/perf.py` |
| Declared dependencies | `mouse_pose_suite/requirements.txt`; pinned versions in `constraints.txt` at the repository root |
| Tracker source/playback/ROI/export | `tools/tracker/legacy.py`: `MainWindow`, `FrameInferenceWorker`, `BatchExportWorker` |
| Disabled standing analysis | `tools/tracker/view.py`: `TrackerView.get_standing_settings` |
| Frame-rate, writer and keypoint-count checks | `common/video.py`; `common/labels.py`: `model_keypoint_count`, `require_supported_keypoints` |
| Selection, center, heading, speed | `tools/tracker/legacy.py`: `extract_single_mouse_from_result`, `safe_center`, `get_heading`, `SingleMouseTrackerState` |
| Zones and overlap behavior | `tools/tracker/legacy.py`: `AnalysisZone`, `RoiVideoCanvas`, `classify_point_zone`, group methods |
| Batch source validation and controls | `tools/batch_predict/view.py`: `BatchPredictView` |
| Hardware and scheduling | `tools/batch_predict/workers.py`: `discover_runtime_devices`, `_batch_plan_for_memory`, `PredictWorker._run_whole_video_mode` |
| Batch files, metrics and cancellation | `multi_gpu_worker.py`: `_process_video`, `_prediction_record`, `_TrackerState`, `_JsonStreamWriter`, `_AsyncVideoWriter`, `gpu_process_main` |
| Pairing, layout, CSV modification | `tools/zone_csv/view.py`: `scan_zone_jobs`, `CsvOverlayStore`, `apply_zones_to_csv`, `_save_current_layout`, `_apply_current_csv` |
| Annotation projects and atomic saves | `tools/label_editor/project.py`; `mujan_io.py` |
| Editor controls and autosave | `tools/label_editor/view.py`; `canvas.py`; `undo_cmds.py` |
| Review and outliers | `tools/quality_check/view.py`; `outlier.py` |
| YOLO export | `tools/quality_check/convert.py`: `export_yolo_pose` |
| Merge and resizing | `tools/dataset_merge/merge.py`: `MergeConfig`, `merge_project`, `_scale_record` |
| Anatomy schemas | `mouse_pose_suite/common/labels.py`; Tracker and Batch worker label constants |
| Arena setup and metrics | `mouse_pose_suite/common/arena.py`; `common/arena_dialog.py`; Tracker/Batch views; Batch coordinator and `multi_gpu_worker.py` |
| Arena tests | `tests/test_arena.py` |
| Training | `train.py`; `MARS/mouse-pose.yaml`; `MARS/data.yaml` |

For brevity, `tools/...` entries in this table are under `mouse_pose_suite/`. Current code takes precedence if later changes diverge from this guide.
