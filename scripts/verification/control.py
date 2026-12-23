#!/usr/bin/env python3
"""Drive an isolated Mouse Pose Suite window and retain verification evidence."""

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "MouseTrackerV1"))


def drive(args, out, report):
    startup = time.perf_counter()
    import cv2
    from PyQt5.QtCore import QT_VERSION_STR, QEventLoop, QTimer
    from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox, QPushButton, QScrollArea

    from annotations import verify_annotations
    from mouse_pose_suite.app import AppContext, MainWindow, apply_global_style
    from mouse_pose_suite.common.arena_dialog import ArenaDialog
    from mouse_pose_suite.main_window import TOOLS
    from mouse_pose_suite.tools.batch_predict import workers
    from mouse_pose_suite.tools.batch_predict.view import BatchPredictView
    from mouse_pose_suite.tools.tracker import legacy
    from mouse_pose_suite.tools.tracker.view import TrackerView
    from mouse_pose_suite.tools.zone_csv.view import ZoneCsvView
    from trajectory import (
        FPS,
        MARKER_X_PX,
        SIZE,
        MarkerDetector,
        calibration,
        check_batch,
        check_csv,
        check_heatmap,
        check_video,
        make_clip,
        marker_worker,
        require,
    )

    app = QApplication(["desktop-verification"])
    app.setApplicationName("Mouse Pose Suite")
    apply_global_style(app)
    window = MainWindow(AppContext())
    errors = []
    report.update(
        python=sys.version.split()[0],
        qt=QT_VERSION_STR,
        opencv=cv2.__version__,
        source=str(ROOT),
        actions=[],
    )

    def click(button):
        require(button.isVisible() and button.isEnabled(), f"Unavailable: {button.text()}")
        report["actions"].append(button.text())
        button.click()
        app.processEvents()
        check_errors()

    def check_errors():
        if errors:
            raise RuntimeError(errors[0])

    def wait_for(condition, label):
        events = QEventLoop()
        deadline = time.monotonic() + args.timeout
        while not condition():
            check_errors()
            require(time.monotonic() < deadline, f"Timeout waiting for {label}")
            QTimer.singleShot(1 if args.profile else 20, events.quit)
            events.exec_()
        check_errors()

    def capture(name):
        app.processEvents()
        require(window.grab().save(str(out / f"{name}.png")), f"Cannot save {name}.png")

    def select_tab(tool):
        button = next(b for b in window.tabs.findChildren(QPushButton) if b.text() == tool.title)
        click(button)
        page = window.stack.currentWidget()
        if page is None or type(page).__name__ != tool.class_name:
            raise RuntimeError(window.status.text())
        return page

    def message(parent, title, text, *unused):
        report["actions"].append(f"{title}: {text}")
        return QMessageBox.Ok

    def verify_batch(model):
        page = select_tab(next(tool for tool in TOOLS if tool.key == "batch_predict"))
        if not isinstance(page, BatchPredictView):
            raise RuntimeError("Missing Batch Predict")
        inputs = out / "batch-input"
        inputs.mkdir()
        make_clip(inputs / "markers.avi")
        config = out / "calibration.json"
        config.write_text(json.dumps(calibration()), encoding="utf-8")
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(inputs)):
            click(page.p_src.btn)

        def confirm():
            dialog = app.activeModalWidget()
            try:
                if not isinstance(dialog, ArenaDialog):
                    raise RuntimeError("Expected Arena Setup")
                wait_for(
                    lambda: (
                        dialog.loader is not None
                        and not dialog.loader.isRunning()
                        and dialog.canvas.frame is not None
                    ),
                    "arena reference",
                )
                actions = {b.text(): b for b in dialog.findChildren(QPushButton)}
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(config), "")):
                    click(actions["Load"])
                require(dialog.grab().save(str(out / "arena.png")), "Cannot capture arena")
                click(actions["Confirm"])
            except Exception as exc:
                errors.append(str(exc))
            finally:
                if dialog is not None and dialog.isVisible():
                    dialog.reject()

        QTimer.singleShot(0, confirm)
        click(next(b for b in page.findChildren(QPushButton) if b.text() == "Set Up / Load Arena"))
        require(
            page.arena_enabled.isChecked() and page.arena_label.text().startswith("Approved:"),
            "Arena was not approved",
        )
        for key, value in calibration().items():
            require(page.arena_calibration[key] == value, f"Calibration changed {key}")
        report["calibration"] = page.arena_label.text()
        capture("approved")
        fixture = model is None
        if fixture:
            model = out / "synthetic-marker-detector"
            model.touch()
            stack.enter_context(patch.object(workers, "gpu_process_main", marker_worker))
        report.update(
            detector=str(model),
            scope="known trajectory" if fixture else "Batch YOLO integration only",
        )
        folder = out / "batch-output"
        folder.mkdir()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(model), "")):
            click(page.p_model.btn)
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(folder)):
            click(page.p_out.btn)
        started = time.perf_counter()
        click(page.p_start)
        wait_for(lambda: page.worker is None, "Batch Predict worker shutdown")
        report["processing_s"] = time.perf_counter() - started
        capture("completed")
        require(page.edit_zones.isEnabled(), page.p_status.text())
        results = check_batch(folder, fixture)
        raw = folder / "markers_ROIVIDEO.mp4"
        annotated = folder / "markers_ANNOTATIONVIDEO.mp4"
        check_video(raw, annotated, len(MARKER_X_PX), FPS, SIZE, markers=True)
        click(page.edit_zones)
        zones = window.stack.currentWidget()
        if not isinstance(zones, ZoneCsvView):
            raise RuntimeError("Batch Predict did not open Edit Analysis Zones")
        job = zones.current_job()
        require(
            job is not None
            and job.video_path == raw
            and job.csv_path == folder / "markers_CSV.csv"
            and zones.overlay is not None
            and zones.overlay.has_keypoints
            and zones.frame_count == results["frames"],
            "Batch handoff failed",
        )
        report["batch" if args.command == "all" else "results"] = results
        capture("batch-handoff")

    def error(parent, title, text, *unused):
        errors.append(str(text))
        return message(parent, title, text)

    with ExitStack() as stack:
        for method in ("critical", "warning"):
            stack.enter_context(patch.object(QMessageBox, method, error))
        stack.enter_context(patch.object(QMessageBox, "information", message))
        stack.callback(window.close)
        window.show()
        app.processEvents()
        tracker = window.stack.currentWidget()
        if not isinstance(tracker, TrackerView):
            raise RuntimeError(window.status.text())
        buttons = {b.text(): b for b in tracker.findChildren(QPushButton)}
        for label in ("Load Model", "Open Video", "Start Analysis", "Export"):
            require(label in buttons and buttons[label].isVisible(), f"Missing {label}")
        require("Start Export" in buttons, "Missing Start Export")
        report["ready"] = window.windowTitle()
        report["startup_s"] = time.perf_counter() - startup
        if args.command == "doctor":
            return
        if args.command == "batch":
            verify_batch(args.model)
            return
        if args.command in ("tabs", "all"):
            report["tabs"] = {}
            for tool in TOOLS:
                page = select_tab(tool)
                capture(tool.key)
                report["tabs"][tool.key] = [
                    b.text() for b in page.findChildren(QPushButton) if b.isVisible() and b.text()
                ]
            if args.command == "tabs":
                return
            verify_batch(None)
            report["annotations"] = verify_annotations(window, out, click, wait_for, capture)
            select_tab(next(tool for tool in TOOLS if tool.key == "tracker"))
        else:
            capture("tracker")

        fixture = args.model is None
        video = args.video or out / "markers.avi"
        if not args.video:
            make_clip(video)
        if fixture:
            stack.enter_context(patch.object(legacy, "YOLO", lambda _: MarkerDetector()))
        model = str(args.model) if args.model else "synthetic-marker-detector"
        report.update(
            detector=model,
            video=str(video),
            scope="known trajectory" if fixture else "YOLO integration only",
        )
        with patch.object(
            QFileDialog, "getOpenFileName", side_effect=[(model, ""), (str(video), "")]
        ):
            click(buttons["Load Model"])
            click(buttons["Open Video"])
        require(
            tracker.model_edit.text() == model and tracker.video_edit.text() == str(video),
            "Tracker did not load the requested model and video",
        )
        require(tracker.preview.frame_bgr is not None, "No decoded preview")
        count, fps = tracker.total_frames, tracker.fps
        require(count >= 2, "Use a video with at least two frames")
        if tracker.chk_smoothing.isChecked():
            click(tracker.chk_smoothing)
        capture("loaded")
        click(buttons["Start Analysis"])
        wait_for(
            lambda: not tracker.analysis_job_active and tracker.state.records, "first analysis"
        )
        require(tracker.btn_toggle_analysis.text() == "Pause Analysis", "Analysis did not start")
        capture("analysis")
        click(tracker.btn_play_pause)
        wait_for(lambda: not tracker.is_playing and not tracker.analysis_job_active, "playback")
        require(tracker.state.records[-1].frame_idx == count - 1, "Analysis ended early")
        if fixture:
            require(tracker.state.records[-1].center_x == 272, "Incorrect live marker position")
        capture("playback")
        if not tracker.btn_export_all.isVisible():
            click(tracker.show_export)
        for box in (tracker.chk_export_raw, tracker.chk_export_annotated, tracker.chk_export_csv):
            if not box.isChecked():
                click(box)
        export_page = tracker.pages.currentWidget()
        if isinstance(export_page, QScrollArea):
            export_page.ensureWidgetVisible(tracker.btn_export_all)
        capture("before-export")

        def export(folder):
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(folder)):
                started = time.perf_counter()
                click(buttons["Start Export"])
            wait_for(lambda: tracker.edit_zones.isEnabled(), "CSV and video export")
            elapsed = time.perf_counter() - started
            csv_path = folder / f"{video.stem}_CSV.csv"
            raw = folder / f"{video.stem}_ROIVIDEO.mp4"
            annotated = folder / f"{video.stem}_ANNOTATIONVIDEO.mp4"
            report["results"] = check_csv(csv_path, count, fps, fixture)
            size = (tracker.frame_w // 2 * 2, tracker.frame_h // 2 * 2)
            check_video(raw, annotated, count, fps, size, markers=not args.video)
            return raw, csv_path, elapsed

        if args.profile:
            import psutil

            process = psutil.Process()
            with tempfile.TemporaryDirectory() as warmup:
                export(Path(warmup))
            initial = process.memory_info().rss
            for _ in range(3):
                with tempfile.TemporaryDirectory() as repeat:
                    export(Path(repeat))
            report["rss_growth_pct"] = 100 * (process.memory_info().rss / initial - 1)
        raw, csv_path, report["export_s"] = export(out)
        capture("export")
        click(tracker.edit_zones)
        zones = window.stack.currentWidget()
        if not isinstance(zones, ZoneCsvView):
            raise RuntimeError("Tracker did not open Edit Analysis Zones")
        job = zones.current_job()
        require(
            job is not None
            and job.video_path == raw
            and job.csv_path == csv_path
            and zones.frame_count == count
            and zones.overlay is not None
            and zones.overlay.has_keypoints
            and zones.overlay.available(0)
            and zones.overlay.available(count - 1),
            "Zone editor did not open the exported pair",
        )
        capture("handoff")
        if fixture:
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(out)):
                click(
                    next(
                        b
                        for b in zones.findChildren(QPushButton)
                        if b.text() == "Export occupancy heat map…"
                    )
                )
            report["results"]["mapped_seconds"] = check_heatmap(out / "markers_occupancy")


def local_file(value):
    path = Path(value).expanduser().absolute()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Expected a local file: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["doctor", "tabs", "tracker", "batch", "all"],
        help="Check readiness, inspect tabs, exercise Tracker or Batch Predict, or run all offline checks",
    )
    parser.add_argument(
        "--model", type=local_file, help="Trusted local YOLO weights instead of marker detector"
    )
    parser.add_argument("--video", type=local_file, help="Short local test clip (requires --model)")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "verification",
        help="Parent of a new private evidence directory",
    )
    parser.add_argument("--timeout", type=int, default=120, help="Seconds per worker step")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Measure RSS across repeated verified exports in offline all",
    )
    args = parser.parse_args()
    if args.profile and (args.command != "all" or args.model):
        parser.error("--profile requires offline all")
    if args.video and not args.model:
        parser.error("--video requires --model")
    if args.video and args.command == "batch":
        parser.error("batch uses a generated calibration clip")
    if args.model and args.command not in ("tracker", "batch", "all"):
        parser.error("--model requires tracker, batch or all")
    if args.timeout <= 0:
        parser.error("Use a positive timeout")
    report = dict(command=args.command, ok=False)
    out = None
    if args.command != "doctor":
        parent = args.output.absolute()
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=args.command + "-", dir=parent))
        report["evidence"] = str(out)
    with tempfile.TemporaryDirectory(prefix="mouse-pose-") as scratch:
        os.environ.update(
            QT_QPA_PLATFORM="offscreen",
            YOLO_CONFIG_DIR=scratch,
            MPLCONFIGDIR=scratch,
            XDG_CONFIG_HOME=scratch,
            YOLO_OFFLINE="true",
        )
        previous = Path.cwd()
        try:
            os.chdir(scratch)
            with redirect_stdout(sys.stderr):
                drive(args, out, report)
            report["ok"] = True
        except Exception as exc:
            report["error"] = str(exc)
            traceback.print_exc()
        finally:
            os.chdir(previous)
    result = json.dumps(report, indent=2)
    if out:
        (out / "report.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
