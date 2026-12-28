"""Video properties shared by views and worker processes; no GUI dependency."""

import math
from pathlib import Path

import cv2


def frame_rate(capture, source):
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(
            f"{Path(source).name} does not report a frame rate, so times and speeds cannot be "
            "measured. Re-encode it at a constant frame rate and try again."
        )
    return fps


def open_video_writer(path, fps, size):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot create output video: {path}")
    return writer
