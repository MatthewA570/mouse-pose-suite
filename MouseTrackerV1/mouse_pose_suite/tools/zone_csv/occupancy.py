"""Occupancy measured from exported positions in recording-frame order."""
import csv
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Occupancy:
    x_edges: np.ndarray
    y_edges: np.ndarray
    counts: np.ndarray
    seconds: np.ndarray
    analyzed_seconds: float
    mapped_seconds: float
    coverage: float
    unit: str
    cell_size: int


def measure_occupancy(positions, detected, width, height, fps, unit):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("A positive video frame rate is required to calculate dwell time.")
    if not np.isfinite([width, height]).all() or min(width, height) <= 0:
        raise ValueError("The recording dimensions must be positive and finite.")
    step = {"px": 32, "cm": 5}[unit]
    x, y = positions.T
    valid = detected & (x >= 0) & (y >= 0)
    # The arena boundary belongs to the floor. Pixel indices stop before the dimensions.
    if unit == "cm":
        valid &= (x <= width) & (y <= height)
    else:
        valid &= (x < width) & (y < height)
    mapped = np.count_nonzero(valid)
    if not mapped:
        raise ValueError("No detected positions fall inside the recording bounds.")
    xe = np.append(np.arange(0, width, step), width)
    ye = np.append(np.arange(0, height, step), height)
    counts, _, _ = np.histogram2d(y[valid], x[valid], bins=(ye, xe))
    return Occupancy(xe, ye, counts.astype(int), counts / fps, len(detected) / fps,
                     mapped / fps, mapped / len(detected), unit, step)


def occupancy_figure(result, recording):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 6), constrained_layout=True)
    ax = fig.subplots()
    mesh = ax.pcolormesh(result.x_edges, result.y_edges, result.seconds,
                         cmap="viridis", vmin=0, shading="flat")
    fig.colorbar(mesh, ax=ax, label="Seconds per cell")
    ax.invert_yaxis()
    ax.set(aspect="equal", xlabel=f"X ({result.unit})", ylabel=f"Y ({result.unit})",
           title=f"{recording} — {result.cell_size} {result.unit} cells\n"
                 f"{result.mapped_seconds:.2f} s mapped / {result.analyzed_seconds:.2f} s analyzed"
                 f" ({result.coverage:.1%} coverage)")
    return fig


def save_occupancy(result, recording, destination):
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        folder = Path(staging) / destination.name
        folder.mkdir()
        stem = f"{recording}_occupancy"
        occupancy_figure(result, recording).savefig(folder / f"{stem}.png", dpi=150)
        with (folder / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(("x_min", "x_max", "y_min", "y_max", "unit", "frame_count", "dwell_seconds"))
            for row, col in np.ndindex(result.counts.shape):
                writer.writerow((*result.x_edges[col:col+2], *result.y_edges[row:row+2],
                                 result.unit, result.counts[row, col], result.seconds[row, col]))
        folder.rename(destination)
