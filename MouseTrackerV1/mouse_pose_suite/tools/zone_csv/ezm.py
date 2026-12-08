"""Elevated zero-maze geometry in pixels of the matching video."""

from bisect import bisect_left
from functools import cached_property
import math

import cv2
import numpy as np

from ..tracker.legacy import AnalysisZone


class EzmLayout:
    def __init__(self, data):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Unsupported EZM layout.")
        self.data = data.copy()
        self.size, self.center, self.inner, self.outer = [
            np.asarray(data[key], dtype=float) for key in ("image_size", "center", "inner", "outer")
        ]
        self.rotation = float(data["rotation"])
        dimensions = (self.size, self.center, self.inner, self.outer)
        if (any(value.shape != (2,) for value in dimensions)
                or not np.isfinite([*np.concatenate(dimensions), self.rotation]).all()
                or np.any(self.size < 2) or np.any(self.inner < 1)
                or np.any(self.outer - self.inner < 1)):
            raise ValueError("Enter positive radii with the inner edge inside the outer edge.")
        angle = math.radians(self.rotation)
        c, s = math.cos(angle), math.sin(angle)
        self.axes = np.array([[c, -s], [s, c]])
        extent = np.linalg.norm(self.axes * self.outer, axis=1)
        if np.any(self.center - extent < 0) or np.any(self.center + extent > self.size - 1):
            raise ValueError("Fit both maze edges fully inside the matching video.")

        self.boundaries = np.asarray(data.get("boundaries", []), dtype=float)
        self.first_open = data.get("first_open", True)
        if (self.boundaries.shape not in ((0,), (4,)) or not isinstance(self.first_open, bool)
                or not np.isfinite(self.boundaries).all()
                or np.any(self.boundaries < 0) or np.any(self.boundaries >= 360)):
            raise ValueError("Mark four distinct wall boundaries in clockwise order.")
        if len(self.boundaries):
            offsets = (self.boundaries - self.boundaries[0]) % 360
            self.sector_ends = offsets[1:].round(10).tolist()
            if np.any(np.diff(np.r_[offsets, 360]) < 1):
                raise ValueError("Mark four distinct wall boundaries in clockwise order.")

    def _edge(self, angles, radii):
        radians = np.deg2rad(np.asarray(angles) % 360)
        rays = np.column_stack((np.cos(radians), np.sin(radians)))
        return self.center + rays / np.linalg.norm((rays @ self.axes) / radii, axis=1)[:, None]

    def marker_positions(self):
        return (self._edge(self.boundaries, self.inner) + self._edge(self.boundaries, self.outer)) / 2

    def with_markers(self, points, first_open):
        delta = np.asarray(points) - self.center
        if np.any(np.linalg.norm(delta, axis=1) < 1):
            raise ValueError("Place each wall marker on the walkway, away from the center.")
        angles = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 360
        return EzmLayout(dict(self.data, boundaries=angles.tolist(), first_open=first_open))

    @cached_property
    def _sectors(self):
        if not len(self.boundaries):
            return []
        sectors = []
        # Sample the arcs at subpixel precision for typical overhead recordings.
        # shortcut: polygon approximation, use analytic outlines if extreme ellipse shapes need support.
        step = min(2, math.degrees(math.sqrt(2 / max(self.outer))))
        for index, (start, end) in enumerate(zip(self.boundaries, np.roll(self.boundaries, -1))):
            span = (end - start) % 360
            angles = np.linspace(start, start + span, math.ceil(span / step) + 1) % 360
            # Use the same exact vertices on both sides of each shared boundary.
            angles[-1] = end
            points = np.vstack((self._edge(angles, self.outer), self._edge(angles[::-1], self.inner)))
            label = "Open" if self.first_open == (index % 2 == 0) else "Closed"
            sectors.append((label, points.astype(np.float32)))
        return sectors

    def zones(self):
        if not self._sectors:
            raise ValueError("Mark all four wall boundaries before applying EZM zones.")
        zones = []
        for index, (label, points) in enumerate(self._sectors):
            x, y, w, h = cv2.boundingRect(points)
            color = (77, 205, 153) if label == "Open" else (255, 177, 92)
            zones.append(AnalysisZone(
                f"{label} sector {index + 1}", "Polygon", (x, y, x + w, y + h),
                color=color, points=points.tolist(), zone_id=f"ezm-{index}",
                group_id=f"ezm-{label.lower()}", group_name=label,
            ))
        return zones

    def classify(self, x, y):
        if not len(self.boundaries):
            return "Outside"
        dx, dy = x - self.center[0], y - self.center[1]
        c, s = self.axes[0, 0], self.axes[1, 0]
        u, v = c * dx + s * dy, -s * dx + c * dy
        # Include points exactly on either fitted ellipse despite rotation roundoff.
        if (math.hypot(u / self.inner[0], v / self.inner[1]) < 1 - 1e-12 or
                math.hypot(u / self.outer[0], v / self.outer[1]) > 1 + 1e-12):
            return "Outside"
        offset = round((math.degrees(math.atan2(dy, dx)) - self.boundaries[0]) % 360, 10) % 360
        index = bisect_left(self.sector_ends, offset)
        return "Open" if self.first_open == (index % 2 == 0) else "Closed"

    def draw(self, frame):
        scale = np.asarray(frame.shape[1::-1]) / self.size
        for label, points in self._sectors:
            color = (153, 205, 77) if label == "Open" else (92, 177, 255)
            cv2.polylines(frame, [np.rint(points * scale).astype(np.int32)], True, color, 2, cv2.LINE_AA)
            middle = len(points) // 4
            label_position = (points[middle] + points[-1 - middle]) * scale / 2
            cv2.putText(frame, label, tuple(np.rint(label_position).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
        if not self._sectors:
            for radii in (self.inner, self.outer):
                points = self._edge(np.arange(0, 360, 2), radii)
                cv2.polylines(frame, [np.rint(points * scale).astype(np.int32)], True, (255, 210, 60), 2, cv2.LINE_AA)


def detect_ring(frame, size):
    """Suggest a concentric ring only when one nested pair fits the floor edges."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    scale = np.asarray(size) / np.asarray(gray.shape[1::-1])
    fits = {}
    for index, contour in enumerate(contours):
        points = contour[:, 0, :]
        if (len(points) < 5 or np.any(points <= 0) or np.any(points >= np.asarray(gray.shape[1::-1]) - 1)
                or cv2.contourArea(contour) < .005 * gray.size):
            continue
        points = (points * scale).astype(np.float32)
        center, axes, rotation = cv2.fitEllipse(points)
        fits[index] = points, np.asarray(center), np.asarray(axes) / 2, rotation

    candidates = []
    for index, (points, inner_center, inner_axes, inner_rotation) in fits.items():
        parent = hierarchy[0, index, 3]
        if parent not in fits:
            continue
        outer_points, center, outer, rotation = fits[parent]
        if min(inner_axes) < 1 or min(outer) < 1:
            continue
        d = math.radians(inner_rotation - rotation)
        c, s = math.cos(d), math.sin(d)
        inner = np.hypot(inner_axes * c, inner_axes[::-1] * s)
        if np.linalg.norm(inner_center - center) > .04 * min(outer) or np.any(outer - inner < 2 * scale):
            continue
        try:
            fit = EzmLayout(dict(version=1, image_size=list(size), center=center.tolist(),
                                 inner=inner.tolist(), outer=outer.tolist(), rotation=rotation))
        except ValueError:
            continue
        # Reject broken contours and pairs that only resemble a ring at a few points.
        if any(np.quantile(np.abs(np.linalg.norm(((p - center) @ fit.axes) / radii, axis=1) - 1), .95) > .05
               for p, radii in ((points, inner), (outer_points, outer))):
            continue
        candidates.append(fit)
    if len(candidates) != 1:
        raise ValueError("Could not find one complete maze ring. Adjust the edges manually.")
    return candidates[0]
