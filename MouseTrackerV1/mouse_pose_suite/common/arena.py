"""Open-field calibration and chronological measurements; no GUI/model dependency."""
from pathlib import Path
import csv
from .files import atomic_text
from .pose_csv import spreadsheet_cell
import json
import math
import cv2
import numpy as np


LAB_SIDE_CM = 91.0
LEGACY_LAB_SIDE_CM = 97.79  # Allow previously saved calibrations to keep their scale.

def ordered(points):
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    p = p[np.argsort(np.arctan2(p[:, 1]-p[:, 1].mean(), p[:, 0]-p[:, 0].mean()))]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


def background(video, with_segments=False, *, with_preview=False):
    cap = cv2.VideoCapture(str(video))
    try:
        w, h, n = [int(cap.get(x)) for x in (3, 4, 7)]
        if min(w, h, n) <= 0:
            raise ValueError('Cannot read video dimensions or frames.')
        frames = []
        scale = min(1., 960 / max(w, h))
        for i in np.linspace(0, n-1, min(25, n)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                frames.append(cv2.resize(frame, (round(w*scale), round(h*scale))))
        if not frames:
            raise ValueError('No readable frames.')
        median = np.median(frames, axis=0).astype(np.uint8)
        if with_segments:
            parts = [part for part in np.array_split(np.asarray(frames), 3) if len(part)]
            segments = [np.median(part, axis=0).astype(np.uint8) for part in parts]
            if with_preview:
                return median, (w, h), segments, [part[len(part)//2].copy() for part in parts]
            return median, (w, h), segments
        return median, (w, h)
    finally:
        cap.release()


def _table_gray(frame):
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (7, 7), 0)


def _tight_table_edges(gray):
    """Fit four independently supported light-to-dark transitions near the image margins."""
    h, w = gray.shape
    if min(h, w) < 40:
        return None
    lines = []
    for side, scan in enumerate((gray, gray[:, ::-1].T, gray[::-1], gray.T)):
        depth, width = scan.shape
        columns = np.linspace(.15 * width, .85 * width, 51).astype(int)
        band = scan[:round(.22 * depth), columns].astype(np.float32)
        gap = max(2, round(.006 * depth))
        contrast = band[:-gap] - band[gap:]
        peaks = contrast.argmax(axis=0)
        strong = contrast[peaks, np.arange(len(columns))] >= 20
        if strong.sum() < .65 * len(columns):
            return None
        points = np.float32(np.column_stack((columns, peaks + gap / 2)))
        vx, vy, x, y = cv2.fitLine(points[strong], cv2.DIST_WELSCH, 0, .01, .01).ravel()
        if abs(vy) > .2 * abs(vx):
            return None
        slope = vy / vx
        intercept = y - slope * x
        supported = strong & (abs(points[:, 1] - (slope * columns + intercept)) <= .012 * depth)
        if supported.mean() < .65 or not supported[:12].any() or not supported[-12:].any():
            return None
        # Convert the scan coordinates back to ax + by + c = 0 in source pixels.
        lines.append(((-slope, 1, -intercept), (1, slope, intercept - w + 1),
                      (slope, 1, intercept - h + 1), (1, -slope, -intercept))[side])
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    corners = np.float32(intersections[:, :2] / intersections[:, 2:])
    if np.any(corners < 0) or np.any(corners >= [w, h]) or not cv2.isContourConvex(corners):
        return None
    return corners


def _aligned_table_bounds(gray, dark_threshold):
    """Find near-axis rim evidence on all four sides of a nearly full frame."""
    if np.mean(gray <= dark_threshold) < .80 or min(gray.shape) < 100:
        return None
    margins = []
    for scan in (gray, gray[:, ::-1].T, gray[::-1], gray.T):
        depth, width = scan.shape
        columns = np.linspace(.15 * width, .85 * width, 51).astype(int)
        band = scan[:round(.065 * depth), columns].astype(np.float32)
        gap = max(2, round(.006 * depth))
        contrast = band[:-gap] - band[gap:]
        # Permit mild curvature of the rim across a narrow horizontal strip.
        nearby = cv2.dilate(contrast, np.ones((2 * gap + 1, 1), np.uint8))
        support = np.quantile(nearby, .25, axis=1)
        peak = int(support.argmax())
        if support[peak] < 25:
            return None
        margins.append(peak + gap / 2)
    top, right, bottom, left = margins
    h, w = gray.shape
    return np.float32([[left, top], [w-1-right, top], [w-1-right, h-1-bottom], [left, h-1-bottom]])


def detect(frame, expected=None):
    gray = _table_gray(frame)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not .08*w*h < area < .95*w*h:
            continue
        hull = cv2.convexHull(contour)
        poly = cv2.approxPolyDP(hull, .025*cv2.arcLength(hull, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        p = ordered(poly)
        if expected is not None:
            overlap, _ = cv2.intersectConvexConvex(expected, p)
            union = cv2.contourArea(expected) + cv2.contourArea(p) - overlap
            if overlap < .90 * union:
                continue
            p = min((np.roll(p, i, axis=0) for i in range(4)),
                    key=lambda points: np.linalg.norm(points - expected))
        if np.any(p[:, 0] <= 1) or np.any(p[:, 1] <= 1) or np.any(p[:, 0] >= w-2) or np.any(p[:, 1] >= h-2):
            continue
        if area / max(cv2.contourArea(hull), 1) >= .85:
            candidates.append((area, p))
    if not candidates and any(cv2.contourArea(c) > .55*w*h for c in contours):
        p = _tight_table_edges(gray)
        if p is not None:
            if expected is None:
                return p
            overlap, _ = cv2.intersectConvexConvex(expected, p)
            if overlap >= .90 * (cv2.contourArea(expected) + cv2.contourArea(p) - overlap):
                return min((np.roll(p, i, axis=0) for i in range(4)),
                           key=lambda points: np.linalg.norm(points - expected))
    candidates.sort(key=lambda x: x[0], reverse=True)
    if expected is not None and not candidates:
        raise ValueError('No dark tabletop matches the saved camera position and size. Review the four corners.')
    if not candidates or (len(candidates)>1 and candidates[1][0] > .7*candidates[0][0]):
        raise ValueError('Arena boundary is ambiguous. Place the four arena corners manually.')
    return candidates[0][1]


class Calibration:
    def __init__(self, data):
        self.data = dict(data)
        if self.data.get('version') != 1:
            raise ValueError('Unsupported arena calibration version.')
        self.size = np.asarray(self.data['image_size'], dtype=float)
        self.corners = np.asarray(self.data['corners'], dtype=np.float32)
        if self.size.shape != (2,) or self.corners.shape != (4, 2):
            raise ValueError('Calibration requires image_size [width, height] and four [x, y] corners.')
        self.width, self.height, self.border = [float(self.data[k]) for k in ('width_cm', 'height_cm', 'border_cm')]
        if self.data.get('preset') == 'lab' and (
            self.width != self.height or self.width not in (LAB_SIDE_CM, LEGACY_LAB_SIDE_CM)
        ):
            raise ValueError(
                f'Lab arena requires a {LAB_SIDE_CM:g} cm square or a {LEGACY_LAB_SIDE_CM:g} cm legacy square.'
            )
        if not np.isfinite([*self.size, *self.corners.ravel(), self.width, self.height, self.border]).all():
            raise ValueError('Calibration values must be finite.')
        if min(self.size) <= 0 or self.border <= 0 or min(self.width, self.height) <= 2*self.border:
            raise ValueError('Enter positive dimensions and a border smaller than half either dimension.')
        if not cv2.isContourConvex(self.corners) or abs(cv2.contourArea(self.corners)) < 4:
            raise ValueError('Corners must form a convex arena boundary in clockwise order.')
        if np.any(self.corners < 0) or np.any(self.corners >= self.size):
            raise ValueError('Corners must be inside the image.')
        self.matrix = cv2.getPerspectiveTransform(self.corners, np.float32([[0,0],[self.width,0],[self.width,self.height],[0,self.height]]))
        # NumPy's Accelerate inversion can exhaust a Qt worker thread's stack on macOS.
        invertible, self.inverse = cv2.invert(self.matrix)
        if not invertible:
            raise ValueError('Arena calibration matrix is singular; check the arena corners.')

    def scaled(self, size):
        size = np.asarray(size, float)
        if abs((size[0]/size[1])/(self.size[0]/self.size[1])-1) > .002:
            raise ValueError('Needs arena review: image aspect ratio changed.')
        return Calibration(dict(self.data, image_size=size.tolist(), corners=(self.corners*size/self.size).tolist()))

    def map(self, point):
        return cv2.perspectiveTransform(np.float32([[point]]), self.matrix)[0, 0]

    def grid_segments(self, spacing_cm):
        """Return physical grid lines as original-image pixel endpoints."""
        spacing = float(spacing_cm)
        if not math.isfinite(spacing) or spacing <= 0:
            raise ValueError('Grid spacing must be a positive, finite number of centimeters.')
        if spacing < (self.width + self.height) / 1000:
            raise ValueError('Grid exceeds 1,000 lines. Increase cell size.')
        counts = [math.ceil(length / spacing) for length in (self.width, self.height)]
        if sum(counts) + 2 > 1000:
            raise ValueError('Grid exceeds 1,000 lines. Increase cell size.')
        xs = [i * spacing for i in range(counts[0])] + [self.width]
        ys = [i * spacing for i in range(counts[1])] + [self.height]
        lines = [[[x, 0], [x, self.height]] for x in xs]
        lines += [[[0, y], [self.width, y]] for y in ys]
        return cv2.perspectiveTransform(np.float32(lines).reshape(-1, 1, 2), self.inverse).reshape(-1, 2, 2)

    def contains(self, point):
        return point is not None and np.isfinite(point).all() and cv2.pointPolygonTest(self.corners, tuple(map(float, point)), False) >= 0

    def polygons(self):
        b, w, h = self.border, self.width, self.height
        center = cv2.perspectiveTransform(np.float32([[[b,b],[w-b,b],[w-b,h-b],[b,h-b]]]), self.inverse)[0]
        return center, self.corners

    def layout(self):
        zones = []
        for i, (name, poly) in enumerate(zip(('Center', 'Periphery'), self.polygons())):
            x, y, w, h = cv2.boundingRect(poly)
            zones.append(dict(zone_id=f'arena-{i}', label=name, shape='polygon', bbox=[x,y,x+w,y+h], points=poly.tolist(), color=[60,220,120] if i==0 else [255,160,60], alpha=50, enabled=True, group_id='', group_name=''))
        return json.dumps(dict(version=1, zones=zones))

    def draw(self, frame):
        for name, poly in zip(('Center', 'Periphery'), self.polygons()):
            cv2.polylines(frame, [poly.astype(np.int32)], True, (70,220,80), 2)
            cv2.putText(frame, name, tuple(poly[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .6, (70,220,80), 2)
        return frame


class ArenaCrop:
    def __init__(self, calibration, padding_percent=10):
        if not 0 <= padding_percent <= 50:
            raise ValueError('Crop padding must be between 0 and 50 percent.')
        if cv2.contourArea(calibration.corners, oriented=True) <= 0:
            raise ValueError('Place arena corners clockwise, starting at the top left.')
        self.padding_percent = padding_percent
        self.full_frame = False
        if calibration.data.get('aligned_full_frame'):
            w, h = calibration.size
            lo = calibration.corners.min(axis=0)
            hi = calibration.corners.max(axis=0)
            margin = (hi - lo) * padding_percent / 100
            if np.all(lo <= margin) and np.all([w-1, h-1] - hi <= margin):
                self.full_frame = True
                self.size = (int(w), int(h))
                self.matrix = self.inverse = np.eye(3)
                return
        edges = np.linalg.norm(calibration.corners - np.roll(calibration.corners, -1, axis=0), axis=1)
        aspect = np.array([calibration.width, calibration.height])
        # Match the longest observed arena edge without upscaling the whole recording.
        inner = aspect / aspect.max() * edges.max()
        margin = inner * padding_percent / 100
        self.size = tuple(max(2, int(np.ceil(length)) + 1) for length in inner + 2 * margin)
        transform = np.array([[inner[0]/calibration.width, 0, margin[0]],
                              [0, inner[1]/calibration.height, margin[1]], [0, 0, 1]])
        self.matrix = transform @ calibration.matrix
        _, self.inverse = cv2.invert(self.matrix)
        w, h = self.size
        denominators = np.array([[0, 0, 1], [w-1, 0, 1], [w-1, h-1, 1], [0, h-1, 1]]) @ self.inverse[2]
        if np.min(denominators) * np.max(denominators) <= 0:
            raise ValueError('Crop extends beyond the perspective transform. Review the corners or reduce padding.')

    def apply(self, frame):
        if self.full_frame:
            return frame
        return cv2.warpPerspective(frame, self.matrix, self.size, borderValue=(114, 114, 114))

    def to_source(self, points):
        points = np.asarray(points, dtype=np.float32)
        if not points.size:
            return points
        return cv2.perspectiveTransform(points.reshape(-1, 1, 2), self.inverse).reshape(points.shape)


def check_crop_stability(segments, reference=None, expected=None):
    """Reject widespread shifts and recover a single partly obscured corner."""
    candidates = [] if reference is None else [reference]
    for segment in segments:
        try:
            candidate = detect(segment, expected)
        except ValueError:
            if reference is not None:
                raise
            continue
        limit = .02 * np.linalg.norm(segment.shape[1::-1])
        if candidates:
            # The first corner can differ between detections of a rotated tabletop.
            candidate = min((np.roll(candidate, shift, axis=0) for shift in range(4)),
                            key=lambda points: np.linalg.norm(points - candidates[0]))
        for previous in candidates:
            offsets = np.linalg.norm(candidate - previous, axis=1)
            if np.count_nonzero(offsets > limit) > 1 or offsets.max() > 3 * limit:
                raise ValueError('Arena boundary changes across the recording. Split the video at camera moves.')
        candidates.append(candidate)
    if reference is None or len(candidates) == 1:
        return reference
    points = np.asarray(candidates)
    corners = np.median(points, axis=0)
    spread = np.linalg.norm(points - corners, axis=2).max(axis=0)
    # Clipped corners move inward. Keep the farthest observation where estimates disagree.
    for index in np.flatnonzero(spread > .01 * np.linalg.norm(segments[0].shape[1::-1])):
        observations = points[:, index]
        corners[index] = observations[np.argmax(np.linalg.norm(observations - corners.mean(axis=0), axis=1))]
    return corners


def crop_calibration_for_video(video, approved=None, samples=None):
    frame, size, segments = samples or background(video, with_segments=True)
    if approved and approved.get('approved_source') == source_signature(video):
        check_crop_stability(segments)
        return Calibration(approved).scaled(size)
    expected = None
    if approved and approved.get('fixed_camera'):
        expected = Calibration(approved).scaled(size).corners * np.float32(np.asarray(frame.shape[1::-1]) / size)
    dimensions = approved or dict(preset='lab', width_cm=LAB_SIDE_CM, height_cm=LAB_SIDE_CM, border_cm=10)
    aspect = float(dimensions['width_cm']) / float(dimensions['height_cm'])
    aligned = None
    if abs((size[0] / size[1]) / aspect - 1) <= .002:
        # A nearly uniform tabletop can give different Otsu splits in individual thirds.
        gray = _table_gray(frame)
        threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        aligned = _aligned_table_bounds(gray, threshold)
    if aligned is not None:
        observed = [aligned]
        limit = .02 * np.linalg.norm(frame.shape[:2])
        for segment in segments:
            rim = _aligned_table_bounds(_table_gray(segment), threshold)
            if rim is None or any(np.max(np.linalg.norm(rim - prev, axis=1)) > limit for prev in observed):
                aligned = None
                break
            observed.append(rim)
    if aligned is not None and expected is not None:
        overlap, _ = cv2.intersectConvexConvex(expected, aligned)
        same_orientation = np.argmin(np.linalg.norm(aligned - expected[0], axis=1)) == 0
        if not same_orientation or overlap < .90 * (cv2.contourArea(expected) + cv2.contourArea(aligned) - overlap):
            aligned = None
    corners = aligned if aligned is not None else check_crop_stability(segments, detect(frame, expected), expected)
    return Calibration(dict(version=1, preset=dimensions.get('preset'), image_size=list(size),
                            **({'aligned_full_frame': True} if aligned is not None else {}),
                            corners=(corners * (np.asarray(size) / frame.shape[1::-1])).tolist(),
                            width_cm=dimensions['width_cm'], height_cm=dimensions['height_cm'],
                            border_cm=dimensions['border_cm']))


def validate_video(calibration, video, samples=None):
    frame, size, segments = samples or background(video, with_segments=True)
    cal = calibration.scaled(size)
    if cal.data.get('approved_source') == source_signature(video):
        return cal, frame
    expected = cal.corners * np.float32(np.asarray(frame.shape[1::-1]) / size) if cal.data.get('fixed_camera') else None
    for segment in segments:
        temporal = detect(segment, expected) * np.asarray(size)/np.asarray(segment.shape[1::-1])
        if np.max(np.linalg.norm(temporal-cal.corners, axis=1)) > .02*np.linalg.norm(size):
            raise ValueError('Needs arena review: boundary changes across the recording.')
    candidate = detect(frame, expected) * np.asarray(size)/np.asarray(frame.shape[1::-1])
    area, _ = cv2.intersectConvexConvex(cal.corners, candidate.astype(np.float32))
    union = abs(cv2.contourArea(cal.corners))+abs(cv2.contourArea(candidate.astype(np.float32)))-area
    if area/max(union, 1) < .90 or np.max(np.linalg.norm(candidate-cal.corners, axis=1)) > .02*np.linalg.norm(size):
        raise ValueError('Needs arena review: arena boundary differs from approved calibration.')
    return cal, frame


def source_signature(video):
    p = Path(video).resolve()
    stat = p.stat()
    return dict(path=str(p), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


class Measurements:
    def __init__(self, calibration, fps):
        self.cal = calibration
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Video FPS must be positive and finite.')
        self.dt = 1/float(fps)
        self.previous = None
        self.last_zone = None
        self.times = dict(Center=0., Periphery=0., Missing=0.)
        self.distance = self.valid_interval_duration = 0.
        self.transitions = 0

    def update(self, point):
        if not self.cal.contains(point):
            self.previous = self.last_zone = None
            self.times['Missing'] += self.dt
            return [float('nan'), float('nan'), float('nan'), 0., 'Missing']
        current = self.cal.map(point)
        step = 0.
        speed = float('nan')
        if self.previous is not None:
            current = .75*self.previous + .25*current
            step = float(np.linalg.norm(current-self.previous))
            self.distance += step
            self.valid_interval_duration += self.dt
            speed = step/self.dt
        x, y = map(float, current)
        b = self.cal.border
        eps = 1e-5
        zone = 'Center' if b-eps <= x <= self.cal.width-b+eps and b-eps <= y <= self.cal.height-b+eps else 'Periphery'
        if self.last_zone is not None and self.last_zone != zone:
            self.transitions += 1
        self.times[zone] += self.dt
        self.previous, self.last_zone = current, zone
        return [x, y, speed, step, zone]

    def summary(self):
        c, p, m = [self.times[k] for k in ('Center','Periphery','Missing')]
        return dict(analyzed_sec=c+p+m, valid_sec=c+p, missing_sec=m, center_sec=c, periphery_sec=p, center_percent=100*c/(c+p) if c+p else '', periphery_percent=100*p/(c+p) if c+p else '', transitions=self.transitions, distance_cm=self.distance, mean_speed_cm_s=self.distance/self.valid_interval_duration if self.valid_interval_duration else '')


def write_summary(path, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path)
    with atomic_text(path) as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writerow({key: spreadsheet_cell(key) for key in keys})
        for row in rows:
            writer.writerow({key: spreadsheet_cell(value) for key, value in row.items()})
