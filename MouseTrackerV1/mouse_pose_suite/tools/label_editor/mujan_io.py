from __future__ import annotations

import copy
import math
import json
from ...common.files import atomic_text, reject_link
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _records_from_payload(payload) -> List[dict]:
    if isinstance(payload, dict):
        for key in ("annotations", "records", "items", "frames"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list) or not all(isinstance(r, dict) for r in payload):
        raise ValueError("Expected a list of annotation records")
    return payload


def load_annotations(path: str | Path) -> List[dict]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return _records_from_payload(payload)


def atomic_save_annotations(path: str | Path, records: Sequence[dict]) -> None:
    """Atomically persist MUJAN records as the canonical top-level list."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(path) as f:
        json.dump(list(records), f, ensure_ascii=False, indent=2)


def record_filename(record: dict) -> str:
    name = record.get("filename") or record.get("image") or record.get("file_name") or ""
    if not isinstance(name, str) or name in (".", "..") or any(c in name for c in "/\\:\0\r\n"):
        raise ValueError(f"Expected a frame filename, got {name!r}")
    return name


def frame_path(frames: Path, record: dict) -> Path:
    return reject_link(frames / record_filename(record))


def record_labels(record: dict) -> List[str]:
    labels = record.get("labels")
    if isinstance(labels, list):
        return [str(x) for x in labels]
    coords = record.get("coords") or {}
    if isinstance(coords, dict):
        for mouse in coords.values():
            if isinstance(mouse, dict):
                xs = mouse.get("x") or mouse.get("XS_coords") or []
                if isinstance(xs, list) and xs:
                    return [f"keypoint {i+1}" for i in range(len(xs))]
    return []


def mouse_keys(record: dict) -> List[str]:
    coords = record.get("coords")
    if not isinstance(coords, dict):
        return []
    return sorted((str(k) for k, v in coords.items() if isinstance(v, dict)), key=_natural_mouse_key)


def _natural_mouse_key(name: str):
    digits = "".join(c for c in name if c.isdigit())
    return (name.rstrip("0123456789").lower(), int(digits) if digits else 0, name.lower())


def next_mouse_key(record: dict) -> str:
    used = set(mouse_keys(record))
    i = 1
    while f"mouse{i}" in used:
        i += 1
    return f"mouse{i}"


def ensure_mouse(record: dict, mouse_key: str, n: Optional[int] = None) -> dict:
    coords = record.setdefault("coords", {})
    if not isinstance(coords, dict):
        coords = record["coords"] = {}
    labels = record_labels(record)
    n = int(n if n is not None else len(labels))
    n = max(0, n)
    mouse = coords.get(mouse_key)
    if not isinstance(mouse, dict):
        mouse = coords[mouse_key] = {"x": [None] * n, "y": [None] * n}
    xs = mouse.get("x")
    ys = mouse.get("y")
    if not isinstance(xs, list):
        xs = mouse["x"] = []
    if not isinstance(ys, list):
        ys = mouse["y"] = []
    while len(xs) < n:
        xs.append(None)
    while len(ys) < n:
        ys.append(None)
    if len(xs) > n and n > 0:
        del xs[n:]
    if len(ys) > n and n > 0:
        del ys[n:]
    if "visibility" in mouse:
        mouse["visibility"] = (mouse["visibility"] + [0] * n)[:n]
    return mouse


def get_point(record: dict, mouse_key: str, index: int) -> Optional[Tuple[float, float]]:
    try:
        mouse = (record.get("coords") or {})[mouse_key]
        if "visibility" in mouse and mouse["visibility"][index] == 0:
            return None
        xs, ys = mouse.get("x") or [], mouse.get("y") or []
        x, y = xs[index], ys[index]
        if x is None or y is None:
            return None
        x, y = float(x), float(y)
        return x, y
    except Exception:
        return None


def set_point(record: dict, mouse_key: str, index: int, point: Optional[Tuple[float, float]]) -> None:
    labels = record_labels(record)
    n = max(len(labels), index + 1)
    mouse = ensure_mouse(record, mouse_key, n)
    if point is None:
        mouse["x"][index] = None
        mouse["y"][index] = None
    else:
        mouse["x"][index] = float(point[0])
        mouse["y"][index] = float(point[1])
    if "visibility" in mouse:
        mouse["visibility"][index] = 0 if point is None else (mouse["visibility"][index] or 2)


def get_visibility(record: dict, mouse_key: str, index: int) -> int:
    mouse = record["coords"][mouse_key]
    visibility = mouse.get("visibility")
    if visibility is None:
        return 2 if get_point(record, mouse_key, index) is not None else 0
    if len(visibility) != len(mouse["x"]) or any(v not in (0, 1, 2) for v in visibility):
        raise ValueError("Visibility must have one value (0, 1, or 2) per keypoint")
    return visibility[index]


def set_visibility(record: dict, mouse_key: str, index: int, value: int) -> None:
    if value not in (0, 1, 2):
        raise ValueError("Invalid keypoint visibility")
    mouse = record["coords"][mouse_key]
    if value and get_point(record, mouse_key, index) is None:
        raise ValueError("Place the keypoint before marking it visible or occluded")
    if "visibility" not in mouse:
        mouse["visibility"] = [get_visibility(record, mouse_key, i) for i in range(len(mouse["x"]))]
    mouse["visibility"][index] = value
    if value == 0:
        set_point(record, mouse_key, index, None)


def get_bbox(record: dict, mouse_key: str):
    box = record["coords"][mouse_key].get("bbox")
    if box is None:
        return None
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("Box must contain four finite pixel coordinates")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= record["width"] and 0 <= y1 < y2 <= record["height"]):
        raise ValueError("Box must have positive area inside the image")
    return tuple(box)


def set_bbox(record: dict, mouse_key: str, box) -> None:
    mouse = record["coords"][mouse_key]
    previous = mouse.get("bbox")
    mouse["bbox"] = list(box) if box is not None else None
    try:
        get_bbox(record, mouse_key)
    except (ValueError, TypeError):
        mouse["bbox"] = previous
        raise


def copy_coords(record: dict) -> dict:
    coords = record.get("coords")
    return copy.deepcopy(coords if isinstance(coords, dict) else {})


def restore_coords(record: dict, coords: dict) -> None:
    record["coords"] = copy.deepcopy(coords)


def visible_points(record: dict, mouse_key: str) -> List[Tuple[int, float, float]]:
    labels = record_labels(record)
    out = []
    for i in range(len(labels)):
        pt = get_point(record, mouse_key, i)
        if pt is not None:
            out.append((i, pt[0], pt[1]))
    return out


def bbox_from_record(record: dict, padding: float = 0.0) -> Optional[Tuple[float, float, float, float]]:
    pts = []
    for key in mouse_keys(record):
        box = get_bbox(record, key)
        if box:
            pts.extend(((box[0], box[1]), (box[2], box[3])))
        else:
            pts.extend((x-padding, y-padding) for index, x, y in visible_points(record, key) if index < 7)
            pts.extend((x+padding, y+padding) for index, x, y in visible_points(record, key) if index < 7)
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    w = float(record.get("width") or 0)
    h = float(record.get("height") or 0)
    x1, y1 = min(xs), min(ys)
    x2, y2 = max(xs), max(ys)
    if w > 0:
        x1, x2 = max(0.0, x1), min(w, x2)
    if h > 0:
        y1, y2 = max(0.0, y1), min(h, y2)
    return x1, y1, x2, y2
