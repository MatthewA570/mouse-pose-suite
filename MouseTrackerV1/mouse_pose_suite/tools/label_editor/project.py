from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ...common.files import reject_link
from .mujan_io import frame_path, atomic_save_annotations, load_annotations, record_filename

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class ProjectItem:
    item_id: str
    path: Path
    frames_dir: Path
    annotations_path: Path
    records: List[dict]

    def image_path(self, record: dict, index: int = 0) -> Path:
        name = record_filename(record)
        if name:
            p = frame_path(self.frames_dir, record)
            if p.exists():
                return p
        images = sorted((p for p in self.frames_dir.iterdir() if not p.is_symlink() and p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=lambda p: p.name.lower()) if self.frames_dir.is_dir() else []
        if images:
            return images[min(max(index, 0), len(images) - 1)]
        return self.frames_dir / name

    def save(self) -> None:
        atomic_save_annotations(self.annotations_path, self.records)


class LabelProject:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.items: List[ProjectItem] = []
        self.reload()

    def reload(self) -> None:
        self.items = []
        candidates = []
        items_dir = self.root / "items"
        if items_dir.is_dir():
            candidates = [p for p in items_dir.iterdir() if p.is_dir()]
        elif (self.root / "frames").is_dir() and (self.root / "annotations.json").is_file():
            candidates = [self.root]
        for p in sorted(candidates, key=lambda x: x.name.lower()):
            frames = p / "frames"
            ann = p / "annotations.json"
            if frames.is_dir() and ann.is_file():
                reject_link(frames)
                records = load_annotations(reject_link(ann))
                for record in records:
                    frame_path(frames, record)
                self.items.append(ProjectItem(p.name, p, frames, ann, records))

    def save_all(self) -> None:
        for item in self.items:
            item.save()
