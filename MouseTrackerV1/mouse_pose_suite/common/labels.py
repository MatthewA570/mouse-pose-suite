"""Mouse keypoint schemas used across the suite."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
_BASE_POINT_COLORS = [
    (255,255,0),(255,0,255),(0,255,0),(0,255,255),(255,128,0),(0,128,255),(255,0,0),(180,180,180),(255,255,255)
]
@dataclass(frozen=True)
class KeypointSchema:
    name: str; count: int; labels: Tuple[str,...]; skeleton: Tuple[Tuple[int,int],...]; colors: Tuple[Tuple[int,int,int],...]
    @property
    def name_to_idx(self) -> Dict[str,int]: return {n:i for i,n in enumerate(self.labels)}
    def color(self, idx:int): return self.colors[idx] if 0 <= idx < len(self.colors) else (200,200,200)
SCHEMA_7 = KeypointSchema("7-point",7,("nose tip","right ear","left ear","neck","right side body","left side body","tail base"),((0,1),(0,2),(1,3),(2,3),(3,4),(3,5),(4,5),(4,6),(5,6)),tuple(_BASE_POINT_COLORS[:7]))
SCHEMA_9 = KeypointSchema("9-point",9,SCHEMA_7.labels+("middle tail","end tail"),SCHEMA_7.skeleton+((6,7),(7,8)),tuple(_BASE_POINT_COLORS[:9]))
SCHEMAS={7:SCHEMA_7,9:SCHEMA_9}; DEFAULT_SCHEMA=SCHEMA_7

def detect_schema_from_kpt_count(n: Optional[int]) -> KeypointSchema:
    if n is None: return DEFAULT_SCHEMA
    n=int(n)
    return SCHEMAS[n] if n in SCHEMAS else (SCHEMA_9 if n>=8 else SCHEMA_7)

def _len_from_mouse(mouse):
    if not isinstance(mouse,dict): return 0
    xs = mouse.get("x") or mouse.get("XS_coords") or mouse.get("xs") or []
    return len(xs) if hasattr(xs,"__len__") else 0

def detect_schema_from_records(records: Sequence) -> KeypointSchema:
    for rec in records or []:
        if not isinstance(rec,dict): continue
        coords=rec.get("coords")
        if isinstance(coords,dict):
            for m in coords.values():
                n=_len_from_mouse(m)
                if n in SCHEMAS: return SCHEMAS[n]
        mice=rec.get("mice")
        if isinstance(mice,list):
            for m in mice:
                n=_len_from_mouse(m)
                if n in SCHEMAS: return SCHEMAS[n]
        for m in rec.get("Object_information",[]) or []:
            n=_len_from_mouse(m)
            if n in SCHEMAS: return SCHEMAS[n]
        for det in rec.get("detections",[]) or []:
            k=det.get("keypoints_xyc") or []
            if len(k) in SCHEMAS: return SCHEMAS[len(k)]
    return DEFAULT_SCHEMA


def model_keypoint_count(model) -> Optional[int]:
    shape = getattr(getattr(model, "model", None), "kpt_shape", None)
    return int(shape[0]) if shape else None


def require_supported_keypoints(count: int) -> None:
    if count not in SCHEMAS:
        raise ValueError(
            f"This model predicts {count} keypoints. Mouse Pose Suite needs a mouse pose model "
            "with 7 or 9 keypoints in the suite order."
        )


def schema_choice_label(schema): return schema.name
def rgb_to_bgr(rgb): r,g,b=rgb; return int(b),int(g),int(r)
def schema_colors_bgr(schema): return [rgb_to_bgr(c) for c in schema.colors]
def make_mouse_name(idx:int): return f"Mouse #{int(idx)+1}"
