from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional

from ..label_editor.mujan_io import bbox_from_record, mouse_keys, visible_points


@dataclass
class OutlierSettings:
    jump_distance: float = 120.0
    min_bbox_area: float = 25.0
    max_bbox_area: float = 1.0e9
    frame_anomaly: float = 180.0


def _center(record: dict):
    pts=[]
    for key in mouse_keys(record): pts.extend((x,y) for _,x,y in visible_points(record,key))
    if not pts:return None
    return sum(x for x,_ in pts)/len(pts), sum(y for _,y in pts)/len(pts)


def detect_outlier_indices(records: List[dict], settings: OutlierSettings) -> List[int]:
    out=set(); prev_center=None
    for i,rec in enumerate(records):
        bb=bbox_from_record(rec)
        c=_center(rec)
        if bb is None:
            out.add(i); prev_center=c; continue
        x1,y1,x2,y2=bb; area=max(0.0,x2-x1)*max(0.0,y2-y1)
        if area < settings.min_bbox_area or area > settings.max_bbox_area: out.add(i)
        if prev_center is not None and c is not None:
            d=math.hypot(c[0]-prev_center[0],c[1]-prev_center[1])
            if d > settings.jump_distance: out.add(i)
        if 0 < i < len(records)-1 and c is not None:
            cp=_center(records[i-1]); cn=_center(records[i+1])
            if cp is not None and cn is not None:
                expected=((cp[0]+cn[0])/2.0,(cp[1]+cn[1])/2.0)
                if math.hypot(c[0]-expected[0],c[1]-expected[1]) > settings.frame_anomaly: out.add(i)
        prev_center=c
    return sorted(out)
