from __future__ import annotations

import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from ...common.files import atomic_text, reject_link
from ..label_editor.mujan_io import get_bbox, get_point, get_visibility, mouse_keys, record_labels


@dataclass
class ExportSample:
    image_path: Path
    record: dict


def _fit_keypoints(record: dict, mouse_key: str, count: int):
    pts=[]
    labels=record_labels(record)
    for i in range(count):
        pt=get_point(record,mouse_key,i) if i < len(labels) else None
        pts.append(pt)
    return pts


def _bbox_for_points(points, w, h, padding):
    good=[p for p in points if p is not None]
    if not good:return None
    xs=[p[0] for p in good]; ys=[p[1] for p in good]
    x1=max(0.0,min(xs)-padding); y1=max(0.0,min(ys)-padding); x2=min(float(w),max(xs)+padding); y2=min(float(h),max(ys)+padding)
    if x2<=x1 or y2<=y1:return None
    return x1,y1,x2,y2


def _yolo_line(record, mouse_key, keypoint_count, padding):
    w=float(record.get("width") or 0); h=float(record.get("height") or 0)
    if w<=0 or h<=0:return None
    pts=_fit_keypoints(record,mouse_key,keypoint_count)
    for pt in pts:
        if pt is not None and not (all(math.isfinite(v) for v in pt) and 0 <= pt[0] <= w and 0 <= pt[1] <= h):
            raise ValueError("Keypoint is outside image bounds or non-finite")
    bb=get_bbox(record,mouse_key) or _bbox_for_points(pts[:7],w,h,padding)
    if bb is None:return None
    x1,y1,x2,y2=bb; cx=(x1+x2)/(2*w); cy=(y1+y2)/(2*h); bw=(x2-x1)/w; bh=(y2-y1)/h
    vals=["0",f"{cx:.8f}",f"{cy:.8f}",f"{bw:.8f}",f"{bh:.8f}"]
    for i, pt in enumerate(pts):
        visibility = get_visibility(record, mouse_key, i) if i < len(record_labels(record)) else 0
        if visibility and pt is None:
            raise ValueError("Labeled keypoint is missing coordinates")
        if pt is None: vals += ["0","0","0"]
        else: vals += [f"{pt[0]/w:.8f}",f"{pt[1]/h:.8f}",str(visibility)]
    return " ".join(vals)


def export_yolo_pose(samples: Sequence[ExportSample], output_dir: str|Path, train_ratio: float=.7, val_ratio: float=.2, test_ratio: float=.1, keypoint_count: int=7, padding: float=8.0, skip_empty: bool=True, seed: int=42):
    if keypoint_count not in (7,9): raise ValueError("keypoint_count must be 7 or 9")
    total=float(train_ratio+val_ratio+test_ratio)
    if total<=0: raise ValueError("Split ratios must sum to > 0")
    train_ratio,val_ratio,test_ratio=(train_ratio/total,val_ratio/total,test_ratio/total)
    out=Path(output_dir).expanduser().resolve(); out.mkdir(parents=True,exist_ok=True)
    usable=[]
    for s in samples:
        if s.image_path.is_symlink(): raise ValueError("Linked frame file")
        if not s.image_path.is_file():continue
        if "observation" in s.record:
            if not s.record.get("reviewed") or s.record["observation"] in ("uncertain", "hidden"):
                continue
            if s.record["observation"] == "absent" and mouse_keys(s.record):
                raise ValueError("Confirmed absent frame still contains an animal annotation")
        lines=[]
        for mk in mouse_keys(s.record):
            line=_yolo_line(s.record,mk,keypoint_count,float(padding))
            if line:lines.append(line)
        if mouse_keys(s.record) and not lines:
            raise ValueError("Animal annotations produced no valid detection box")
        if lines or (not skip_empty and ("observation" not in s.record or s.record["observation"] == "absent")):
            usable.append((s,lines))
    rnd=random.Random(seed); rnd.shuffle(usable); n=len(usable); nt=int(round(n*train_ratio)); nv=int(round(n*val_ratio)); nt=min(nt,n); nv=min(nv,n-nt)
    if any("split" in s.record for s, _ in usable):
        if any(s.record.get("split") not in ("train", "val", "test") for s, _ in usable):
            raise ValueError("Every sample must have a valid explicit split")
        assigned=[(s.record["split"], (s, lines)) for s, lines in usable]
    else:
        assigned=[("train",x) for x in usable[:nt]] + [("val",x) for x in usable[nt:nt+nv]] + [("test",x) for x in usable[nt+nv:]]
    counts={"train":0,"val":0,"test":0}
    for split,(sample,lines) in assigned:
        img_dir=reject_link(out/"images"/split); lab_dir=reject_link(out/"labels"/split); img_dir.mkdir(parents=True,exist_ok=True); lab_dir.mkdir(parents=True,exist_ok=True)
        name=sample.image_path.name; dst=img_dir/name; stem=Path(name).stem; k=1
        while dst.exists() or (lab_dir/(dst.stem+".txt")).exists(): dst=img_dir/f"{stem}_{k:03d}{sample.image_path.suffix}"; k+=1
        shutil.copy2(sample.image_path,reject_link(dst))
        with atomic_text(lab_dir/(dst.stem+".txt")) as f:
            f.writelines(line+"\n" for line in lines)
        counts[split]+=1
    yaml=(f'path: "{out.as_posix()}"\ntrain: images/train\nval: images/val\ntest: images/test\n'
          f'kpt_shape: [{keypoint_count}, 3]\n'
          'names:\n  0: mouse\n')
    with atomic_text(out/"data.yaml") as f:
        f.write(yaml)
    return {"output":str(out),"counts":counts,"total":sum(counts.values()),"keypoints":keypoint_count}
