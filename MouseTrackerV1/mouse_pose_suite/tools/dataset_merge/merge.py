from __future__ import annotations

import copy
from ...common.files import atomic_text, reject_link
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2

from ..label_editor.mujan_io import atomic_save_annotations, load_annotations, mouse_keys, frame_path

IMAGE_EXTS={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}

@dataclass
class MergeConfig:
    project_dir: str
    output_dir: str
    resize_long_edge: int = 0
    skip_empty: bool = False
    allow_existing: bool = False
    write_splits: bool = True
    train_ratio: float = .8
    val_ratio: float = .1
    test_ratio: float = .1
    seed: int = 42


def _scale_record(record:dict,sx:float,sy:float,new_w:int,new_h:int)->dict:
    out=copy.deepcopy(record);out["width"]=int(new_w);out["height"]=int(new_h)
    coords=out.get("coords") or {}
    if isinstance(coords,dict):
        for mouse in coords.values():
            if not isinstance(mouse,dict):continue
            xs=mouse.get("x") or [];ys=mouse.get("y") or []
            for i,x in enumerate(xs):
                if x is not None:xs[i]=float(x)*sx
            for i,y in enumerate(ys):
                if y is not None:ys[i]=float(y)*sy
            if mouse.get("bbox") is not None:
                x1,y1,x2,y2=mouse["bbox"]
                mouse["bbox"]=[x1*sx,y1*sy,x2*sx,y2*sy]
    return out


def merge_project(cfg:MergeConfig,progress=None):
    root=Path(cfg.project_dir).expanduser().resolve();out=Path(cfg.output_dir).expanduser().resolve();items=root/"items"
    if not items.is_dir():raise FileNotFoundError(f"Project items folder not found: {items}")
    if out.exists() and any(out.iterdir()) and not cfg.allow_existing:raise FileExistsError("Output directory is not empty. Enable 'Allow existing output' to continue.")
    images_out=reject_link(out/"images");images_out.mkdir(parents=True,exist_ok=True)
    merged=[];renamed=0;seen=set();tasks=[]
    for item in sorted((p for p in items.iterdir() if p.is_dir()),key=lambda p:p.name.lower()):
        ann=item/"annotations.json";frames=item/"frames"
        if not ann.is_file() or not frames.is_dir():continue
        for ri,rec in enumerate(load_annotations(reject_link(ann))):
            if cfg.skip_empty and not mouse_keys(rec):continue
            src=frame_path(frames,rec)
            if not src.is_file():continue
            tasks.append((item.name,ri,src,rec))
    total=max(1,len(tasks))
    for n,(item_id,ri,src,rec) in enumerate(tasks,1):
        base=src.name;name=base
        if name.lower() in seen or (images_out/name).exists():
            stem,suf=Path(base).stem,Path(base).suffix;k=1
            while f"{stem}_{item_id}_{k:03d}{suf}".lower() in seen or (images_out/f"{stem}_{item_id}_{k:03d}{suf}").exists():k+=1
            name=f"{stem}_{item_id}_{k:03d}{suf}";renamed+=1
        seen.add(name.lower());dst=images_out/name
        reject_link(dst)
        out_rec=copy.deepcopy(rec);out_rec["filename"]=name
        if cfg.resize_long_edge and int(cfg.resize_long_edge)>0:
            img=cv2.imread(str(src),cv2.IMREAD_COLOR)
            if img is None:continue
            h,w=img.shape[:2];scale=float(cfg.resize_long_edge)/max(w,h)
            if scale<1.0 or scale>1.0:
                nw=max(1,int(round(w*scale)));nh=max(1,int(round(h*scale)));img=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
                if not cv2.imwrite(str(dst),img):
                    raise OSError(f"Could not write resized frame: {dst}")
                out_rec=_scale_record(out_rec,nw/w,nh/h,nw,nh)
            else:shutil.copy2(src,dst)
        else:shutil.copy2(src,dst)
        merged.append(out_rec)
        if progress:progress(n,total,f"Merging {n}/{total}")
    atomic_save_annotations(out/"annotations.json",merged)
    split_counts={}
    if cfg.write_splits:
        ratios=[max(0,float(cfg.train_ratio)),max(0,float(cfg.val_ratio)),max(0,float(cfg.test_ratio))];s=sum(ratios) or 1;ratios=[x/s for x in ratios];names=[r.get("filename","") for r in merged if r.get("filename")];rnd=random.Random(cfg.seed);rnd.shuffle(names);nt=int(round(len(names)*ratios[0]));nv=int(round(len(names)*ratios[1]));nt=min(nt,len(names));nv=min(nv,len(names)-nt);parts={"train":names[:nt],"val":names[nt:nt+nv],"test":names[nt+nv:]}
        for k,v in parts.items():
            with atomic_text(out/f"{k}.txt") as f:
                f.writelines(f"images/{x}\n" for x in v)
            split_counts[k]=len(v)
    return {"output":str(out),"records":len(merged),"renamed":renamed,"splits":split_counts}
