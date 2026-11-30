"""Pure cv2 drawing helpers."""
from __future__ import annotations
import math
from typing import Iterable, Optional, Sequence, Tuple
import cv2, numpy as np
from .labels import KeypointSchema, rgb_to_bgr
SKELETON_COLOR_BGR=(0,90,255); TRAJECTORY_COLOR_BGR=(255,200,0); HEADING_COLOR_BGR=(80,255,80); CENTER_DOT_COLOR_BGR=(0,255,255)
def _ipt(x,y): return int(round(float(x))), int(round(float(y)))
def draw_pose(frame,kxy,kcf,schema:KeypointSchema,kpt_conf,show_points=True,show_skeleton=True,show_labels=False,point_radius=4):
    if frame is None or kxy is None: return
    n=min(len(kxy),schema.count); ok=np.ones(n,dtype=bool) if kcf is None else np.asarray(kcf[:n])>=float(kpt_conf)
    if show_skeleton:
        for ia,ib in schema.skeleton:
            if ia<n and ib<n and ok[ia] and ok[ib]:
                cv2.line(frame,_ipt(*kxy[ia][:2]),_ipt(*kxy[ib][:2]),SKELETON_COLOR_BGR,2,cv2.LINE_AA)
    if show_points:
        for i in range(n):
            if not ok[i]: continue
            x,y=kxy[i][:2]; c=rgb_to_bgr(schema.color(i)); px,py=_ipt(x,y)
            cv2.circle(frame,(px,py),point_radius,c,-1,cv2.LINE_AA)
            if show_labels: cv2.putText(frame,schema.labels[i],(px+6,py-6),cv2.FONT_HERSHEY_SIMPLEX,.42,c,1,cv2.LINE_AA)
def draw_bbox(frame,bbox,color_bgr=(0,220,255),thickness=2,label=""):
    if frame is None or bbox is None or len(bbox)<4: return
    x1,y1,x2,y2=(int(round(v)) for v in bbox[:4]); cv2.rectangle(frame,(x1,y1),(x2,y2),color_bgr,thickness,cv2.LINE_AA)
    if label: cv2.putText(frame,label,(x1+3,max(14,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,color_bgr,1,cv2.LINE_AA)
def draw_trajectory(frame,points:Iterable,max_len=200):
    if frame is None or points is None: return
    pts=list(points)[-max_len:]
    for a,b in zip(pts[:-1],pts[1:]):
        if a is not None and b is not None: cv2.line(frame,_ipt(*a[:2]),_ipt(*b[:2]),TRAJECTORY_COLOR_BGR,2,cv2.LINE_AA)
def draw_heading_arrow(frame,center:Optional[Sequence[float]],angle_deg:Optional[float],length=50):
    if frame is None or center is None or angle_deg is None: return
    x0,y0=float(center[0]),float(center[1]); r=math.radians(angle_deg); x1=x0+math.cos(r)*length; y1=y0+math.sin(r)*length
    cv2.arrowedLine(frame,_ipt(x0,y0),_ipt(x1,y1),HEADING_COLOR_BGR,3,cv2.LINE_AA,tipLength=.25)
