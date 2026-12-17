"""Performance helpers shared by tools."""
from __future__ import annotations
import time
from collections import deque
from threading import Lock
from typing import Optional
class FpsCounter:
    def __init__(self,window=30): self.window=max(2,int(window)); self._times=deque(maxlen=self.window)
    def tick(self): self._times.append(time.perf_counter())
    def fps(self):
        if len(self._times)<2:return 0.0
        dt=self._times[-1]-self._times[0]; return float(len(self._times)-1)/dt if dt>0 else 0.0
    def reset(self): self._times.clear()
class PaintThrottle:
    def __init__(self,hz=60.0): self.min_interval=1.0/max(1.0,hz); self._last=0.0
    def should_run(self):
        now=time.perf_counter()
        if now-self._last>=self.min_interval: self._last=now; return True
        return False
    def reset(self): self._last=0.0
class SharedModelRegistry:
    def __init__(self): self._lock=Lock(); self._models={}
    def get_or_load(self,path:str):
        from mouse_pose_suite.common.torch_compat import load_model as YOLO
        if not path:return None
        with self._lock:
            if path not in self._models:self._models[path]=YOLO(path)
            return self._models[path]
    def cached_paths(self):
        with self._lock:return list(self._models)
    def evict(self,path):
        with self._lock:self._models.pop(path,None)
    def evict_all(self):
        with self._lock:self._models.clear()
def detect_model_kpt_count(model)->Optional[int]:
    if model is None:return None
    try:
        k=getattr(model,"kpt_shape",None) or getattr(getattr(model,"model",None),"kpt_shape",None)
        if k:return int(k[0])
    except Exception:pass
    return 7 if getattr(model,"task",None)=="pose" else None
