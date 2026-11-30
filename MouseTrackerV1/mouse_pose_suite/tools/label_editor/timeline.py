from __future__ import annotations
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QSlider, QWidget
from PyQt5.QtCore import Qt

class FrameTimeline(QWidget):
    frameChanged = pyqtSignal(int)
    def __init__(self,parent=None):
        super().__init__(parent); row=QHBoxLayout(self); row.setContentsMargins(0,0,0,0)
        self.label=QLabel("0 / 0"); self.slider=QSlider(Qt.Horizontal); self.slider.setRange(0,0); self.slider.valueChanged.connect(self._changed); row.addWidget(self.slider,1); row.addWidget(self.label)
    def set_count(self,n):
        n=max(0,int(n)); self.slider.setRange(0,max(0,n-1)); self._changed(self.slider.value())
    def set_frame(self,i): self.slider.setValue(int(i))
    def _changed(self,v): self.label.setText(f"{v+1} / {self.slider.maximum()+1 if self.slider.maximum()>=0 else 0}"); self.frameChanged.emit(int(v))
