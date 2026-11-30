from __future__ import annotations
from typing import Dict, List
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QButtonGroup,QFrame,QHBoxLayout,QPushButton,QSizePolicy
class TopTabs(QFrame):
    toolSelected=pyqtSignal(str); helpRequested=pyqtSignal()
    def __init__(self,tools:List,parent=None):
        super().__init__(parent); self.setObjectName("topTabs"); self.setFixedHeight(46)
        row=QHBoxLayout(self); row.setContentsMargins(8,0,8,0); row.setSpacing(2)
        self._buttons:Dict[str,QPushButton]={}; self._group=QButtonGroup(self); self._group.setExclusive(True); last=None
        for t in tools:
            if last is not None and t.section!=last:
                sep=QFrame(); sep.setObjectName("tabSeparator"); sep.setFrameShape(QFrame.VLine); row.addWidget(sep)
            last=t.section
            btn=QPushButton(f"{t.icon}  {t.title}"); btn.setObjectName("tabItem"); btn.setCheckable(True); btn.setToolTip(f"{t.title} — {t.description}"); btn.setSizePolicy(QSizePolicy.Preferred,QSizePolicy.Expanding)
            btn.clicked.connect(lambda _checked=False,k=t.key:self.toolSelected.emit(k)); self._group.addButton(btn); self._buttons[t.key]=btn; row.addWidget(btn)
        row.addStretch(1); self.help_btn=QPushButton("?"); self.help_btn.setObjectName("helpButton"); self.help_btn.setFixedSize(32,30); self.help_btn.setToolTip("Keyboard shortcuts (F1)"); self.help_btn.clicked.connect(self.helpRequested.emit); row.addWidget(self.help_btn)
    def select(self,key):
        b=self._buttons.get(key)
        if b is not None and not b.isChecked(): b.setChecked(True)
