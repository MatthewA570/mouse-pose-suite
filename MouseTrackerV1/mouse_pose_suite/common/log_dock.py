from __future__ import annotations
from collections import deque
from typing import Optional
from PyQt5.QtCore import pyqtSignal,QTimer
from PyQt5.QtWidgets import QApplication,QCheckBox,QDialog,QFrame,QHBoxLayout,QLabel,QPlainTextEdit,QPushButton,QSizePolicy,QVBoxLayout,QWidget
class ErrorDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent); self.setWindowTitle("Error"); self.setModal(False); self.resize(820,520); self.setSizeGripEnabled(True)
        v=QVBoxLayout(self); v.setContentsMargins(14,14,14,14); v.setSpacing(8)
        self.header=QLabel(""); self.header.setStyleSheet("color:#e25555;font-weight:700;font-size:14px;"); self.header.setWordWrap(True); v.addWidget(self.header)
        self.body=QPlainTextEdit(); self.body.setReadOnly(True); self.body.setObjectName("logDockView"); self.body.setLineWrapMode(QPlainTextEdit.NoWrap); v.addWidget(self.body,1)
        row=QHBoxLayout(); self.btn_copy=QPushButton("Copy"); self.btn_copy.clicked.connect(self._copy); close=QPushButton("Close"); close.setObjectName("primary"); close.clicked.connect(self.accept); row.addStretch(1); row.addWidget(self.btn_copy); row.addWidget(close); v.addLayout(row)
    def set_error(self,header,body): self.header.setText(header); self.body.setPlainText(body); self.body.verticalScrollBar().setValue(0)
    def _copy(self): QApplication.clipboard().setText(f"{self.header.text()}\n{self.body.toPlainText()}"); self.btn_copy.setText("Copied ✓"); QTimer.singleShot(1200,lambda:self.btn_copy.setText("Copy"))
class LogDock(QFrame):
    requestExpand=pyqtSignal(bool)
    def __init__(self,max_lines=2000,parent=None):
        super().__init__(parent); self.setObjectName("logDock"); self._buffer=deque(maxlen=int(max_lines)); self._expanded=False; self._error_dialog:Optional[ErrorDialog]=None
        v=QVBoxLayout(self); v.setContentsMargins(0,0,0,0); v.setSpacing(0); head=QWidget(); head.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed); h=QHBoxLayout(head); h.setContentsMargins(0,0,6,0); h.setSpacing(6)
        self.btn_toggle=QPushButton("▸  Logs"); self.btn_toggle.setObjectName("logDockHandle"); self.btn_toggle.clicked.connect(self.toggle_expanded); self.btn_toggle.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed); h.addWidget(self.btn_toggle,1)
        self.last_msg=QLabel("Ready"); h.addWidget(self.last_msg,3); self.chk_errors=QCheckBox("Errors only"); self.chk_errors.toggled.connect(self._refresh_view); h.addWidget(self.chk_errors); self.chk_autopopup=QCheckBox("Popup on error"); self.chk_autopopup.setChecked(True); h.addWidget(self.chk_autopopup)
        c=QPushButton("Copy all"); c.clicked.connect(lambda:QApplication.clipboard().setText(self.body.toPlainText())); h.addWidget(c); cl=QPushButton("Clear"); cl.clicked.connect(self.clear); h.addWidget(cl); v.addWidget(head)
        self.body=QPlainTextEdit(); self.body.setObjectName("logDockView"); self.body.setReadOnly(True); self.body.setLineWrapMode(QPlainTextEdit.NoWrap); self.body.setMinimumHeight(160); self.body.hide(); v.addWidget(self.body,1); self.setMinimumHeight(28); self.setMaximumHeight(28)
    def bind_to(self,hub): hub.line.connect(self._on_line)
    def clear(self): self._buffer.clear(); self.body.clear(); self.last_msg.setText("Cleared")
    def set_expanded(self,on):
        self._expanded=bool(on); self.body.setVisible(self._expanded); self.btn_toggle.setText("▾  Logs" if self._expanded else "▸  Logs"); self.setMinimumHeight(160 if self._expanded else 28); self.setMaximumHeight(420 if self._expanded else 28); self.requestExpand.emit(self._expanded)
    def toggle_expanded(self): self.set_expanded(not self._expanded)
    def _on_line(self,text,level="info"):
        self._buffer.append((level,text)); self._render_one(level,text); first=(text or "").splitlines()[0] if text else ""; self.last_msg.setText(f"[{level}] {first[:200]}")
        if level=="error" and self.chk_autopopup.isChecked(): self._popup_error(first,text)
    def _render_one(self,level,text):
        if self.chk_errors.isChecked() and level!="error": return
        prefix={"error":"✖ ","warning":"! ","ok":"✓ "}.get(level,"  "); self.body.appendPlainText(prefix+str(text)); self.body.verticalScrollBar().setValue(self.body.verticalScrollBar().maximum())
    def _refresh_view(self): self.body.clear(); [self._render_one(l,t) for l,t in self._buffer]
    def _popup_error(self,header,body):
        if self._error_dialog is None:self._error_dialog=ErrorDialog(self.window())
        self._error_dialog.set_error(header,body); self._error_dialog.show(); self._error_dialog.raise_(); self._error_dialog.activateWindow()
