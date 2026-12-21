from __future__ import annotations

from collections import deque
from typing import Optional

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .icons import icon


class ErrorDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Error")
        self.setModal(False)
        self.resize(820, 520)
        self.setSizeGripEnabled(True)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(8)
        self.header = QLabel("")
        self.header.setStyleSheet("color:#a43926;font-weight:700;font-size:14px;")
        self.header.setTextFormat(Qt.TextFormat.PlainText)
        self.header.setWordWrap(True)
        v.addWidget(self.header)
        self.body = QPlainTextEdit()
        self.body.setReadOnly(True)
        self.body.setObjectName("logDockView")
        self.body.setLineWrapMode(QPlainTextEdit.NoWrap)
        v.addWidget(self.body, 1)
        row = QHBoxLayout()
        self.btn_copy = QPushButton("Copy")
        self.btn_copy.clicked.connect(self._copy)
        close = QPushButton("Close")
        close.setObjectName("primary")
        close.clicked.connect(self.accept)
        row.addStretch(1)
        row.addWidget(self.btn_copy)
        row.addWidget(close)
        v.addLayout(row)

    def set_error(self, header, body):
        self.header.setText(header)
        self.body.setPlainText(body)
        if bar := self.body.verticalScrollBar():
            bar.setValue(0)

    def _copy(self):
        if not (clipboard := QApplication.clipboard()):
            return
        clipboard.setText(f"{self.header.text()}\n{self.body.toPlainText()}")
        self.btn_copy.setText("Copied")
        QTimer.singleShot(1200, lambda: self.btn_copy.setText("Copy"))


class LogDock(QFrame):
    requestExpand = pyqtSignal(bool)

    def __init__(self, max_lines=2000, parent=None):
        super().__init__(parent)
        self.setObjectName("logDock")
        self._buffer = deque(maxlen=int(max_lines))
        self._expanded = False
        self._error_dialog: Optional[ErrorDialog] = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        head = QWidget()
        head.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        h = QHBoxLayout(head)
        h.setSpacing(8)
        self.btn_toggle = QPushButton(icon("log"), "Log")
        self.btn_toggle.setObjectName("logDockHandle")
        self.btn_toggle.clicked.connect(self.toggle_expanded)
        self.btn_toggle.setCheckable(True)
        h.addWidget(self.btn_toggle)
        self.last_msg = QLabel("Ready")
        self.last_msg.setTextFormat(Qt.TextFormat.PlainText)
        self.last_msg.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        h.addWidget(self.last_msg, 1)
        self.chk_errors = QCheckBox("Errors only")
        self.chk_errors.toggled.connect(self._refresh_view)
        h.addWidget(self.chk_errors)
        self.chk_autopopup = QCheckBox("Popup on error")
        self.chk_autopopup.setChecked(True)
        h.addWidget(self.chk_autopopup)
        c = QPushButton("Copy all")
        c.clicked.connect(self._copy_log)
        h.addWidget(c)
        cl = QPushButton("Clear")
        cl.clicked.connect(self.clear)
        h.addWidget(cl)
        h.setContentsMargins(8, 4, 8, 4)
        v.addWidget(head)
        self._actions = [self.chk_errors, self.chk_autopopup, c, cl]
        self.body = QPlainTextEdit()
        self.body.setObjectName("logDockView")
        self.body.setReadOnly(True)
        self.body.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.body.setFixedHeight(142)
        v.addWidget(self.body)
        self.set_expanded(False)

    def bind_to(self, hub):
        hub.line.connect(self._on_line)

    def _copy_log(self):
        if clipboard := QApplication.clipboard():
            clipboard.setText(self.body.toPlainText())

    def clear(self):
        self._buffer.clear()
        self.body.clear()
        self.last_msg.setText("Cleared")
        self.last_msg.setToolTip("")

    def set_expanded(self, on):
        self._expanded = bool(on)
        self.body.setVisible(self._expanded)
        self.btn_toggle.setChecked(self._expanded)
        for action in self._actions:
            action.setVisible(self._expanded)
        self.requestExpand.emit(self._expanded)

    def toggle_expanded(self):
        self.set_expanded(not self._expanded)

    def _on_line(self, text, level="info"):
        self._buffer.append((level, text))
        self._render_one(level, text)
        first = (text or "").splitlines()[0] if text else ""
        self.last_msg.setText(f"[{level}] {first[:200]}")
        self.last_msg.setToolTip(first)
        if level == "error" and self.chk_autopopup.isChecked():
            self._popup_error(first, text)

    def _render_one(self, level, text):
        if self.chk_errors.isChecked() and level != "error":
            return
        prefix = f"[{level}] "
        self.body.appendPlainText(prefix + str(text))
        if bar := self.body.verticalScrollBar():
            bar.setValue(bar.maximum())

    def _refresh_view(self):
        self.body.clear()
        for level, text in self._buffer:
            self._render_one(level, text)

    def _popup_error(self, header, body):
        if self._error_dialog is None:
            self._error_dialog = ErrorDialog(self.window())
        self._error_dialog.set_error(header, body)
        self._error_dialog.show()
        self._error_dialog.raise_()
        self._error_dialog.activateWindow()
