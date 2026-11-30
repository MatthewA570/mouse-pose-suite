from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from PyQt5.QtCore import QObject, QSettings, pyqtSignal
from .common.perf import SharedModelRegistry

@dataclass
class HandoffPayload:
    target_tool: str
    data: Dict[str, Any] = field(default_factory=dict)

class LogHub(QObject):
    line = pyqtSignal(str, str)
    def write(self, text: str, level: str = "info") -> None:
        self.line.emit(str(text), str(level or "info"))

class HandoffBus(QObject):
    requested = pyqtSignal(object)
    def send(self, target_tool: str, data: Optional[Dict[str, Any]] = None) -> None:
        self.requested.emit(HandoffPayload(target_tool, dict(data or {})))

class RecentStore:
    def __init__(self): self.settings = QSettings("MousePoseSuite", "MousePoseSuite")
    def get(self, key: str, default=""):
        return self.settings.value(f"recent/{key}", default)
    def set(self, key: str, value) -> None:
        self.settings.setValue(f"recent/{key}", str(value or ""))
    def remember_path(self, key: str, path: str) -> None:
        if path: self.set(key, str(Path(path)))

class AppContext:
    def __init__(self):
        self.models = SharedModelRegistry()
        self.log = LogHub()
        self.handoff = HandoffBus()
        self.recent = RecentStore()
    def log_line(self, text: str, level: str = "info") -> None:
        self.log.write(text, level)
