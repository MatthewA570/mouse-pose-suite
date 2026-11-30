from __future__ import annotations

import copy
from PyQt5.QtWidgets import QUndoCommand


class CoordsSnapshotCommand(QUndoCommand):
    """Undo command that swaps a frame's complete ``coords`` payload."""
    def __init__(self, record: dict, before: dict, after: dict, refresh, text: str = "Edit annotation"):
        super().__init__(text)
        self.record = record
        self.before = copy.deepcopy(before)
        self.after = copy.deepcopy(after)
        self.refresh = refresh
        self._first = True

    def _apply(self, value):
        self.record["coords"] = copy.deepcopy(value)
        if self.refresh:
            self.refresh()

    def redo(self):
        self._apply(self.after)

    def undo(self):
        self._apply(self.before)
