"""Single-stroke icons shared by the workspace and Tracker."""

from PyQt5.QtCore import QByteArray, QRectF, Qt
from PyQt5.QtGui import QIcon, QIconEngine, QPainter, QPixmap
from PyQt5.QtSvg import QSvgRenderer

from . import styles

_PATHS = {
    "logo": "M7 12c-8-9 3-12 4-5h2c2-8 11-1 4 5l-2 6-3 3-3-3z M10 13h.1M14 13h.1M11 18h2",
    "track": "M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5 M4 15l5-6 5 5 6-7 M9 8v2m5 3v2",
    "layers": "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5M2 17l10 5 10-5",
    "zones": "M3 3h18v18H3z M8 8h8v8H8z",
    "edit": "M4 16L17 3l4 4L8 20l-5 1z M14 6l4 4",
    "quality": "M3 12a9 9 0 1 1 18 0 9 9 0 1 1-18 0M8 12l3 3 5-6",
    "merge": "M4 20v-4q0-4 4-4h8q4 0 4 4v4M12 12V3m-4 4 4-4 4 4",
    "sun": "M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
    "moon": "M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z",
    "density": "M4 4h16M4 20h16M4 12h16M12 6v3m-2-2 2 2 2-2M12 18v-3m-2 2 2-2 2 2",
    "panel": "M3 4h18v16H3zM10 4v16",
    "help": "M3 12a9 9 0 1 1 18 0 9 9 0 1 1-18 0 M9 9a3 3 0 1 1 4 3q-1 .5-1 2m0 3v.1",
    "log": "M3 5h18v14H3z M6 9l3 3-3 3m6 0h5",
    "folder": "M2 6V4h7l2 2h10v4M2 6v14h17l3-10H5l-3 10",
    "crop": "M6 2v16h16M2 6h16v16 M9 15l12-12",
    "points": "M4 12a8 8 0 1 1 16 0 8 8 0 1 1-16 0M12 1v5m0 12v5M1 12h5m12 0h5M11 12h2",
    "fit": "M3 9V3h6 M15 3h6v6M3 15v6h6M21 15v6h-6",
    "plus": "M4 12h16M12 4v16",
    "minus": "M4 12h16",
    "export": "M5 9H3v12h18V9h-2M12 15V2m-5 5 5-5 5 5",
    "play": "M6 4v16l14-8z",
    "pause": "M7 5h3v14H7zM15 5h3v14h-3z",
    "prev": "M19 5v14L8 12zM5 5v14",
    "next": "M5 5v14l11-7zM19 5v14",
    "stop": "M5 5h14v14H5z",
    "pin": "M14 3l7 7-2 2-2-1-5 6-1 3-7-7 3-1 6-5-1-2z M7 17l-5 5",
    "close": "M5 5l14 14M5 19 19 5",
}


class _Symbol(QIconEngine):
    def __init__(self, name, color):
        super().__init__()
        self.name = name
        self.color = color

    def clone(self):
        return _Symbol(self.name, self.color)

    def pixmap(self, size, mode, state):
        pixmap = QPixmap(size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        self.paint(painter, pixmap.rect(), mode, state)
        painter.end()
        return pixmap

    def paint(self, painter, rect, mode, state):
        stroke = self.color or styles.colors.secondary
        if state == QIcon.State.On or stroke == styles.ACCENT:
            stroke = styles.colors.link
        elif stroke == "#ffffff":
            stroke = styles.colors.on_accent
        if mode == QIcon.Mode.Disabled:
            stroke = styles.colors.disabled
        fill = stroke if self.name in {"play", "pause", "prev", "next", "stop"} else "none"
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
            f'<path d="{_PATHS[self.name]}" stroke="{stroke}" fill="{fill}" stroke-width="1.65" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg>'
        )
        QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(rect))


def icon(name: str, color: str | None = None) -> QIcon:
    return QIcon(_Symbol(name, color))
