"""Shared project browser, viewer and inspector for annotation tools."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...common.icons import icon


def action(text, slot, role="", symbol=""):
    button = QPushButton(text)
    if role:
        button.setObjectName(role)
    if symbol:
        button.setIcon(icon(symbol))
    button.clicked.connect(slot)
    return button


def caption(text):
    label = QLabel(text)
    label.setObjectName("muted")
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return label


def section(title, *controls):
    group = QGroupBox(title)
    column = QVBoxLayout(group)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(12)
    for control in controls:
        if isinstance(control, QWidget):
            column.addWidget(control)
        else:
            column.addLayout(control)
    return group


def row(*controls):
    layout = QHBoxLayout()
    layout.setSpacing(8)
    for control in controls:
        layout.addWidget(control)
    return layout


class AnnotationWorkspace:
    def __init__(self, view, title, list_title, canvas, save, send):
        root = QVBoxLayout(view)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        header = QHBoxLayout(toolbar)
        header.setContentsMargins(16, 12, 16, 12)
        header.setSpacing(8)
        header.addWidget(QLabel(title))
        header.addSpacing(8)
        header.addWidget(action("Open Project", view.open_project, "flat", "folder"))
        self.path = caption("No project selected")
        header.addWidget(self.path, 1)
        header.addWidget(send)
        header.addWidget(save)
        root.addWidget(toolbar)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)
        browser = QWidget()
        browser.setMinimumWidth(128)
        browser.setMaximumWidth(400)
        column = QVBoxLayout(browser)
        column.setContentsMargins(16, 16, 16, 16)
        column.setSpacing(12)
        column.addWidget(QLabel(list_title))
        self.items = QListWidget()
        self.items.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        column.addWidget(self.items)
        split.addWidget(browser)

        viewer = QWidget()
        self.center = QVBoxLayout(viewer)
        self.center.setContentsMargins(16, 16, 16, 16)
        self.center.setSpacing(12)
        self.center.addWidget(canvas, 1)
        self.navigation = QHBoxLayout()
        self.navigation.setSpacing(8)
        self.center.addLayout(self.navigation)
        split.addWidget(viewer)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        bar = self.tabs.tabBar()
        if bar is not None:
            bar.setExpanding(True)
            bar.setDrawBase(False)
        self.tabs.setMinimumWidth(380)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        split.setSizes([204, 720, 336])

    def add_page(self, title, *groups):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        body.setObjectName("inspector")
        column = QVBoxLayout(body)
        column.setContentsMargins(16, 16, 16, 16)
        column.setSpacing(24)
        for group in groups:
            column.addWidget(group)
        column.addStretch()
        scroll.setWidget(body)
        self.tabs.addTab(scroll, title)
