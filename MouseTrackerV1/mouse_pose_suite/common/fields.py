"""Desktop form controls that retain Qt signals, validation and keyboard handling."""

from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)


class Dropdown(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setItemDelegate(QStyledItemDelegate(self))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        view = self.view()
        if view is not None and view.isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class Switch(QCheckBox):
    """A whole-row toggle, with the label aligned to the left of the form."""

    def __init__(self, text):
        super().__init__()
        self.setAccessibleName(text)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 44, 0)
        label = QLabel(text)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        label.setAlignment(Qt.Alignment(Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(label)
        self.setMinimumHeight(24)

    def event(self, event):
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Space:
            event.accept()
            return True
        return super().event(event)

    def hitButton(self, pos):
        return self.rect().contains(pos)


class PercentField(QWidget):
    def __init__(self, name: str, initial: int, maximum: int = 100):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        row = QHBoxLayout()
        label = QLabel(name)
        row.addWidget(label, 1)
        self.number = QSpinBox()
        self.number.setObjectName("percent")
        self.number.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.number.setKeyboardTracking(False)
        self.number.setSuffix("%")
        self.number.setFixedWidth(62)
        self.number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimumHeight(16)
        for control in (self.number, self.slider):
            control.setAccessibleName(name)
            control.setRange(0, maximum)
            control.setValue(initial)
        self.slider.valueChanged.connect(self.number.setValue)
        self.number.valueChanged.connect(self.slider.setValue)
        label.setBuddy(self.number)
        row.addWidget(self.number)
        box.addLayout(row)
        box.addWidget(self.slider)
