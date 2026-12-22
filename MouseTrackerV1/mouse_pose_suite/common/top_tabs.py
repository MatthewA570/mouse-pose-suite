from PyQt5.QtCore import QSize
from PyQt5.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from . import styles
from .icons import icon


class ToolSidebar(QFrame):
    def __init__(self, tools, select_tool, show_help, parent=None):
        super().__init__(parent)
        self.setObjectName("toolSidebar")
        self._buttons: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        self._sections = []
        self._collapsed = False
        self._compact = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 8)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.brand = QLabel("Mouse Pose Suite")
        self.brand.setObjectName("brand")
        self.brand.setIndent(8)
        self.toggle_button = QPushButton(icon("panel"), "")
        self.toggle_button.setObjectName("flat")
        self.toggle_button.setFixedSize(32, 32)
        self.toggle_button.clicked.connect(self._toggle)
        header.addWidget(self.brand, 1)
        header.addWidget(self.toggle_button)
        header.setContentsMargins(0, 10, 0, 10)
        layout.addLayout(header)

        last = None
        for tool in tools:
            if tool.section != last:
                section = QLabel(tool.section.upper())
                section.setObjectName("navSection")
                layout.addWidget(section)
                self._sections.append(section)
                last = tool.section
            button = QPushButton(icon(tool.icon), tool.title)
            button.setObjectName("navItem")
            button.setCheckable(True)
            button.setAccessibleName(tool.title)
            button.setToolTip(f"{tool.title}\n{tool.description}")
            button.setIconSize(QSize(19, 19))
            button.clicked.connect(lambda _checked=False, k=tool.key: select_tool(k))
            self._group.addButton(button)
            self._buttons[tool.key] = button
            layout.addWidget(button)
        layout.addStretch()
        self.theme = QPushButton()
        self.theme.setObjectName("navItem")
        self.theme.setCheckable(True)
        self.theme.setChecked(styles.colors is styles.DARK)
        self.theme.toggled.connect(self._update_theme_button)
        self._update_theme_button(self.theme.isChecked())
        layout.addWidget(self.theme)
        self.density = QPushButton(icon("density"), "Compact controls")
        self.density.setObjectName("navItem")
        self.density.setCheckable(True)
        self.density.setAccessibleName("Compact controls")
        self.density.setToolTip("Toggle compact controls for all tools")
        layout.addWidget(self.density)
        self.help_btn = QPushButton(icon("help"), "Shortcuts")
        self.help_btn.setObjectName("navItem")
        self.help_btn.setAccessibleName("Shortcuts")
        self.help_btn.setToolTip("Keyboard shortcuts (F1)")
        self.help_btn.clicked.connect(show_help)
        layout.addWidget(self.help_btn)
        self._refresh()

    def _update_theme_button(self, dark):
        action = "Light mode" if dark else "Dark mode"
        self.theme.setIcon(icon("sun" if dark else "moon"))
        self.theme.setAccessibleName(action)
        self.theme.setToolTip(f"Switch to {action.lower()}")
        self.theme.setText("" if self._collapsed else action)

    def select(self, key):
        self._buttons[key].setChecked(True)

    def _toggle(self):
        self._collapsed = not self._collapsed
        self._refresh()

    def adapt_to_width(self, width: int):
        compact = width < 1120
        if compact != self._compact:
            self._compact = compact
            self._collapsed = compact
            self._refresh()

    def _refresh(self):
        action = "Expand sidebar" if self._collapsed else "Collapse sidebar"
        self.toggle_button.setAccessibleName(action)
        self.toggle_button.setToolTip(action)
        for label in [self.brand, *self._sections]:
            label.setVisible(not self._collapsed)
        for button in [*self._buttons.values(), self.theme, self.density, self.help_btn]:
            button.setText("" if self._collapsed else button.accessibleName())
        self.setFixedWidth(56 if self._collapsed else max(198, self.sizeHint().width()))
