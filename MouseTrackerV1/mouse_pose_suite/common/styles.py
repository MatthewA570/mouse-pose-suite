from dataclasses import dataclass
from pathlib import Path

from PyQt5.QtCore import QSettings
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QPalette

ACCENT = "#006e72"
THEME_KEY = "appearance/dark"


@dataclass(frozen=True)
class Colors:
    window: str = "#e9e9e1"
    panel: str = "#faf9f1"
    field: str = "#f4f7f1"
    selected: str = "#d9ece8"
    border: str = "#b9c6c1"
    outline: str = "#9aafa9"
    text: str = "#202d2d"
    secondary: str = "#485e5b"
    muted: str = "#5f6e6c"
    sidebar: str = "#efefe6"
    toolbar: str = "#f6f5ec"
    hover: str = "#e2eee9"
    hover_border: str = "#527b77"
    pressed: str = "#cce4de"
    danger: str = "#9a3925"
    danger_border: str = "#c98978"
    danger_hover: str = "#f7ded5"
    disabled: str = "#788683"
    scrollbar: str = "#809b95"
    accent: str = ACCENT
    on_accent: str = "#ffffff"
    accent_hover: str = "#00595d"
    link: str = ACCENT
    track: str = "#e3e6dd"
    ticks: str = "#718682"
    progress: str = "#8ecbc2"


LIGHT = Colors()
DARK = Colors(
    window="#16191a",
    panel="#202425",
    field="#292f30",
    selected="#1c4142",
    border="#373f40",
    outline="#556061",
    text="#e4e8e6",
    secondary="#c1cbca",
    muted="#a4b1af",
    sidebar="#191d1e",
    toolbar="#1c2021",
    hover="#333c3d",
    hover_border="#729695",
    pressed="#214d4e",
    danger="#f3a08c",
    danger_border="#935448",
    danger_hover="#482c26",
    disabled="#899493",
    scrollbar="#627170",
    accent="#53bcb6",
    on_accent="#102526",
    accent_hover="#69cbc5",
    link="#78d2cc",
    track="#303738",
    ticks="#899997",
    progress="#176366",
)
colors = LIGHT

FONT_FAMILY = "Atkinson Hyperlegible Next"

ART = (Path(__file__).resolve().parent / "controls").as_posix()


def stylesheet(c: Colors) -> str:
    controls = f"{ART}/dark" if c is DARK else ART
    return f"""
QWidget {{ color:{c.text}; font-size:11px; }}
QLabel#errorHeading {{ color:{c.danger}; font-weight:700; font-size:14px; }}
QLabel#currentTime {{ color:{c.link}; font-weight:600; }}
QLabel#pinText {{ font-size:12px; color:{c.link}; }}
QLabel#mainTitle {{ font-size:20px; font-weight:600; }}
QLabel#muted, QLabel#subtitle {{ color:{c.secondary}; font-size:12px; }}
QLabel#subtext {{ color:{c.muted}; font-size:9px; }}
QLabel#section {{ color:{c.secondary}; font-size:11px; font-weight:600; letter-spacing:1px; }}
QLabel#brand {{ font-size:14px; font-weight:700; }}
QLabel#navSection {{
    font-size:11px; font-weight:600; color:{c.muted}; padding:16px 8px 4px;
}}
QGroupBox {{
    background:{c.panel}; border:none;
    margin-top:0; padding:36px 16px 16px; font-weight:600; color:{c.secondary};
    text-transform:uppercase; font-size:11px; letter-spacing:1px;
}}
QGroupBox::title {{ subcontrol-origin:padding; subcontrol-position:top left; top:12px; left:16px; }}
QFrame#toolSidebar {{ background:{c.sidebar}; border-right:1px solid {c.border}; }}
QFrame#toolbar {{ background:{c.toolbar}; border-bottom:1px solid {c.border}; }}
QPushButton {{
    background:{c.field}; color:{c.text}; border:1px solid {c.outline};
    border-radius:6px; min-height:32px; padding:0 12px; font-weight:normal;
}}
QPushButton:hover:enabled {{ background:{c.hover}; border-color:{c.hover_border}; }}
QPushButton:pressed:enabled {{ background:{c.pressed}; }}
QPushButton#compact, QFrame#toolbar QPushButton, QFrame#logDock QPushButton {{
    min-height:26px; padding:0 8px;
}}
QPushButton#flat, QPushButton#navItem, QPushButton#logDockHandle {{
    background:transparent; color:{c.secondary}; border:1px solid transparent; padding:0 8px; min-height:26px;
}}
QPushButton#navItem {{ text-align:left; min-height:36px; padding:0 8px; }}
QPushButton#flat:hover, QPushButton#navItem:hover, QPushButton#logDockHandle:hover {{
    background:{c.field}; color:{c.text};
}}
QPushButton:checked, QPushButton#navItem:checked, QPushButton#flat:checked {{
    color:{c.link}; background:{c.selected};
}}
QPushButton#primary:enabled {{ background:{c.accent}; color:{c.on_accent}; border-color:{c.accent}; font-weight:600; }}
QPushButton#primary:hover:enabled {{ background:{c.accent_hover}; }}
QPushButton#danger:enabled {{ background:transparent; color:{c.danger}; border-color:{c.danger_border}; }}
QPushButton#danger:hover:enabled {{ background:{c.danger_hover}; }}
QPushButton:disabled, QPushButton#flat:disabled {{ color:{c.disabled}; border-color:{c.border}; }}
QPushButton:focus, QPushButton#navItem:focus, QPushButton#flat:focus,
QPushButton#logDockHandle:focus, QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{
    border-color:{c.accent};
}}
QFrame#logDock {{ background:{c.sidebar}; border-top:1px solid {c.border}; }}
QFrame#logDock QLabel, QFrame#logDock QCheckBox {{ color:{c.secondary}; font-size:12px; }}
QFrame#logDock QPushButton {{ padding:0 8px; font-size:12px; }}
QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox {{
    background:{c.field}; border:1px solid {c.outline}; border-radius:6px;
    padding:0 12px; min-height:32px;
    selection-background-color:{c.accent}; selection-color:{c.on_accent};
}}
QLineEdit:read-only {{ color:{c.secondary}; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled, QCheckBox:disabled {{
    color:{c.disabled}; border-color:{c.border};
}}
QLineEdit[joined="left"] {{ border-top-right-radius:0; border-bottom-right-radius:0; }}
QPushButton[joined="right"] {{ border-top-left-radius:0; border-bottom-left-radius:0; border-left:0; }}
QAbstractSpinBox {{ padding:0 4px; min-width:110px; }}
QSpinBox#percent {{
    min-width:50px; min-height:24px; padding:0 2px; font-size:12px;
}}
QWidget#inspector {{ background:{c.panel}; }}
QWidget#inspector QGroupBox {{ padding:26px 0 0; }}
QWidget#inspector QGroupBox::title {{ top:0; left:0; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin:border; width:32px; border:none;
}}
QAbstractSpinBox::down-button {{
    subcontrol-position:left center; border-right:1px solid {c.outline};
}}
QAbstractSpinBox::up-button {{
    subcontrol-position:right center; border-left:1px solid {c.outline};
}}
QAbstractSpinBox::up-arrow {{ image:url("{controls}/plus.svg"); width:14px; height:14px; }}
QAbstractSpinBox::down-arrow {{ image:url("{controls}/minus.svg"); width:14px; height:14px; }}
QAbstractSpinBox::up-button:hover:enabled, QAbstractSpinBox::down-button:hover:enabled {{
    background:{c.pressed}; border-radius:5px;
}}
QAbstractSpinBox QLineEdit, QComboBox QLineEdit {{
    border:none; min-height:0; padding:0; background:transparent;
}}
QComboBox {{ padding-right:32px; }}
QComboBox::drop-down {{ subcontrol-origin:border; subcontrol-position:right center; width:32px; border:none; }}
QComboBox::down-arrow {{ image:url("{controls}/down.svg"); width:14px; height:14px; }}
QComboBox QAbstractItemView, QMenu {{
    background:{c.panel}; color:{c.text}; border:1px solid {c.outline}; padding:4px;
    outline:0; selection-background-color:{c.selected}; selection-color:{c.link};
}}
QComboBox QAbstractItemView::item, QMenu::item {{ padding:8px 12px; border-radius:4px; }}
QMenu::item:selected {{ background:{c.selected}; color:{c.link}; }}
QMenu::separator {{ height:1px; background:{c.outline}; margin:4px; }}
QPlainTextEdit#logDockView {{ background:{c.window}; border:none; padding:6px; font-size:12px; }}
QCheckBox {{ spacing:8px; }}
QCheckBox:focus {{ color:{c.link}; }}
QCheckBox::indicator:focus {{ border:1px solid {c.accent}; border-radius:10px; }}
QCheckBox QLabel:disabled {{ color:{c.disabled}; }}
QCheckBox::indicator {{ width:34px; height:20px; image:url("{controls}/off.svg"); }}
QCheckBox::indicator:checked {{ image:url("{controls}/on.svg"); }}
QCheckBox::indicator:unchecked:disabled {{ image:url("{ART}/off-disabled.svg"); }}
QCheckBox::indicator:checked:disabled {{ image:url("{ART}/on-disabled.svg"); }}
QSlider::sub-page:horizontal {{ background:{c.accent}; border-radius:2px; }}
QSlider::groove:horizontal {{ height:4px; background:{c.outline}; }}
QSlider::handle:horizontal {{ background:{c.accent}; width:14px; height:14px; margin:-5px 0; border-radius:7px; }}
QTabWidget::pane {{ background:{c.panel}; border:none; border-top:1px solid {c.border}; }}
QTabBar::tab {{ background:{c.panel}; color:{c.secondary}; border-bottom:2px solid transparent; min-height:18px; padding:10px 8px; }}
QTabBar::tab:hover {{ background:{c.field}; color:{c.text}; }}
QTabBar::tab:selected {{ color:{c.link}; border-bottom-color:{c.accent}; }}
QPushButton#poseRow {{
    min-height:27px; background:{c.panel}; border:none; border-bottom:1px solid {c.border};
    border-radius:0; margin:0; padding:0;
}}
QPushButton#poseRow:hover:enabled, QPushButton#poseRow:checked {{ background:{c.selected}; }}
QPushButton#poseRow:focus {{ border:1px solid {c.accent}; }}
QPushButton#poseRow QLabel {{ background:transparent; border:none; font-size:12px; }}
QPushButton#poseRow QLabel:disabled {{ color:{c.muted}; }}
QProgressBar {{
    background:{c.field}; border:1px solid {c.border}; border-radius:4px;
    text-align:center; min-height:18px;
}}
QProgressBar::chunk {{ background:{c.progress}; }}
QListWidget,QTreeWidget,QTableWidget {{ background:{c.panel}; border:1px solid {c.border}; }}
QTreeWidget#zoneLayers {{ outline:none; border-radius:6px; }}
QTreeWidget#zoneLayers::item {{ min-height:38px; }}
QTreeWidget#zoneLayers::item:hover {{ background:rgba(0,110,114,28); }}
QTreeWidget#zoneLayers::item:selected {{ background:rgba(0,110,114,65); color:{c.text}; }}
QListWidget::item {{ padding:5px 7px; }}
QListWidget::item:selected {{ background:{c.selected}; color:{c.link}; }}
QHeaderView::section {{ background:{c.panel}; color:{c.secondary}; padding:6px; border:none; border-bottom:1px solid {c.border}; }}
QScrollArea {{ border:none; }}
QScrollBar:vertical {{ background:{c.panel}; width:8px; }}
QScrollBar::handle:vertical {{ background:{c.scrollbar}; border-radius:4px; min-height:28px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background:transparent; }}
QSplitter::handle {{ background:{c.border}; }}
QToolTip {{ background:{c.field}; color:{c.text}; border:1px solid {c.outline}; padding:4px 8px; }}
"""


COMPACT_QSS = """
QPushButton, QComboBox, QLineEdit, QAbstractSpinBox { min-height:26px; }
QPushButton#navItem { min-height:30px; }
QGroupBox { padding:30px 12px 12px; }
QGroupBox::title { top:8px; left:12px; }
QWidget#inspector QGroupBox { padding:22px 0 0; }
QWidget#inspector QGroupBox::title { top:0; left:0; }
QTabBar::tab { padding:7px 8px; }
"""


def apply_global_style(app):
    app.setStyle("Fusion")
    fonts = Path(__file__).resolve().parent / "fonts"
    for filename in ("AtkinsonHyperlegibleNext.ttf", "Syncopate-Regular.ttf", "Syncopate-Bold.ttf"):
        QFontDatabase.addApplicationFont(str(fonts / filename))
    font = QFont(FONT_FAMILY) if FONT_FAMILY in QFontDatabase().families() else app.font()
    font.setPixelSize(11)
    app.setFont(font)
    settings = QSettings("MousePoseSuite", "MousePoseSuite")
    apply_theme(app, settings.value(THEME_KEY, False, type=bool))


def apply_theme(app, dark: bool):
    global colors
    colors = DARK if dark else LIGHT
    palette = app.palette()
    palette.setColor(QPalette.Window, QColor(colors.window))
    palette.setColor(QPalette.Base, QColor(colors.panel))
    palette.setColor(QPalette.AlternateBase, QColor(colors.field))
    palette.setColor(QPalette.Button, QColor(colors.field))
    palette.setColor(QPalette.Highlight, QColor(colors.accent))
    palette.setColor(QPalette.HighlightedText, QColor(colors.on_accent))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        palette.setColor(role, QColor(colors.text))
    app.setPalette(palette)
    app.setStyleSheet(stylesheet(colors))
