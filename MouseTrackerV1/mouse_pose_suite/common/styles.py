from pathlib import Path

from PyQt5.QtGui import QColor, QFont, QFontDatabase, QPalette

ACCENT = "#006e72"
BG_0 = "#e9e9e1"
BG_1 = "#faf9f1"
BG_2 = "#f4f7f1"
BG_3 = "#d9ece8"
BORDER = "#b9c6c1"
BORDER_LIGHT = "#9aafa9"
TEXT = "#202d2d"
TEXT_DIM = "#485e5b"
TEXT_MUTED = "#5f6e6c"

FONT_FAMILY = "Atkinson Hyperlegible Next"

ART = (Path(__file__).resolve().parent / "controls").as_posix()

GLOBAL_QSS = f"""
QWidget {{ color:{TEXT}; font-size:11px; }}
QLabel#mainTitle {{ font-size:20px; font-weight:600; }}
QLabel#muted, QLabel#subtitle {{ color:{TEXT_DIM}; font-size:12px; }}
QLabel#section {{ color:{TEXT_DIM}; font-size:11px; font-weight:600; letter-spacing:1px; }}
QLabel#brand {{ font-size:14px; font-weight:700; }}
QLabel#navSection {{
    font-size:11px; font-weight:600; color:{TEXT_MUTED}; padding:16px 8px 4px;
}}
QGroupBox {{
    background:{BG_1}; border:none;
    margin-top:0; padding:36px 16px 16px; font-weight:600; color:{TEXT_DIM};
    text-transform:uppercase; font-size:11px; letter-spacing:1px;
}}
QGroupBox::title {{ subcontrol-origin:padding; subcontrol-position:top left; top:12px; left:16px; }}
QFrame#toolSidebar {{ background:#efefe6; border-right:1px solid {BORDER}; }}
QFrame#toolbar {{ background:#f6f5ec; border-bottom:1px solid {BORDER}; }}
QPushButton {{
    background:{BG_2}; color:{TEXT}; border:1px solid {BORDER_LIGHT};
    border-radius:6px; min-height:32px; padding:0 12px; font-weight:normal;
}}
QPushButton:hover:enabled {{ background:#e2eee9; border-color:#527b77; }}
QPushButton:pressed:enabled {{ background:#cce4de; }}
QPushButton#compact, QFrame#toolbar QPushButton, QFrame#logDock QPushButton {{
    min-height:26px; padding:0 8px;
}}
QPushButton#flat, QPushButton#navItem, QPushButton#logDockHandle {{
    background:transparent; color:{TEXT_DIM}; border:1px solid transparent; padding:0 8px; min-height:26px;
}}
QPushButton#navItem {{ text-align:left; min-height:36px; padding:0 8px; }}
QPushButton#flat:hover, QPushButton#navItem:hover, QPushButton#logDockHandle:hover {{
    background:{BG_2}; color:{TEXT};
}}
QPushButton:checked, QPushButton#navItem:checked, QPushButton#flat:checked {{
    color:{ACCENT}; background:{BG_3};
}}
QPushButton#primary:enabled {{ background:{ACCENT}; color:#ffffff; border-color:{ACCENT}; font-weight:600; }}
QPushButton#primary:hover:enabled {{ background:#00595d; }}
QPushButton#danger:enabled {{ background:transparent; color:#9a3925; border-color:#c98978; }}
QPushButton#danger:hover:enabled {{ background:#f7ded5; }}
QPushButton:disabled, QPushButton#flat:disabled {{ color:#788683; border-color:{BORDER}; }}
QPushButton:focus, QPushButton#navItem:focus, QPushButton#flat:focus,
QPushButton#logDockHandle:focus, QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{
    border-color:{ACCENT};
}}
QFrame#logDock {{ background:#efefe6; border-top:1px solid {BORDER}; }}
QFrame#logDock QLabel, QFrame#logDock QCheckBox {{ color:{TEXT_DIM}; font-size:12px; }}
QFrame#logDock QPushButton {{ padding:0 8px; font-size:12px; }}
QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox {{
    background:{BG_2}; border:1px solid {BORDER_LIGHT}; border-radius:6px;
    padding:0 12px; min-height:32px;
    selection-background-color:{ACCENT}; selection-color:{BG_0};
}}
QLineEdit:read-only {{ color:#435955; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled, QCheckBox:disabled {{
    color:#788683; border-color:{BORDER};
}}
QLineEdit[joined="left"] {{ border-top-right-radius:0; border-bottom-right-radius:0; }}
QPushButton[joined="right"] {{ border-top-left-radius:0; border-bottom-left-radius:0; border-left:0; }}
QAbstractSpinBox {{ padding:0 4px; min-width:110px; }}
QSpinBox#percent {{
    min-width:50px; min-height:24px; padding:0 2px; font-size:12px;
}}
QWidget#inspector {{ background:{BG_1}; }}
QWidget#inspector QGroupBox {{ padding:26px 0 0; }}
QWidget#inspector QGroupBox::title {{ top:0; left:0; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin:border; width:32px; border:none;
}}
QAbstractSpinBox::down-button {{
    subcontrol-position:left center; border-right:1px solid {BORDER_LIGHT};
}}
QAbstractSpinBox::up-button {{
    subcontrol-position:right center; border-left:1px solid {BORDER_LIGHT};
}}
QAbstractSpinBox::up-arrow {{ image:url("{ART}/plus.svg"); width:14px; height:14px; }}
QAbstractSpinBox::down-arrow {{ image:url("{ART}/minus.svg"); width:14px; height:14px; }}
QAbstractSpinBox::up-button:hover:enabled, QAbstractSpinBox::down-button:hover:enabled {{
    background:#cedcd6; border-radius:5px;
}}
QAbstractSpinBox QLineEdit, QComboBox QLineEdit {{
    border:none; min-height:0; padding:0; background:transparent;
}}
QComboBox {{ padding-right:32px; }}
QComboBox::drop-down {{ subcontrol-origin:border; subcontrol-position:right center; width:32px; border:none; }}
QComboBox::down-arrow {{ image:url("{ART}/down.svg"); width:14px; height:14px; }}
QComboBox QAbstractItemView, QMenu {{
    background:#faf9f1; color:{TEXT}; border:1px solid #93aaa3; padding:4px;
    outline:0; selection-background-color:#d9ece8; selection-color:{ACCENT};
}}
QComboBox QAbstractItemView::item, QMenu::item {{ padding:8px 12px; border-radius:4px; }}
QMenu::item:selected {{ background:#d9ece8; color:{ACCENT}; }}
QMenu::separator {{ height:1px; background:{BORDER_LIGHT}; margin:4px; }}
QPlainTextEdit#logDockView {{ background:{BG_0}; border:none; padding:6px; font-size:12px; }}
QCheckBox {{ spacing:8px; }}
QCheckBox:focus {{ color:{ACCENT}; }}
QCheckBox::indicator:focus {{ border:1px solid {ACCENT}; border-radius:10px; }}
QCheckBox QLabel:disabled {{ color:#788683; }}
QCheckBox::indicator {{ width:34px; height:20px; image:url("{ART}/off.svg"); }}
QCheckBox::indicator:checked {{ image:url("{ART}/on.svg"); }}
QCheckBox::indicator:unchecked:disabled {{ image:url("{ART}/off-disabled.svg"); }}
QCheckBox::indicator:checked:disabled {{ image:url("{ART}/on-disabled.svg"); }}
QSlider::sub-page:horizontal {{ background:{ACCENT}; border-radius:2px; }}
QSlider::groove:horizontal {{ height:4px; background:{BORDER_LIGHT}; }}
QSlider::handle:horizontal {{ background:{ACCENT}; width:14px; height:14px; margin:-5px 0; border-radius:7px; }}
QTabWidget::pane {{ background:{BG_1}; border:none; border-top:1px solid {BORDER}; }}
QTabBar::tab {{ background:{BG_1}; color:{TEXT_DIM}; border-bottom:2px solid transparent; min-height:18px; padding:10px 8px; }}
QTabBar::tab:hover {{ background:{BG_2}; color:{TEXT}; }}
QTabBar::tab:hover {{ background:{BG_2}; color:{TEXT}; }}
QTabBar::tab:selected {{ color:{ACCENT}; border-bottom-color:{ACCENT}; }}
QProgressBar {{
    background:{BG_2}; border:1px solid {BORDER}; border-radius:4px;
    text-align:center; min-height:18px;
}}
QProgressBar::chunk {{ background:#8ecbc2; }}
QListWidget,QTreeWidget,QTableWidget {{ background:{BG_1}; border:1px solid {BORDER}; }}
QTreeWidget#zoneLayers {{ outline:none; border-radius:6px; }}
QTreeWidget#zoneLayers::item {{ min-height:38px; }}
QTreeWidget#zoneLayers::item:hover {{ background:rgba(0,110,114,28); }}
QTreeWidget#zoneLayers::item:selected {{ background:rgba(0,110,114,65); color:{TEXT}; }}
QListWidget::item {{ padding:5px 7px; }}
QListWidget::item:selected {{ background:{BG_3}; color:{ACCENT}; }}
QHeaderView::section {{ background:{BG_1}; color:{TEXT_DIM}; padding:6px; border:none; border-bottom:1px solid {BORDER}; }}
QScrollArea {{ border:none; }}
QScrollBar:vertical {{ background:{BG_1}; width:8px; }}
QScrollBar::handle:vertical {{ background:#809b95; border-radius:4px; min-height:28px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background:transparent; }}
QSplitter::handle {{ background:{BORDER}; }}
QToolTip {{ background:{BG_2}; color:{TEXT}; border:1px solid {BORDER_LIGHT}; padding:4px 8px; }}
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
    palette = app.palette()
    palette.setColor(QPalette.Window, QColor(BG_0))
    palette.setColor(QPalette.Base, QColor(BG_1))
    palette.setColor(QPalette.AlternateBase, QColor(BG_2))
    palette.setColor(QPalette.Button, QColor(BG_2))
    palette.setColor(QPalette.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.HighlightedText, QColor(BG_0))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        palette.setColor(role, QColor(TEXT))
    app.setPalette(palette)
    app.setStyleSheet(GLOBAL_QSS)
