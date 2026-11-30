"""Qt compatibility shim. The whole suite targets PyQt5."""
from __future__ import annotations
import os, sys
for _k in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_PLUGIN_PATH", "QT_QPA_FONTDIR", "QT_QPA_PLATFORMTHEME"):
    os.environ.pop(_k, None)
try:
    from PyQt5.QtCore import Qt
except ImportError as e:
    raise SystemExit("PyQt5 is required. Install it with: pip install PyQt5") from e

def align_center(): return Qt.AlignCenter
def align_left(): return Qt.AlignLeft
def align_right(): return Qt.AlignRight
def align_top(): return Qt.AlignTop
def align_left_vcenter(): return Qt.AlignLeft | Qt.AlignVCenter
def align_right_vcenter(): return Qt.AlignRight | Qt.AlignVCenter
def orient_horizontal(): return Qt.Horizontal
def orient_vertical(): return Qt.Vertical
def left_button(): return Qt.LeftButton
def right_button(): return Qt.RightButton
def middle_button(): return Qt.MiddleButton
def no_button(): return Qt.NoButton
def no_pen(): return Qt.NoPen
def no_brush(): return Qt.NoBrush
def solid_line(): return Qt.SolidLine
def dash_line(): return Qt.DashLine
def keep_aspect(): return Qt.KeepAspectRatio
def smooth_transform(): return Qt.SmoothTransformation
def fast_transform(): return Qt.FastTransformation
def arrow_cursor(): return Qt.ArrowCursor
def cross_cursor(): return Qt.CrossCursor
def open_hand_cursor(): return Qt.OpenHandCursor
def closed_hand_cursor(): return Qt.ClosedHandCursor
def pointing_hand_cursor(): return Qt.PointingHandCursor
def size_all_cursor(): return Qt.SizeAllCursor
def strong_focus(): return Qt.StrongFocus
def click_focus(): return Qt.ClickFocus
def user_role(): return Qt.UserRole
def key(name: str): return getattr(Qt, "Key_" + name)
def app_exec(app): return app.exec_()
def dialog_exec(dialog): return dialog.exec_()
def is_dark_appearance() -> bool: return True
def python_info() -> str: return f"Python {sys.version.split()[0]}"
