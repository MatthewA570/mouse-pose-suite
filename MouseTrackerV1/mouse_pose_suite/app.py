"""Application entry point.

Run with::

    python -m mouse_pose_suite
"""
from __future__ import annotations
import sys
from .common.torch_compat import apply as _apply_torch_compat
_apply_torch_compat()
from PyQt5.QtWidgets import QApplication
from .common.styles import apply_global_style
from .context import AppContext
from .main_window import MainWindow

def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    app = QApplication(argv)
    app.setApplicationName("Mouse Pose Suite")
    apply_global_style(app)
    ctx = AppContext()
    win = MainWindow(ctx)
    win.show()
    return app.exec_()

if __name__ == "__main__":
    sys.exit(main())
