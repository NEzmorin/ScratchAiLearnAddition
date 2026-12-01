"""Non's Studio — application entry point.

Run this file from VS Code or with:
    python main.py
"""
import sys

from PySide6.QtWidgets import QApplication

from interface import APP_STYLE, MainWindow


def main() -> int:
    # 1) Create the Qt application.
    app = QApplication(sys.argv)
    app.setApplicationName("Non's Studio")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)

    # 2) Create and display the main window defined in interface.py.
    window = MainWindow()
    window.show()

    # 3) Start Qt's event loop; this keeps the desktop app running.
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
