"""Run the desktop app:  python -m app

    python -m app --screenshots assets/screenshots   # regenerate the README images
"""
import argparse
import sys

from PyQt6.QtWidgets import QApplication, QMessageBox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screenshots", metavar="DIR", help="save a PNG of every tab and exit")
    args = ap.parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName("Triage Desk")
    from . import theme
    theme.apply(app)

    from .engines import Engines
    from .main_window import MainWindow
    try:
        engines = Engines()
    except FileNotFoundError as e:
        QMessageBox.critical(None, "Triage Desk: models not found", str(e))
        return 1
    win = MainWindow(engines)
    if args.screenshots:
        from .screenshots import capture
        capture(app, win, args.screenshots)
        return 0
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
