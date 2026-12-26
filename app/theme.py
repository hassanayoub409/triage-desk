"""Colours and the Qt stylesheet. Brand colours: green, light yellow, amber, red."""
from PyQt6.QtGui import QColor, QPalette

GREEN = "#4F7D32"
GREEN_DARK = "#3E6427"
YELLOW = "#FFD16A"
AMBER = "#F5B52E"
RED = "#D9361E"

BG = "#F7F5EF"
SURFACE = "#FFFFFF"
TEXT = "#1F271B"
MUTED = "#6A6F63"
BORDER = "#E3DED2"
TRACK = "#EEEAE0"

STYLESHEET = f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QWidget#Page {{ background: {BG}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {BG}; border: none; }}

QFrame#Header {{ background: {GREEN}; }}
QLabel#AppTitle {{ color: white; font-size: 22px; font-weight: 700; }}
QLabel#AppSubtitle {{ color: #E6EFDD; font-size: 13px; }}
QLabel#HeaderLabel {{ color: white; font-weight: 600; }}

QFrame#Card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#ResultCard {{ background: {SURFACE}; border: 1px solid {BORDER};
                     border-top: 4px solid {AMBER}; border-radius: 10px; }}
QLabel#StepTitle {{ font-size: 15px; font-weight: 700; }}
QLabel#StepBadge {{ background: {GREEN}; color: white; border-radius: 11px; font-weight: 700;
                    min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px; }}
QLabel#Muted {{ color: {MUTED}; }}
QLabel#Small {{ color: {MUTED}; font-size: 12px; }}
QLabel#SectionLabel {{ color: {MUTED}; font-size: 11px; font-weight: 700; letter-spacing: 1px; }}
QLabel#QueueName {{ font-size: 26px; font-weight: 800; }}
QLabel#IntentName {{ font-size: 16px; }}
QLabel#BigNumber {{ font-size: 28px; font-weight: 800; }}
QLabel#Placeholder {{ color: {MUTED}; font-size: 15px; }}


QPlainTextEdit, QLineEdit, QComboBox {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px;
    selection-background-color: {YELLOW}; selection-color: {TEXT}; }}
QPlainTextEdit:focus, QLineEdit:focus, QComboBox:focus {{ border: 2px solid {GREEN}; }}
QPlainTextEdit#MessageBox {{ font-size: 16px; }}
QComboBox {{ padding: 5px 10px; min-width: 210px; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; selection-background-color: #E5EFDC;
                               selection-color: {TEXT}; }}

QPushButton {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px; padding: 7px 14px; }}
QPushButton:hover {{ border-color: {GREEN}; }}
QPushButton#Primary {{ background: {GREEN}; color: white; border: none; font-weight: 700; padding: 9px 18px; }}
QPushButton#Primary:hover {{ background: {GREEN_DARK}; }}
QPushButton#Primary:disabled {{ background: #A9BC9C; }}
QPushButton#Chip {{ background: #F3F0E7; border: 1px solid {BORDER}; border-radius: 14px; padding: 5px 12px;
                    font-size: 12px; text-align: left; }}
QPushButton#Chip:hover {{ background: #FFF3D6; border-color: {AMBER}; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: {GREEN}; }}
QTabBar::tab {{ background: transparent; color: #E6EFDD; padding: 10px 18px; font-weight: 600;
                border-bottom: 3px solid transparent; }}
QTabBar::tab:selected {{ color: white; border-bottom: 3px solid {YELLOW}; }}
QTabBar::tab:hover {{ color: white; }}

QSlider::groove:horizontal {{ height: 6px; background: {TRACK}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {RED}; border-radius: 3px; }}
QSlider::add-page:horizontal {{ background: #CFE0C2; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {YELLOW}; border: 2px solid {AMBER}; width: 16px;
                              margin: -7px 0; border-radius: 9px; }}

QProgressBar {{ background: {TRACK}; border: none; border-radius: 4px; height: 8px; text-align: center; }}
QProgressBar::chunk {{ background: {GREEN}; border-radius: 4px; }}

QTableWidget {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px;
                gridline-color: {TRACK}; selection-background-color: #FFF3D6; selection-color: {TEXT}; }}
QHeaderView::section {{ background: #F3F0E7; border: none; border-bottom: 1px solid {BORDER};
                        padding: 6px; font-weight: 700; color: {MUTED}; }}
QToolTip {{ background: {TEXT}; color: white; border: none; padding: 6px; }}
"""

_PILL = "border-radius: 12px; padding: 4px 12px; font-weight: 700;"
PILL = {
    "go": f"background: #E5EFDC; color: {GREEN_DARK}; {_PILL}",
    "human": f"background: #FBE3DE; color: {RED}; {_PILL}",
    "urgent": f"background: {RED}; color: white; {_PILL}",
}


def apply(app):
    app.setStyle("Fusion")
    pal = QPalette()
    for role, colour in ((QPalette.ColorRole.Window, BG), (QPalette.ColorRole.Base, SURFACE),
                         (QPalette.ColorRole.Text, TEXT), (QPalette.ColorRole.WindowText, TEXT),
                         (QPalette.ColorRole.Button, SURFACE), (QPalette.ColorRole.ButtonText, TEXT),
                         (QPalette.ColorRole.Highlight, YELLOW),
                         (QPalette.ColorRole.HighlightedText, TEXT),
                         (QPalette.ColorRole.PlaceholderText, MUTED)):
        pal.setColor(role, QColor(colour))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)
