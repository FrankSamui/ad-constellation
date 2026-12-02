"""Central light-theme definitions for the desktop application."""

from __future__ import annotations

from PyQt5.QtGui import QColor, QFont, QPalette
from PyQt5.QtWidgets import QApplication, QWidget


APP_FONT_FAMILIES = "'Segoe UI', 'Microsoft YaHei UI', 'PingFang SC', 'Noto Sans CJK SC', sans-serif"


LIGHT_STYLESHEET = f"""
QWidget {{
    color: #172033;
    font-family: {APP_FONT_FAMILIES};
    font-size: 13px;
}}
QMainWindow, QDialog {{
    background: #f4f7fb;
}}
QWidget#AppCentralWidget {{
    background: #eef3f8;
}}
QFrame[uiRole="surface"], QWidget[uiRole="surface"] {{
    background: #ffffff;
    border: 1px solid #dbe3ee;
    border-radius: 10px;
}}
QFrame[uiRole="viewerSurface"] {{
    background: #10151d;
    border: 1px solid #cfd9e6;
    border-radius: 10px;
}}
QFrame[uiRole="userSummaryCard"] {{
    background: #eef5ff;
    border: 1px solid #cfe0f7;
    border-radius: 10px;
}}
QFrame[uiRole="userChartCard"] {{
    background: #ffffff;
    border: 1px solid #e0e7f0;
    border-radius: 10px;
}}
QLabel[uiRole="userMetricName"] {{
    color: #617087;
    font-size: 12px;
    font-weight: 700;
}}
QLabel[uiRole="userMetricValue"] {{
    color: #172842;
    font-size: 17px;
    font-weight: 700;
}}
QLabel[uiRole="userChartTitle"] {{
    color: #24344d;
    font-size: 13px;
    font-weight: 700;
    padding: 1px 0 4px 0;
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QLabel[uiRole="sectionTitle"] {{
    color: #16213a;
    font-size: 16px;
    font-weight: 700;
    padding: 2px 0 5px 0;
}}
QLabel[uiRole="subsectionTitle"] {{
    color: #26344d;
    font-size: 13px;
    font-weight: 700;
    padding: 8px 0 3px 0;
}}
QLabel[uiRole="fieldName"] {{
    color: #27364f;
    font-size: 12px;
    font-weight: 700;
    padding: 1px 2px 0 2px;
}}
QLabel[uiRole="fieldValue"] {{
    background: #f7f9fc;
    border: 1px solid #e1e8f1;
    border-radius: 7px;
    color: #44536b;
    padding: 7px 9px;
}}
QLabel[uiRole="metadata"] {{
    background: #f0f5fb;
    border: 1px solid #dce6f2;
    border-radius: 8px;
    color: #516078;
    padding: 9px;
    font-size: 12px;
}}
QLabel[uiRole="summary"] {{
    background: #edf4ff;
    border: 1px solid #cfe0ff;
    border-radius: 8px;
    color: #1d3d70;
    padding: 10px 12px;
}}
QLabel[uiRole="helper"] {{
    color: #6b778c;
    font-size: 11px;
}}
QLabel[uiRole="warning"] {{
    color: #9a6700;
    background: #fff8e1;
    border: 1px solid #f3dc9a;
    border-radius: 6px;
    padding: 5px 7px;
}}
QLabel[uiRole="link"] {{
    color: #1d63d8;
}}
QLabel[uiRole="linkDisabled"] {{
    color: #8a96a8;
}}
QMenuBar {{
    background: #ffffff;
    border-bottom: 1px solid #dbe3ee;
    padding: 3px 8px;
}}
QMenuBar::item {{
    background: transparent;
    border-radius: 6px;
    padding: 7px 11px;
}}
QMenuBar::item:selected {{
    background: #eaf2ff;
    color: #174ea6;
}}
QMenu {{
    background: #ffffff;
    border: 1px solid #cfd9e6;
    border-radius: 8px;
    padding: 6px;
}}
QMenu::item {{
    border-radius: 6px;
    padding: 7px 28px 7px 10px;
}}
QMenu::item:selected {{
    background: #eaf2ff;
    color: #174ea6;
}}
QMenu::separator {{
    height: 1px;
    background: #e5ebf2;
    margin: 5px 8px;
}}
QPushButton {{
    min-height: 29px;
    background: #ffffff;
    border: 1px solid #c9d4e2;
    border-radius: 7px;
    color: #26344d;
    padding: 4px 12px;
}}
QPushButton:hover {{
    background: #f4f8ff;
    border-color: #8eb4ef;
    color: #174ea6;
}}
QPushButton:pressed {{
    background: #e6effc;
}}
QPushButton:focus {{
    border: 1px solid #4f8ee8;
}}
QPushButton:disabled {{
    background: #f3f5f8;
    border-color: #e0e5ec;
    color: #9aa5b4;
}}
QPushButton[uiRole="primary"] {{
    background: #2563eb;
    border-color: #2563eb;
    color: #ffffff;
    font-weight: 600;
}}
QPushButton[uiRole="primary"]:hover {{
    background: #1d4ed8;
    border-color: #1d4ed8;
    color: #ffffff;
}}
QPushButton[uiRole="compact"] {{
    min-width: 24px;
    min-height: 22px;
    padding: 0;
}}
QPushButton[uiRole="collapsibleHeader"] {{
    min-height: 31px;
    background: #f7f9fc;
    border: 1px solid #dbe3ee;
    color: #26344d;
    font-weight: 700;
    text-align: left;
    padding: 4px 10px;
}}
QPushButton[uiRole="collapsibleHeader"]:hover {{
    background: #eef4fc;
    border-color: #b8c9de;
}}
QPushButton[uiRole="modeSwitch"] {{
    background: #f3f6fa;
    border-color: #d7e0eb;
    color: #536176;
    font-weight: 600;
}}
QPushButton[uiRole="modeSwitch"]:checked {{
    background: #e5efff;
    border-color: #7fa7e8;
    color: #174ea6;
}}
QLabel[uiRole="viewerTip"] {{
    background: transparent;
    border: none;
    padding: 0;
    color: #f4f7fb;
    font-size: 13px;
}}
QLabel[uiRole="viewerZoom"] {{
    background: transparent;
    border: none;
    padding: 0;
    color: #f4f7fb;
    font-size: 12px;
    font-weight: 600;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QTextBrowser {{
    background: #ffffff;
    border: 1px solid #cbd6e3;
    border-radius: 7px;
    selection-background-color: #b9d3ff;
    selection-color: #172033;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    min-height: 30px;
    padding: 2px 8px;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus, QTextEdit:focus, QTextBrowser:focus {{
    border: 1px solid #4f8ee8;
}}
QComboBox {{
    padding-right: 30px;
}}
QComboBox:on {{
    background: #ffffff;
    border-color: #4f8ee8;
}}
QComboBox::drop-down {{
    border: none;
    width: 28px;
}}
QComboBox QAbstractItemView {{
    background: #ffffff;
    color: #172033;
    border: 1px solid #aebed2;
    border-radius: 6px;
    padding: 4px;
    selection-background-color: #eaf2ff;
    selection-color: #174ea6;
    outline: none;
}}
QComboBox QAbstractItemView::item {{
    min-height: 30px;
    padding: 3px 8px;
    border-radius: 4px;
}}
QComboBox QAbstractItemView::item:hover {{
    background: #f2f6fc;
    color: #174ea6;
}}
QComboBox QAbstractItemView::item:selected {{
    background: #eaf2ff;
    color: #174ea6;
}}
QCheckBox {{
    spacing: 8px;
    color: #2f3c52;
}}
QCheckBox::indicator {{
    width: 17px;
    height: 17px;
    border: 1px solid #aebbc9;
    border-radius: 4px;
    background: #ffffff;
}}
QCheckBox::indicator:hover {{
    border-color: #4f8ee8;
}}
QCheckBox::indicator:checked {{
    background: #2563eb;
    border-color: #2563eb;
}}
QSlider::groove:horizontal {{
    height: 5px;
    border-radius: 2px;
    background: #dfe6ef;
}}
QSlider::sub-page:horizontal {{
    background: #4f8ee8;
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: #ffffff;
    border: 2px solid #2563eb;
}}
QProgressBar {{
    min-height: 13px;
    border: 1px solid #d4deea;
    border-radius: 7px;
    background: #edf1f6;
    text-align: center;
    color: #34435a;
}}
QProgressBar::chunk {{
    border-radius: 6px;
    background: #3b82f6;
}}
QGroupBox {{
    background: #ffffff;
    border: 1px solid #dbe3ee;
    border-radius: 9px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: 700;
    color: #26344d;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    background: #ffffff;
}}
QTableWidget, QTableView {{
    background: #ffffff;
    alternate-background-color: #f7f9fc;
    border: 1px solid #d8e1ec;
    border-radius: 8px;
    gridline-color: #e5ebf2;
    selection-background-color: #dceaff;
    selection-color: #17365f;
}}
QHeaderView::section {{
    background: #eef3f9;
    border: none;
    border-right: 1px solid #d8e1ec;
    border-bottom: 1px solid #d8e1ec;
    color: #35445b;
    font-weight: 600;
    padding: 7px 8px;
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 11px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #c4cedb;
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: #aab7c7;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 11px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #c4cedb;
    border-radius: 4px;
    min-width: 28px;
}}
QSplitter::handle {{
    background: #dfe6ef;
}}
QSplitter::handle:hover {{
    background: #b9c9dd;
}}
QToolTip {{
    background: #172033;
    color: #ffffff;
    border: 1px solid #172033;
    border-radius: 5px;
    padding: 5px 7px;
}}
"""


def apply_light_theme(app: QApplication) -> None:
    """Apply the application palette, font, and stylesheet."""
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor('#f4f7fb'))
    palette.setColor(QPalette.WindowText, QColor('#172033'))
    palette.setColor(QPalette.Base, QColor('#ffffff'))
    palette.setColor(QPalette.AlternateBase, QColor('#f7f9fc'))
    palette.setColor(QPalette.ToolTipBase, QColor('#172033'))
    palette.setColor(QPalette.ToolTipText, QColor('#ffffff'))
    palette.setColor(QPalette.Text, QColor('#172033'))
    palette.setColor(QPalette.Button, QColor('#ffffff'))
    palette.setColor(QPalette.ButtonText, QColor('#26344d'))
    palette.setColor(QPalette.Highlight, QColor('#b9d3ff'))
    palette.setColor(QPalette.HighlightedText, QColor('#172033'))
    app.setPalette(palette)
    app.setFont(QFont('Segoe UI', 10))
    app.setStyleSheet(LIGHT_STYLESHEET)


def set_ui_role(widget: QWidget, role: str) -> None:
    """Assign a semantic styling role to a widget."""
    widget.setProperty('uiRole', str(role))
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()
