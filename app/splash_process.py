"""Responsive standalone startup window."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QApplication, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from core.i18n import DEFAULT_LANGUAGE, tr
from utils.app_paths import APP_PATHS


SPLASH_WIDTH = 662
SPLASH_HEIGHT = 463


def run_splash_process(stop_file: str | Path) -> int:
    """Show startup progress until the main application signals readiness."""
    splash_path = APP_PATHS.splash_image_path
    if splash_path is None or not splash_path.is_file():
        return 0

    app = QApplication(sys.argv[:1])
    pixmap = QPixmap(str(splash_path))
    if pixmap.isNull():
        return 0
    pixmap = pixmap.scaled(SPLASH_WIDTH, SPLASH_HEIGHT, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    window = QWidget(None, Qt.Window | Qt.FramelessWindowHint)
    window.setWindowTitle('AD Constellation')
    layout = QVBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    image = QLabel()
    image.setPixmap(pixmap)
    layout.addWidget(image)

    footer = QWidget()
    footer.setObjectName('startupFooter')
    footer.setStyleSheet("""
        QWidget#startupFooter { background: #111c2b; }
        QLabel { color: #f3f7fc; font-size: 14px; }
        QProgressBar { border: none; border-radius: 3px; background: #36455a; }
        QProgressBar::chunk { border-radius: 3px; background: #67c6ed; }
    """)
    footer_layout = QVBoxLayout(footer)
    footer_layout.setContentsMargins(20, 10, 20, 13)
    footer_layout.setSpacing(7)
    row = QHBoxLayout()
    description = QLabel(tr('startup_loading_runtime', DEFAULT_LANGUAGE))
    percentage = QLabel('0%')
    percentage.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    row.addWidget(description, 1)
    row.addWidget(percentage)
    footer_layout.addLayout(row)
    bar = QProgressBar()
    bar.setRange(0, 100)
    bar.setFixedHeight(6)
    bar.setTextVisible(False)
    bar.setValue(0)
    footer_layout.addWidget(bar)
    layout.addWidget(footer)
    window.setFixedSize(layout.sizeHint())

    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        window.move(
            available.x() + max(0, (available.width() - window.width()) // 2),
            available.y() + max(0, (available.height() - window.height()) // 2),
        )

    stop_path = Path(stop_file)
    progress_path = stop_path.with_name('progress.json')
    timer = QTimer(window)
    timer.setInterval(80)

    def show_progress() -> None:
        try:
            progress = json.loads(progress_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            progress = None
        if progress is not None:
            value = progress['percent']
            description.setText(tr(progress['stage'], progress['language']))
            percentage.setText(f'{value}%')
            bar.setValue(value)
            bar.setAccessibleName(description.text())
        if stop_path.exists():
            timer.stop()
            if bar.value() == 100:
                QTimer.singleShot(160, app.quit)
            else:
                app.quit()

    if stop_path.exists():
        return 0
    show_progress()
    timer.timeout.connect(show_progress)
    timer.start()
    window.show()
    return int(app.exec_())
