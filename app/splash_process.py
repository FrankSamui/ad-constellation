"""Responsive standalone startup image process."""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QApplication, QLabel, QWidget

from utils.app_paths import APP_PATHS

SPLASH_WIDTH = 662
SPLASH_HEIGHT = 463


def run_splash_process(stop_file: str | Path) -> int:
    """Show a normal, coverable frameless window until the main app is ready."""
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
    window.setFixedSize(SPLASH_WIDTH, SPLASH_HEIGHT)
    label = QLabel(window)
    label.setGeometry(0, 0, SPLASH_WIDTH, SPLASH_HEIGHT)
    label.setPixmap(pixmap)
    label.setScaledContents(False)

    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        window.move(
            available.x() + max(0, (available.width() - SPLASH_WIDTH) // 2),
            available.y() + max(0, (available.height() - SPLASH_HEIGHT) // 2),
        )

    stop_path = Path(stop_file)
    timer = QTimer(window)
    timer.setInterval(80)

    def close_when_ready() -> None:
        if stop_path.exists():
            timer.stop()
            window.close()
            app.quit()

    timer.timeout.connect(close_when_ready)
    timer.start()
    window.show()
    return int(app.exec_())
