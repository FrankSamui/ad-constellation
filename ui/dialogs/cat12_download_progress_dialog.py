from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.theme import set_ui_role


class Cat12DownloadProgressDialog(QDialog):
    """Progress dialog for browser-assisted CAT12 download workflows."""

    cancel_requested = pyqtSignal()
    browser_help_requested = pyqtSignal()

    def __init__(self, parent=None, *, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self._allow_programmatic_close = False
        self.setWindowFlags(Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint | Qt.WindowMinimizeButtonHint)
        self.setWindowModality(Qt.NonModal)
        self.setMinimumWidth(640)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.message_label = QLabel('')
        self.message_label.setWordWrap(True)
        self.message_label.setMinimumWidth(560)
        layout.addWidget(self.message_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.browser_help_link = QLabel('', self)
        self.browser_help_link.setTextFormat(Qt.RichText)
        self.browser_help_link.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.browser_help_link.setOpenExternalLinks(False)
        set_ui_role(self.browser_help_link, 'link')
        self.browser_help_link.linkActivated.connect(self._on_browser_help_link_activated)
        layout.addWidget(self.browser_help_link, alignment=Qt.AlignLeft)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        self.cancel_button = QPushButton(self)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        button_row.addWidget(self.cancel_button)
        layout.addLayout(button_row)

        self.retranslate()
        self.reset_dialog()

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def set_language(self, language: str) -> None:
        self.language = normalize_language(language)
        self.retranslate()

    def retranslate(self) -> None:
        self.setWindowTitle(self._t('download_cat12_title'))
        self.cancel_button.setText(self._t('cancel'))
        self.set_browser_help_enabled(self.browser_help_link.isEnabled())
        if not self.message_label.text().strip():
            self.message_label.setText(self._t('download_cat12_preparing'))

    def set_allow_programmatic_close(self, value: bool) -> None:
        self._allow_programmatic_close = bool(value)

    def reset_dialog(self) -> None:
        self.set_allow_programmatic_close(False)
        self.set_progress(0, self._t('download_cat12_preparing'))
        self.set_cancel_enabled(True)
        self.set_browser_help_enabled(True)

    def set_progress(self, value: int, text: str) -> None:
        self.message_label.setText(str(text))
        self.progress_bar.setValue(max(0, min(100, int(value))))
        self.repaint()

    def set_cancel_enabled(self, enabled: bool) -> None:
        self.cancel_button.setEnabled(bool(enabled))

    def set_browser_help_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self.browser_help_link.setEnabled(enabled)
        label_text = self._t('browser_did_not_open')
        if enabled:
            self.browser_help_link.setText(f'<a href="browser-help">{label_text}</a>')
            set_ui_role(self.browser_help_link, 'link')
        else:
            self.browser_help_link.setText(label_text)
            set_ui_role(self.browser_help_link, 'linkDisabled')

    def _on_browser_help_link_activated(self, _link: str) -> None:
        if self.browser_help_link.isEnabled():
            self.browser_help_requested.emit()

    def reject(self) -> None:
        if self._allow_programmatic_close:
            super().reject()

    def closeEvent(self, event) -> None:
        if self._allow_programmatic_close:
            super().closeEvent(event)
            return
        event.ignore()
