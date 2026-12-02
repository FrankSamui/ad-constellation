from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
)

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.localization import retranslate_button_box


class ManualCat12SetupDialog(QDialog):
    """Display manual CAT12 setup instructions in a copyable text area."""

    def __init__(self, parent=None, *, message: str, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self._message = str(message or '')
        self.setWindowTitle(self._t('manual_cat12_setup_title'))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(820, 560)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        description = QLabel(self._t('manual_cat12_setup_description'), self)
        description.setWordWrap(True)
        layout.addWidget(description)

        self.text_edit = QPlainTextEdit(self)
        self.text_edit.setPlainText(self._message)
        self.text_edit.setReadOnly(True)
        self.text_edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.text_edit.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        layout.addWidget(self.text_edit)

        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        retranslate_button_box(buttons, self.language)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)
