from __future__ import annotations

from typing import Iterable

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.localization import retranslate_button_box


class MissingFeatureInputDialog(QDialog):
    """Collect numeric values for feature columns absent from the selected Excel row."""

    def __init__(self, parent=None, *, subject: str, missing_columns: Iterable[str], language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self.setWindowTitle(self._t('missing_feature_title'))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(560, 420)

        self._edits: dict[str, QLineEdit] = {}
        missing_list = [str(item).strip() for item in missing_columns if str(item).strip()]

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        description = QLabel(self._t('missing_feature_description'))
        description.setWordWrap(True)
        outer_layout.addWidget(description)

        subject_label = QLabel(f'<b>{self._t("subject")}</b>: {subject}')
        subject_label.setTextFormat(Qt.RichText)
        outer_layout.addWidget(subject_label)

        form_layout = QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)
        for column_name in missing_list:
            edit = QLineEdit()
            edit.setPlaceholderText(self._t('numeric_value'))
            self._edits[column_name] = edit
            form_layout.addRow(column_name, edit)
        outer_layout.addLayout(form_layout)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        retranslate_button_box(buttons, self.language)
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def _validate_and_accept(self) -> None:
        try:
            self.get_feature_values()
        except Exception as exc:
            QMessageBox.warning(self, self._t('invalid_value'), str(exc))
            return
        self.accept()

    def get_feature_values(self) -> dict[str, float]:
        values: dict[str, float] = {}
        for column_name, edit in self._edits.items():
            text = edit.text().strip()
            if not text:
                raise ValueError(self._t('missing_numeric_required', column=column_name))
            try:
                values[column_name] = float(text)
            except Exception as exc:
                raise ValueError(self._t('missing_numeric_invalid', column=column_name)) from exc
        return values
