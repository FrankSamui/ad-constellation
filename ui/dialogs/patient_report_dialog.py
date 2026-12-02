from __future__ import annotations

import os
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.localization import retranslate_button_box
from ui.theme import set_ui_role


class PatientReportDialog(QDialog):
    """Collect patient identity and the PDF report output folder."""

    def __init__(self, parent=None, *, output_dir: str = '', default_output_dir: str = '', language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self.setWindowTitle(self._t('patient_report_dialog_title'))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(620, 290)
        self._default_output_dir = str(default_output_dir or output_dir or '')

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(18, 18, 18, 18)
        outer_layout.setSpacing(14)

        title = QLabel(self._t('patient_report_dialog_heading'))
        set_ui_role(title, 'sectionTitle')
        outer_layout.addWidget(title)

        description = QLabel(self._t('patient_report_dialog_description'))
        description.setWordWrap(True)
        description.setStyleSheet('color:#627087;')
        outer_layout.addWidget(description)

        form_layout = QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setHorizontalSpacing(14)
        form_layout.setVerticalSpacing(10)

        self.patient_name_edit = QLineEdit()
        self.patient_name_edit.setPlaceholderText(self._t('patient_name_placeholder'))
        self.patient_id_edit = QLineEdit()
        self.patient_id_edit.setPlaceholderText(self._t('patient_id_placeholder'))
        self.output_dir_edit = QLineEdit(str(output_dir or ''))

        form_layout.addRow(self._t('patient_name'), self.patient_name_edit)
        form_layout.addRow(self._t('patient_id'), self.patient_id_edit)

        output_row = QHBoxLayout()
        output_row.setContentsMargins(0, 0, 0, 0)
        output_row.setSpacing(8)
        output_row.addWidget(self.output_dir_edit, 1)
        browse_button = QPushButton(self._t('browse'))
        browse_button.clicked.connect(self._browse_output_dir)
        output_row.addWidget(browse_button)
        restore_button = QPushButton(self._t('restore_defaults'))
        restore_button.clicked.connect(self._restore_output_dir)
        output_row.addWidget(restore_button)
        form_layout.addRow(self._t('report_output_folder'), output_row)
        outer_layout.addLayout(form_layout)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        retranslate_button_box(buttons, self.language)
        ok_button = buttons.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setText(self._t('generate_report'))
            set_ui_role(ok_button, 'primary')
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)


    def _restore_output_dir(self) -> None:
        default_path = Path(self._default_output_dir).expanduser()
        try:
            default_path.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self.output_dir_edit.setText(str(default_path))

    def _browse_output_dir(self) -> None:
        current = self.output_dir_edit.text().strip()
        start_dir = current if os.path.isdir(current) else str(Path(current).parent) if current else ''
        selected = QFileDialog.getExistingDirectory(self, self._t('select_report_output_folder'), start_dir)
        if selected:
            self.output_dir_edit.setText(selected)

    def _validate_and_accept(self) -> None:
        if not self.patient_name_edit.text().strip():
            QMessageBox.warning(self, self._t('patient_report_dialog_title'), self._t('patient_name_required'))
            self.patient_name_edit.setFocus()
            return
        if not self.patient_id_edit.text().strip():
            QMessageBox.warning(self, self._t('patient_report_dialog_title'), self._t('patient_id_required'))
            self.patient_id_edit.setFocus()
            return
        output_dir = self.output_dir_edit.text().strip()
        if not output_dir:
            QMessageBox.warning(self, self._t('patient_report_dialog_title'), self._t('report_output_folder_required'))
            self.output_dir_edit.setFocus()
            return
        try:
            Path(output_dir).expanduser().mkdir(parents=True, exist_ok=True)
        except OSError:
            QMessageBox.warning(self, self._t('patient_report_dialog_title'), self._t('report_output_folder_invalid'))
            self.output_dir_edit.setFocus()
            return
        self.accept()

    def get_report_options(self) -> dict[str, str]:
        return {
            'patient_name': self.patient_name_edit.text().strip(),
            'patient_id': self.patient_id_edit.text().strip(),
            'output_dir': str(Path(self.output_dir_edit.text().strip()).expanduser()),
        }
