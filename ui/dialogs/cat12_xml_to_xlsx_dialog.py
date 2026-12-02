from __future__ import annotations

import os

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.localization import retranslate_button_box


class Cat12XmlToXlsxDialog(QDialog):
    """Collect CAT12 report XML, ROI XML, and covariate workbook paths."""

    def __init__(self, parent=None, *, browse_dir: str = '', language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self.browse_dir = str(browse_dir or '')
        self.setWindowTitle(self._t('cat12_xml_to_xlsx_title'))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(720, 250)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        description = QLabel(self._t('cat12_xml_to_xlsx_description'))
        description.setWordWrap(True)
        outer_layout.addWidget(description)

        form_layout = QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)

        self.report_xml_edit = QLineEdit()
        self.roi_xml_edit = QLineEdit()
        self.covariate_edit = QLineEdit()

        form_layout.addRow(
            self._t('cat12_report_xml'),
            self._build_path_row(self.report_xml_edit, self._browse_report_xml),
        )
        form_layout.addRow(
            self._t('cat12_roi_xml'),
            self._build_path_row(self.roi_xml_edit, self._browse_roi_xml),
        )
        form_layout.addRow(
            self._t('covariate_excel'),
            self._build_path_row(self.covariate_edit, self._browse_covariate),
        )
        outer_layout.addLayout(form_layout)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        retranslate_button_box(buttons, self.language)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def _build_path_row(self, line_edit: QLineEdit, callback) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(line_edit)
        button = QPushButton(self._t('browse'))
        button.clicked.connect(callback)
        row.addWidget(button)
        return row

    def _start_directory(self, current_text: str) -> str:
        current = str(current_text or '').strip()
        if current:
            if os.path.isdir(current):
                return current
            parent = os.path.dirname(current)
            if parent and os.path.isdir(parent):
                return parent
        return self.browse_dir

    def _browse_report_xml(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self._t('select_cat12_report_xml'),
            self._start_directory(self.report_xml_edit.text()),
            self._t('file_filter_xml'),
        )
        if file_path:
            self.report_xml_edit.setText(file_path)

    def _browse_roi_xml(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self._t('select_cat12_roi_xml'),
            self._start_directory(self.roi_xml_edit.text()),
            self._t('file_filter_xml'),
        )
        if file_path:
            self.roi_xml_edit.setText(file_path)

    def _browse_covariate(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self._t('select_covariate_excel'),
            self._start_directory(self.covariate_edit.text()),
            self._t('file_filter_excel'),
        )
        if file_path:
            self.covariate_edit.setText(file_path)

    def get_selected_paths(self) -> dict[str, str]:
        return {
            'report_xml_path': self.report_xml_edit.text().strip(),
            'roi_xml_path': self.roi_xml_edit.text().strip(),
            'covariate_path': self.covariate_edit.text().strip(),
        }
