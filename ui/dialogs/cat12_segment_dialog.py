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


class Cat12SegmentDialog(QDialog):
    """Collect the T1 MRI, SPM executable, and covariate workbook for CAT12 segmentation."""

    def __init__(
        self,
        parent=None,
        *,
        default_native_path: str = '',
        default_spm_path: str = '',
        default_covariate_path: str = '',
        native_browse_dir: str = '',
        spm_browse_dir: str = '',
        covariate_browse_dir: str = '',
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self.setWindowTitle(self._t('cat12_segment_title'))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(660, 240)
        self.native_browse_dir = str(native_browse_dir or '')
        self.spm_browse_dir = str(spm_browse_dir or '')
        self.covariate_browse_dir = str(covariate_browse_dir or '')

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        description = QLabel(self._t('cat12_segment_description'))
        description.setWordWrap(True)
        outer_layout.addWidget(description)

        form_layout = QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)

        self.native_path_edit = QLineEdit(default_native_path)
        self.spm_path_edit = QLineEdit(default_spm_path)
        self.covariate_path_edit = QLineEdit(default_covariate_path)

        form_layout.addRow(self._t('t1_mri'), self._build_path_row(self.native_path_edit, self._browse_native_path))
        form_layout.addRow('spm12.exe', self._build_path_row(self.spm_path_edit, self._browse_spm_path))
        form_layout.addRow(self._t('covariate_excel'), self._build_path_row(self.covariate_path_edit, self._browse_covariate_path))

        outer_layout.addLayout(form_layout)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        retranslate_button_box(buttons, self.language)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def _build_path_row(self, line_edit: QLineEdit, browse_callback) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(line_edit)
        button = QPushButton(self._t('browse'))
        button.clicked.connect(browse_callback)
        row.addWidget(button)
        return row

    @staticmethod
    def _existing_parent_or_directory(path_text: str) -> str:
        path_text = str(path_text or '').strip()
        if not path_text:
            return ''
        if os.path.isdir(path_text):
            return path_text
        parent = os.path.dirname(path_text)
        return parent if parent and os.path.isdir(parent) else path_text

    def _browse_native_path(self) -> None:
        start_dir = self.native_browse_dir or self._existing_parent_or_directory(self.native_path_edit.text())
        file_path, _ = QFileDialog.getOpenFileName(self, self._t('select_t1_mri'), start_dir, self._t('file_filter_nii'))
        if file_path:
            self.native_path_edit.setText(file_path)

    def _browse_spm_path(self) -> None:
        start_dir = self.spm_browse_dir or self._existing_parent_or_directory(self.spm_path_edit.text())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self._t('select_spm12_exe'),
            start_dir,
            self._t('file_filter_spm_exe'),
        )
        if file_path:
            self.spm_path_edit.setText(file_path)

    def _browse_covariate_path(self) -> None:
        start_dir = self.covariate_browse_dir or self._existing_parent_or_directory(self.covariate_path_edit.text())
        file_path, _ = QFileDialog.getOpenFileName(self, self._t('select_covariate_excel'), start_dir, self._t('file_filter_excel'))
        if file_path:
            self.covariate_path_edit.setText(file_path)

    def get_selected_paths(self) -> dict[str, str]:
        return {
            'native_path': self.native_path_edit.text().strip(),
            'spm_path': self.spm_path_edit.text().strip(),
            'covariate_path': self.covariate_path_edit.text().strip(),
        }
