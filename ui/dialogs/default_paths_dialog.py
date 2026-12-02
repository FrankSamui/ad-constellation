from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Mapping

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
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


class DefaultPathsDialog(QDialog):
    """Collect persistent default directories used by file-selection workflows."""

    FIELD_GROUPS = OrderedDict([
        ('group_file', OrderedDict([
            ('nii_dir', 'field_nii_dir'),
            ('vbm_data_dir', 'field_vbm_data_dir'),
        ])),
        ('group_preprocessing', OrderedDict([
            ('dcm_dir', 'field_dcm_dir'),
            ('cat12_segment_t1_dir', 'field_cat12_segment_t1_dir'),
            ('cat12_covariate_excel_dir', 'field_cat12_covariate_excel_dir'),
            ('cat12_xml_to_xlsx_dir', 'field_cat12_xml_to_xlsx_dir'),
            ('spm12_dir', 'field_spm12_dir'),
        ])),
        ('group_inference', OrderedDict([
            ('model_dir', 'field_model_dir'),
            ('report_output_dir', 'field_report_output_dir'),
        ])),
        ('group_download', OrderedDict([
            ('cat12_root_dir', 'field_cat12_root_dir'),
        ])),
    ])

    FIELD_TITLES = {
        'nii_dir': 'select_nii_dir',
        'vbm_data_dir': 'select_vbm_data_dir',
        'dcm_dir': 'select_dcm_dir',
        'cat12_segment_t1_dir': 'select_cat12_segment_t1_dir',
        'cat12_covariate_excel_dir': 'select_cat12_covariate_excel_dir',
        'cat12_xml_to_xlsx_dir': 'select_cat12_xml_to_xlsx_dir',
        'report_output_dir': 'select_report_output_dir',
        'model_dir': 'select_model_dir',
        'spm12_dir': 'select_spm12_dir',
        'cat12_root_dir': 'select_cat12_root_dir',
    }

    def __init__(
        self,
        parent=None,
        *,
        path_defaults: Mapping[str, str] | None = None,
        factory_defaults: Mapping[str, str] | None = None,
        fallback_dir: str = '',
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self.setWindowTitle(self._t('default_paths_title'))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(820, 560)
        self._fallback_dir = str(fallback_dir or os.getcwd())
        self._edits: dict[str, QLineEdit] = {}
        self._warning_labels: dict[str, QLabel] = {}
        self._factory_defaults = self._normalize_values(dict(factory_defaults or {}), allow_empty=False)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        description = QLabel(self._t('default_paths_description'))
        description.setWordWrap(True)
        outer_layout.addWidget(description)

        values = self._normalize_values(dict(path_defaults or {}), allow_empty=True)
        for group_key, fields in self.FIELD_GROUPS.items():
            group_box = QGroupBox(self._t(group_key), self)
            group_layout = QFormLayout(group_box)
            group_layout.setContentsMargins(10, 10, 10, 10)
            group_layout.setSpacing(8)
            for key, label_key in fields.items():
                line_edit = QLineEdit(str(values.get(key, '') or ''))
                line_edit.setMinimumWidth(520)
                line_edit.textChanged.connect(lambda _text='', field_key=key: self._update_warning(field_key))
                self._edits[key] = line_edit
                group_layout.addRow(self._t(label_key), self._build_directory_row(key, line_edit))
                warning_label = QLabel('', self)
                warning_label.setWordWrap(True)
                set_ui_role(warning_label, 'warning')
                self._warning_labels[key] = warning_label
                group_layout.addRow('', warning_label)
            outer_layout.addWidget(group_box)

        note = QLabel(self._t('default_paths_note'))
        note.setWordWrap(True)
        outer_layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        retranslate_button_box(buttons, self.language)
        reset_button = buttons.addButton(self._t('restore_defaults'), QDialogButtonBox.ResetRole)
        reset_button.clicked.connect(self.restore_defaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)

        self._update_all_warnings()

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def _build_directory_row(self, key: str, line_edit: QLineEdit) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(line_edit)
        browse_button = QPushButton(self._t('browse'))
        browse_button.clicked.connect(lambda _checked=False, field_key=key: self._browse_directory(field_key))
        row.addWidget(browse_button)
        return row

    def _browse_directory(self, key: str) -> None:
        line_edit = self._edits.get(key)
        if line_edit is None:
            return
        start_dir = line_edit.text().strip() or self._fallback_dir
        selected_dir = QFileDialog.getExistingDirectory(self, self._t(self.FIELD_TITLES.get(key, 'select_directory')), start_dir)
        if selected_dir:
            line_edit.setText(self._normalize_path(selected_dir))

    @staticmethod
    def _normalize_path(path_text: str, *, allow_empty: bool = True) -> str:
        text = str(path_text or '').strip()
        if not text:
            if allow_empty:
                return ''
            raise ValueError(tr('default_paths_empty_error', DEFAULT_LANGUAGE))
        path = Path(os.path.expanduser(text))
        return str(path if path.is_absolute() else Path(os.path.abspath(str(path))))

    @classmethod
    def _normalize_values(cls, values: Mapping[str, str], *, allow_empty: bool) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for group_fields in cls.FIELD_GROUPS.values():
            for key in group_fields.keys():
                value = str(values.get(key, '') or '').strip()
                if key == 'spm12_dir' and value and Path(value).name.lower() == 'spm12.exe':
                    value = str(Path(value).parent)
                normalized[key] = cls._normalize_path(value, allow_empty=allow_empty)
        return normalized

    def _field_label(self, key: str) -> str:
        for fields in self.FIELD_GROUPS.values():
            label_key = fields.get(key)
            if label_key:
                return self._t(label_key)
        return key

    def _warning_for_key(self, key: str) -> str:
        path_text = self._normalize_path(self._edits.get(key).text() if key in self._edits else '', allow_empty=True)
        if not path_text:
            return self._t('warning_empty_default')
        path = Path(path_text)
        if key == 'spm12_dir':
            folder = path.parent if path.name.lower() == 'spm12.exe' else path
            if not (folder / 'spm12.exe').exists():
                return self._t('warning_spm12_missing')
            return ''
        if key == 'model_dir':
            classifier_dir = path / 'classifier'
            similarity_dir = path / 'cluster_similarity'
            if not classifier_dir.exists() or not similarity_dir.exists():
                return self._t('warning_model_missing')
            return ''
        if key != 'cat12_root_dir' and not path.exists():
            return self._t('warning_folder_missing')
        return ''

    def _update_warning(self, key: str) -> None:
        label = self._warning_labels.get(key)
        if label is None:
            return
        label.setText(self._warning_for_key(key))
        label.setVisible(bool(label.text()))

    def _update_all_warnings(self) -> None:
        for key in self._edits.keys():
            self._update_warning(key)

    def restore_defaults(self) -> None:
        for key, value in self._factory_defaults.items():
            edit = self._edits.get(key)
            if edit is not None:
                edit.setText(str(value or ''))
        self._update_all_warnings()

    def _first_empty_field(self) -> tuple[str, str] | None:
        for key, edit in self._edits.items():
            if not edit.text().strip():
                return key, self._field_label(key)
        return None

    def accept(self) -> None:
        empty_field = self._first_empty_field()
        if empty_field is not None:
            _key, label = empty_field
            QMessageBox.warning(self, self._t('default_paths_empty_title'), self._t('default_paths_empty_message', field=label))
            return
        self._update_all_warnings()
        super().accept()

    def get_path_defaults(self) -> dict[str, str]:
        return self._normalize_values({key: edit.text() for key, edit in self._edits.items()}, allow_empty=False)
