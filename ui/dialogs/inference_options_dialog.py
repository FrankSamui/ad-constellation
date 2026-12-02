"""Dialog for selecting runtime bundle and explanation precision options."""

from __future__ import annotations

import os
from typing import Dict, Iterable

from model_runtime.runtime_bundle import RuntimeBundleLoader
from utils.classification_targets import (
    CLASSIFICATION_TARGET_OPTIONS,
    DEFAULT_CLASSIFICATION_TARGET,
    normalize_classification_target,
)
from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.localization import retranslate_button_box
from ui.theme import set_ui_role
from ui.widgets import ReliableComboBox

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


PRECISION_PRESETS: Dict[str, Dict[str, int]] = {
    'Low': {'repeats': 16, 'n_steps': 16},
    'Medium': {'repeats': 32, 'n_steps': 32},
    'High': {'repeats': 64, 'n_steps': 64},
}


class InferenceOptionsDialog(QDialog):
    """Collect the model path, model key, and inference options."""

    def __init__(
        self,
        parent=None,
        *,
        default_model_path: str = 'model/pmci_smci',
        default_model_key: str = '',
        available_model_keys: Iterable[str] = (),
        default_precision_label: str = 'Medium',
        default_classification_target: str = DEFAULT_CLASSIFICATION_TARGET,
        model_browse_start_dir: str = '',
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self.setWindowTitle(self._t('inference_settings_title'))
        self.setModal(True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(520, 240)
        self.model_browse_start_dir = str(model_browse_start_dir or '')

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        description = QLabel(self._t('inference_settings_description'))
        description.setWordWrap(True)
        outer_layout.addWidget(description)

        form_layout = QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)

        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(6)
        self.model_path_edit = QLineEdit(default_model_path)
        self.model_path_edit.setPlaceholderText(default_model_path)
        path_row.addWidget(self.model_path_edit)
        browse_button = QPushButton(self._t('browse'))
        set_ui_role(browse_button, 'primary')
        browse_button.clicked.connect(self._browse_model_path)
        path_row.addWidget(browse_button)
        form_layout.addRow(self._t('model_path'), path_row)

        self._no_model_placeholder = self._t('no_models_available')
        self._model_key_items_available = False
        self.model_key_combo = ReliableComboBox()
        self.model_key_combo.setEditable(False)
        self._set_model_key_items(list(available_model_keys), default_model_key)
        form_layout.addRow(self._t('model_key'), self.model_key_combo)

        self.classification_target_combo = ReliableComboBox()
        self.classification_target_combo.addItems(list(CLASSIFICATION_TARGET_OPTIONS))
        self.classification_target_combo.setCurrentText(normalize_classification_target(default_classification_target))
        form_layout.addRow(self._t('classification_target'), self.classification_target_combo)

        self.precision_combo = ReliableComboBox()
        precision_label = default_precision_label if default_precision_label in PRECISION_PRESETS else 'Medium'
        precision_text_keys = {'Low': 'precision_low', 'Medium': 'precision_medium', 'High': 'precision_high'}
        for precision_key in PRECISION_PRESETS.keys():
            self.precision_combo.addItem(self._t(precision_text_keys.get(precision_key, precision_key)), precision_key)
        precision_index = self.precision_combo.findData(precision_label)
        self.precision_combo.setCurrentIndex(precision_index if precision_index >= 0 else self.precision_combo.findData('Medium'))
        form_layout.addRow(self._t('significance_precision'), self.precision_combo)

        outer_layout.addLayout(form_layout)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        retranslate_button_box(buttons, self.language)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)

        self.model_path_edit.textChanged.connect(self._refresh_model_keys_from_input)
        self._refresh_model_keys_from_input(self.model_path_edit.text())

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def _set_model_key_items(self, available_model_keys: Iterable[str], fallback_model_key: str) -> None:
        current_text = self.model_key_combo.currentText().strip() if hasattr(self, 'model_key_combo') else ''
        if current_text == getattr(self, '_no_model_placeholder', ''):
            current_text = ''
        fallback_text = str(fallback_model_key or '').strip()
        key_list = []
        seen = set()
        for item in available_model_keys:
            key = str(item).strip()
            if key and key not in seen:
                key_list.append(key)
                seen.add(key)

        self.model_key_combo.blockSignals(True)
        self.model_key_combo.clear()
        self._model_key_items_available = bool(key_list)
        if key_list:
            self.model_key_combo.setEditable(False)
            self.model_key_combo.setEnabled(True)
            self.model_key_combo.addItems(key_list)
            if current_text in key_list:
                selected_text = current_text
            elif fallback_text in key_list:
                selected_text = fallback_text
            else:
                selected_text = key_list[0]
            self.model_key_combo.setCurrentIndex(key_list.index(selected_text))
        else:
            self.model_key_combo.setEditable(False)
            self.model_key_combo.addItem(self._no_model_placeholder)
            self.model_key_combo.setCurrentIndex(0)
            self.model_key_combo.setEnabled(False)
        self.model_key_combo.blockSignals(False)

    def _browse_model_path(self) -> None:
        """Allow the user to select the directory that contains classifier/ and cluster_similarity/."""
        start_dir = self.model_browse_start_dir or self.model_path_edit.text().strip() or os.getcwd()
        selected_dir = QFileDialog.getExistingDirectory(self, self._t('select_model_path'), start_dir)
        if selected_dir:
            self.model_path_edit.setText(selected_dir)

    def _refresh_model_keys_from_input(self, path_text: str) -> None:
        """Refresh the model-key list when the selected path changes."""
        path_text = str(path_text).strip()
        if not path_text:
            return
        fallback_model_key = self.model_key_combo.currentText().strip()
        if fallback_model_key == self._no_model_placeholder:
            fallback_model_key = ''
        key_list = RuntimeBundleLoader.available_model_keys_from_path(path_text)
        self._set_model_key_items(key_list, fallback_model_key)

    def get_selected_options(self) -> Dict[str, object]:
        """Return the selected runtime and precision options as a plain dictionary."""
        precision_label = self.precision_combo.currentData()
        if not precision_label:
            precision_label = 'Medium'
        preset = dict(PRECISION_PRESETS.get(str(precision_label), PRECISION_PRESETS['Medium']))
        return {
            'model_path': self.model_path_edit.text().strip(),
            'model_key': self.model_key_combo.currentText().strip() if self._model_key_items_available else '',
            'classification_target': self.classification_target_combo.currentText().strip(),
            'analysis_precision_label': str(precision_label),
            'ig_repeats': int(preset['repeats']),
            'ig_n_steps': int(preset['n_steps']),
        }
