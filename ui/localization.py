"""Qt localization helpers shared by windows and dialogs."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QLibraryInfo, QLocale, QTranslator
from PyQt5.QtWidgets import QApplication, QDialogButtonBox

from core.i18n import LANGUAGE_ZH_CN, normalize_language, tr


_STANDARD_BUTTON_KEYS = {
    QDialogButtonBox.Ok: 'button_ok',
    QDialogButtonBox.Cancel: 'cancel',
    QDialogButtonBox.Close: 'close',
    QDialogButtonBox.Save: 'button_save',
    QDialogButtonBox.Reset: 'button_reset',
    QDialogButtonBox.RestoreDefaults: 'restore_defaults',
    QDialogButtonBox.Yes: 'button_yes',
    QDialogButtonBox.No: 'button_no',
    QDialogButtonBox.Apply: 'button_apply',
}


def install_qt_translation(app: QApplication, language: str) -> None:
    """Install the matching Qt translation catalog for standard controls."""
    previous = getattr(app, '_ad_qt_translator', None)
    if previous is not None:
        app.removeTranslator(previous)

    normalized = normalize_language(language)
    locale_name = 'zh_CN' if normalized == LANGUAGE_ZH_CN else 'en_US'
    QLocale.setDefault(QLocale(locale_name))

    translator = QTranslator(app)
    loaded = False
    if normalized == LANGUAGE_ZH_CN:
        translations_path = Path(QLibraryInfo.location(QLibraryInfo.TranslationsPath))
        for base_name in ('qtbase_zh_CN', 'qt_zh_CN'):
            if translator.load(base_name, str(translations_path)):
                loaded = True
                break
    if loaded:
        app.installTranslator(translator)
    app._ad_qt_translator = translator


def retranslate_button_box(button_box: QDialogButtonBox, language: str) -> None:
    """Set deterministic bilingual labels for standard dialog buttons."""
    normalized = normalize_language(language)
    for standard_button, key in _STANDARD_BUTTON_KEYS.items():
        button = button_box.button(standard_button)
        if button is not None:
            button.setText(tr(key, normalized))
