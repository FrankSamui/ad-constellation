"""File-backed application settings for interface language and default paths."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from core.i18n import DEFAULT_LANGUAGE, LANGUAGE_OPTIONS
from utils.app_paths import APP_PATHS, CAT12_BUNDLE_NAME


CONFIG_SCHEMA_VERSION = 5
CONFIG_FILE_NAME = 'AD_Constellation_settings.json'
PATH_DEFAULT_KEYS = (
    'nii_dir',
    'vbm_data_dir',
    'dcm_dir',
    'cat12_segment_t1_dir',
    'cat12_covariate_excel_dir',
    'cat12_xml_to_xlsx_dir',
    'report_output_dir',
    'model_dir',
    'spm12_dir',
    'cat12_root_dir',
)

BUNDLE_RELATIVE_DEFAULTS = {
    'nii_dir': Path('resources') / 'examples' / 'inference_test',
    'vbm_data_dir': Path('resources') / 'examples' / 'inference_test',
    'dcm_dir': Path('resources') / 'examples' / 'dcm_test',
    'cat12_segment_t1_dir': Path('resources') / 'examples' / 'cat12_test',
    'cat12_covariate_excel_dir': Path('resources') / 'examples' / 'cat12_test',
    'cat12_xml_to_xlsx_dir': Path('resources') / 'examples' / 'xml2xlsx_test',
    'report_output_dir': Path('resources') / 'examples' / 'inference_test' / 'report',
    'model_dir': Path('model') / 'pmci_smci',
    'spm12_dir': Path('CAT12') / CAT12_BUNDLE_NAME,
    'cat12_root_dir': Path('CAT12'),
}


class AppSettingsError(RuntimeError):
    """Raised when the file-backed configuration cannot be safely used."""


class AppSettings:
    """Manage user settings through a validated JSON file."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.config_path = Path(config_path) if config_path is not None else self.default_config_path()
        self._data: dict[str, Any] | None = None

    @staticmethod
    def default_config_path() -> Path:
        return APP_PATHS.settings_dir / CONFIG_FILE_NAME

    @staticmethod
    def default_path_defaults() -> dict[str, str]:
        """Return defaults resolved entirely below the installation directory."""
        try:
            APP_PATHS.ensure_runtime_dirs()
        except OSError as exc:
            raise AppSettingsError(
                f'Unable to create installation data directories below {APP_PATHS.bundle_root}: {exc}'
            ) from exc
        return {
            'nii_dir': str(APP_PATHS.inference_examples_dir),
            'vbm_data_dir': str(APP_PATHS.inference_examples_dir),
            'dcm_dir': str(APP_PATHS.dcm_examples_dir),
            'cat12_segment_t1_dir': str(APP_PATHS.cat12_examples_dir),
            'cat12_covariate_excel_dir': str(APP_PATHS.cat12_examples_dir),
            'cat12_xml_to_xlsx_dir': str(APP_PATHS.xml2xlsx_examples_dir),
            'report_output_dir': str(APP_PATHS.inference_reports_dir),
            'model_dir': str(APP_PATHS.model_dir / 'pmci_smci'),
            'spm12_dir': str(APP_PATHS.cat12_bundle_dir),
            'cat12_root_dir': str(APP_PATHS.cat12_dir),
        }

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        return {
            'schema_version': CONFIG_SCHEMA_VERSION,
            'bundle_root': str(APP_PATHS.bundle_root),
            'language': DEFAULT_LANGUAGE,
            'paths': cls.normalize_path_defaults(cls.default_path_defaults()),
        }

    @staticmethod
    def normalize_default_path(path_text: str, *, spm12_folder: bool = False) -> str:
        text = str(path_text or '').strip()
        if not text:
            raise AppSettingsError('Path values must be non-empty strings.')
        path = Path(os.path.expandvars(os.path.expanduser(text)))
        if spm12_folder and path.name.lower() == 'spm12.exe':
            path = path.parent
        if not path.is_absolute():
            path = Path(os.path.abspath(str(path)))
        return str(path.resolve(strict=False))

    @classmethod
    def normalize_path_defaults(cls, values: Mapping[str, str]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        defaults = cls.default_path_defaults()
        for key in PATH_DEFAULT_KEYS:
            raw_value = values.get(key, defaults[key])
            if not isinstance(raw_value, str) or not raw_value.strip():
                raise AppSettingsError(f'Invalid required path setting: paths.{key}')
            normalized[key] = cls.normalize_default_path(raw_value, spm12_folder=(key == 'spm12_dir'))
        cls.ensure_writable_directories(normalized)
        return normalized

    @staticmethod
    def ensure_writable_directories(values: Mapping[str, str]) -> None:
        """Create only directories that the application writes to by default."""
        report_output = str(values.get('report_output_dir') or '').strip()
        if report_output:
            try:
                Path(report_output).expanduser().mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

    @staticmethod
    def _normalized_compare_path(path_value: str | Path) -> str:
        return os.path.normcase(os.path.normpath(str(path_value)))

    @classmethod
    def _rebase_install_relative_defaults(
        cls,
        paths: dict[str, Any],
        stored_bundle_root: str | Path | None,
        defaults: Mapping[str, str],
    ) -> None:
        """Move unchanged install-relative defaults to the current installation root."""
        if not stored_bundle_root:
            return
        old_root = Path(str(stored_bundle_root)).expanduser()
        for key, relative_path in BUNDLE_RELATIVE_DEFAULTS.items():
            current_value = paths.get(key)
            if not isinstance(current_value, str) or not current_value.strip():
                continue
            old_default = old_root / relative_path
            if cls._normalized_compare_path(current_value) == cls._normalized_compare_path(old_default):
                paths[key] = defaults[key]


    @classmethod
    def _migrate_config(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Normalize supported settings and preserve user-selected custom paths."""
        version = data.get('schema_version', 1)
        if not isinstance(version, int) or version < 1 or version > CONFIG_SCHEMA_VERSION:
            raise AppSettingsError(
                f'Unsupported configuration schema_version: {version!r}. '
                f'Expected an integer from 1 to {CONFIG_SCHEMA_VERSION}.'
            )

        migrated = deepcopy(data)
        paths = migrated.get('paths') if isinstance(migrated.get('paths'), dict) else {}
        defaults = cls.default_path_defaults()
        cls._rebase_install_relative_defaults(paths, migrated.get('bundle_root'), defaults)

        for key in PATH_DEFAULT_KEYS:
            if not isinstance(paths.get(key), str) or not str(paths.get(key)).strip():
                paths[key] = defaults[key]

        migrated['paths'] = paths
        migrated['bundle_root'] = str(APP_PATHS.bundle_root)
        migrated['schema_version'] = CONFIG_SCHEMA_VERSION
        return migrated

    @classmethod
    def validate_config(cls, data: Any) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise AppSettingsError('Configuration root must be a JSON object.')
        migrated = cls._migrate_config(data)
        language = migrated.get('language')
        if language not in LANGUAGE_OPTIONS:
            raise AppSettingsError(f'Invalid language setting: {language!r}.')
        paths = migrated.get('paths')
        if not isinstance(paths, dict):
            raise AppSettingsError('Configuration field paths must be a JSON object.')
        return {
            'schema_version': CONFIG_SCHEMA_VERSION,
            'bundle_root': str(APP_PATHS.bundle_root),
            'language': language,
            'paths': cls.normalize_path_defaults(paths),
        }

    @classmethod
    def _create_runtime_default_config(cls) -> dict[str, Any]:
        return cls.validate_config(cls.default_config())

    def _write_config_file(self, data: Mapping[str, Any]) -> None:
        validated = self.validate_config(deepcopy(dict(data)))
        temp_path = self.config_path.with_name(self.config_path.name + '.tmp')
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with temp_path.open('w', encoding='utf-8') as file_obj:
                json.dump(validated, file_obj, ensure_ascii=False, indent=2)
                file_obj.write('\n')
            os.replace(temp_path, self.config_path)
        except OSError as exc:
            raise AppSettingsError(f'Unable to write configuration file: {exc}') from exc
        self._data = validated

    def _read_config_file(self) -> dict[str, Any]:
        if self._data is not None:
            AppSettings.ensure_writable_directories(self._data.get('paths', {}))
            return deepcopy(self._data)
        if not self.config_path.exists():
            data = self._create_runtime_default_config()
            self._write_config_file(data)
            return deepcopy(data)
        try:
            with self.config_path.open('r', encoding='utf-8') as file_obj:
                raw_data = json.load(file_obj)
        except json.JSONDecodeError as exc:
            raise AppSettingsError(
                f'Configuration JSON is invalid at line {exc.lineno}, column {exc.colno}: {exc.msg}'
            ) from exc
        except OSError as exc:
            raise AppSettingsError(f'Unable to read configuration file: {exc}') from exc
        validated = self.validate_config(raw_data)
        self._data = validated
        if validated != raw_data:
            self._write_config_file(validated)
        return deepcopy(self._data)

    def load_language(self) -> str:
        return str(self._read_config_file()['language'])

    def save_language(self, language: str) -> None:
        if language not in LANGUAGE_OPTIONS:
            raise AppSettingsError(f'Invalid language setting: {language!r}.')
        data = self._read_config_file()
        data['language'] = language
        self._write_config_file(data)

    def load_path_defaults(self) -> dict[str, str]:
        data = self._read_config_file()
        AppSettings.ensure_writable_directories(data['paths'])
        return dict(data['paths'])

    def save_path_defaults(self, values: Mapping[str, str]) -> dict[str, str]:
        data = self._read_config_file()
        normalized_paths = self.normalize_path_defaults(values)
        data['paths'] = normalized_paths
        self._write_config_file(data)
        return normalized_paths
