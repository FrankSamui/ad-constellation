"""Background worker for recursive DICOM-to-NIfTI conversion."""

from __future__ import annotations

import threading
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from services.dicom_to_nii_service import DicomConversionError, DicomConversionSummary, DicomToNiiService


class DicomToNiiWorker(QThread):
    """Discover and convert all leaf DICOM folders under one selected directory."""

    progress_changed = pyqtSignal(int, str)
    interaction_requested = pyqtSignal(str, str, str, object)
    finished_success = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, parent, source_root: str, *, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self.source_root = str(source_root)
        self.service = DicomToNiiService(language=self.language)
        self._silent_mode = False

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def _request_user_message(self, level: str, title: str, message: str) -> None:
        if self._silent_mode:
            return
        holder = {'event': threading.Event(), 'silent': False}
        self.interaction_requested.emit(str(level), str(title), str(message), holder)
        holder['event'].wait()
        self._silent_mode = bool(holder.get('silent', False))

    def run(self) -> None:
        try:
            self.progress_changed.emit(2, self._t('dcm_worker_scanning'))
            candidates = self.service.discover_candidates(self.source_root)
            output_dir = str(Path(self.source_root).resolve().parent)
            if not candidates:
                self._request_user_message(
                    'critical',
                    self._t('dcm_to_nii_title'),
                    self._t('dcm_no_candidates'),
                )
                self.finished_success.emit(
                    DicomConversionSummary(
                        root_dir=self.source_root,
                        output_dir=output_dir,
                        converted_paths=tuple(),
                        warning_count=0,
                        error_count=0,
                        skipped_count=0,
                        no_candidates=True,
                    )
                )
                return

            converted_paths: list[str] = []
            warning_count = 0
            error_count = 0
            total = len(candidates)
            for index, candidate in enumerate(candidates, start=1):
                progress_value = 5 + int(round(((index - 1) / max(1, total)) * 90))
                self.progress_changed.emit(progress_value, self._t('dcm_converting', name=candidate.output_name, current=index, total=total))
                try:
                    output_path, warnings = self.service.convert_candidate(candidate, output_dir)
                    converted_paths.append(output_path)
                    for warning in warnings:
                        warning_count += 1
                        self._request_user_message('warning', warning.title, warning.message)
                except DicomConversionError as exc:
                    error_count += 1
                    self._request_user_message(
                        'critical',
                        self._t('dcm_to_nii_title'),
                        self._t('dcm_failed_convert', source_dir=candidate.source_dir, error=exc),
                    )
                except Exception as exc:
                    error_count += 1
                    self._request_user_message(
                        'critical',
                        self._t('dcm_to_nii_title'),
                        self._t('dcm_unexpected_failure', source_dir=candidate.source_dir, error=self._t('error_dicom_conversion_failed_generic')),
                    )

            self.progress_changed.emit(100, self._t('dcm_completed_progress'))
            summary = DicomConversionSummary(
                root_dir=self.source_root,
                output_dir=output_dir,
                converted_paths=tuple(converted_paths),
                warning_count=int(warning_count),
                error_count=int(error_count),
                skipped_count=max(0, total - len(converted_paths) - error_count),
                no_candidates=False,
            )
            self.finished_success.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))
