"""Background worker for CAT12 standalone segmentation."""

from __future__ import annotations

import time
import uuid

from PyQt5.QtCore import QThread, pyqtSignal

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr

from services.cat12_preprocessing_service import Cat12PreprocessingService, Cat12ProcessingError


class Cat12SegmentWorker(QThread):
    """Launch CAT12 in a visible command window and monitor the task asynchronously."""

    task_started = pyqtSignal(str, str, int, str)
    progress_changed = pyqtSignal(int, str)
    finished_success = pyqtSignal(str, object)
    failed = pyqtSignal(str, str, object)

    def __init__(self, parent, native_path: str, spm_executable_path: str, covariate_excel_path: str, *, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self.task_id = uuid.uuid4().hex
        self.native_path = str(native_path)
        self.spm_executable_path = str(spm_executable_path)
        self.covariate_excel_path = str(covariate_excel_path)
        self.service = Cat12PreprocessingService()
        self.subject = ''
        self.pid: int | None = None
        self._stop_requested = False
        self._task_info = None
        self._process = None

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)

    def request_stop(self) -> None:
        self._stop_requested = True
        if self._task_info is None or self.pid is None:
            return
        self.progress_changed.emit(2, self._t('cat12_worker_stopping', subject=self.subject))
        self.service.terminate_process_tree(self.pid)

    def run(self) -> None:
        try:
            self.progress_changed.emit(0, self._t('cat12_worker_preparing'))
            task_info = self.service.prepare_segment_task(self.native_path, self.spm_executable_path, self.covariate_excel_path)
            self._task_info = task_info
            self.subject = task_info.subject

            self.progress_changed.emit(5, self._t('cat12_worker_launching'))
            process = self.service.launch_segment_task(task_info)
            self._process = process
            self.pid = int(process.pid)
            self.task_started.emit(self.task_id, self.subject, int(process.pid), task_info.native_path)
            self.progress_changed.emit(10, self._t('cat12_worker_running'))

            while True:
                if self._stop_requested:
                    self.service.terminate_process_tree(int(process.pid))
                return_code = process.poll()
                if return_code is not None:
                    break
                time.sleep(0.5)

            if self._stop_requested:
                self.progress_changed.emit(95, self._t('cat12_worker_finalizing_interrupted'))
                self.service.finalize_failed_task(task_info)
                raise Cat12ProcessingError(
                    self._t('cat12_worker_stopped_error'),
                    archive_dir=str(self.service.archive_path_for_task(task_info)),
                    log_path=str(self.service.archive_log_path_for_task(task_info)),
                )

            if int(return_code) != 0:
                self.progress_changed.emit(95, self._t('cat12_worker_finalizing_incomplete'))
                archive_dir = self.service.finalize_failed_task(task_info)
                raise Cat12ProcessingError(
                    self._t('cat12_worker_failed_error'),
                    archive_dir=str(archive_dir),
                    log_path=str(archive_dir / task_info.log_path.name),
                )

            self.progress_changed.emit(95, self._t('cat12_worker_publishing'))
            result = self.service.finalize_successful_task(task_info)
            self.progress_changed.emit(100, self._t('cat12_worker_completed'))
            self.finished_success.emit(self.task_id, result)
        except Cat12ProcessingError as exc:
            payload = {
                'archive_dir': getattr(exc, 'archive_dir', None),
                'log_path': getattr(exc, 'log_path', None),
                'spm_executable_path': self.spm_executable_path,
                'subject': self.subject,
                'pid': self.pid,
                'native_path': self.native_path,
            }
            self.failed.emit(self.task_id, str(exc), payload)
        except Exception as exc:
            payload = {
                'archive_dir': None,
                'log_path': None,
                'spm_executable_path': self.spm_executable_path,
                'subject': self.subject,
                'pid': self.pid,
                'native_path': self.native_path,
            }
            self.failed.emit(self.task_id, str(exc), payload)
