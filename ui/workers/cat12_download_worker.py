from __future__ import annotations

from PyQt5.QtCore import QThread, pyqtSignal

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr

from services.cat12_download_service import (
    Cat12BrowserNotOpened,
    Cat12DownloadCanceled,
    Cat12DownloadError,
    Cat12DownloadResult,
    Cat12DownloadService,
)


class Cat12DownloadWorker(QThread):
    """Background worker for downloading and preparing CAT12 standalone assets."""

    progress_changed = pyqtSignal(int, str)
    finished_success = pyqtSignal(object)
    failed = pyqtSignal(str)
    canceled = pyqtSignal(str)
    browser_help_requested = pyqtSignal(str)

    def __init__(self, parent, cat12_root: str, *, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.cat12_root = str(cat12_root)
        self.language = normalize_language(language)
        self.service = Cat12DownloadService()
        self._cancel_requested = False
        self._browser_help_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def request_browser_help(self) -> None:
        self._browser_help_requested = True

    def _is_cancel_requested(self) -> bool:
        return bool(self._cancel_requested)

    def _is_browser_help_requested(self) -> bool:
        return bool(self._browser_help_requested)

    def run(self) -> None:
        try:
            result = self.service.download_and_prepare(
                self.cat12_root,
                progress_callback=self._emit_progress,
                cancel_requested=self._is_cancel_requested,
                browser_help_requested=self._is_browser_help_requested,
                language=self.language,
            )
            if not isinstance(result, Cat12DownloadResult):
                raise Cat12DownloadError(tr('download_cat12_invalid_result', self.language))
            self.finished_success.emit(result)
        except Cat12BrowserNotOpened:
            self.browser_help_requested.emit(Cat12DownloadService.manual_setup_instructions(self.cat12_root, language=self.language))
        except Cat12DownloadCanceled as exc:
            self.canceled.emit(str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))

    def _emit_progress(self, value: int, text: str) -> None:
        self.progress_changed.emit(int(value), str(text))
