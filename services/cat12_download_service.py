from __future__ import annotations

import subprocess
import time
import webbrowser
import zipfile
from dataclasses import dataclass
from pathlib import Path

from core.i18n import DEFAULT_LANGUAGE, tr


class Cat12DownloadError(RuntimeError):
    """Raised when the CAT12 standalone bundle cannot be prepared."""


class Cat12DownloadCanceled(RuntimeError):
    """Raised when the user cancels the CAT12 download workflow."""


class Cat12BrowserNotOpened(RuntimeError):
    """Raised when browser-based downloading needs manual setup instructions."""


@dataclass(frozen=True)
class Cat12DownloadResult:
    """Summary returned after the CAT12 standalone bundle workflow finishes."""

    cat12_root: str
    downloads_dir: str
    zip_archive_deleted: bool
    matlab_runtime_installer_path: str
    installer_launch_attempted: bool
    installer_launch_error: str | None


class Cat12DownloadService:
    """Guide CAT12 standalone asset downloads through the user's default browser."""

    CAT12_ZIP_NAME = 'CAT12.8_r1931_R2017b_MCR_Win.zip'
    MCR_INSTALLER_NAME = 'MCR_R2017b_win64_installer.exe'
    CAT12_ZIP_URL = 'https://www.neuro.uni-jena.de/cat12/CAT12.8_r1931_R2017b_MCR_Win.zip'
    MCR_INSTALLER_URL = (
        'https://ssd.mathworks.com/supportfiles/downloads/R2017b/'
        'deployment_files/R2017b/installers/win64/MCR_R2017b_win64_installer.exe'
    )

    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def default_cat12_root(application_root: str | Path) -> Path:
        return Path(application_root).resolve() / 'CAT12'

    @staticmethod
    def has_any_existing_content(cat12_root: str | Path) -> bool:
        root = Path(cat12_root).expanduser().resolve()
        if not root.exists():
            return False
        return any(root.iterdir())

    @classmethod
    def manual_setup_instructions(cls, cat12_root: str | Path, *, language: str = DEFAULT_LANGUAGE) -> str:
        root = Path(cat12_root).expanduser().resolve()
        downloads_dir = root / 'downloads'
        bundle_dir = root / 'CAT12.8_r1931_R2017b_MCR_Win'
        spm_path = bundle_dir / 'spm12.exe'
        return '\n'.join([
            tr('manual_cat12_intro', language),
            '',
            tr('manual_cat12_heading', language),
            tr('manual_cat12_step_1', language, root=root),
            tr('manual_cat12_step_2', language, downloads_dir=downloads_dir),
            tr('manual_cat12_step_3', language, cat12_url=cls.CAT12_ZIP_URL),
            tr('manual_cat12_step_4', language, zip_path=downloads_dir / cls.CAT12_ZIP_NAME),
            tr('manual_cat12_step_5', language, root=root),
            tr('manual_cat12_step_6', language, mcr_url=cls.MCR_INSTALLER_URL),
            tr('manual_cat12_step_7', language, installer_path=downloads_dir / cls.MCR_INSTALLER_NAME),
            tr('manual_cat12_step_8', language, bundle_dir=bundle_dir),
            tr('manual_cat12_step_9', language),
            '',
            tr('manual_cat12_expected', language, spm_path=spm_path),
            '',
            tr('manual_cat12_after', language),
        ])

    @staticmethod
    def _check_canceled(
        cancel_requested: callable | None,
        browser_help_requested: callable | None = None,
        *,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        if browser_help_requested is not None and bool(browser_help_requested()):
            raise Cat12BrowserNotOpened(tr('cat12_browser_stopped', language))
        if cancel_requested is not None and bool(cancel_requested()):
            raise Cat12DownloadCanceled(tr('cat12_download_canceled_message', language))

    @staticmethod
    def _file_signature(path: Path) -> tuple[int | None, int | None, float | None]:
        if not path.exists() or not path.is_file():
            return None, None, None
        stat = path.stat()
        return stat.st_size, getattr(stat, 'st_mtime_ns', None), stat.st_mtime

    @staticmethod
    def _open_directory(path: Path) -> None:
        try:
            subprocess.Popen(['explorer', str(path)])
        except Exception:
            try:
                webbrowser.open(path.resolve().as_uri(), new=0, autoraise=True)
            except Exception:
                pass

    @staticmethod
    def _open_url(url: str) -> None:
        opened = webbrowser.open(url, new=2, autoraise=True)
        if not opened:
            raise Cat12BrowserNotOpened(f'Unable to open the default browser for: {url}')

    @classmethod
    def _wait_for_browser_download(
        cls,
        expected_filename: str,
        destination_dir: Path,
        *,
        progress_callback: callable | None = None,
        cancel_requested: callable | None = None,
        browser_help_requested: callable | None = None,
        label: str,
        timeout_seconds: int = 3600,
        language: str = DEFAULT_LANGUAGE,
    ) -> Path:
        destination_path = destination_dir / expected_filename
        baseline_signature = cls._file_signature(destination_path)
        start_time = time.time()
        stable_counter = 0
        last_signature = None
        while True:
            cls._check_canceled(cancel_requested, browser_help_requested, language=language)
            elapsed = int(time.time() - start_time)
            if elapsed > timeout_seconds:
                raise Cat12DownloadError(
                    tr('cat12_timeout_waiting', language, filename=expected_filename, destination_dir=destination_dir))

            signature = cls._file_signature(destination_path)
            if signature == (None, None, None) or signature == baseline_signature:
                if progress_callback is not None:
                    progress_callback(
                        0,
                        tr('cat12_waiting_for_file', language, label=label, filename=expected_filename, destination_dir=destination_dir, elapsed=elapsed)
                    )
                stable_counter = 0
                last_signature = None
                time.sleep(1.0)
                continue

            if signature == last_signature:
                stable_counter += 1
            else:
                last_signature = signature
                stable_counter = 0

            size_bytes = signature[0] or 0
            size_mb = size_bytes / (1024 * 1024)
            if progress_callback is not None:
                progress_callback(
                    0,
                    tr('cat12_detected_file', language, label=label, size_mb=size_mb, destination_dir=destination_dir)
                )

            if stable_counter >= 2 and size_bytes > 0:
                return destination_path

            time.sleep(1.0)

    @staticmethod
    def _extract_zip(
        zip_path: Path,
        destination_dir: Path,
        *,
        progress_callback: callable | None = None,
        cancel_requested: callable | None = None,
        browser_help_requested: callable | None = None,
        progress_start: int = 0,
        progress_end: int = 100,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        with zipfile.ZipFile(zip_path, 'r') as archive:
            members = archive.infolist()
            total_members = max(1, len(members))
            for index, member in enumerate(members, start=1):
                Cat12DownloadService._check_canceled(cancel_requested, browser_help_requested, language=language)
                archive.extract(member, path=destination_dir)
                if progress_callback is not None:
                    ratio = index / total_members
                    progress_value = progress_start + int(round((progress_end - progress_start) * ratio))
                    progress_callback(progress_value, tr('cat12_extracting_bundle', language, current=index, total=total_members))

    def download_and_prepare(
        self,
        cat12_root: str | Path,
        *,
        progress_callback: callable | None = None,
        cancel_requested: callable | None = None,
        browser_help_requested: callable | None = None,
        language: str = DEFAULT_LANGUAGE,
    ) -> Cat12DownloadResult:
        cat12_root = Path(cat12_root).expanduser().resolve()
        downloads_dir = cat12_root / 'downloads'
        zip_path = downloads_dir / self.CAT12_ZIP_NAME
        installer_path = downloads_dir / self.MCR_INSTALLER_NAME
        if progress_callback is not None:
            progress_callback(2, tr('cat12_preparing_root', language, root=cat12_root))
        cat12_root.mkdir(parents=True, exist_ok=True)
        downloads_dir.mkdir(parents=True, exist_ok=True)
        self._check_canceled(cancel_requested, browser_help_requested, language=language)

        if progress_callback is not None:
            progress_callback(
                10,
                tr('cat12_opening_zip_browser', language, downloads_dir=downloads_dir),
            )
        self._open_url(self.CAT12_ZIP_URL)
        zip_path = self._wait_for_browser_download(
            self.CAT12_ZIP_NAME,
            downloads_dir,
            progress_callback=(lambda _value, text: progress_callback(20, text)) if progress_callback is not None else None,
            cancel_requested=cancel_requested,
            browser_help_requested=browser_help_requested,
            label='CAT12 ZIP',
            language=language,
        )
        self._check_canceled(cancel_requested, browser_help_requested, language=language)
        if progress_callback is not None:
            progress_callback(30, tr('cat12_extracting_zip', language, root=cat12_root))
        self._extract_zip(
            zip_path,
            cat12_root,
            progress_callback=progress_callback,
            cancel_requested=cancel_requested,
            browser_help_requested=browser_help_requested,
            progress_start=30,
            progress_end=75,
            language=language,
        )
        self._check_canceled(cancel_requested, browser_help_requested, language=language)

        zip_deleted = False
        if progress_callback is not None:
            progress_callback(76, tr('cat12_removing_zip', language))
        try:
            if zip_path.exists():
                zip_path.unlink()
                zip_deleted = True
        except Exception:
            zip_deleted = False

        self._check_canceled(cancel_requested, browser_help_requested, language=language)

        bundle_dir = cat12_root / 'CAT12.8_r1931_R2017b_MCR_Win'
        if progress_callback is not None:
            progress_callback(
                80,
                tr('cat12_opening_mcr_browser', language, downloads_dir=downloads_dir, bundle_dir=bundle_dir),
            )
        self._open_url(self.MCR_INSTALLER_URL)
        installer_path = self._wait_for_browser_download(
            self.MCR_INSTALLER_NAME,
            downloads_dir,
            progress_callback=(lambda _value, text: progress_callback(88, text)) if progress_callback is not None else None,
            cancel_requested=cancel_requested,
            browser_help_requested=browser_help_requested,
            label='MATLAB Runtime installer',
            language=language,
        )
        self._check_canceled(cancel_requested, browser_help_requested, language=language)
        if progress_callback is not None:
            progress_callback(95, tr('cat12_mcr_ready', language, downloads_dir=downloads_dir))
        if progress_callback is not None:
            progress_callback(100, tr('cat12_workflow_completed', language))
        return Cat12DownloadResult(
            cat12_root=str(cat12_root),
            downloads_dir=str(downloads_dir),
            zip_archive_deleted=bool(zip_deleted),
            matlab_runtime_installer_path=str(installer_path),
            installer_launch_attempted=False,
            installer_launch_error=None,
        )
