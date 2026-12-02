"""Centralized runtime paths for source and installed execution.

The packaged application keeps models, resources, settings, generated reports,
and CAT12 data below the installation directory. The installation root is
resolved from the executable location in frozen builds and from the project root
in source execution.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


CAT12_BUNDLE_NAME = 'CAT12.8_r1931_R2017b_MCR_Win'
SPM12_EXECUTABLE_NAME = 'spm12.exe'


def _embedded_root(bundle_root: Path) -> Path:
    """Return the PyInstaller internal data root for one-folder builds."""
    runtime_root = getattr(sys, '_MEIPASS', None)
    if runtime_root:
        return Path(runtime_root).resolve()
    internal_root = bundle_root / '_internal'
    if getattr(sys, 'frozen', False):
        return internal_root
    return internal_root if internal_root.is_dir() else bundle_root


@dataclass(frozen=True)
class AppPaths:
    """Resolved installation, resource, configuration, and output paths."""

    bundle_root: Path
    embedded_root: Path
    executable_path: Path

    model_dir: Path
    resources_dir: Path
    resources_examples_dir: Path
    resources_logo_dir: Path
    resources_manual_dir: Path

    inference_examples_dir: Path
    inference_reports_dir: Path
    dcm_examples_dir: Path
    cat12_examples_dir: Path
    xml2xlsx_examples_dir: Path

    installer_assets_dir: Path
    app_icon_path: Path | None
    report_logo_path: Path | None
    splash_image_path: Path | None

    settings_dir: Path
    cat12_dir: Path
    cat12_bundle_dir: Path
    cat12_downloads_dir: Path
    default_spm12_executable: Path
    default_mcr_root: Path

    @classmethod
    def detect(cls) -> 'AppPaths':
        """Resolve all paths from the executable location or the source tree."""
        frozen = bool(getattr(sys, 'frozen', False))
        if frozen:
            executable_path = Path(sys.executable).resolve()
            bundle_root = executable_path.parent
        else:
            bundle_root = Path(__file__).resolve().parents[1]
            executable_path = bundle_root / 'main.py'

        embedded_root = _embedded_root(bundle_root)
        resources_dir = bundle_root / 'resources'
        examples_dir = resources_dir / 'examples'
        inference_examples_dir = examples_dir / 'inference_test'
        logo_dir = resources_dir / 'logo'
        manual_dir = resources_dir / 'manual'

        installer_assets_dir = (
            embedded_root / 'app_assets' / 'installer'
            if frozen
            else bundle_root / 'installer' / 'assets'
        )
        app_icon_path = installer_assets_dir / 'setup_icon.ico'
        report_logo_path = logo_dir / 'logo.png'
        splash_image_path = logo_dir / 'splash.png'

        cat12_dir = bundle_root / 'CAT12'
        cat12_bundle_dir = cat12_dir / CAT12_BUNDLE_NAME

        return cls(
            bundle_root=bundle_root,
            embedded_root=embedded_root,
            executable_path=executable_path,
            model_dir=bundle_root / 'model',
            resources_dir=resources_dir,
            resources_examples_dir=examples_dir,
            resources_logo_dir=logo_dir,
            resources_manual_dir=manual_dir,
            inference_examples_dir=inference_examples_dir,
            inference_reports_dir=inference_examples_dir / 'report',
            dcm_examples_dir=examples_dir / 'dcm_test',
            cat12_examples_dir=examples_dir / 'cat12_test',
            xml2xlsx_examples_dir=examples_dir / 'xml2xlsx_test',
            installer_assets_dir=installer_assets_dir,
            app_icon_path=app_icon_path if app_icon_path.is_file() else None,
            report_logo_path=report_logo_path if report_logo_path.is_file() else None,
            splash_image_path=splash_image_path if splash_image_path.is_file() else None,
            settings_dir=bundle_root / 'settings',
            cat12_dir=cat12_dir,
            cat12_bundle_dir=cat12_bundle_dir,
            cat12_downloads_dir=cat12_dir / 'downloads',
            default_spm12_executable=cat12_bundle_dir / SPM12_EXECUTABLE_NAME,
            default_mcr_root=cat12_bundle_dir / 'v93',
        )

    def ensure_runtime_dirs(self) -> None:
        """Create installation-relative directories written by the application."""
        for directory in (
            self.settings_dir,
            self.inference_reports_dir,
            self.cat12_dir,
            self.cat12_downloads_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


APP_PATHS = AppPaths.detect()
