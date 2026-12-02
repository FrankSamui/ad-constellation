"""Qt application bootstrap for AD Constellation."""

from __future__ import annotations

from collections.abc import Callable

from PyQt5.QtCore import QLocale, Qt
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication, QMessageBox

from core.i18n import DEFAULT_LANGUAGE, LANGUAGE_ZH_CN, localize_error, tr
from core.version import APP_VERSION
from ui.localization import install_qt_translation
from ui.theme import apply_light_theme
from utils.app_paths import APP_PATHS
from utils.app_settings import AppSettings, AppSettingsError


def configure_vtk_runtime() -> None:
    """Initialize VTK and suppress non-actionable native warning dialogs."""
    from utils.vtk_compat import vtk

    if hasattr(vtk.vtkObject, 'GlobalWarningDisplayOff'):
        vtk.vtkObject.GlobalWarningDisplayOff()
    if hasattr(vtk.vtkOutputWindow, 'SetGlobalWarningDisplay'):
        vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)


def _system_interface_language() -> str:
    """Resolve the initial error-dialog language from the operating system locale."""
    return LANGUAGE_ZH_CN if QLocale.system().language() == QLocale.Chinese else DEFAULT_LANGUAGE


def main(
    startup_complete_callback: Callable[[], None] | None = None,
    startup_progress_callback: Callable[[int, str, str], None] | None = None,
) -> int:
    """Create the Qt application and start the main event loop."""
    if hasattr(Qt, 'AA_DisableWindowContextHelpButton'):
        QApplication.setAttribute(Qt.AA_DisableWindowContextHelpButton, True)
    app = QApplication([])
    app.setApplicationName('AD Constellation')
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName('AD Constellation')
    app.setStyle('Fusion')
    apply_light_theme(app)
    if APP_PATHS.app_icon_path is not None:
        app.setWindowIcon(QIcon(str(APP_PATHS.app_icon_path)))

    language = _system_interface_language()

    def report_progress(percent: int, stage: str) -> None:
        if startup_progress_callback is not None:
            startup_progress_callback(percent, stage, language)

    try:
        settings = AppSettings()
        language = settings.load_language()
        install_qt_translation(app, language)
        report_progress(75, 'startup_preparing_viewer')
        configure_vtk_runtime()
        from ui.main_window import MainWindow

        report_progress(88, 'startup_building_window')
        window = MainWindow(app_settings=settings)
    except AppSettingsError as exc:
        if startup_complete_callback is not None:
            startup_complete_callback()
        config_path = AppSettings.default_config_path()
        install_qt_translation(app, language)
        QMessageBox.critical(
            None,
            tr('configuration_error_title', language),
            tr(
                'configuration_error_message',
                language,
                config_path=config_path,
                details=localize_error(exc, language, fallback_key='error_settings_save_failed_generic'),
            ),
        )
        return 1

    window.showMaximized()
    app.processEvents()
    window.apply_initial_splitter_sizes()
    app.processEvents()
    report_progress(100, 'startup_ready')
    if startup_complete_callback is not None:
        startup_complete_callback()
    return app.exec_()
