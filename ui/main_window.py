"""Main Qt window coordinating case loading, inference, and visualization."""

from __future__ import annotations

import multiprocessing
import os
import pickle
import queue
import re
import tempfile
import time
from datetime import datetime
from functools import cached_property
from typing import TYPE_CHECKING
from pathlib import Path
from html import escape

import numpy as np

from PyQt5.QtCore import QEventLoop, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QIcon
from PyQt5.QtWidgets import (
    QAction,
    QActionGroup,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
    QProgressDialog,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
)
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from core.config import UI_DEFAULTS
from model_runtime.runtime_bundle import RuntimeBundleLoader
from visualization.render_presets import get_color_preset_names
from services.case_loader import CaseLoaderService
from services.inference_service import InferenceService
from services.cluster_similarity_service import ClusterSimilarityService
from services.cat12_preprocessing_service import Cat12RunResult
from services.patient_report_service import PatientReportPayload, ReportAttributionItem
from services.report_render_process import ReportRenderJob, ReportVolumeSnapshot, run_report_render_job
from services.cat12_download_service import Cat12DownloadResult, Cat12DownloadService
from ui.dialogs import Cat12DownloadProgressDialog, Cat12SegmentDialog, Cat12XmlToXlsxDialog, CurrentSegmentTasksDialog, DefaultPathsDialog, InferenceOptionsDialog, ManualCat12SetupDialog, MissingFeatureInputDialog, PatientReportDialog
from ui import StyledTextLine
from ui.widgets import AttributionBarChart, CollapsibleSection, LabeledValueField, NumericSliderControl, ReliableComboBox
from ui.localization import install_qt_translation
from ui.theme import set_ui_role
from ui.workers import Cat12DownloadWorker, Cat12SegmentWorker, ClusterRefreshWorker, DicomToNiiWorker, InferenceWorker
from visualization.overlay_constellation import ConstellationOverlayController
from visualization.overlay_roi import ROIOverlayController
from visualization.overlay_surface_proxy import SurfaceProxyController
from visualization.mpr_slice_viewer import MPRSliceViewer
from visualization.scene_state import VolumeSceneState
from visualization.vtk_volume_viewer import VTKVolumeViewer
from visualization.vtk_localization import vtk_localize_category, vtk_tr
from data.volume_data import VolumeData
from utils.debug_utils import debug_log, error_log, warn_log
from core.i18n import DEFAULT_LANGUAGE, LANGUAGE_OPTIONS, LocalizedError, Translator, language_native_name, localize_error, normalize_language
from utils.nii_utils import extract_subject_from_path, resolve_case_file_set
from utils.torch_utils import get_device
from utils.excel_utils import find_duplicate_excel_columns, find_missing_feature_columns, load_excel_dataframe, match_unique_subject_row
from utils.cluster_combo import DISTANCE_LIMIT_LEVELS, combo_key as build_combo_key, distance_index_to_value, distance_value_to_index, distance_value_to_label
from utils.app_paths import APP_PATHS
from utils.app_settings import AppSettings, AppSettingsError
from utils.classification_targets import (
    is_negative_binary_label,
    is_positive_binary_label,
    map_binary_label_to_target,
    normalize_classification_target,
)


if TYPE_CHECKING:
    from services.explanation_service import ExplanationResult, ExplanationService


class ControlledProgressDialog(QProgressDialog):
    """Progress dialog with explicit control over user-initiated window closes."""

    close_requested = pyqtSignal()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._allow_programmatic_close = False
        self._close_requests_cancel = False

    def set_allow_programmatic_close(self, value: bool) -> None:
        self._allow_programmatic_close = bool(value)

    def set_close_requests_cancel(self, value: bool) -> None:
        self._close_requests_cancel = bool(value)

    def cancel(self) -> None:
        if self._allow_programmatic_close:
            super().cancel()
            return
        if self._close_requests_cancel:
            self.close_requested.emit()

    def reject(self) -> None:
        if self._allow_programmatic_close:
            super().reject()
            return
        if self._close_requests_cancel:
            self.close_requested.emit()

    def closeEvent(self, event) -> None:
        if self._allow_programmatic_close:
            super().closeEvent(event)
            return
        if self._close_requests_cancel:
            self.close_requested.emit()
            event.accept()
            return
        event.ignore()


class AdaptiveButtonGrid(QWidget):
    """Adaptive button grid that prevents horizontal truncation."""

    def __init__(self, parent: QWidget | None = None, *, spacing: int = 4) -> None:
        super().__init__(parent)
        self._buttons: list[QPushButton] = []
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setHorizontalSpacing(int(spacing))
        self._layout.setVerticalSpacing(int(spacing))
        self._current_columns = 0

    def set_buttons(self, buttons: list[QPushButton]) -> None:
        self._buttons = [button for button in buttons if button is not None]
        for button in self._buttons:
            button.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Fixed)
            button.setMinimumHeight(max(28, int(button.minimumHeight() or 0)))
            button.setMinimumWidth(max(108, int(button.sizeHint().width())))
        self._relayout()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout()

    def _column_count_for_width(self, width: int) -> int:
        button_count = len(self._buttons)
        if button_count <= 1:
            return button_count
        available = max(1, int(width) - self._layout.contentsMargins().left() - self._layout.contentsMargins().right())
        spacing = int(self._layout.horizontalSpacing())
        min_button_width = 0
        for button in self._buttons:
            hint = button.sizeHint()
            min_button_width = max(min_button_width, int(hint.width()))
        min_button_width = max(84, min_button_width)
        for columns in range(button_count, 0, -1):
            required = columns * min_button_width + max(0, columns - 1) * spacing
            if required <= available:
                return columns
        return 1

    def _clear_layout(self) -> None:
        while self._layout.count() > 0:
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(self)

    def _relayout(self) -> None:
        if not self._buttons:
            return
        columns = max(1, self._column_count_for_width(self.width()))
        if columns == self._current_columns and self._layout.count() == len(self._buttons):
            return
        self._current_columns = columns
        self._clear_layout()
        for index, button in enumerate(self._buttons):
            row = index // columns
            column = index % columns
            self._layout.addWidget(button, row, column)
        for column in range(columns):
            self._layout.setColumnStretch(column, 1)



class MainWindow(QMainWindow):
    """Main application window coordinating UI, inference, and visualization."""

    VIEW_MODE_2D_T1 = '2D_T1'
    VIEW_MODE_3D_T1 = '3D_T1'
    VIEW_MODE_3D_GM = '3D_GM'
    T1_VIEW_COLOR_PRESET = 'Gray'
    GM_VIEW_COLOR_PRESET = 'Viridis'
    GENERAL_SLIDER_RENDER_DEBOUNCE_MS = 300
    CLIP_INTERACTIVE_RENDER_DEBOUNCE_MS = 24
    CLIP_INTERACTION_SETTLE_MS = 180
    CLUSTER_REFRESH_DEBOUNCE_MS = 300
    HIGH_COST_SLIDER_SETTLE_MS = 0
    RESULT_POSITIVE_COLOR = '#c62828'
    RESULT_NEGATIVE_COLOR = '#1f6fd2'
    TIP_POSITIVE_COLOR = '#ec4e4e'
    TIP_NEGATIVE_COLOR = '#7ec8ff'
    TIP_NEUTRAL_COLOR = '#d8d8d8'
    RESULT_MODE_USER = 'user'
    RESULT_MODE_DEVELOPER = 'developer'

    @property
    def language(self) -> str:
        return self._translator.language

    @language.setter
    def language(self, value: object) -> None:
        if hasattr(self, '_translator'):
            self._translator.set_language(value)
        else:
            self._translator = Translator(value)

    @cached_property
    def explanation_service(self) -> ExplanationService:
        from services.explanation_service import ExplanationService

        return ExplanationService()

    def __init__(self, *, app_settings: AppSettings | None = None) -> None:
        super().__init__()
        self.native_volume_data = VolumeData()
        self.gm_volume_data = VolumeData()
        self.viewer = None
        self.case_loader = CaseLoaderService()
        self.app_settings = app_settings if app_settings is not None else AppSettings()
        self.language = self._load_language()
        self.path_defaults = self._load_path_defaults()
        self.model_path = self._default_model_path()
        self.cluster_similarity_root = RuntimeBundleLoader.suggest_cluster_similarity_root(self.model_path)
        self.bundle_loader = RuntimeBundleLoader(model_path=self.model_path, model_key=UI_DEFAULTS.default_model_key)
        self.inference_service = InferenceService(self.bundle_loader)
        self.cluster_similarity_service = ClusterSimilarityService(self.cluster_similarity_root)
        self.roi_overlay = ROIOverlayController()
        self.constellation_overlay = ConstellationOverlayController(language=self.language)
        self.surface_proxy_overlay = SurfaceProxyController(self.roi_overlay, self.constellation_overlay)
        self.scene_state = VolumeSceneState(
            volume_data=self.native_volume_data,
            roi_overlay=self.roi_overlay,
            constellation_overlay=self.constellation_overlay,
        )
        self.current_view_mode = ''

        self.current_native_path = None
        self.current_gm_path = None
        self.current_y_path = None
        self.current_excel_path = None
        self.current_cat12_native_path = None
        self.current_cat12_spm_path = self._default_cat12_spm12_path()
        self.current_cat12_covariate_path = None
        self.current_inference_result = None
        self.current_explanation_result = None
        self.has_inference_result = False

        self.file_label = None
        self.gm_file_label = None
        self.y_file_label = None
        self.excel_label = None
        self.metadata_label = None
        self.file_details_section = None
        self.color_combo = None
        self.opacity_control = None
        self.contrast_control = None
        self.smoothing_checkbox = None
        self.clip_x_control = None
        self.clip_y_control = None
        self.clip_z_control = None
        self.axial_button = None
        self.coronal_button = None
        self.sagittal_button = None
        self.camera_button_grid = None
        self.reset_all_button = None
        self.roi_checkbox = None
        self.constellation_checkbox = None
        self.overlay_always_on_top_checkbox = None
        self.cluster_distance_control = None
        self.min_cluster_control = None
        self.granularity_control = None
        self.roi_brightness_control = None
        self.constellation_brightness_control = None
        self.result_summary_label = None
        self.result_text = None
        self.result_mode_stack = None
        self.result_user_page = None
        self.result_developer_page = None
        self.result_user_mode_button = None
        self.result_developer_mode_button = None
        self.result_mode_button_group = None
        self.current_result_mode = self.RESULT_MODE_USER
        self.main_splitter = None
        self.control_panel = None
        self.viewer_panel = None
        self.result_panel = None
        self.current_analysis_precision_label = None
        self.current_classification_target = UI_DEFAULTS.default_classification_target
        self.vtk_widget = None
        self.viewer_container = None
        self.viewer_stack = None
        self.mpr_viewer = None
        self.three_d_controls_widget = None
        self.action_view_2d_t1 = None
        self.action_view_3d_t1 = None
        self.action_view_3d_gm = None
        self.file_menu = None
        self.view_menu = None
        self.preprocessing_menu = None
        self.infer_menu = None
        self.settings_menu = None
        self.action_open = None
        self.action_excel = None
        self.action_infer = None
        self.action_dcm_to_nii = None
        self.action_cat12_xml_to_xlsx = None
        self.action_cat12_segment = None
        self.action_current_segment_tasks = None
        self.action_download_cat12 = None
        self.action_default_paths = None
        self.language_menu = None
        self.language_action_group = None
        self.language_actions = {}
        self.display_controls_label = None
        self.color_preset_label = None
        self.internal_view_clipping_label = None
        self.explanation_layers_label = None
        self.result_title_label = None
        self.user_predicted_class_title_label = None
        self.user_predicted_class_value_label = None
        self.user_confidence_title_label = None
        self.user_confidence_value_label = None
        self.user_roi_chart_title_label = None
        self.user_roi_chart = None
        self.user_category_chart_title_label = None
        self.user_category_chart = None
        self.user_constellation_chart_title_label = None
        self.user_constellation_chart = None
        self.user_report_button = None
        self.explain_section = None
        self.advanced_section = None
        self.advanced_title_label = None
        self.progress_dialog = None
        self._inference_cancel_requested = False
        self.inference_worker = None
        self.cat12_workers: dict[str, Cat12SegmentWorker] = {}
        self.cat12_task_records: dict[str, dict] = {}
        self.current_segment_tasks_dialog = None
        self.dcm_to_nii_worker = None
        self.cat12_download_worker = None
        self.cat12_download_progress_dialog = None
        self._cat12_download_cancel_requested = False
        self._cat12_browser_help_requested = False
        self._manual_cat12_setup_warning_shown = False
        self.cluster_refresh_worker = None
        self._cluster_refresh_initializing_result = False
        self._cluster_refresh_pending = False
        self._cluster_refresh_timer = QTimer(self)
        self._cluster_refresh_timer.setSingleShot(True)
        self._cluster_refresh_timer.timeout.connect(self._run_cluster_refresh_pipeline)
        self._overlay_preload_active = False
        self._overlay_preload_iterator = None
        self._overlay_preload_restore_state = None
        self._overlay_refresh_timer = QTimer(self)
        self._overlay_refresh_timer.setSingleShot(True)
        self._overlay_refresh_timer.timeout.connect(self._flush_scheduled_render_updates)
        self._clip_finalize_timer = QTimer(self)
        self._clip_finalize_timer.setSingleShot(True)
        self._clip_finalize_timer.timeout.connect(self._finalize_clip_interaction_from_timer)
        self._clip_interaction_active = False
        self._combo_precompute_timer = QTimer(self)
        self._combo_precompute_timer.setSingleShot(True)
        self._combo_precompute_timer.timeout.connect(self._run_combo_precompute_step)
        self._cluster_similarity_combo_cache: dict[str, list[dict]] = {}
        self._combo_precompute_active = False
        self._combo_precompute_context: dict[str, object] = {}
        self._pending_roi_overlay_refresh = False
        self._pending_constellation_overlay_refresh = False
        self._pending_mpr_refresh = False
        self._pending_viewer_render = False
        self._pending_overlay_legend_refresh = False
        self._active_overlay_space = 't1'
        self._language_switch_in_progress = False
        self._language_switch_render_scheduled = False

        self.default_color_preset = UI_DEFAULTS.color_preset
        self.default_opacity_scale = UI_DEFAULTS.opacity_scale
        self.default_contrast_value = UI_DEFAULTS.contrast_value
        self.default_smoothing_enabled = UI_DEFAULTS.smoothing_enabled
        self.default_granularity_value = UI_DEFAULTS.granularity_value
        self.default_cluster_distance = UI_DEFAULTS.cluster_distance
        self.default_cluster_distance_index = distance_value_to_index(UI_DEFAULTS.cluster_distance)
        self._applied_cluster_granularity = int(self.default_granularity_value)
        self._applied_cluster_distance_index = int(self.default_cluster_distance_index)
        self.default_min_cluster_nodes = UI_DEFAULTS.min_cluster_nodes
        self.similarity_min_cluster_nodes = UI_DEFAULTS.similarity_min_cluster_nodes
        self.default_roi_brightness_scale = UI_DEFAULTS.roi_brightness_scale
        self.default_constellation_brightness_scale = UI_DEFAULTS.constellation_brightness_scale
        self.default_overlay_always_on_top = UI_DEFAULTS.overlay_always_on_top

        self.setup_ui()
        self.connect_signals()

    def _load_language(self) -> str:
        """Load the configured interface language."""
        return self.app_settings.load_language()

    def _save_language(self, language: str) -> None:
        """Persist the selected interface language."""
        self.app_settings.save_language(language)

    def _t(self, key: str, **kwargs) -> str:
        """Translate a UI string for the current language."""
        return self._translator.text(key, **kwargs)

    def _error_text(self, error: BaseException, fallback_key: str = 'error_unexpected') -> str:
        """Return localized presentation text for an exception."""
        return localize_error(error, self.language, fallback_key=fallback_key)

    def _worker_failure_text(self, message: object, fallback_key: str) -> str:
        """Keep detailed worker diagnostics in English mode and localized guidance in Chinese mode."""
        if self.language == DEFAULT_LANGUAGE:
            detail = str(message).strip()
            return detail or self._t(fallback_key)
        return self._t(fallback_key)

    def _view_mode_display_name(self, mode: str | None = None) -> str:
        """Return a translated display name for a view mode."""
        mode_value = self._normalize_view_mode(self.current_view_mode if mode is None else mode)
        if mode_value == self.VIEW_MODE_3D_T1:
            return self._t('view_mode_3d_t1')
        if mode_value == self.VIEW_MODE_3D_GM:
            return self._t('view_mode_3d_gm')
        return self._t('view_mode_2d_t1')

    def _task_status_text(self, status: str) -> str:
        """Return a translated status label for CAT12 task rows."""
        key = f'task_status_{str(status or "").strip().lower()}'
        return self._t(key) if key in {'task_status_preparing', 'task_status_running', 'task_status_stopping'} else str(status or '')

    def _retranslate_static_ui(self, progress_callback=None) -> None:
        """Refresh visible interface labels after a language change."""
        def mark(value: int, key: str) -> None:
            if progress_callback is not None:
                progress_callback(int(value), self._t(key))

        self.setWindowTitle(self._t('app_window_title'))
        mark(8, 'language_switch_menus')
        if self.file_menu is not None:
            self.file_menu.setTitle(self._t('menu_file'))
        if self.view_menu is not None:
            self.view_menu.setTitle(self._t('menu_view'))
        if self.preprocessing_menu is not None:
            self.preprocessing_menu.setTitle(self._t('menu_preprocessing'))
        if self.infer_menu is not None:
            self.infer_menu.setTitle(self._t('menu_inference'))
        if self.settings_menu is not None:
            self.settings_menu.setTitle(self._t('menu_settings'))
        if getattr(self, 'help_menu', None) is not None:
            self.help_menu.setTitle(self._t('menu_help'))
        if getattr(self, 'action_user_manual', None) is not None:
            self.action_user_manual.setText(self._t('action_user_manual'))
        if self.language_menu is not None:
            self.language_menu.setTitle(self._t('action_language'))
        action_texts = (
            (self.action_open, 'action_open_original_nii'),
            (self.action_excel, 'action_open_excel'),
            (self.action_infer, 'action_run_inference'),
            (self.action_dcm_to_nii, 'action_dcm_to_nii'),
            (self.action_cat12_xml_to_xlsx, 'action_cat12_xml_to_xlsx'),
            (self.action_cat12_segment, 'action_cat12_segment'),
            (self.action_current_segment_tasks, 'action_current_segment_tasks'),
            (self.action_download_cat12, 'action_download_cat12'),
            (self.action_default_paths, 'action_default_paths'),
            (self.action_view_2d_t1, 'action_view_2d_t1'),
            (self.action_view_3d_t1, 'action_view_3d_t1'),
            (self.action_view_3d_gm, 'action_view_3d_gm'),
        )
        for action, key in action_texts:
            if action is not None:
                action.setText(self._t(key))
        mark(28, 'language_switch_actions')
        label_texts = (
            (self.display_controls_label, 'display_controls'),
            (self.color_preset_label, 'color_preset'),
            (self.internal_view_clipping_label, 'internal_view_clipping'),
            (self.explanation_layers_label, 'explanation_layers'),
            (self.result_title_label, 'results'),
        )
        for label, key in label_texts:
            if label is not None:
                label.setText(self._t(key))
        if self.file_details_section is not None:
            self.file_details_section.set_title(self._t('file_details'))
        if self.advanced_section is not None:
            self.advanced_section.set_title(self._t('advanced_settings'))
        if self.result_user_mode_button is not None:
            self.result_user_mode_button.setText(self._t('result_mode_user'))
        if self.result_developer_mode_button is not None:
            self.result_developer_mode_button.setText(self._t('result_mode_developer'))
        self._refresh_user_mode_static_texts()
        if not self.has_inference_result:
            self._clear_user_mode_results()
        selected_preset = self.color_combo.currentData() if self.color_combo is not None else self.default_color_preset
        self._populate_color_combo(str(selected_preset or self.default_color_preset))
        mark(44, 'language_switch_panels')
        self._refresh_file_status_labels()
        if self.metadata_label is not None:
            self.metadata_label.setText(self._build_loaded_case_metadata_text())
        mark(58, 'language_switch_status')
        if self.axial_button is not None:
            self.axial_button.setText(self._t('axial'))
        if self.coronal_button is not None:
            self.coronal_button.setText(self._t('coronal'))
        if self.sagittal_button is not None:
            self.sagittal_button.setText(self._t('sagittal'))
        if self.reset_all_button is not None:
            self.reset_all_button.setText(self._t('reset'))
        if self.roi_checkbox is not None:
            self.roi_checkbox.setText(self._t('roi_overlay'))
        if self.constellation_checkbox is not None:
            self.constellation_checkbox.setText(self._t('voxel_constellation_overlay'))
        if self.overlay_always_on_top_checkbox is not None:
            self.overlay_always_on_top_checkbox.setText(self._t('overlay_always_on_top'))
            self.overlay_always_on_top_checkbox.setToolTip(self._t('overlay_always_on_top_tooltip'))
        slider_titles = (
            (self.opacity_control, 'opacity_scale'),
            (self.contrast_control, 'contrast'),
            (self.clip_x_control, 'x_clip'),
            (self.clip_y_control, 'y_clip'),
            (self.clip_z_control, 'z_clip'),
            (self.roi_brightness_control, 'roi_brightness'),
            (self.constellation_brightness_control, 'constellation_brightness'),
            (self.granularity_control, 'aggregation_granularity'),
            (self.cluster_distance_control, 'cluster_merge_distance'),
            (self.min_cluster_control, 'minimum_cluster_nodes'),
        )
        for control, key in slider_titles:
            if control is not None and getattr(control, 'title_label', None) is not None:
                control.set_language(self.language)
                control.title_label.setText(self._t(key))
        mark(72, 'language_switch_controls')
        if self.result_summary_label is not None and not self.has_inference_result:
            self.result_summary_label.setText(self._t('inference_not_run'))
        if self.roi_checkbox is not None:
            self.roi_checkbox.setToolTip(self._t('roi_overlay_tooltip'))
        if self.granularity_control is not None:
            self._sync_granularity_helper()
        if self.cluster_distance_control is not None:
            self._sync_distance_helper()
        if self.viewer is not None:
            self.viewer.set_language(self.language)
        if self.mpr_viewer is not None:
            self.mpr_viewer.set_language(self.language)
            self.mpr_viewer.set_volume_legend(
                0.0,
                255.0,
                visible=True,
                title=self._t('legend_signal_intensity'),
            )
        self.constellation_overlay.set_language(self.language)
        if self.viewer is not None and self._surface_proxy_enabled():
            self.surface_proxy_overlay.refresh_constellation(self.viewer.get_overlay_renderer())
        if self.has_inference_result:
            self._refresh_result_panel()
        if self.mpr_viewer is not None:
            self.mpr_viewer.refresh_constellation_overlay()
        self._update_overlay_legends()
        mark(86, 'language_switch_visuals')
        if self.cat12_download_progress_dialog is not None:
            self.cat12_download_progress_dialog.set_language(self.language)
        if self.current_segment_tasks_dialog is not None and self.current_segment_tasks_dialog.isVisible():
            if hasattr(self.current_segment_tasks_dialog, 'set_language'):
                self.current_segment_tasks_dialog.set_language(self.language)
        self._sync_language_menu_checks()
        mark(100, 'language_switch_done')

    def _create_section_label(self, text: str, *, bold: bool = False, point_size: int | None = None) -> QLabel:
        """Create a consistently styled section label for the control panel."""
        label = QLabel(text)
        role = 'sectionTitle' if bold or (point_size is not None and int(point_size) >= 15) else 'subsectionTitle'
        set_ui_role(label, role)
        return label

    def _create_path_status_field(self, name: str, value: str) -> LabeledValueField:
        """Create a labeled read-only field for one active input file."""
        return LabeledValueField(name=name, value=value)

    def _create_slider_control(self, title: str, minimum: int, maximum: int, value: int, **kwargs) -> NumericSliderControl:
        """Construct a numeric slider control with the standard application widget."""
        return NumericSliderControl(title, minimum, maximum, value, language=self.language, **kwargs)

    def _color_preset_display_name(self, preset_name: str) -> str:
        key = {
            'Gray': 'color_preset_gray',
            'Viridis': 'color_preset_viridis',
            'Heat': 'color_preset_heat',
        }.get(str(preset_name), '')
        return self._t(key) if key else str(preset_name)

    def _populate_color_combo(self, selected_preset: str) -> None:
        if self.color_combo is None:
            return
        previous = self.color_combo.blockSignals(True)
        self.color_combo.clear()
        for preset_name in get_color_preset_names():
            self.color_combo.addItem(self._color_preset_display_name(preset_name), preset_name)
        self._set_color_preset_selection(selected_preset)
        self.color_combo.blockSignals(previous)

    def _set_color_preset_selection(self, preset_name: str) -> None:
        if self.color_combo is None:
            return
        index = self.color_combo.findData(str(preset_name))
        if index >= 0:
            self.color_combo.setCurrentIndex(index)

    def _localized_category_name(self, category: object) -> str:
        key = {
            'Cortical thickness': 'category_cortical_thickness',
            'White matter hyperintensity': 'category_white_matter_hyperintensity',
            'Relative gray matter volume': 'category_relative_gray_matter_volume',
            'Relative white matter volume': 'category_relative_white_matter_volume',
            'Relative CSF volume': 'category_relative_csf_volume',
            'Total surface area': 'category_total_surface_area',
            'CSF p-tau181': 'category_csf_ptau181',
            'CSF p-tau181/Aβ42': 'category_csf_ptau181_abeta42',
            'Gray matter by ROIs': 'category_gray_matter_rois',
            'White matter by ROIs': 'category_white_matter_rois',
        }.get(str(category), '')
        return self._t(key) if key else str(category or self._t('unknown_value'))

    def _localized_precision_name(self, precision: object) -> str:
        key = {
            'Low': 'precision_low',
            'Medium': 'precision_medium',
            'High': 'precision_high',
        }.get(str(precision), '')
        return self._t(key) if key else str(precision or self._t('not_available'))

    @staticmethod
    def _set_path_status(field: LabeledValueField | None, prefix: str, path: str, detail: str | None = None) -> None:
        """Update a file-status field with the file name and full-path tooltip."""
        if field is None:
            return
        file_name = os.path.basename(path)
        suffix = f' {detail}' if detail else ''
        field.set_name(prefix)
        field.set_value(f'{file_name}{suffix}')
        field.set_value_tooltip(path)

    @staticmethod
    def _set_missing_path_status(field: LabeledValueField | None, prefix: str, expected_name: str, missing_text: str) -> None:
        """Update a file-status field for an optional case file that is unavailable."""
        if field is None:
            return
        field.set_name(prefix)
        field.set_value(missing_text)
        field.set_value_tooltip(expected_name)

    @staticmethod
    def _set_empty_path_status(field: LabeledValueField | None, prefix: str, empty_text: str) -> None:
        """Reset a file-status field while preserving its translated field name."""
        if field is None:
            return
        field.set_name(prefix)
        field.set_value(empty_text)
        field.set_value_tooltip('')

    @staticmethod
    def _escape_html(value: object) -> str:
        """Escape plain text for safe insertion into Qt rich-text widgets."""
        return escape(str(value), quote=True)

    @classmethod
    def _result_signed_color(cls, signed_value: float) -> str:
        """Return the result-panel color for a signed attribution value."""
        return cls.RESULT_POSITIVE_COLOR if float(signed_value) > 0.0 else cls.RESULT_NEGATIVE_COLOR

    @classmethod
    def _tip_signed_color(cls, signed_value: float) -> str:
        """Return the viewer-tip color for a signed attribution value."""
        return cls.TIP_POSITIVE_COLOR if float(signed_value) > 0.0 else cls.TIP_NEGATIVE_COLOR

    @classmethod
    def _tip_cluster_color(cls, predicted_label: object) -> str:
        """Return the viewer-tip color for one cluster summary."""
        if is_positive_binary_label(predicted_label):
            return cls.TIP_POSITIVE_COLOR
        if is_negative_binary_label(predicted_label):
            return cls.TIP_NEGATIVE_COLOR
        return cls.TIP_NEUTRAL_COLOR

    @staticmethod
    def _make_tip_line(text: str, color_hex: str) -> StyledTextLine:
        """Create one styled tip line for the 2D and 3D viewers."""
        return StyledTextLine(str(text), str(color_hex))

    @staticmethod
    def _format_alpha_per_mille(alpha_value: float) -> str:
        """Format a normalized attribution ratio as a compact per-mille value."""
        per_mille = float(alpha_value) * 1000.0
        if abs(per_mille) >= 10.0:
            text = f'{per_mille:.1f}'
        else:
            text = f'{per_mille:.2f}'
        return f'{text.rstrip("0").rstrip(".")}‰' if '.' in text else f'{text}‰'

    @staticmethod
    def _format_contribution_per_mille(alpha_value: float) -> str:
        """Format one user-facing contribution using |α| in per-mille."""
        return MainWindow._format_alpha_per_mille(abs(float(alpha_value)))

    @staticmethod
    def _format_optional_confidence(value: object) -> str:
        """Format an optional cluster confidence without inventing a zero value."""
        if value in {None, ''}:
            return '--'
        try:
            return f'{max(0.0, min(1.0, float(value))):.3f}'
        except (TypeError, ValueError):
            return '--'

    def _localized_confidence_level(self, confidence: float) -> str:
        """Map a probability value to a concise localized confidence level."""
        value = float(confidence)
        if value > 0.9:
            return self._t('confidence_very_high')
        if value > 0.8:
            return self._t('confidence_high')
        if value > 0.7:
            return self._t('confidence_moderate')
        if value > 0.6:
            return self._t('confidence_hesitant')
        return self._t('confidence_very_hesitant')

    def _refresh_user_mode_static_texts(self) -> None:
        """Refresh every static caption used by the simplified result page."""
        if self.user_predicted_class_title_label is not None:
            self.user_predicted_class_title_label.setText(self._t('user_classification'))
        if self.user_confidence_title_label is not None:
            self.user_confidence_title_label.setText(self._t('user_confidence'))
        if self.user_roi_chart_title_label is not None:
            self.user_roi_chart_title_label.setText(self._t('roi_attribution_findings'))
        if self.user_category_chart_title_label is not None:
            self.user_category_chart_title_label.setText(self._t('structural_category_findings'))
        if self.user_constellation_chart_title_label is not None:
            self.user_constellation_chart_title_label.setText(self._t('cluster_summary'))
        if self.user_report_button is not None:
            self.user_report_button.setText(self._t('output_report'))
        if self.user_roi_chart is not None:
            self.user_roi_chart.set_headers(self._t('user_contribution'))
        if self.user_category_chart is not None:
            self.user_category_chart.set_headers(self._t('user_contribution'))
        if self.user_constellation_chart is not None:
            self.user_constellation_chart.set_headers(self._t('user_contribution'), self._t('user_confidence'))

    def _clear_user_mode_results(self) -> None:
        """Reset the simplified result page without exposing internal translation keys."""
        self._refresh_user_mode_static_texts()
        if self.user_predicted_class_value_label is not None:
            self.user_predicted_class_value_label.setText('--')
        if self.user_confidence_value_label is not None:
            self.user_confidence_value_label.setText('--')
        if self.user_report_button is not None:
            self.user_report_button.setEnabled(False)
            self.user_report_button.setVisible(False)
        empty_text = self._t('user_waiting_for_result')
        if self.user_roi_chart is not None:
            self.user_roi_chart.clear(empty_text=empty_text, value_title=self._t('user_contribution'))
        if self.user_category_chart is not None:
            self.user_category_chart.clear(empty_text=empty_text, value_title=self._t('user_contribution'))
        if self.user_constellation_chart is not None:
            self.user_constellation_chart.clear(
                empty_text=empty_text,
                value_title=self._t('user_contribution'),
                extra_title=self._t('user_confidence'),
            )

    def _build_user_chart_items(
        self,
        items: list[dict],
        *,
        label_builder,
        alpha_key: str = 'score_alpha',
        confidence_builder=None,
        detail_builder=None,
        limit: int = 8,
    ) -> list[dict[str, object]]:
        """Convert explanation items into the responsive user chart format."""
        sorted_items = sorted(
            list(items),
            key=lambda item: abs(float(item.get(alpha_key, 0.0))),
            reverse=True,
        )
        chart_items: list[dict[str, object]] = []
        for item in sorted_items[:max(0, int(limit))]:
            alpha_value = float(item.get(alpha_key, 0.0))
            confidence_value = ''
            detail_text = ''
            if confidence_builder is not None:
                confidence_value = str(confidence_builder(item) or '')
            if detail_builder is not None:
                detail_text = str(detail_builder(item) or '')
            chart_items.append({
                'label': str(label_builder(item)),
                'detail_text': detail_text,
                'value': abs(alpha_value),
                'positive': alpha_value >= 0.0,
                'display_value': self._format_contribution_per_mille(alpha_value),
                'extra_value': confidence_value,
            })
        return chart_items

    def _refresh_user_mode_results(self, inf, exp: ExplanationResult, cluster_summaries: list[dict]) -> None:
        """Populate the simplified result page from the current inference artifacts."""
        self._refresh_user_mode_static_texts()
        if self.user_predicted_class_value_label is not None:
            self.user_predicted_class_value_label.setText(str(inf.predicted_label))
        if self.user_confidence_value_label is not None:
            self.user_confidence_value_label.setText(self._localized_confidence_level(float(inf.confidence)))
        if self.user_report_button is not None:
            self.user_report_button.setVisible(True)
            self.user_report_button.setEnabled(True)

        roi_chart_items = self._build_user_chart_items(
            list(exp.roi_items),
            label_builder=lambda item: (
                f'{item.get("roi_name", self._t("not_available"))} · '
                f'{(self._t("gray_matter_label") if item.get("dominant_tissue") == "gray_matter" else self._t("white_matter_label")).strip()}'
            ),
        )
        category_chart_items = self._build_user_chart_items(
            list(exp.category_items),
            label_builder=lambda item: self._localized_category_name(item.get('category')),
        )
        constellation_chart_items = self._build_user_chart_items(
            list(cluster_summaries),
            label_builder=lambda item: self._t(
                'constellation_item',
                index=item.get('cluster_index', self._t('not_available')),
            ),
            confidence_builder=lambda item: self._format_optional_confidence(item.get('cluster_predicted_confidence')),
            detail_builder=lambda item: self._t(
                'user_dominant_roi',
                value=item.get('dominant_roi_name') or self._resolve_roi_name(item.get('dominant_roi_id')),
            ),
        )

        if self.user_roi_chart is not None:
            self.user_roi_chart.set_chart_data(
                roi_chart_items,
                empty_text=self._t('no_roi_findings'),
                value_title=self._t('user_contribution'),
            )
        if self.user_category_chart is not None:
            self.user_category_chart.set_chart_data(
                category_chart_items,
                empty_text=self._t('no_category_findings'),
                value_title=self._t('user_contribution'),
            )
        if self.user_constellation_chart is not None:
            self.user_constellation_chart.set_chart_data(
                constellation_chart_items,
                empty_text=self._t('no_clusters'),
                value_title=self._t('user_contribution'),
                extra_title=self._t('user_confidence'),
            )

    def _default_report_output_directory(self) -> str:
        """Return the user-configured report output directory, recreating it when missing."""
        output_dir = Path(self._default_path('report_output_dir')).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        return str(output_dir.resolve())

    @staticmethod
    def _safe_report_filename_component(value: object) -> str:
        text = re.sub(r'[\/:*?"<>|\s]+', '_', str(value or '').strip())
        text = re.sub(r'_+', '_', text).strip('._')
        return text[:48] or 'unknown'

    @classmethod
    def _report_serializable_value(cls, value):
        """Detach tensors and copy mutable arrays before handing data to the child process."""
        if hasattr(value, 'detach') and hasattr(value, 'cpu'):
            return np.asarray(value.detach().cpu().numpy()).copy()
        if isinstance(value, np.ndarray):
            return np.asarray(value).copy()
        if isinstance(value, dict):
            return {key: cls._report_serializable_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._report_serializable_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._report_serializable_value(item) for item in value)
        return value

    def _build_report_render_job(
        self,
        *,
        payload: PatientReportPayload,
        output_path: Path,
        image_directory: Path,
        cluster_summaries: list[dict],
    ) -> ReportRenderJob:
        """Create an immutable report job without touching the active VTK scene."""
        inf = self.current_inference_result
        exp = self.current_explanation_result
        if inf is None or exp is None or self.native_volume_data.display_array is None:
            raise LocalizedError('report_requires_result')

        volume = ReportVolumeSnapshot(
            display_array=np.asarray(self.native_volume_data.display_array, dtype=np.uint8).copy(),
            spacing=tuple(float(value) for value in self.native_volume_data.spacing[:3]),
            contrast_value=int(self.default_contrast_value),
            shape=tuple(int(value) for value in self.native_volume_data.shape),
            source_shape=tuple(int(value) for value in (self.native_volume_data.source_shape or self.native_volume_data.shape)),
            file_path=str(self.current_native_path or self.native_volume_data.file_path or ''),
        )
        roi_masks = {
            int(key): np.asarray(value, dtype=np.uint8).copy()
            for key, value in (getattr(exp, 'native_roi_masks', {}) or {}).items()
        }
        graph_nodes = list(getattr(exp, 'display_gat_nodes', []) or exp.gat_nodes)
        return ReportRenderJob(
            volume=volume,
            language=self.language,
            color_preset=str(self.default_color_preset),
            opacity_scale=int(self.default_opacity_scale),
            smoothing_enabled=bool(self.default_smoothing_enabled),
            roi_items=self._report_serializable_value(list(exp.roi_items)),
            roi_masks=roi_masks,
            atlas_path=str(inf.bundle.atlas_path),
            roi_label_map=self._report_serializable_value(inf.bundle.roi_label_map or {}),
            graph_payload=self._report_serializable_value(inf.explain_graph_payload or {}),
            graph_nodes=self._report_serializable_value(graph_nodes),
            cluster_annotations=self._report_serializable_value(cluster_summaries),
            granularity=int(self.default_granularity_value),
            distance_limit=float(self.default_cluster_distance),
            min_cluster_nodes=int(self.default_min_cluster_nodes),
            roi_brightness=float(self.default_roi_brightness_scale) / 100.0,
            constellation_brightness=float(self.default_constellation_brightness_scale) / 100.0,
            report_payload=payload,
            output_pdf_path=str(output_path.resolve()),
            image_output_directory=str(image_directory.resolve()),
        )

    def _run_report_process(
        self,
        *,
        job: ReportRenderJob,
        job_file: Path,
        progress: QProgressDialog,
    ) -> str:
        """Run report rendering in a spawned process and relay progress safely to Qt."""
        progress.setLabelText(self._t('report_loading_job'))
        progress.setValue(8)
        progress.repaint()
        QApplication.processEvents(QEventLoop.ExcludeUserInputEvents, 30)
        with job_file.open('wb') as stream:
            pickle.dump(job, stream, protocol=pickle.HIGHEST_PROTOCOL)

        context = multiprocessing.get_context('spawn')
        status_queue = context.Queue()
        process = context.Process(
            target=run_report_render_job,
            args=(str(job_file), status_queue),
            name='ADConstellationReportProcess',
        )
        process.start()
        result_path = ''
        error_message = ''
        error_traceback = ''

        def drain_messages() -> None:
            nonlocal result_path, error_message, error_traceback
            while True:
                try:
                    message = status_queue.get_nowait()
                except queue.Empty:
                    break
                if not isinstance(message, dict):
                    continue
                message_type = str(message.get('type', ''))
                if message_type == 'progress':
                    key = str(message.get('key', 'generating_report'))
                    kwargs = dict(message.get('kwargs', {}))
                    progress.setLabelText(self._t(key, **kwargs))
                    progress.setValue(max(0, min(100, int(message.get('value', 0)))))
                    progress.repaint()
                elif message_type == 'success':
                    result_path = str(message.get('path', ''))
                elif message_type == 'error':
                    error_message = str(message.get('message', ''))
                    error_traceback = str(message.get('traceback', ''))

        try:
            while process.is_alive():
                drain_messages()
                QApplication.processEvents(QEventLoop.ExcludeUserInputEvents, 30)
                time.sleep(0.03)
            process.join()
            drain_messages()
        finally:
            status_queue.close()
            status_queue.join_thread()

        if error_traceback:
            error_log(f'[MainWindow] Isolated report process traceback:\n{error_traceback}')
        if process.exitcode != 0:
            exit_code = int(process.exitcode or 0)
            if not error_message:
                error_message = f'Report process exited with code {exit_code} (0x{exit_code & 0xFFFFFFFF:08X}).'
            raise RuntimeError(error_message)
        if not result_path or not Path(result_path).is_file():
            raise RuntimeError(error_message or 'The report process did not return a PDF file.')
        return result_path

    def _build_default_report_cluster_summaries(self) -> list[dict]:
        """Build cluster summaries using report defaults without changing the live overlay."""
        inf = self.current_inference_result
        exp = self.current_explanation_result
        if inf is None or exp is None:
            return []
        graph_nodes = list(getattr(exp, 'display_gat_nodes', []) or exp.gat_nodes)
        overlay = ConstellationOverlayController(language=self.language)
        overlay.configure(
            self._report_serializable_value(inf.explain_graph_payload or {}),
            self._report_serializable_value(inf.bundle.roi_label_map or {}),
            display_spacing=tuple(float(value) for value in self.native_volume_data.spacing[:3]),
            display_origin=(0.0, 0.0, 0.0),
        )
        overlay.update_nodes(self._report_serializable_value(graph_nodes))
        overlay.set_granularity(int(self.default_granularity_value))
        overlay.set_distance_limit(float(self.default_cluster_distance))
        overlay.set_min_cluster_nodes(int(self.default_min_cluster_nodes))
        overlay.set_brightness(float(self.default_constellation_brightness_scale) / 100.0)

        _, _, combo_key = self._current_combo_settings(
            granularity_value=int(self.default_granularity_value),
            distance_index=int(distance_value_to_index(float(self.default_cluster_distance))),
        )
        cached_records = self._cluster_similarity_combo_cache.get(combo_key)
        if cached_records is not None:
            filtered = self._filter_cluster_records_by_min_nodes(cached_records, int(self.default_min_cluster_nodes))
            overlay.update_cluster_annotations(self._clone_cluster_records(filtered))
        return overlay.build_cluster_summaries()

    def _report_attribution_items(
        self,
        items: list[dict],
        label_builder,
        *,
        confidence_builder=None,
        dominant_roi_builder=None,
    ) -> tuple[ReportAttributionItem, ...]:
        sorted_items = sorted(items, key=lambda item: abs(float(item.get('score_alpha', 0.0))), reverse=True)[:8]
        result = []
        for item in sorted_items:
            confidence = confidence_builder(item) if confidence_builder is not None else ''
            dominant_roi = dominant_roi_builder(item) if dominant_roi_builder is not None else ''
            result.append(ReportAttributionItem(
                label=str(label_builder(item)),
                alpha=float(item.get('score_alpha', 0.0)),
                confidence=str(confidence or ''),
                dominant_roi=str(dominant_roi or ''),
            ))
        return tuple(result)

    def output_user_report(self) -> None:
        """Generate a report in a separate process without mutating the live visualization."""
        inf = self.current_inference_result
        exp = self.current_explanation_result
        if inf is None or exp is None or not self.has_inference_result:
            QMessageBox.warning(self, self._t('report_error_title'), self._t('report_requires_result'))
            return

        default_report_dir = self._default_report_output_directory()
        dialog = PatientReportDialog(
            self,
            output_dir=default_report_dir,
            default_output_dir=default_report_dir,
            language=self.language,
        )
        if dialog.exec_() != dialog.Accepted:
            return
        options = dialog.get_report_options()
        timestamp = datetime.now()
        output_name = (
            f'AD_Constellation_Report_{self._safe_report_filename_component(options["patient_name"])}_'
            f'{self._safe_report_filename_component(options["patient_id"])}_{timestamp.strftime("%Y%m%d_%H%M%S")}.pdf'
        )
        output_directory = Path(options['output_dir']).expanduser().resolve()
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / output_name
        cluster_summaries = self._build_default_report_cluster_summaries()

        roi_items = self._report_attribution_items(
            list(exp.roi_items),
            lambda item: (
                f'{item.get("roi_name", self._t("not_available"))} · '
                f'{(self._t("gray_matter_label") if item.get("dominant_tissue") == "gray_matter" else self._t("white_matter_label")).strip()}'
            ),
        )
        whole_brain_items = self._report_attribution_items(
            list(exp.category_items),
            lambda item: self._localized_category_name(item.get('category')),
        )
        constellation_items = self._report_attribution_items(
            list(cluster_summaries),
            lambda item: self._t('constellation_item', index=item.get('cluster_index', self._t('not_available'))),
            confidence_builder=lambda item: self._format_optional_confidence(item.get('cluster_predicted_confidence')),
            dominant_roi_builder=lambda item: (
                item.get('dominant_roi_name') or self._resolve_roi_name(item.get('dominant_roi_id'))
            ),
        )
        payload = PatientReportPayload(
            language=self.language,
            patient_name=options['patient_name'],
            patient_id=options['patient_id'],
            generated_at=timestamp,
            nifti_path=str(self.current_native_path or self.native_volume_data.file_path or ''),
            nifti_shape=tuple(self.native_volume_data.source_shape or self.native_volume_data.shape),
            model_directory=str(inf.bundle.model_dir),
            model_key=str(inf.model_key),
            classification_result=str(inf.predicted_label),
            confidence_label=self._localized_confidence_level(float(inf.confidence)),
            confidence_probability=float(inf.confidence),
            roi_items=roi_items,
            whole_brain_items=whole_brain_items,
            constellation_items=constellation_items,
        )

        progress = QProgressDialog(self._t('report_preparing_scene'), '', 0, 100, self)
        progress.setWindowTitle(self._t('generating_report'))
        progress.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(5)
        progress.show()
        if self.user_report_button is not None:
            self.user_report_button.setEnabled(False)

        try:
            with tempfile.TemporaryDirectory(prefix='ad_constellation_report_') as temporary_directory:
                temporary_path = Path(temporary_directory)
                job = self._build_report_render_job(
                    payload=payload,
                    output_path=output_path,
                    image_directory=temporary_path / 'images',
                    cluster_summaries=cluster_summaries,
                )
                completed_path = self._run_report_process(
                    job=job,
                    job_file=temporary_path / 'report_job.pkl',
                    progress=progress,
                )
                output_path = Path(completed_path)
            progress.setValue(100)
        except Exception as exc:
            error_log(f'[MainWindow] Report generation failed: {exc}')
            QMessageBox.critical(self, self._t('report_error_title'), self._error_text(exc, 'report_generation_failed'))
            return
        finally:
            progress.close()
            if self.user_report_button is not None:
                self.user_report_button.setEnabled(bool(self.has_inference_result))

        QMessageBox.information(
            self,
            self._t('report_completed_title'),
            self._t('report_completed_message', path=str(output_path)),
        )

    def _format_result_list(self, title: str, items_html: list[str], empty_text: str) -> str:
        """Build one rich-text section for the result browser."""
        if items_html:
            body = '<ul style="margin-top:0;">' + ''.join(items_html) + '</ul>'
        else:
            body = f'<p style="margin-top:0;">{self._escape_html(empty_text)}</p>'
        return f'<h3 style="margin-bottom:6px;">{self._escape_html(title)}</h3>' + body

    def _format_result_notice(self, message: str) -> str:
        """Build a highlighted result-panel notice paragraph."""
        return f'<p style="margin-top:0;color:#8a4b00;">{self._escape_html(message)}</p>'

    def _build_roi_result_items_html(self, exp: ExplanationResult) -> list[str]:
        """Build rich-text ROI finding entries for the result browser."""
        lines: list[str] = []
        for item in list(exp.roi_items):
            signed_value = float(item.get('score_signed', 0.0))
            alpha_value = float(item.get('score_alpha', 0.0))
            color_hex = self._result_signed_color(alpha_value)
            tissue = self._t('gray_matter_label') if item.get('dominant_tissue') == 'gray_matter' else self._t('white_matter_label')
            text = (
                f'{item.get("roi_name", self._t("not_available"))}{tissue}: '
                f'{self._t("result_alpha")}={self._format_alpha_per_mille(alpha_value)}, '
                f'{self._t("result_signed")}={signed_value:.4f}'
            )
            lines.append(f'<li><span style="color:{color_hex};">{self._escape_html(text)}</span></li>')
        return lines

    def _build_category_result_items_html(self, exp: ExplanationResult) -> list[str]:
        """Build rich-text structural category entries for the result browser."""
        lines: list[str] = []
        for item in list(exp.category_items):
            signed_value = float(item.get('score_signed', 0.0))
            alpha_value = float(item.get('score_alpha', 0.0))
            color_hex = self._result_signed_color(alpha_value)
            text = (
                f'{self._localized_category_name(item.get("category"))}: '
                f'{self._t("result_alpha")}={self._format_alpha_per_mille(alpha_value)}, '
                f'{self._t("result_signed")}={signed_value:.4f}'
            )
            lines.append(f'<li><span style="color:{color_hex};">{self._escape_html(text)}</span></li>')
        return lines

    def _build_cluster_result_items_html(self, cluster_summaries: list[dict]) -> list[str]:
        """Build rich-text cluster entries for the result browser."""
        lines: list[str] = []
        for item in list(cluster_summaries):
            signed_value = float(item.get('score_signed_sum', item.get('mean_signed_score', 0.0)))
            alpha_value = float(item.get('score_alpha', 0.0))
            color_hex = self._result_signed_color(alpha_value)
            dominant_roi_name = item.get('dominant_roi_name') or self._resolve_roi_name(item.get('dominant_roi_id'))
            display_center = item.get('display_center', item.get('center', [0.0, 0.0, 0.0]))
            cluster_predicted_label = map_binary_label_to_target(
                item.get('cluster_predicted_label_raw', item.get('cluster_predicted_label', self._t('not_available'))),
                getattr(self.current_inference_result, 'classification_target', self.current_classification_target),
            )
            text = (
                f'{self._t("cluster_item_prefix", index=item.get("cluster_index", self._t("not_available")))}: '
                f'{self._t("result_alpha")}={self._format_alpha_per_mille(alpha_value)}, {self._t("result_signed")}={signed_value:.4f}, '
                f'{self._t("result_nodes")}={int(item.get("node_count", 0))}, '
                f'{self._t("result_native_center")}={[round(float(v), 1) for v in display_center]}, '
                f'{self._t("result_dominant_roi")}={dominant_roi_name}, '
                f'{self._t("result_predicted_label")}={cluster_predicted_label}, '
                f'{self._t("result_predicted_confidence")}={float(item.get("cluster_predicted_confidence", 0.0)):.3f}'
            )
            lines.append(f'<li><span style="color:{color_hex};">{self._escape_html(text)}</span></li>')
        return lines

    def _build_default_tip_lines(self, exp: ExplanationResult) -> tuple[StyledTextLine, ...]:
        """Build native VTK corner text using only the normalized attribution ratio."""
        category_items = list(exp.category_items[:4])
        if not category_items:
            return (self._make_tip_line(vtk_tr('no_category_tip', self.language), self.TIP_NEUTRAL_COLOR),)
        unknown_text = vtk_tr('unknown_value', self.language)
        return tuple(
            self._make_tip_line(
                f'{vtk_localize_category(item.get("category", unknown_text), self.language)}: '
                f'{self._format_alpha_per_mille(float(item.get("score_alpha", 0.0)))}',
                self._tip_signed_color(float(item.get('score_alpha', 0.0))),
            )
            for item in category_items
        )

    def apply_initial_splitter_sizes(self) -> None:
        """Apply the visible-window default widths after Qt finishes first layout."""
        splitter = self.main_splitter
        if splitter is None or splitter.count() != 3:
            return
        handle_space = splitter.handleWidth() * max(0, splitter.count() - 1)
        available_width = max(0, splitter.width() - handle_space)
        requested_side_width = 500
        minimum_side_width = 200
        minimum_viewer_width = 480
        if available_width >= requested_side_width * 2 + minimum_viewer_width:
            side_width = requested_side_width
        else:
            side_width = max(
                minimum_side_width,
                (available_width - minimum_viewer_width) // 2,
            )
        viewer_width = max(minimum_viewer_width, available_width - side_width * 2)
        splitter.setSizes([side_width, viewer_width, side_width])

    def setup_ui(self) -> None:
        """Build the window layout and initialize the visualization widgets."""
        self.setWindowTitle(self._t('app_window_title'))
        if APP_PATHS.app_icon_path is not None:
            self.setWindowIcon(QIcon(str(APP_PATHS.app_icon_path)))
        self.resize(UI_DEFAULTS.window_width, UI_DEFAULTS.window_height)
        self._build_menu()

        central_widget = QWidget(self)
        central_widget.setObjectName('AppCentralWidget')
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(0)
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(8)
        main_layout.addWidget(self.main_splitter)

        self.control_panel = self._build_control_panel()
        self.viewer_panel = self._build_viewer_panel()
        self.result_panel = self._build_result_panel()
        self.main_splitter.addWidget(self.control_panel)
        self.main_splitter.addWidget(self.viewer_panel)
        self.main_splitter.addWidget(self.result_panel)
        self.main_splitter.setCollapsible(0, False)
        self.main_splitter.setCollapsible(1, False)
        self.main_splitter.setCollapsible(2, False)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes(list(UI_DEFAULTS.splitter_sizes))

        self.viewer = VTKVolumeViewer(self.vtk_widget, language=self.language)
        self.viewer.initialize()
        self.viewer.set_hover_text_provider(self._resolve_viewer_hover_text)
        self.mpr_viewer = MPRSliceViewer(self.scene_state, self.viewer_stack, language=self.language)
        self.mpr_viewer.cursor_changed.connect(self._on_scene_cursor_changed)
        self.viewer_stack.addWidget(self.mpr_viewer)
        self.viewer_stack.setCurrentWidget(self.mpr_viewer)
        self._apply_default_ui_state()
        self._set_inference_ui_visible(False)
        self.set_view_mode('2D_T1')

    def _build_menu(self) -> None:
        """Create the application menus and connect menu actions."""
        self.file_menu = self.menuBar().addMenu(self._t('menu_file'))
        self.view_menu = self.menuBar().addMenu(self._t('menu_view'))
        self.preprocessing_menu = self.menuBar().addMenu(self._t('menu_preprocessing'))
        self.infer_menu = self.menuBar().addMenu(self._t('menu_inference'))
        self.settings_menu = self.menuBar().addMenu(self._t('menu_settings'))
        self.help_menu = self.menuBar().addMenu(self._t('menu_help'))

        self.action_open = QAction(self._t('action_open_original_nii'), self)
        self.action_excel = QAction(self._t('action_open_excel'), self)
        self.action_infer = QAction(self._t('action_run_inference'), self)
        self.action_dcm_to_nii = QAction(self._t('action_dcm_to_nii'), self)
        self.action_cat12_xml_to_xlsx = QAction(self._t('action_cat12_xml_to_xlsx'), self)
        self.action_cat12_segment = QAction(self._t('action_cat12_segment'), self)
        self.action_current_segment_tasks = QAction(self._t('action_current_segment_tasks'), self)
        self.action_download_cat12 = QAction(self._t('action_download_cat12'), self)
        self.action_default_paths = QAction(self._t('action_default_paths'), self)
        self.action_user_manual = QAction(self._t('action_user_manual'), self)
        self.action_view_2d_t1 = QAction(self._t('action_view_2d_t1'), self)
        self.action_view_3d_t1 = QAction(self._t('action_view_3d_t1'), self)
        self.action_view_3d_gm = QAction(self._t('action_view_3d_gm'), self)
        for action in (self.action_view_2d_t1, self.action_view_3d_t1, self.action_view_3d_gm):
            action.setCheckable(True)
        self.action_view_2d_t1.setChecked(True)
        view_group = QActionGroup(self)
        view_group.setExclusive(True)
        view_group.addAction(self.action_view_2d_t1)
        view_group.addAction(self.action_view_3d_t1)
        view_group.addAction(self.action_view_3d_gm)

        self.action_open.triggered.connect(self.open_nii_file)
        self.action_excel.triggered.connect(self.open_excel_file)
        self.action_infer.triggered.connect(self.run_inference)
        self.action_dcm_to_nii.triggered.connect(self.run_dcm_to_nii)
        self.action_cat12_xml_to_xlsx.triggered.connect(self.run_cat12_xml_to_xlsx)
        self.action_cat12_segment.triggered.connect(self.run_cat12_segment)
        self.action_current_segment_tasks.triggered.connect(self.open_current_segment_tasks_dialog)
        self.action_download_cat12.triggered.connect(self.download_cat12_bundle)
        self.action_default_paths.triggered.connect(self.open_default_paths_settings)
        self.action_user_manual.triggered.connect(self.open_user_manual)
        self.action_view_2d_t1.triggered.connect(lambda checked: self.set_view_mode(self.VIEW_MODE_2D_T1) if checked else None)
        self.action_view_3d_t1.triggered.connect(lambda checked: self.set_view_mode(self.VIEW_MODE_3D_T1) if checked else None)
        self.action_view_3d_gm.triggered.connect(lambda checked: self.set_view_mode(self.VIEW_MODE_3D_GM) if checked else None)

        self.file_menu.addAction(self.action_open)
        self.file_menu.addAction(self.action_excel)
        self.view_menu.addAction(self.action_view_2d_t1)
        self.view_menu.addAction(self.action_view_3d_t1)
        self.view_menu.addAction(self.action_view_3d_gm)
        self.preprocessing_menu.addAction(self.action_dcm_to_nii)
        self.preprocessing_menu.addAction(self.action_cat12_xml_to_xlsx)
        self.preprocessing_menu.addAction(self.action_cat12_segment)
        self.preprocessing_menu.addAction(self.action_current_segment_tasks)
        self.preprocessing_menu.addSeparator()
        self.preprocessing_menu.addAction(self.action_download_cat12)
        self.infer_menu.addAction(self.action_infer)
        self.settings_menu.addAction(self.action_default_paths)
        self.help_menu.addAction(self.action_user_manual)
        self.language_menu = self.settings_menu.addMenu(self._t('action_language'))
        self.language_action_group = QActionGroup(self)
        self.language_action_group.setExclusive(True)
        self.language_actions = {}
        for language_code in LANGUAGE_OPTIONS:
            action = QAction(language_native_name(language_code), self)
            action.setCheckable(True)
            action.setData(language_code)
            action.setChecked(language_code == self.language)
            action.triggered.connect(lambda checked=False, code=language_code: self.change_language(code) if checked else None)
            self.language_action_group.addAction(action)
            self.language_menu.addAction(action)
            self.language_actions[language_code] = action

    def _build_control_panel(self) -> QWidget:
        """Build the scrollable left control panel used for loading and display settings."""
        panel = QFrame()
        panel.setFrameShape(QFrame.NoFrame)
        panel.setMinimumWidth(200)
        set_ui_role(panel, 'surface')
        panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        outer_layout = QVBoxLayout(panel)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        scroll_area = QScrollArea(panel)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer_layout.addWidget(scroll_area)

        scroll_widget = QWidget()
        scroll_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        scroll_area.setWidget(scroll_widget)

        layout = QVBoxLayout(scroll_widget)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        self.display_controls_label = self._create_section_label(self._t('display_controls'), bold=True, point_size=15)
        layout.addWidget(self.display_controls_label)

        self.file_label = self._create_path_status_field(self._t('current_original_prefix'), self._t('not_loaded'))
        self.gm_file_label = self._create_path_status_field(self._t('current_gm_prefix'), self._t('not_loaded'))
        self.y_file_label = self._create_path_status_field(self._t('current_deformation_prefix'), self._t('not_loaded'))
        self.excel_label = self._create_path_status_field(self._t('current_excel_prefix'), self._t('not_loaded'))
        for file_label in (self.file_label, self.gm_file_label, self.y_file_label, self.excel_label):
            layout.addWidget(file_label)

        self.file_details_section = CollapsibleSection(self._t('file_details'), expanded=False)
        self.metadata_label = QLabel(self._t('no_image_loaded'))
        self.metadata_label.setWordWrap(True)
        self.metadata_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        set_ui_role(self.metadata_label, 'metadata')
        self.file_details_section.content_layout.addWidget(self.metadata_label)
        layout.addWidget(self.file_details_section)

        self.three_d_controls_widget = QWidget()
        three_d_layout = QVBoxLayout(self.three_d_controls_widget)
        three_d_layout.setContentsMargins(0, 0, 0, 0)
        three_d_layout.setSpacing(8)

        self.color_preset_label = QLabel(self._t('color_preset'))
        set_ui_role(self.color_preset_label, 'subsectionTitle')
        three_d_layout.addWidget(self.color_preset_label)
        self.color_combo = ReliableComboBox()
        self._populate_color_combo(self.default_color_preset)
        three_d_layout.addWidget(self.color_combo)

        self.opacity_control = self._create_slider_control(
            self._t('opacity_scale'),
            UI_DEFAULTS.opacity_scale_min,
            UI_DEFAULTS.opacity_scale_max,
            self.default_opacity_scale,
            display_scale=0.01,
            decimals=2,
        )
        three_d_layout.addWidget(self.opacity_control)

        self.contrast_control = self._create_slider_control(self._t('contrast'), -100, 100, self.default_contrast_value)
        three_d_layout.addWidget(self.contrast_control)

        self.clip_x_control = self._create_slider_control(self._t('x_clip'), -95, 95, 0, suffix='%')
        self.clip_y_control = self._create_slider_control(self._t('y_clip'), -95, 95, 0, suffix='%')
        self.clip_z_control = self._create_slider_control(self._t('z_clip'), -95, 95, 0, suffix='%')
        self.internal_view_clipping_label = QLabel(self._t('internal_view_clipping'))
        set_ui_role(self.internal_view_clipping_label, 'subsectionTitle')
        three_d_layout.addWidget(self.internal_view_clipping_label)
        three_d_layout.addWidget(self.clip_x_control)
        three_d_layout.addWidget(self.clip_y_control)
        three_d_layout.addWidget(self.clip_z_control)

        self.axial_button = QPushButton(self._t('axial'))
        self.coronal_button = QPushButton(self._t('coronal'))
        self.sagittal_button = QPushButton(self._t('sagittal'))
        self.camera_button_grid = AdaptiveButtonGrid(self.three_d_controls_widget)
        self.camera_button_grid.set_buttons([self.axial_button, self.coronal_button, self.sagittal_button])
        three_d_layout.addWidget(self.camera_button_grid)

        self.reset_all_button = QPushButton(self._t('reset'))
        self.reset_all_button.setMinimumHeight(32)
        set_ui_role(self.reset_all_button, 'primary')
        three_d_layout.addWidget(self.reset_all_button)
        layout.addWidget(self.three_d_controls_widget)

        self.explain_section = QWidget()
        explain_layout = QVBoxLayout(self.explain_section)
        explain_layout.setContentsMargins(0, 0, 0, 0)
        explain_layout.setSpacing(8)
        self.explanation_layers_label = self._create_section_label(self._t('explanation_layers'), bold=True)
        explain_layout.addWidget(self.explanation_layers_label)
        self.roi_checkbox = QCheckBox(self._t('roi_overlay'))
        self.constellation_checkbox = QCheckBox(self._t('voxel_constellation_overlay'))
        self.overlay_always_on_top_checkbox = QCheckBox(self._t('overlay_always_on_top'))
        explain_layout.addWidget(self.roi_checkbox)
        explain_layout.addWidget(self.constellation_checkbox)
        explain_layout.addWidget(self.overlay_always_on_top_checkbox)
        self.roi_brightness_control = self._create_slider_control(self._t('roi_brightness'), 50, 600, self.default_roi_brightness_scale, display_scale=0.01, decimals=2)
        self.constellation_brightness_control = self._create_slider_control(self._t('constellation_brightness'), 50, 700, self.default_constellation_brightness_scale, display_scale=0.01, decimals=2)
        explain_layout.addWidget(self.roi_brightness_control)
        explain_layout.addWidget(self.constellation_brightness_control)
        layout.addWidget(self.explain_section)

        self.advanced_section = CollapsibleSection(self._t('advanced_settings'), expanded=False)
        advanced_layout = self.advanced_section.content_layout
        self.granularity_control = self._create_slider_control(self._t('aggregation_granularity'), 1, 5, self.default_granularity_value)
        self.cluster_distance_control = self._create_slider_control(self._t('cluster_merge_distance'), 0, len(DISTANCE_LIMIT_LEVELS) - 1, self.default_cluster_distance_index, display_values=[distance_value_to_label(item) for item in DISTANCE_LIMIT_LEVELS])
        self.min_cluster_control = self._create_slider_control(self._t('minimum_cluster_nodes'), 1, 32, self.default_min_cluster_nodes)
        advanced_layout.addWidget(self.granularity_control)
        advanced_layout.addWidget(self.cluster_distance_control)
        advanced_layout.addWidget(self.min_cluster_control)
        layout.addWidget(self.advanced_section)

        layout.addStretch(1)
        return panel

    def _build_viewer_panel(self) -> QWidget:
        """Build the central viewer area for 2D and 3D visualization."""
        panel = QFrame()
        panel.setMinimumWidth(480)
        set_ui_role(panel, 'viewerSurface')
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.viewer_stack = QStackedWidget(panel)

        container = QFrame()
        set_ui_role(container, 'viewerSurface')
        self.viewer_container = container
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)
        self.vtk_widget = QVTKRenderWindowInteractor(container)
        container_layout.addWidget(self.vtk_widget)

        self.viewer_stack.addWidget(container)
        layout.addWidget(self.viewer_stack)
        return panel


    def _build_result_panel(self) -> QWidget:
        """Build the right-side panel with simplified user and detailed developer modes."""
        panel = QFrame()
        panel.setFrameShape(QFrame.NoFrame)
        panel.setMinimumWidth(200)
        panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        set_ui_role(panel, 'surface')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.result_title_label = QLabel(self._t('results'))
        set_ui_role(self.result_title_label, 'sectionTitle')
        layout.addWidget(self.result_title_label)

        mode_layout = QHBoxLayout()
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.setSpacing(6)
        self.result_user_mode_button = QPushButton(self._t('result_mode_user'))
        self.result_developer_mode_button = QPushButton(self._t('result_mode_developer'))
        for button in (self.result_user_mode_button, self.result_developer_mode_button):
            button.setCheckable(True)
            set_ui_role(button, 'modeSwitch')
            mode_layout.addWidget(button, 1)
        self.result_mode_button_group = QButtonGroup(self)
        self.result_mode_button_group.setExclusive(True)
        self.result_mode_button_group.addButton(self.result_user_mode_button)
        self.result_mode_button_group.addButton(self.result_developer_mode_button)
        self.result_user_mode_button.clicked.connect(lambda checked: self._set_result_mode(self.RESULT_MODE_USER) if checked else None)
        self.result_developer_mode_button.clicked.connect(lambda checked: self._set_result_mode(self.RESULT_MODE_DEVELOPER) if checked else None)
        layout.addLayout(mode_layout)

        self.result_mode_stack = QStackedWidget(panel)
        self.result_mode_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        user_scroll = QScrollArea(self.result_mode_stack)
        user_scroll.setWidgetResizable(True)
        user_scroll.setFrameShape(QFrame.NoFrame)
        user_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        user_content = QWidget(user_scroll)
        user_layout = QVBoxLayout(user_content)
        user_layout.setContentsMargins(0, 0, 0, 0)
        user_layout.setSpacing(10)

        summary_card = QFrame(user_content)
        set_ui_role(summary_card, 'userSummaryCard')
        summary_layout = QGridLayout(summary_card)
        summary_layout.setContentsMargins(14, 12, 14, 12)
        summary_layout.setHorizontalSpacing(14)
        summary_layout.setVerticalSpacing(10)
        summary_layout.setColumnStretch(1, 1)

        self.user_predicted_class_title_label = QLabel(self._t('user_classification'))
        self.user_predicted_class_value_label = QLabel('--')
        self.user_predicted_class_value_label.setWordWrap(True)
        self.user_confidence_title_label = QLabel(self._t('user_confidence'))
        self.user_confidence_value_label = QLabel('--')
        self.user_confidence_value_label.setWordWrap(True)
        for title_label in (self.user_predicted_class_title_label, self.user_confidence_title_label):
            set_ui_role(title_label, 'userMetricName')
        for value_label in (self.user_predicted_class_value_label, self.user_confidence_value_label):
            set_ui_role(value_label, 'userMetricValue')
            value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        summary_layout.addWidget(self.user_predicted_class_title_label, 0, 0)
        summary_layout.addWidget(self.user_predicted_class_value_label, 0, 1)
        summary_layout.addWidget(self.user_confidence_title_label, 1, 0)
        summary_layout.addWidget(self.user_confidence_value_label, 1, 1)
        user_layout.addWidget(summary_card)

        def build_chart_card(title: str) -> tuple[QFrame, QVBoxLayout, QLabel]:
            card = QFrame(user_content)
            set_ui_role(card, 'userChartCard')
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(12, 10, 12, 10)
            card_layout.setSpacing(4)
            title_label = QLabel(title)
            title_label.setWordWrap(True)
            set_ui_role(title_label, 'userChartTitle')
            card_layout.addWidget(title_label)
            return card, card_layout, title_label

        roi_card, roi_layout, self.user_roi_chart_title_label = build_chart_card(self._t('roi_attribution_findings'))
        self.user_roi_chart = AttributionBarChart(roi_card)
        roi_layout.addWidget(self.user_roi_chart)
        user_layout.addWidget(roi_card)

        category_card, category_layout, self.user_category_chart_title_label = build_chart_card(self._t('structural_category_findings'))
        self.user_category_chart = AttributionBarChart(category_card)
        category_layout.addWidget(self.user_category_chart)
        user_layout.addWidget(category_card)

        constellation_card, constellation_layout, self.user_constellation_chart_title_label = build_chart_card(self._t('cluster_summary'))
        self.user_constellation_chart = AttributionBarChart(constellation_card)
        constellation_layout.addWidget(self.user_constellation_chart)
        user_layout.addWidget(constellation_card)

        user_layout.addStretch(1)
        self.user_report_button = QPushButton(self._t('output_report'))
        set_ui_role(self.user_report_button, 'primary')
        self.user_report_button.setMinimumHeight(42)
        self.user_report_button.setEnabled(False)
        self.user_report_button.setVisible(False)
        self.user_report_button.clicked.connect(self.output_user_report)
        user_layout.addWidget(self.user_report_button)

        user_scroll.setWidget(user_content)
        self.result_user_page = user_scroll
        self.result_mode_stack.addWidget(self.result_user_page)

        self.result_developer_page = QWidget(self.result_mode_stack)
        developer_layout = QVBoxLayout(self.result_developer_page)
        developer_layout.setContentsMargins(0, 0, 0, 0)
        developer_layout.setSpacing(10)
        self.result_summary_label = QLabel(self._t('inference_not_run'))
        self.result_summary_label.setWordWrap(True)
        self.result_summary_label.setTextFormat(Qt.RichText)
        set_ui_role(self.result_summary_label, 'summary')
        developer_layout.addWidget(self.result_summary_label)
        self.result_text = QTextBrowser()
        self.result_text.setOpenExternalLinks(False)
        self.result_text.setReadOnly(True)
        developer_layout.addWidget(self.result_text)
        self.result_mode_stack.addWidget(self.result_developer_page)

        layout.addWidget(self.result_mode_stack)
        self._refresh_user_mode_static_texts()
        self._clear_user_mode_results()
        self._set_result_mode(self.RESULT_MODE_USER)
        return panel

    def _set_result_mode(self, mode: str) -> None:
        """Switch the result area without discarding either mode's state."""
        normalized = self.RESULT_MODE_DEVELOPER if str(mode).strip().lower() == self.RESULT_MODE_DEVELOPER else self.RESULT_MODE_USER
        self.current_result_mode = normalized
        if self.result_mode_stack is not None:
            target = self.result_developer_page if normalized == self.RESULT_MODE_DEVELOPER else self.result_user_page
            if target is not None:
                self.result_mode_stack.setCurrentWidget(target)
        for button, checked in (
            (self.result_user_mode_button, normalized == self.RESULT_MODE_USER),
            (self.result_developer_mode_button, normalized == self.RESULT_MODE_DEVELOPER),
        ):
            if button is None:
                continue
            previous = button.blockSignals(True)
            button.setChecked(checked)
            button.blockSignals(previous)

    def connect_signals(self) -> None:
        """Connect widget signals to the corresponding update handlers."""
        self.color_combo.currentIndexChanged.connect(self.on_color_preset_changed)
        self._bind_general_slider(self.opacity_control, self.on_opacity_slider_changed)
        self._bind_high_cost_slider(self.contrast_control, self.on_contrast_slider_changed)
        self._bind_general_slider(self.clip_x_control, self.on_clip_x_changed)
        self._bind_general_slider(self.clip_y_control, self.on_clip_y_changed)
        self._bind_general_slider(self.clip_z_control, self.on_clip_z_changed)
        for clip_control in (self.clip_x_control, self.clip_y_control, self.clip_z_control):
            if clip_control is not None:
                clip_control.interactionFinished.connect(self.on_clip_interaction_finished)
        self.axial_button.clicked.connect(self.viewer_set_axial)
        self.coronal_button.clicked.connect(self.viewer_set_coronal)
        self.sagittal_button.clicked.connect(self.viewer_set_sagittal)
        self.reset_all_button.clicked.connect(self.on_reset_all_clicked)
        self.roi_checkbox.toggled.connect(self.on_roi_overlay_toggled)
        self.roi_checkbox.toggled.connect(self._sync_overlay_control_visibility)
        self.constellation_checkbox.toggled.connect(self.on_constellation_overlay_toggled)
        self.constellation_checkbox.toggled.connect(self._sync_overlay_control_visibility)
        self.overlay_always_on_top_checkbox.toggled.connect(self.on_overlay_always_on_top_toggled)
        self.cluster_distance_control.valueChanged.connect(self._sync_distance_helper)
        self._bind_high_cost_slider(self.cluster_distance_control, self.on_cluster_distance_changed)
        self._bind_high_cost_slider(self.min_cluster_control, self.on_min_cluster_changed)
        self.granularity_control.valueChanged.connect(self._sync_granularity_helper)
        self._bind_high_cost_slider(self.granularity_control, self.on_granularity_changed)
        self._bind_general_slider(self.roi_brightness_control, self.on_roi_brightness_changed)
        self._bind_general_slider(self.constellation_brightness_control, self.on_constellation_brightness_changed)

    @staticmethod
    def _bind_general_slider(control: NumericSliderControl | None, handler) -> None:
        if control is not None:
            control.valueChanged.connect(handler)

    @staticmethod
    def _bind_high_cost_slider(control: NumericSliderControl | None, handler) -> None:
        if control is not None:
            control.interactionFinished.connect(handler)

    def _capture_splitter_sizes(self) -> list[int] | None:
        if self.main_splitter is None:
            return None
        sizes = [int(value) for value in self.main_splitter.sizes()]
        if not sizes or sum(sizes) <= 0:
            return None
        return sizes

    def _restore_splitter_sizes(self, sizes: list[int] | None) -> None:
        if self.main_splitter is None or not sizes or len(sizes) != self.main_splitter.count():
            return
        self.main_splitter.setSizes([max(1, int(value)) for value in sizes])

    def _preserve_splitter_sizes(self, callback) -> None:
        sizes = self._capture_splitter_sizes()
        callback()
        if sizes is not None:
            QTimer.singleShot(0, lambda stored=sizes: self._restore_splitter_sizes(stored))

    def _on_scene_cursor_changed(self, i_value: int, j_value: int, k_value: int) -> None:
        self.scene_state.set_cursor(i_value, j_value, k_value)

    def _set_3d_controls_visible(self, visible: bool) -> None:
        if self.three_d_controls_widget is not None:
            self.three_d_controls_widget.setVisible(bool(visible))

    def _normalize_view_mode(self, mode: str) -> str:
        normalized = str(mode).strip().upper().replace(' ', '_')
        if normalized in {'2D', self.VIEW_MODE_2D_T1}:
            return self.VIEW_MODE_2D_T1
        if normalized in {'3D', self.VIEW_MODE_3D_T1}:
            return self.VIEW_MODE_3D_T1
        if normalized in {'3D_GM', '3D_CAT12_GM', self.VIEW_MODE_3D_GM}:
            return self.VIEW_MODE_3D_GM
        return self.VIEW_MODE_2D_T1


    def _has_native_case_loaded(self) -> bool:
        return bool(self.current_native_path and self.native_volume_data.raw_array is not None)

    def _has_gm_case_loaded(self) -> bool:
        return bool(self.current_gm_path and self.gm_volume_data.raw_array is not None)

    def _has_deformation_field_loaded(self) -> bool:
        return bool(self.current_y_path)

    def _is_view_mode_allowed(self, mode: str | None = None) -> bool:
        mode_value = self._normalize_view_mode(self.current_view_mode if mode is None else mode)
        if mode_value == self.VIEW_MODE_3D_T1:
            return self._has_native_case_loaded()
        if mode_value == self.VIEW_MODE_3D_GM:
            return self._has_native_case_loaded() and self._has_gm_case_loaded()
        return True

    def _view_mode_block_message(self, mode: str | None = None) -> str:
        mode_value = self._normalize_view_mode(self.current_view_mode if mode is None else mode)
        if mode_value == self.VIEW_MODE_3D_T1:
            return self._t('view_3d_t1_requires_case')
        if mode_value == self.VIEW_MODE_3D_GM:
            return self._t('view_3d_gm_requires_case_and_gm')
        return ''

    def _sync_view_action_checks(self, mode: str | None = None) -> None:
        mode_value = self._normalize_view_mode(self.current_view_mode if mode is None else mode)
        for action, is_checked in (
            (self.action_view_2d_t1, mode_value == self.VIEW_MODE_2D_T1),
            (self.action_view_3d_t1, mode_value == self.VIEW_MODE_3D_T1),
            (self.action_view_3d_gm, mode_value == self.VIEW_MODE_3D_GM),
        ):
            if action is None:
                continue
            previous = action.blockSignals(True)
            action.setChecked(bool(is_checked))
            action.blockSignals(previous)

    def _preferred_fallback_view_mode(self, preferred_mode: str | None = None) -> str:
        preferred = self._normalize_view_mode(self.current_view_mode if preferred_mode is None else preferred_mode)
        if self._is_view_mode_allowed(preferred):
            return preferred
        if preferred == self.VIEW_MODE_3D_GM and self._is_view_mode_allowed(self.VIEW_MODE_3D_T1):
            return self.VIEW_MODE_3D_T1
        return self.VIEW_MODE_2D_T1

    def _is_3d_view_mode(self, mode: str | None = None) -> bool:
        mode_value = self._normalize_view_mode(self.current_view_mode if mode is None else mode)
        return mode_value in {self.VIEW_MODE_3D_T1, self.VIEW_MODE_3D_GM}

    def _uses_gm_volume_view(self, mode: str | None = None) -> bool:
        mode_value = self._normalize_view_mode(self.current_view_mode if mode is None else mode)
        return mode_value == self.VIEW_MODE_3D_GM

    def _viewer_supports_native_overlays(self, mode: str | None = None) -> bool:
        return self._is_3d_view_mode(mode)

    def _overlays_always_on_top(self) -> bool:
        return bool(self.overlay_always_on_top_checkbox is not None and self.overlay_always_on_top_checkbox.isChecked())

    def _surface_proxy_enabled(self) -> bool:
        return bool(self._viewer_supports_native_overlays() and not self._overlays_always_on_top())

    def _resolve_viewer_hover_text(self, actor, pick_position=None):
        surface_text = self.surface_proxy_overlay.resolve_hover_text(actor, pick_position) if getattr(self, 'surface_proxy_overlay', None) is not None else ()
        if surface_text:
            return surface_text
        return self.constellation_overlay.resolve_hover_text(actor)

    def _update_hover_pick_renderer_for_current_state(self) -> None:
        if self.viewer is None:
            return
        target_renderer = self._constellation_overlay_renderer_target()
        if self._surface_proxy_enabled() and self.surface_proxy_overlay.has_constellation_proxy_actors():
            target_renderer = self.viewer.get_overlay_renderer()
        self.viewer.set_hover_pick_renderer(target_renderer)

    def _roi_overlay_renderer_target(self):
        if self.viewer is None:
            return None
        if self._overlays_always_on_top():
            return self.viewer.get_roi_overlay_renderer()
        return self.viewer.renderer

    def _constellation_overlay_renderer_target(self):
        if self.viewer is None:
            return None
        if self._overlays_always_on_top():
            return self.viewer.get_overlay_renderer()
        return self.viewer.renderer

    def _active_volume_legend_title(self, mode: str | None = None) -> str:
        return vtk_tr('legend_volume', self.language) if self._uses_gm_volume_view(mode) else vtk_tr('legend_signal_intensity', self.language)

    def _volume_data_for_view_mode(self, mode: str | None = None):
        mode_value = self._normalize_view_mode(self.current_view_mode if mode is None else mode)
        if mode_value == self.VIEW_MODE_3D_GM and self.gm_volume_data.raw_array is not None:
            return self.gm_volume_data
        return self.native_volume_data

    def _overlay_space_for_view_mode(self, mode: str | None = None) -> str:
        return 'gm' if self._uses_gm_volume_view(mode) else 't1'

    def _preferred_color_preset_for_view_mode(self, mode: str | None = None) -> str:
        return self.GM_VIEW_COLOR_PRESET if self._uses_gm_volume_view(mode) else self.T1_VIEW_COLOR_PRESET

    def _apply_view_mode_color_preset(self, mode: str | None = None) -> None:
        preset_name = self._preferred_color_preset_for_view_mode(mode)
        if self.color_combo is not None:
            previous = self.color_combo.blockSignals(True)
            self._set_color_preset_selection(preset_name)
            self.color_combo.blockSignals(previous)
        if self.viewer is not None:
            self.viewer.apply_color_preset(preset_name, render_now=False)

    def _clear_pending_render_updates(self) -> None:
        if self._overlay_refresh_timer is not None:
            self._overlay_refresh_timer.stop()
        if self._clip_finalize_timer is not None:
            self._clip_finalize_timer.stop()
        self._clip_interaction_active = False
        self.surface_proxy_overlay.set_interaction_preview(False)
        self.roi_overlay.set_interaction_preview(False)
        self.constellation_overlay.set_interaction_preview(False)
        if self.viewer is not None:
            self.viewer.set_clip_interaction_preview(False)
        self._pending_roi_overlay_refresh = False
        self._pending_constellation_overlay_refresh = False
        self._pending_mpr_refresh = False
        self._pending_viewer_render = False
        self._pending_overlay_legend_refresh = False

    def _configure_overlays_for_view_mode(self, mode: str | None = None) -> None:
        if self.current_inference_result is None or self.current_explanation_result is None:
            return
        bundle = self.current_inference_result.bundle
        explanation_result = self.current_explanation_result
        overlay_space = self._overlay_space_for_view_mode(mode)
        if overlay_space == self._active_overlay_space and getattr(self, 'roi_overlay', None) is not None and getattr(self, 'constellation_overlay', None) is not None:
            return

        if overlay_space == 'gm':
            roi_masks = getattr(explanation_result, 'gm_roi_masks', {}) or {}
            display_nodes = list(getattr(explanation_result, 'gm_display_gat_nodes', []) or getattr(explanation_result, 'display_gat_nodes', []) or explanation_result.gat_nodes)
            spacing_source = self.gm_volume_data
        else:
            roi_masks = getattr(explanation_result, 'native_roi_masks', {}) or {}
            display_nodes = list(getattr(explanation_result, 'display_gat_nodes', []) or explanation_result.gat_nodes)
            spacing_source = self.native_volume_data

        spacing = tuple(float(v) for v in getattr(spacing_source, 'spacing', (1.0, 1.0, 1.0)))
        self.roi_overlay.configure(bundle.atlas_path, bundle.roi_label_map, native_roi_masks=roi_masks, display_spacing=spacing)
        self.constellation_overlay.configure(
            self.current_inference_result.explain_graph_payload,
            bundle.roi_label_map,
            display_spacing=spacing,
            display_origin=(0.0, 0.0, 0.0),
        )
        self.roi_overlay.update_items(list(getattr(explanation_result, 'roi_items', [])))
        self.constellation_overlay.update_nodes(display_nodes)
        self.surface_proxy_overlay.configure(
            shape=getattr(spacing_source, 'shape', ()),
            spacing=spacing,
            origin=(0.0, 0.0, 0.0),
            roi_overlay=self.roi_overlay,
            constellation_overlay=self.constellation_overlay,
        )
        self._active_overlay_space = overlay_space
        self._refresh_cluster_similarity_annotations()

    def _apply_view_mode_volume(self, mode: str | None = None) -> None:
        active_volume = self._volume_data_for_view_mode(self.current_view_mode if mode is None else mode)
        if self.viewer is not None and active_volume is not None and active_volume.raw_array is not None:
            self.viewer.set_volume_legend_title(self._active_volume_legend_title(mode), render_now=False)
            self.viewer.set_volume_data(active_volume)
        elif self.viewer is not None:
            self.viewer.set_volume_legend_title(self._active_volume_legend_title(mode), render_now=False)

    def set_view_mode(self, mode: str) -> None:
        mode_value = self._normalize_view_mode(mode)
        if not self._is_view_mode_allowed(mode_value):
            message = self._view_mode_block_message(mode_value)
            if message:
                QMessageBox.warning(self, self._t('view_unavailable_title'), message)
            self._sync_view_action_checks(self._preferred_fallback_view_mode(self.current_view_mode))
            return
        if mode_value == self.current_view_mode and self.viewer_stack is not None:
            return

        self._clear_pending_render_updates()
        target_volume = self._volume_data_for_view_mode(mode_value)
        mode_label = self._view_mode_display_name(mode_value)
        progress_created = False
        progress_dialog = self.progress_dialog
        if progress_dialog is None:
            self._show_progress_dialog(self._t('switching_view_title'), self._t('preparing_view', view_mode=mode_label), modal=False)
            progress_dialog = self.progress_dialog
            progress_created = progress_dialog is not None
        if progress_dialog is not None:
            progress_dialog.setLabelText(self._t('preparing_view', view_mode=mode_label))
            progress_dialog.setValue(8)
            QApplication.processEvents()

        if self.viewer is not None:
            self.viewer.set_volume_legend_title(self._active_volume_legend_title(mode_value), render_now=False)
            self.viewer.set_hover_enabled(self._is_3d_view_mode(mode_value))

        previous_volume = getattr(self.scene_state, 'volume_data', None)
        self.current_view_mode = mode_value
        self.scene_state.set_view_mode(mode_value)
        if target_volume is not None and target_volume is not previous_volume:
            self.scene_state.set_volume_data(target_volume)

        self._sync_view_action_checks(mode_value)
        self._set_3d_controls_visible(self._is_3d_view_mode(mode_value))
        self._sync_overlay_control_visibility()

        if progress_dialog is not None:
            progress_dialog.setValue(28)

        if self._is_3d_view_mode(mode_value):
            self._apply_view_mode_color_preset(mode_value)
            self._apply_view_mode_volume(mode_value)
            self._configure_overlays_for_view_mode(mode_value)
            if progress_dialog is not None:
                progress_dialog.setLabelText(self._t('rendering_view', view_mode=mode_label))
                progress_dialog.setValue(72)
                QApplication.processEvents()
            self._flush_render_update_now(
                refresh_roi=True,
                refresh_constellation=True,
                render_viewer=True,
                update_legends=True,
            )
            if self.viewer_stack is not None:
                self.viewer_stack.setCurrentIndex(0)
        else:
            self._configure_overlays_for_view_mode(self.VIEW_MODE_2D_T1)
            self._clear_viewer_overlay_layers()
            if self.mpr_viewer is not None:
                self.mpr_viewer.set_volume_legend(0.0, 255.0, visible=True, title=self._t('legend_signal_intensity'))
                self.mpr_viewer.refresh_view()
            self._update_overlay_legends()
            if self.viewer_stack is not None and self.mpr_viewer is not None:
                self.viewer_stack.setCurrentWidget(self.mpr_viewer)

        if progress_dialog is not None:
            progress_dialog.setValue(100)
        if progress_created:
            self._close_progress_dialog()

    def _set_inference_ui_visible(self, visible: bool) -> None:
        def apply_visibility() -> None:
            self.explain_section.setVisible(visible)
            self.advanced_section.setVisible(visible)
            self._sync_overlay_control_visibility()
            if not visible:
                self.viewer.set_default_tip_text('', render_now=False)
                self.viewer.set_tip_text('')
                if self.mpr_viewer is not None:
                    self.mpr_viewer.set_default_tip_text('')

        self._preserve_splitter_sizes(apply_visibility)

    def _sync_overlay_control_visibility(self) -> None:
        show_roi_controls = bool(
            self.has_inference_result
            and self.roi_checkbox is not None
            and self.roi_checkbox.isChecked()
        )
        show_constellation_controls = bool(
            self.has_inference_result
            and self.constellation_checkbox is not None
            and self.constellation_checkbox.isChecked()
        )
        if self.roi_brightness_control is not None:
            self.roi_brightness_control.setVisible(show_roi_controls)
        if self.constellation_brightness_control is not None:
            self.constellation_brightness_control.setVisible(show_constellation_controls)
        if self.overlay_always_on_top_checkbox is not None:
            show_overlay_top_control = bool(self.has_inference_result and self._is_3d_view_mode(self.current_view_mode))
            self.overlay_always_on_top_checkbox.setVisible(show_overlay_top_control)
            self.overlay_always_on_top_checkbox.setEnabled(show_overlay_top_control)
        if self.advanced_section is not None:
            self.advanced_section.setVisible(show_constellation_controls)

    def _granularity_text(self, value: int) -> str:
        mapping = {
            1: self._t('granularity_fine'),
            2: self._t('granularity_medium'),
            3: self._t('granularity_coarse'),
            4: self._t('granularity_very_coarse'),
            5: self._t('granularity_aggressive'),
        }
        return mapping.get(int(value), self._t('granularity_medium'))

    def _sync_granularity_helper(self) -> None:
        label = self._granularity_text(self.granularity_control.value())
        self.granularity_control.set_helper_text(self._t('granularity_helper', label=label))

    def _sync_distance_helper(self) -> None:
        value = distance_index_to_value(self.cluster_distance_control.value())
        label = distance_value_to_label(value)
        all_labels = ', '.join(distance_value_to_label(item) for item in DISTANCE_LIMIT_LEVELS)
        self.cluster_distance_control.set_helper_text(self._t('distance_helper', label=label, allowed=all_labels))

    def _current_combo_settings(self, *, granularity_value: int | None = None, distance_index: int | None = None) -> tuple[int, float, str]:
        granularity = int(self.granularity_control.value() if granularity_value is None else granularity_value)
        index = int(self.cluster_distance_control.value() if distance_index is None else distance_index)
        distance_limit = float(distance_index_to_value(index))
        return granularity, distance_limit, build_combo_key(granularity, distance_limit)

    def _similarity_analysis_enabled(self, min_cluster_nodes: int | None = None) -> bool:
        value = int(self.min_cluster_control.value() if min_cluster_nodes is None else min_cluster_nodes)
        return value >= int(self.similarity_min_cluster_nodes)


    def _has_combo_bundle(self, model_key: str, combo_key: str) -> bool:
        try:
            return self.cluster_similarity_service.has_bundle(model_key, combo_key)
        except Exception:
            return False

    def _ensure_combo_bundle_available(self, granularity_value: int, distance_index: int, *, show_error: bool = True) -> bool:
        if not self.has_inference_result or self.current_inference_result is None:
            return True
        if not self._similarity_analysis_enabled():
            return True
        _, _, combo_key = self._current_combo_settings(granularity_value=granularity_value, distance_index=distance_index)
        if self._has_combo_bundle(self.current_inference_result.model_key, combo_key):
            return True
        if show_error:
            QMessageBox.warning(
                self,
                self._t('cluster_macro_unavailable_title'),
                self._t('cluster_macro_unavailable_message', model_key=self.current_inference_result.model_key, combo_key=combo_key),
            )
        return False

    def _set_cluster_control_state(self, granularity_value: int, distance_limit: int, min_cluster_nodes: int) -> None:
        self.granularity_control.blockSignals(True)
        self.cluster_distance_control.blockSignals(True)
        self.min_cluster_control.blockSignals(True)
        try:
            self.granularity_control.set_value(int(granularity_value))
            self.cluster_distance_control.set_value(int(distance_value_to_index(float(distance_limit))))
            self.min_cluster_control.set_value(int(min_cluster_nodes))
        finally:
            self.granularity_control.blockSignals(False)
            self.cluster_distance_control.blockSignals(False)
            self.min_cluster_control.blockSignals(False)

        self._apply_cluster_settings_to_overlay()
        self._sync_granularity_helper()
        self._sync_distance_helper()

    def _apply_cluster_settings_to_overlay(self) -> None:
        granularity, distance_limit, _ = self._current_combo_settings()
        self.constellation_overlay.set_granularity(int(granularity))
        self.constellation_overlay.set_distance_limit(float(distance_limit))
        self.constellation_overlay.set_min_cluster_nodes(int(self.min_cluster_control.value()))
        self._applied_cluster_granularity = int(granularity)
        self._applied_cluster_distance_index = int(self.cluster_distance_control.value())

    def _apply_cluster_defaults(self) -> None:
        self._set_cluster_control_state(
            self.default_granularity_value,
            self.default_cluster_distance,
            self.default_min_cluster_nodes,
        )

    def _clone_cluster_records(self, cluster_records: list[dict]) -> list[dict]:
        return [dict(record) for record in cluster_records]

    def _filter_cluster_records_by_min_nodes(self, cluster_records: list[dict], min_cluster_nodes: int) -> list[dict]:
        threshold = max(1, int(min_cluster_nodes))
        return [dict(record) for record in cluster_records if int(record.get('node_count', 0)) >= threshold]

    def _make_disabled_cluster_records(self, cluster_records: list[dict], message: str) -> list[dict]:
        return [{**dict(record), 'similarity_analysis': 'disabled', 'similarity_message': message} for record in cluster_records]

    def _precompute_cluster_similarity_combo_cache(self) -> None:
        if self.current_inference_result is None:
            self._cluster_similarity_combo_cache = {}
            self._combo_precompute_context = {}
            self._combo_precompute_active = False
            return

        model_key = str(self.current_inference_result.model_key)
        subject = str(self.current_inference_result.subject)
        combo_settings = [
            (int(granularity), float(distance_limit), build_combo_key(granularity, distance_limit))
            for granularity in range(1, 6)
            for distance_limit in DISTANCE_LIMIT_LEVELS
        ]
        self._combo_precompute_context = {
            'model_key': model_key,
            'subject': subject,
            'current_granularity': int(self.constellation_overlay.granularity_value),
            'current_distance': float(self.constellation_overlay.distance_limit),
            'current_min_cluster_nodes': int(self.constellation_overlay.min_cluster_nodes),
            'combo_settings': combo_settings,
            'combo_index': 0,
            'combo_cache': {},
            'total_settings': max(1, len(combo_settings)),
        }
        self._combo_precompute_active = True
        self.constellation_overlay.set_min_cluster_nodes(1)
        if self.progress_dialog is not None:
            self.progress_dialog.setLabelText(self._t('progress_cluster_combos_initial', total=len(combo_settings)))
            self.progress_dialog.setValue(68)
        self._combo_precompute_timer.start(0)

    def _restore_combo_precompute_overlay_state(self) -> None:
        if not self._combo_precompute_context:
            return
        self.constellation_overlay.set_granularity(int(self._combo_precompute_context.get('current_granularity', self.default_granularity_value)))
        self.constellation_overlay.set_distance_limit(float(self._combo_precompute_context.get('current_distance', self.default_cluster_distance)))
        self.constellation_overlay.set_min_cluster_nodes(int(self._combo_precompute_context.get('current_min_cluster_nodes', self.default_min_cluster_nodes)))

    def _finish_combo_precompute(self) -> None:
        combo_cache = self._combo_precompute_context.get('combo_cache', {}) if self._combo_precompute_context else {}
        self._restore_combo_precompute_overlay_state()
        self._cluster_similarity_combo_cache = {
            str(key): self._clone_cluster_records(value)
            for key, value in dict(combo_cache).items()
        }
        self._combo_precompute_active = False
        self._combo_precompute_context = {}
        self._refresh_cluster_similarity_annotations()
        self.has_inference_result = True
        self._reset_left_panel_for_inference_result()
        self.roi_overlay.set_enabled(bool(self.roi_checkbox.isChecked()))
        self.constellation_overlay.set_enabled(bool(self.constellation_checkbox.isChecked()))
        self._refresh_overlays()
        self._refresh_result_panel()
        if self.progress_dialog is not None:
            self.progress_dialog.setLabelText(self._t('inference_completed'))
            self.progress_dialog.setValue(100)
            self.progress_dialog.close()
            self.progress_dialog = None
        self._set_controls_enabled(True)

    def _run_combo_precompute_step(self) -> None:
        if not self._combo_precompute_active:
            return
        if self.current_inference_result is None or not self._combo_precompute_context:
            self._combo_precompute_active = False
            self._combo_precompute_context = {}
            self._cluster_similarity_combo_cache = {}
            self._set_controls_enabled(True)
            return

        combo_settings = list(self._combo_precompute_context.get('combo_settings', []))
        combo_index = int(self._combo_precompute_context.get('combo_index', 0))
        total_settings = int(self._combo_precompute_context.get('total_settings', max(1, len(combo_settings))))
        combo_cache = self._combo_precompute_context.get('combo_cache', {})
        model_key = str(self._combo_precompute_context.get('model_key', self.current_inference_result.model_key))
        subject = str(self._combo_precompute_context.get('subject', self.current_inference_result.subject))

        if combo_index >= len(combo_settings):
            self._finish_combo_precompute()
            return

        granularity, distance_limit, combo_key = combo_settings[combo_index]
        self.constellation_overlay.set_granularity(int(granularity))
        self.constellation_overlay.set_distance_limit(float(distance_limit))

        progress_value = 68 + int(round(((combo_index + 1) / max(total_settings, 1)) * 31.0))
        if self.progress_dialog is not None:
            self.progress_dialog.setLabelText(self._t('progress_cluster_combos_current', current=combo_index + 1, total=total_settings))
            self.progress_dialog.setValue(max(0, min(99, progress_value)))

        try:
            base_records = self.constellation_overlay.build_cluster_records(subject=subject)
            eligible_records = [
                dict(record)
                for record in base_records
                if int(record.get('node_count', 0)) >= int(self.similarity_min_cluster_nodes)
            ]
            if not self._has_combo_bundle(model_key, combo_key):
                message = self._t('cluster_macro_unavailable_inline', model_key=model_key, combo_key=combo_key)
                combo_cache[combo_key] = [
                    {**dict(record), 'similarity_analysis': 'unavailable', 'similarity_message': message}
                    for record in base_records
                ]
            else:
                try:
                    annotated_records = self.cluster_similarity_service.annotate_clusters(
                        model_key,
                        combo_key,
                        eligible_records,
                        classification_target=str(getattr(self.current_inference_result, 'classification_target', self.current_classification_target)),
                    )
                    annotated_by_index = {int(record.get('cluster_index', -1)): dict(record) for record in annotated_records}
                    combo_cache[combo_key] = [
                        dict(annotated_by_index.get(int(record.get('cluster_index', -1)), record))
                        for record in base_records
                    ]
                except Exception as exc:
                    self._abort_combo_precompute_with_error(
                        self._t('cluster_macro_invalid_message', model_key=model_key, combo_key=combo_key, error=self._error_text(exc, 'error_cluster_refresh_failed_generic'))
                    )
                    return
        except Exception as exc:
            self._abort_combo_precompute_with_error(
                self._t('cluster_macro_combo_failed_message', model_key=model_key, combo_key=combo_key, error=self._error_text(exc, 'error_cluster_refresh_failed_generic'))
            )
            return

        self._combo_precompute_context['combo_cache'] = combo_cache
        self._combo_precompute_context['combo_index'] = combo_index + 1
        self._combo_precompute_timer.start(0)

    def _abort_combo_precompute_with_error(self, message: str) -> None:
        self._combo_precompute_timer.stop()
        self._combo_precompute_active = False
        self._combo_precompute_context = {}
        self._cluster_similarity_combo_cache = {}
        self._clear_inference_state(reset_runtime_preferences=False)
        self._reset_left_panel_for_loaded_case()
        self._close_progress_dialog()
        self._set_controls_enabled(True)
        QMessageBox.critical(self, self._t('inference_error_title'), self._worker_failure_text(message, 'error_inference_failed_generic'))

    def _cached_cluster_annotations_for_current_settings(self) -> list[dict] | None:
        if self.current_inference_result is None:
            return None
        _, _, combo_key = self._current_combo_settings()
        cached_records = self._cluster_similarity_combo_cache.get(combo_key)
        if cached_records is None:
            return None

        filtered_records = self._filter_cluster_records_by_min_nodes(cached_records, int(self.min_cluster_control.value()))
        if not self._similarity_analysis_enabled():
            message = self._t(
                'cluster_macro_disabled_worker_message',
                current=int(self.min_cluster_control.value()),
                threshold=int(self.similarity_min_cluster_nodes),
            )
            return self._make_disabled_cluster_records(filtered_records, message)
        return self._clone_cluster_records(filtered_records)

    def _clear_inference_state(self, *, reset_runtime_preferences: bool = True) -> None:
        self.current_inference_result = None
        self.current_explanation_result = None
        self.has_inference_result = False
        self._cluster_refresh_pending = False
        self._cluster_refresh_initializing_result = False
        self.roi_overlay.update_items([])
        self.constellation_overlay.update_nodes([])
        self.roi_overlay.set_enabled(False)
        self.constellation_overlay.set_enabled(False)
        self._set_inference_ui_visible(False)
        self.current_analysis_precision_label = None
        if reset_runtime_preferences:
            self.current_classification_target = UI_DEFAULTS.default_classification_target
        self._cluster_similarity_combo_cache = {}
        self.result_summary_label.setText(self._t('inference_not_run'))
        self.result_text.clear()
        self._clear_user_mode_results()
        self._refresh_overlays()
        self._update_overlay_legends()
        if self.mpr_viewer is not None:
            self.mpr_viewer.refresh_view()

    def _reset_left_panel_for_loaded_case(self) -> None:
        self._apply_default_ui_state()
        self._set_inference_ui_visible(False)
        self._sync_overlay_control_visibility()

    def _reset_left_panel_for_inference_result(self) -> None:
        self._apply_default_ui_state()
        self._set_inference_ui_visible(True)
        self._sync_overlay_control_visibility()

    def _prepare_for_new_inference_run(self) -> None:
        self._set_result_mode(self.RESULT_MODE_USER)
        self._combo_precompute_timer.stop()
        self._combo_precompute_active = False
        self._combo_precompute_context = {}
        self._cluster_refresh_timer.stop()
        self._cluster_refresh_pending = False
        self._cluster_refresh_initializing_result = False
        self._clear_inference_state()
        self._reset_left_panel_for_loaded_case()
        self.result_summary_label.setText(self._t('inference_running_status'))
        self.result_text.setHtml(self._t('inference_preparing_explanation_html'))

    def _apply_default_ui_state(self) -> None:
        self._set_color_preset_selection(self.default_color_preset)
        self.opacity_control.set_value(self.default_opacity_scale)
        self.contrast_control.set_value(self.default_contrast_value)
        self.clip_x_control.set_value(0)
        self.clip_y_control.set_value(0)
        self.clip_z_control.set_value(0)
        self.roi_checkbox.setChecked(False)
        self.roi_checkbox.setEnabled(True)
        self.roi_checkbox.setToolTip(self._t('roi_overlay_tooltip'))
        self.constellation_checkbox.setChecked(UI_DEFAULTS.constellation_overlay_enabled)
        self.overlay_always_on_top_checkbox.setChecked(self.default_overlay_always_on_top)
        self.overlay_always_on_top_checkbox.setEnabled(True)
        self.overlay_always_on_top_checkbox.setToolTip(self._t('overlay_always_on_top_tooltip'))
        self.roi_brightness_control.set_value(self.default_roi_brightness_scale)
        self.constellation_brightness_control.set_value(self.default_constellation_brightness_scale)
        self._set_cluster_control_state(
            self.default_granularity_value,
            self.default_cluster_distance,
            self.default_min_cluster_nodes,
        )
        self.viewer.apply_color_preset(self.default_color_preset)
        self.viewer.set_opacity_scale(self.default_opacity_scale)
        self.viewer.set_smoothing_enabled(self.default_smoothing_enabled)
        self.roi_overlay.set_brightness(self.default_roi_brightness_scale / 100.0)
        self.constellation_overlay.set_brightness(self.default_constellation_brightness_scale / 100.0)
        if self.mpr_viewer is not None:
            self.mpr_viewer.set_volume_legend(0.0, 255.0, visible=True, title=self._t('legend_signal_intensity'))
            self.mpr_viewer.refresh_view()
        if self.viewer is not None:
            self.viewer.set_volume_legend_title(self._active_volume_legend_title(), render_now=False)

    def _refresh_file_status_labels(self) -> None:
        """Refresh loaded-file labels using the active interface language."""
        if self.current_native_path:
            self._set_path_status(self.file_label, self._t('current_original_prefix'), self.current_native_path)
            subject = extract_subject_from_path(self.current_native_path)
        else:
            self._set_empty_path_status(self.file_label, self._t('current_original_prefix'), self._t('not_loaded'))
            subject = ''

        if self.current_gm_path:
            self._set_path_status(self.gm_file_label, self._t('current_gm_prefix'), self.current_gm_path)
        elif subject:
            expected_name = f'mwp1{subject}.nii'
            self._set_missing_path_status(
                self.gm_file_label,
                self._t('current_gm_prefix'),
                expected_name,
                self._t('not_found_expected', expected_name=expected_name),
            )
        else:
            self._set_empty_path_status(self.gm_file_label, self._t('current_gm_prefix'), self._t('not_loaded'))

        if self.current_y_path:
            self._set_path_status(self.y_file_label, self._t('current_deformation_prefix'), self.current_y_path)
        elif subject:
            expected_name = f'y_{subject}.nii'
            self._set_missing_path_status(
                self.y_file_label,
                self._t('current_deformation_prefix'),
                expected_name,
                self._t('not_found_expected', expected_name=expected_name),
            )
        else:
            self._set_empty_path_status(self.y_file_label, self._t('current_deformation_prefix'), self._t('not_loaded'))

        if self.current_excel_path:
            self._set_path_status(self.excel_label, self._t('current_excel_prefix'), self.current_excel_path)
        else:
            self._set_empty_path_status(self.excel_label, self._t('current_excel_prefix'), self._t('not_loaded'))

    def _build_loaded_case_metadata_text(self) -> str:
        """Assemble metadata text describing the currently loaded case files."""
        sections = []
        if self.native_volume_data.raw_array is not None:
            sections.append(self._t('original_image') + '\n' + self.native_volume_data.get_metadata_text(self.language))
        if self.gm_volume_data.raw_array is not None:
            sections.append(self._t('gm_image') + '\n' + self.gm_volume_data.get_metadata_text(self.language))
        if self.current_y_path:
            sections.append(f"{self._t('deformation_field')}\n{self._t('file_label')}: {os.path.basename(self.current_y_path)}")
        if self.current_excel_path:
            dataframe = self.case_loader.excel_df
            row_count = len(dataframe) if dataframe is not None else 0
            excel_lines = [
                self._t('current_excel_prefix'),
                f"{self._t('file_label')}: {os.path.basename(self.current_excel_path)}",
            ]
            if row_count:
                excel_lines.append(self._t('metadata_row_count', count=row_count))
            sections.append('\n'.join(excel_lines))
        return '\n\n'.join(sections) if sections else self._t('no_image_loaded')


    def _factory_path_defaults(self) -> dict[str, str]:
        """Return configured defaults used when a new settings file is created."""
        return self.app_settings.default_path_defaults()

    @staticmethod
    def _normalize_default_path(path_text: str, *, spm12_folder: bool = False) -> str:
        return AppSettings.normalize_default_path(path_text, spm12_folder=spm12_folder)

    def _normalize_path_default_values(self, values: dict[str, str]) -> dict[str, str]:
        return AppSettings.normalize_path_defaults(values)

    def _load_path_defaults(self) -> dict[str, str]:
        return self.app_settings.load_path_defaults()

    def _save_path_defaults(self, values: dict[str, str]) -> None:
        self.path_defaults = self.app_settings.save_path_defaults(values)

    def _default_path(self, key: str) -> str:
        value = str(self.path_defaults.get(key, '') or '').strip()
        normalized = self._normalize_default_path(value, spm12_folder=(key == 'spm12_dir'))
        directory = Path(normalized).expanduser()
        if key == 'spm12_dir' and directory.name.lower() == 'spm12.exe':
            directory = directory.parent
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return normalized

    @staticmethod
    def _directory_path(path_text: str) -> str:
        path = Path(str(path_text or '')).expanduser()
        if not str(path):
            return ''
        if path.name.lower() == 'spm12.exe':
            return str(path.parent)
        return str(path)

    def _default_nii_dir(self) -> str:
        return self._default_path('nii_dir')

    def _default_vbm_data_dir(self) -> str:
        return self._default_path('vbm_data_dir')

    def _default_dcm_dir(self) -> str:
        return self._default_path('dcm_dir')

    def _default_cat12_segment_t1_dir(self) -> str:
        return self._default_path('cat12_segment_t1_dir')

    def _default_cat12_covariate_excel_dir(self) -> str:
        return self._default_path('cat12_covariate_excel_dir')

    def _default_cat12_xml_to_xlsx_dir(self) -> str:
        directory = Path(self._default_path('cat12_xml_to_xlsx_dir')).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        return str(directory.resolve())

    def _default_model_path(self) -> str:
        return self._default_path('model_dir')

    def _default_spm12_dir(self) -> str:
        return self._directory_path(self._default_path('spm12_dir'))

    def _default_cat12_download_root_path(self) -> str:
        return self._default_path('cat12_root_dir')

    def open_user_manual(self) -> None:
        manual_name = (
            'AD_Constellation_v2_1_Manual_Chinese_Version.pdf'
            if self.language == 'zh_CN'
            else 'AD_Constellation_v2_1_Manual_English_Version.pdf'
        )
        manual_path = APP_PATHS.resources_manual_dir / manual_name
        if not manual_path.exists():
            QMessageBox.warning(
                self,
                self._t('manual_missing_title'),
                self._t('manual_missing_message', path=str(manual_path)),
            )
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(manual_path)))

    def open_default_paths_settings(self) -> None:
        dialog = DefaultPathsDialog(
            self,
            path_defaults=self.path_defaults,
            factory_defaults=self._factory_path_defaults(),
            fallback_dir=str(APP_PATHS.bundle_root),
            language=self.language,
        )
        if dialog.exec_() != dialog.Accepted:
            return
        try:
            self._save_path_defaults(dialog.get_path_defaults())
        except AppSettingsError as exc:
            QMessageBox.critical(self, self._t('settings_save_error_title'), self._error_text(exc, 'error_settings_save_failed_generic'))
            return
        self.current_cat12_native_path = None
        self.current_cat12_spm_path = self._default_cat12_spm12_path()
        self.current_cat12_covariate_path = None

    def _sync_language_menu_checks(self) -> None:
        for code, action in getattr(self, 'language_actions', {}).items():
            if action is not None:
                action.setChecked(code == self.language)

    def _schedule_language_switch_render(self) -> None:
        """Schedule one native render after the language transaction returns to Qt."""
        if self._language_switch_render_scheduled:
            return
        self._language_switch_render_scheduled = True
        QTimer.singleShot(0, self._render_after_language_switch)

    def _render_after_language_switch(self) -> None:
        self._language_switch_render_scheduled = False
        if self.viewer is None or not self._is_3d_view_mode(self.current_view_mode):
            return
        self.viewer.render()

    def change_language(self, language: str) -> None:
        normalized_language = normalize_language(language)
        previous_language = self.language
        if normalized_language == previous_language:
            self._sync_language_menu_checks()
            return
        if self._language_switch_in_progress:
            self._sync_language_menu_checks()
            return

        self._language_switch_in_progress = True
        previous_hover_enabled = False
        render_batch_started = False
        updates_disabled = False
        cursor_overridden = False
        switch_error = None
        rollback_error = None
        language_applied = False
        app = None
        try:
            app = QApplication.instance()
            if app is not None:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                cursor_overridden = True

            if self.viewer is not None:
                previous_hover_enabled = bool(getattr(self.viewer, '_hover_enabled', False))
                self.viewer.set_hover_enabled(False)
                self.viewer.begin_render_batch()
                render_batch_started = True

            self.setUpdatesEnabled(False)
            updates_disabled = True

            self.language = normalized_language
            language_applied = True
            if app is not None:
                install_qt_translation(app, normalized_language)
            self._retranslate_static_ui()
            self._save_language(normalized_language)
        except Exception as exc:
            switch_error = exc
            if language_applied:
                try:
                    self.language = previous_language
                    if app is not None:
                        install_qt_translation(app, previous_language)
                    self._retranslate_static_ui()
                except Exception as exc_rollback:
                    rollback_error = exc_rollback
        finally:
            if updates_disabled:
                self.setUpdatesEnabled(True)
                self.update()
            if render_batch_started and self.viewer is not None:
                self.viewer.end_render_batch(render_if_pending=False)
                self.viewer.set_hover_enabled(previous_hover_enabled and self._is_3d_view_mode(self.current_view_mode))
                self._schedule_language_switch_render()
            if cursor_overridden:
                QApplication.restoreOverrideCursor()
            self._language_switch_in_progress = False

        if switch_error is not None:
            error_log(f'[MainWindow] Language switch failed: {switch_error}')
            if rollback_error is not None:
                error_log(f'[MainWindow] Language switch rollback failed: {rollback_error}')
            self._sync_language_menu_checks()
            QMessageBox.critical(
                self,
                self._t('language_switch_title'),
                self._error_text(switch_error, 'error_unexpected'),
            )

    def _on_progress_dialog_close_requested(self) -> None:
        self._request_inference_cancel()

    def _request_inference_cancel(self) -> None:
        if self._inference_cancel_requested:
            return
        has_inference_worker = self.inference_worker is not None and self.inference_worker.isRunning()
        has_initial_cluster_worker = (
            self._cluster_refresh_initializing_result
            and self.cluster_refresh_worker is not None
            and self.cluster_refresh_worker.isRunning()
        )
        if not has_inference_worker and not has_initial_cluster_worker:
            return
        self._inference_cancel_requested = True
        if has_inference_worker and hasattr(self.inference_worker, 'request_cancel'):
            self.inference_worker.request_cancel()
        if has_initial_cluster_worker and hasattr(self.cluster_refresh_worker, 'request_cancel'):
            self.cluster_refresh_worker.request_cancel()
        if self.progress_dialog is not None:
            self.progress_dialog.setLabelText(self._t('inference_canceling'))
            self.progress_dialog.repaint()
            QApplication.processEvents()

    def _application_root_path(self) -> str:
        """Return the resolved application bundle root.

        Packaged model and resources directories are resolved beside the current
        executable, independent of the directory selected during installation.
        """
        return str(APP_PATHS.bundle_root)

    def _default_cat12_root_path(self) -> str:
        return self._default_cat12_download_root_path()

    def _default_cat12_spm12_path(self) -> str:
        return str(Path(self._default_spm12_dir()) / 'spm12.exe')

    def _load_excel_path(self, file_path: str) -> None:
        df = self.case_loader.load_excel(file_path)
        self.current_excel_path = str(file_path)
        self._clear_inference_state(reset_runtime_preferences=False)
        self._set_path_status(self.excel_label, self._t('current_excel_prefix'), file_path, detail=self._t('rows_count_detail', count=len(df)))

    def _load_case_from_native_path(self, file_path: str, *, show_case_warning: bool = True) -> None:
        case_files = resolve_case_file_set(file_path)
        native_volume = VolumeData()
        native_volume.load_from_nii(case_files.native_path)
        gm_volume = VolumeData()
        if case_files.gm_path:
            gm_volume.load_from_nii(case_files.gm_path)
        else:
            gm_volume.clear()

        self.native_volume_data = native_volume
        self.gm_volume_data = gm_volume
        self.scene_state.set_volume_data(self.native_volume_data)
        self.scene_state.set_mpr_volume_data(self.native_volume_data)
        self.current_native_path = case_files.native_path
        self.current_gm_path = case_files.gm_path
        self.current_y_path = case_files.y_path
        self._clear_inference_state()
        self._reset_left_panel_for_loaded_case()
        self._set_path_status(self.file_label, self._t('current_original_prefix'), case_files.native_path)
        if case_files.gm_path:
            self._set_path_status(self.gm_file_label, self._t('current_gm_prefix'), case_files.gm_path)
        else:
            self._set_missing_path_status(self.gm_file_label, self._t('current_gm_prefix'), f'mwp1{case_files.subject}.nii', self._t('not_found_expected', expected_name=f'mwp1{case_files.subject}.nii'))
        if case_files.y_path:
            self._set_path_status(self.y_file_label, self._t('current_deformation_prefix'), case_files.y_path)
        else:
            self._set_missing_path_status(self.y_file_label, self._t('current_deformation_prefix'), f'y_{case_files.subject}.nii', self._t('not_found_expected', expected_name=f'y_{case_files.subject}.nii'))
        self.metadata_label.setText(self._build_loaded_case_metadata_text())
        target_view_mode = self._preferred_fallback_view_mode(self.current_view_mode)
        self.current_view_mode = ''
        self.set_view_mode(target_view_mode)
        if self.mpr_viewer is not None:
            self.mpr_viewer.refresh_view()

        if not show_case_warning:
            return

        missing_names = []
        if not case_files.gm_path:
            missing_names.append(f'mwp1{case_files.subject}.nii')
        if not case_files.y_path:
            missing_names.append(f'y_{case_files.subject}.nii')
        if missing_names:
            available_features = [self._t('feature_2d_t1_view'), self._t('feature_3d_t1_view')]
            if case_files.gm_path:
                available_features.append(self._t('feature_3d_gm_view'))
            blocked_features = []
            if not case_files.gm_path:
                blocked_features.append(self._t('feature_3d_gm_view'))
            if not case_files.has_full_inference_inputs:
                blocked_features.append(self._t('menu_inference'))
            detail_lines = [
                self._t('case_warning_loaded_t1'),
                '',
                self._t('case_warning_missing_optional'),
                '\n'.join(f'- {name}' for name in missing_names),
                '',
                self._t('case_warning_available'),
                '\n'.join(f'- {name}' for name in available_features),
            ]
            if blocked_features:
                detail_lines.extend([
                    '',
                    self._t('case_warning_unavailable'),
                    '\n'.join(f'- {name}' for name in blocked_features),
                ])
            QMessageBox.warning(self, self._t('case_warning_title'), '\n'.join(detail_lines))

    def open_nii_file(self) -> None:
        """Open a subject case by resolving the original image and any optional companion files."""
        file_path, _ = QFileDialog.getOpenFileName(self, self._t('open_original_nii_title'), self._default_nii_dir(), self._t('file_filter_nii'))
        if not file_path:
            return
        try:
            self._load_case_from_native_path(file_path, show_case_warning=True)
        except Exception as exc:
            QMessageBox.critical(self, self._t('load_error_title'), self._error_text(exc, 'error_load_volume_failed'))

    def open_excel_file(self) -> None:
        """Open the Excel feature table required for model inference."""
        file_path, _ = QFileDialog.getOpenFileName(self, self._t('open_excel_file_title'), self._default_vbm_data_dir(), self._t('file_filter_excel'))
        if not file_path:
            return
        try:
            self._load_excel_path(file_path)
        except Exception as exc:
            QMessageBox.critical(self, self._t('excel_error_title'), self._error_text(exc, 'error_load_excel_failed'))

    def run_dcm_to_nii(self) -> None:
        """Convert all leaf DICOM folders under one selected directory into NIfTI volumes."""
        if self.dcm_to_nii_worker is not None and self.dcm_to_nii_worker.isRunning():
            QMessageBox.information(self, self._t('dcm_to_nii_title'), self._t('dcm_already_running'))
            return

        source_root = QFileDialog.getExistingDirectory(self, self._t('select_dicom_root_folder'), self._default_dcm_dir())
        if not source_root:
            return

        self._show_progress_dialog(self._t('dcm_to_nii_title'), self._t('dcm_scanning_selected'), modal=True)
        if self.progress_dialog is not None:
            self.progress_dialog.setValue(0)

        self.dcm_to_nii_worker = DicomToNiiWorker(self, source_root, language=self.language)
        self.dcm_to_nii_worker.progress_changed.connect(self._on_dcm_to_nii_progress_changed)
        self.dcm_to_nii_worker.interaction_requested.connect(self._on_dcm_to_nii_interaction_requested)
        self.dcm_to_nii_worker.finished_success.connect(self._on_dcm_to_nii_finished)
        self.dcm_to_nii_worker.failed.connect(self._on_dcm_to_nii_failed)
        self.dcm_to_nii_worker.finished.connect(self._on_dcm_to_nii_worker_stopped)
        self.dcm_to_nii_worker.start()

    def _on_dcm_to_nii_progress_changed(self, value: int, text: str) -> None:
        self._set_progress_dialog_state(int(value), text)

    def _on_dcm_to_nii_interaction_requested(self, level: str, title: str, message: str, holder: object) -> None:
        box = QMessageBox(self)
        level_text = str(level).lower().strip()
        if level_text == 'warning':
            box.setIcon(QMessageBox.Warning)
        else:
            box.setIcon(QMessageBox.Critical)
        box.setWindowTitle(str(title))
        box.setText(str(message))
        ok_button = box.addButton(QMessageBox.Ok)
        silent_button = box.addButton(self._t('silence_remaining_task'), QMessageBox.ActionRole)
        box.setDefaultButton(ok_button)
        box.exec_()
        if isinstance(holder, dict):
            holder['silent'] = box.clickedButton() is silent_button
            event = holder.get('event')
            if event is not None:
                event.set()

    def _on_dcm_to_nii_finished(self, summary: object) -> None:
        self._close_progress_dialog()
        if bool(getattr(summary, 'no_candidates', False)):
            return
        converted_paths = list(getattr(summary, 'converted_paths', ()) or ())
        warning_count = int(getattr(summary, 'warning_count', 0) or 0)
        error_count = int(getattr(summary, 'error_count', 0) or 0)
        output_dir = str(getattr(summary, 'output_dir', '') or '')
        lines = [
            self._t('dcm_converted_files', count=len(converted_paths)),
            self._t('dcm_warnings', count=warning_count),
            self._t('dcm_errors', count=error_count),
        ]
        if output_dir:
            lines.extend(['', self._t('output_folder', path=output_dir)])
        if converted_paths:
            preview = converted_paths[:6]
            lines.extend(['', self._t('generated_files')])
            lines.extend(preview)
            if len(converted_paths) > len(preview):
                lines.append(self._t('more_files', count=len(converted_paths) - len(preview)))
        QMessageBox.information(self, self._t('dcm_to_nii_completed_title'), '\n'.join(lines))

    def _on_dcm_to_nii_failed(self, message: str) -> None:
        self._close_progress_dialog()
        QMessageBox.critical(self, self._t('dcm_to_nii_error_title'), self._worker_failure_text(message, 'error_dicom_conversion_failed_generic'))

    def download_cat12_bundle(self) -> None:
        dialog = self.cat12_download_progress_dialog
        if dialog is not None and dialog.isVisible():
            QMessageBox.information(self, self._t('download_cat12_title'), self._t('download_cat12_already_open'))
            return
        if self.cat12_download_worker is not None and self.cat12_download_worker.isRunning():
            QMessageBox.information(self, self._t('download_cat12_title'), self._t('download_cat12_task_running'))
            return

        cat12_root = self._default_cat12_root_path()
        if Cat12DownloadService.has_any_existing_content(cat12_root):
            QMessageBox.critical(
                self,
                self._t('download_cat12_title'),
                '\n'.join([
                    self._t('download_cat12_root_not_empty'),
                    cat12_root,
                    '',
                    self._t('download_cat12_clear_root'),
                ]),
            )
            return

        self._show_cat12_download_progress_dialog()
        self.cat12_download_worker = Cat12DownloadWorker(self, cat12_root, language=self.language)
        self.cat12_download_worker.progress_changed.connect(self._on_cat12_download_progress_changed)
        self.cat12_download_worker.finished_success.connect(self._on_cat12_download_finished)
        self.cat12_download_worker.failed.connect(self._on_cat12_download_failed)
        self.cat12_download_worker.canceled.connect(self._on_cat12_download_canceled)
        self.cat12_download_worker.browser_help_requested.connect(self._on_cat12_download_browser_help_requested)
        self.cat12_download_worker.finished.connect(self._on_cat12_download_worker_stopped)
        self.cat12_download_worker.start()

    def _show_cat12_download_progress_dialog(self) -> None:
        dialog = self.cat12_download_progress_dialog
        if dialog is None:
            dialog = Cat12DownloadProgressDialog(self, language=self.language)
            dialog.cancel_requested.connect(self._request_cancel_cat12_download)
            dialog.browser_help_requested.connect(self._request_cat12_browser_help)
            self.cat12_download_progress_dialog = dialog
        dialog.reset_dialog()
        self._cat12_download_cancel_requested = False
        self._cat12_browser_help_requested = False
        self._manual_cat12_setup_warning_shown = False
        dialog.show()
        dialog.raise_()

    def _set_cat12_download_dialog_state(self, value: int, text: str) -> None:
        dialog = self.cat12_download_progress_dialog
        if dialog is None:
            return
        dialog.set_progress(max(0, min(100, int(value))), str(text))

    def _close_cat12_download_progress_dialog(self) -> None:
        dialog = self.cat12_download_progress_dialog
        self._cat12_download_cancel_requested = False
        self._cat12_browser_help_requested = False
        if dialog is not None:
            dialog.set_allow_programmatic_close(True)
            dialog.close()
            dialog.deleteLater()
            self.cat12_download_progress_dialog = None
        self._cat12_download_cancel_requested = False
        self._cat12_browser_help_requested = False

    def _request_cancel_cat12_download(self) -> None:
        if self._cat12_download_cancel_requested:
            return
        self._cat12_download_cancel_requested = True
        worker = self.cat12_download_worker
        if worker is not None:
            worker.request_cancel()
        dialog = self.cat12_download_progress_dialog
        if dialog is not None:
            dialog.set_progress(dialog.progress_bar.value(), self._t('download_cat12_canceling'))
            dialog.set_cancel_enabled(False)
            dialog.set_browser_help_enabled(False)

    def _request_cat12_browser_help(self) -> None:
        if self._cat12_browser_help_requested:
            return
        self._cat12_browser_help_requested = True
        worker = self.cat12_download_worker
        if worker is not None:
            worker.request_browser_help()
        dialog = self.cat12_download_progress_dialog
        if dialog is not None:
            dialog.set_progress(dialog.progress_bar.value(), self._t('download_cat12_stopping_manual'))
            dialog.set_cancel_enabled(False)
            dialog.set_browser_help_enabled(False)
        cat12_root = worker.cat12_root if worker is not None else self._default_cat12_root_path()
        message = Cat12DownloadService.manual_setup_instructions(cat12_root, language=self.language)
        self._close_cat12_download_progress_dialog()
        self._show_manual_cat12_setup_warning(message)

    def _show_manual_cat12_setup_warning(self, message: str) -> None:
        if self._manual_cat12_setup_warning_shown:
            return
        self._manual_cat12_setup_warning_shown = True
        dialog = ManualCat12SetupDialog(self, message=str(message), language=self.language)
        dialog.exec_()

    def _on_cat12_download_progress_changed(self, value: int, text: str) -> None:
        self._set_cat12_download_dialog_state(int(value), text)

    def _on_cat12_download_finished(self, result: object) -> None:
        self._close_cat12_download_progress_dialog()
        if not isinstance(result, Cat12DownloadResult):
            QMessageBox.critical(self, self._t('download_cat12_error_title'), self._t('download_cat12_invalid_result'))
            return
        self.current_cat12_spm_path = self._default_cat12_spm12_path()
        lines = [
            self._t('download_cat12_success'),
            '',
            self._t('download_cat12_root_label', path=result.cat12_root),
            self._t('download_cat12_downloads_label', path=result.downloads_dir),
            self._t('download_cat12_zip_removed', value=self._t('yes') if result.zip_archive_deleted else self._t('no')),
            '',
            self._t('download_cat12_run_installer'),
            result.matlab_runtime_installer_path,
            '',
            self._t('download_cat12_installer_destination'),
            os.path.join(result.cat12_root, 'CAT12.8_r1931_R2017b_MCR_Win'),
            '',
            self._t('download_cat12_v93_hint'),
            '',
            self._t('download_cat12_open_installer_folder'),
        ]
        QMessageBox.information(self, self._t('download_cat12_completed_title'), '\n'.join(lines))
        try:
            Cat12DownloadService._open_directory(Path(result.matlab_runtime_installer_path).parent)
        except Exception:
            pass

    def _on_cat12_download_browser_help_requested(self, message: str) -> None:
        self._close_cat12_download_progress_dialog()
        self._show_manual_cat12_setup_warning(str(message))

    def _on_cat12_download_failed(self, message: str) -> None:
        self._close_cat12_download_progress_dialog()
        QMessageBox.critical(self, self._t('download_cat12_error_title'), self._worker_failure_text(message, 'error_cat12_download_failed_generic'))

    def _on_cat12_download_canceled(self, message: str) -> None:
        self._close_cat12_download_progress_dialog()
        QMessageBox.information(self, self._t('download_cat12_canceled_title'), str(message))

    def run_cat12_xml_to_xlsx(self) -> None:
        """Convert selected CAT12 XML outputs and one covariate workbook into a VBM workbook."""
        dialog = Cat12XmlToXlsxDialog(
            self,
            browse_dir=self._default_cat12_xml_to_xlsx_dir(),
            language=self.language,
        )
        if dialog.exec_() != dialog.Accepted:
            return

        selected = dialog.get_selected_paths()
        report_xml_path = str(selected.get('report_xml_path') or '').strip()
        roi_xml_path = str(selected.get('roi_xml_path') or '').strip()
        covariate_path = str(selected.get('covariate_path') or '').strip()
        if not report_xml_path:
            QMessageBox.critical(self, self._t('cat12_xml_to_xlsx_error_title'), self._t('cat12_xml_to_xlsx_required_report'))
            return
        if not roi_xml_path:
            QMessageBox.critical(self, self._t('cat12_xml_to_xlsx_error_title'), self._t('cat12_xml_to_xlsx_required_roi'))
            return
        if not covariate_path:
            QMessageBox.critical(self, self._t('cat12_xml_to_xlsx_error_title'), self._t('cat12_xml_to_xlsx_required_covariate'))
            return

        try:
            from services.cat12_xml_to_xlsx_service import convert_cat12_xml_to_xlsx

            result = convert_cat12_xml_to_xlsx(report_xml_path, roi_xml_path, covariate_path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                self._t('cat12_xml_to_xlsx_error_title'),
                self._error_text(exc, 'error_cat12_xml_to_xlsx_failed_generic'),
            )
            return

        result_lines = [
            self._t('cat12_xml_to_xlsx_completed'),
            '',
            self._t('label_subject_value', value=result.subject),
            self._t('cat12_xml_to_xlsx_output', path=result.output_path),
        ]
        if not bool(getattr(result, 'covariate_matched', False)):
            result_lines.extend(['', self._t('cat12_xml_to_xlsx_covariate_not_matched')])
        QMessageBox.information(
            self,
            self._t('cat12_xml_to_xlsx_completed_title'),
            '\n'.join(result_lines),
        )

    def _show_cat12_segment_dialog(self):
        default_native_path = str(self.current_cat12_native_path or '')
        default_spm_path = str(self.current_cat12_spm_path or self._default_cat12_spm12_path())
        default_covariate_path = str(self.current_cat12_covariate_path or '')
        dialog = Cat12SegmentDialog(
            self,
            default_native_path=default_native_path,
            default_spm_path=default_spm_path,
            default_covariate_path=default_covariate_path,
            native_browse_dir=self._default_cat12_segment_t1_dir(),
            spm_browse_dir=self._default_spm12_dir(),
            covariate_browse_dir=self._default_cat12_covariate_excel_dir(),
            language=self.language,
        )
        if dialog.exec_() != dialog.Accepted:
            return None
        return dialog.get_selected_paths()

    def _validate_cat12_segment_inputs(self, native_path: str, spm_path: str, covariate_path: str) -> str:
        native_path = str(native_path).strip()
        spm_path = str(spm_path).strip()
        covariate_path = str(covariate_path).strip()
        if not native_path:
            raise LocalizedError('cat12_segment_required_t1')
        if not spm_path:
            raise LocalizedError('cat12_segment_required_spm')
        if not covariate_path:
            raise LocalizedError('cat12_segment_required_covariate')
        subject = extract_subject_from_path(native_path)
        covariate_df = load_excel_dataframe(covariate_path)
        match_unique_subject_row(covariate_df, subject)
        return subject

    def run_cat12_segment(self) -> None:
        """Collect CAT12 inputs, validate covariates, and launch background segmentation."""
        setup = self._show_cat12_segment_dialog()
        if setup is None:
            return

        native_path = str(setup.get('native_path') or '').strip()
        spm_path = str(setup.get('spm_path') or '').strip()
        covariate_path = str(setup.get('covariate_path') or '').strip()
        try:
            subject = self._validate_cat12_segment_inputs(native_path, spm_path, covariate_path)
        except Exception as exc:
            QMessageBox.critical(self, self._t('cat12_segment_error_title'), self._error_text(exc, 'error_cat12_processing_failed_generic'))
            return

        self.current_cat12_native_path = os.path.normpath(native_path)
        self.current_cat12_spm_path = os.path.normpath(spm_path)
        self.current_cat12_covariate_path = os.path.normpath(covariate_path)

        worker = Cat12SegmentWorker(
            self,
            self.current_cat12_native_path,
            self.current_cat12_spm_path,
            self.current_cat12_covariate_path,
            language=self.language,
        )
        self.cat12_workers[worker.task_id] = worker
        self.cat12_task_records[worker.task_id] = {
            'task_id': worker.task_id,
            'subject': subject,
            'pid': None,
            'status': 'preparing',
            'native_path': native_path,
        }
        worker.task_started.connect(self._on_cat12_task_started)
        worker.progress_changed.connect(self._on_cat12_segment_progress_changed)
        worker.finished_success.connect(self._on_cat12_segment_finished)
        worker.failed.connect(self._on_cat12_segment_failed)
        worker.finished.connect(self._on_cat12_segment_worker_stopped)
        worker.start()
        self._refresh_current_segment_tasks_dialog()

    def _on_cat12_task_started(self, task_id: str, subject: str, pid: int, native_path: str) -> None:
        record = self.cat12_task_records.get(str(task_id), {})
        record.update({
            'task_id': str(task_id),
            'subject': str(subject),
            'pid': int(pid),
            'status': 'running',
            'native_path': str(native_path),
        })
        self.cat12_task_records[str(task_id)] = record
        self._refresh_current_segment_tasks_dialog()
        QMessageBox.information(
            self,
            self._t('action_cat12_segment'),
            '\n'.join([
                self._t('cat12_segment_started'),
                '',
                self._t('label_subject_value', value=subject),
                self._t('label_pid_value', value=pid),
            ]),
        )

    def _on_cat12_segment_progress_changed(self, value: int, text: str) -> None:
        _ = value
        self.statusBar().showMessage(str(text), 5000)

    def _on_cat12_segment_finished(self, task_id: str, result: object) -> None:
        if not isinstance(result, Cat12RunResult):
            raise LocalizedError('error_cat12_result_missing')
        self.cat12_task_records.pop(str(task_id), None)
        self._refresh_current_segment_tasks_dialog()
        if self.current_native_path and os.path.normcase(os.path.abspath(self.current_native_path)) == os.path.normcase(os.path.abspath(result.native_path)):
            self._load_case_from_native_path(self.current_native_path, show_case_warning=False)
            self._load_excel_path(result.xlsx_output_path)
        QMessageBox.information(
            self,
            self._t('cat12_segment_completed_title'),
            '\n'.join([
                self._t('cat12_segment_finished'),
                '',
                self._t('label_gm_image', path=result.gm_output_path),
                self._t('label_deformation_field', path=result.y_output_path),
                self._t('label_excel_file', path=result.xlsx_output_path),
                self._t('label_artifacts_folder', path=result.archive_dir),
                self._t('label_log_file', path=result.log_path),
            ]),
        )

    def _on_cat12_segment_failed(self, task_id: str, message: str, payload: object) -> None:
        self.cat12_task_records.pop(str(task_id), None)
        self._refresh_current_segment_tasks_dialog()
        details = []
        if isinstance(payload, dict):
            archive_dir = str(payload.get('archive_dir') or '').strip()
            log_path = str(payload.get('log_path') or '').strip()
            if archive_dir:
                details.append(self._t('label_artifacts_folder', path=archive_dir))
            if log_path:
                details.append(self._t('label_log_file', path=log_path))
        detail_text = '\n'.join(details)
        if detail_text:
            detail_text = f'\n\n{detail_text}'
        QMessageBox.critical(
            self,
            self._t('cat12_segment_error_title'),
            f"{self._worker_failure_text(message, 'error_cat12_processing_failed_generic')}{detail_text}\n\n{self._t('cat12_mcr_hint')}",
        )

    def open_current_segment_tasks_dialog(self) -> None:
        if self.current_segment_tasks_dialog is None:
            self.current_segment_tasks_dialog = CurrentSegmentTasksDialog(
                self,
                task_provider=self._current_segment_task_rows,
                terminate_callback=self._terminate_cat12_segment_task,
                language=self.language,
            )
            self.current_segment_tasks_dialog.finished.connect(self._on_current_segment_tasks_dialog_closed)
        self.current_segment_tasks_dialog.refresh_tasks()
        self.current_segment_tasks_dialog.show()
        self.current_segment_tasks_dialog.raise_()
        self.current_segment_tasks_dialog.activateWindow()

    def _current_segment_task_rows(self) -> list[dict]:
        tasks = []
        for task_id, record in self.cat12_task_records.items():
            row = dict(record)
            row['task_id'] = str(task_id)
            tasks.append(row)
        tasks.sort(key=lambda item: (str(item.get('subject') or '').lower(), int(item.get('pid') or 0)))
        return tasks

    def _terminate_cat12_segment_task(self, task_id: str) -> None:
        worker = self.cat12_workers.get(str(task_id))
        if worker is None:
            return
        record = self.cat12_task_records.get(str(task_id))
        if record is not None:
            record['status'] = 'Stopping'
        worker.request_stop()
        self._refresh_current_segment_tasks_dialog()

    def _refresh_current_segment_tasks_dialog(self) -> None:
        dialog = self.current_segment_tasks_dialog
        if dialog is not None:
            dialog.refresh_tasks()

    def _on_current_segment_tasks_dialog_closed(self) -> None:
        if self.current_segment_tasks_dialog is not None:
            self.current_segment_tasks_dialog.deleteLater()
            self.current_segment_tasks_dialog = None

    def run_inference(self) -> None:
        """Validate inputs, collect runtime options, and launch the inference worker."""
        try:
            if not self.current_native_path:
                raise LocalizedError('require_original_nii')
            if not self.current_gm_path:
                subject = os.path.splitext(os.path.basename(self.current_native_path))[0]
                raise LocalizedError('require_gm_file', file_name=f'mwp1{subject}.nii')
            if not self.current_y_path:
                subject = os.path.splitext(os.path.basename(self.current_native_path))[0]
                raise LocalizedError('require_deformation_file', file_name=f'y_{subject}.nii')
            if self.case_loader.excel_df is None:
                raise LocalizedError('require_excel')
        except Exception as exc:
            QMessageBox.critical(self, self._t('inference_error_title'), self._error_text(exc, 'error_inference_failed_generic'))
            return

        try:
            duplicate_columns = find_duplicate_excel_columns(self.current_excel_path) if self.current_excel_path else []
        except Exception as exc:
            QMessageBox.critical(self, self._t('inference_error_title'), self._error_text(exc, 'error_inference_failed_generic'))
            return
        if duplicate_columns:
            QMessageBox.critical(
                self,
                self._t('inference_error_title'),
                self._t('excel_duplicate_columns_error', columns=', '.join(duplicate_columns)),
            )
            return

        options = self._show_inference_options_dialog()
        if options is None:
            return
        try:
            should_continue, feature_overrides = self._prompt_inference_feature_overrides(
                model_path=str(options['model_path']),
                model_key=str(options['model_key']),
            )
        except Exception as exc:
            QMessageBox.critical(self, self._t('inference_error_title'), self._error_text(exc, 'error_inference_failed_generic'))
            return
        if not should_continue:
            return
        options['feature_overrides'] = dict(feature_overrides)
        self._start_inference_worker(**options)

    def _prompt_inference_feature_overrides(self, *, model_path: str, model_key: str):
        if self.case_loader.excel_df is None:
            return True, {}
        subject = extract_subject_from_path(self.current_native_path)
        subject_row = match_unique_subject_row(self.case_loader.excel_df, subject)
        feature_columns = RuntimeBundleLoader.read_feature_columns(model_path, model_key)
        missing_columns = find_missing_feature_columns(subject_row, feature_columns)
        if not missing_columns:
            return True, {}
        dialog = MissingFeatureInputDialog(self, subject=subject, missing_columns=missing_columns, language=self.language)
        if dialog.exec_() != dialog.Accepted:
            return False, {}
        return True, dialog.get_feature_values()

    def _show_inference_options_dialog(self):
        model_path = self._default_model_path()
        available_keys = RuntimeBundleLoader.available_model_keys_from_path(model_path)
        runtime_device = get_device()
        if runtime_device.type == 'cpu':
            default_precision_label = 'Low'
        elif runtime_device.type == 'cuda':
            default_precision_label = 'High'
        else:
            default_precision_label = 'Medium'
        default_model_key = self.bundle_loader.model_key if self.bundle_loader.model_key in available_keys else ''
        dialog = InferenceOptionsDialog(
            self,
            default_model_path=model_path,
            default_model_key=default_model_key,
            available_model_keys=available_keys,
            default_precision_label=default_precision_label,
            default_classification_target=self.current_classification_target,
            model_browse_start_dir=self._default_model_path(),
            language=self.language,
        )
        if dialog.exec_() != dialog.Accepted:
            return None
        options = dialog.get_selected_options()
        model_path = str(options['model_path']).strip()
        model_key = str(options['model_key']).strip()
        if not model_path:
            QMessageBox.critical(self, self._t('inference_error_title'), self._t('model_path_required'))
            return None
        if not model_key:
            QMessageBox.critical(self, self._t('inference_error_title'), self._t('model_key_required'))
            return None
        if not os.path.isabs(model_path):
            model_path = os.path.normpath(os.path.join(self._application_root_path(), model_path))
        try:
            resolved_model_path = RuntimeBundleLoader.resolve_model_path(model_path)
        except Exception as exc:
            QMessageBox.critical(self, self._t('inference_error_title'), self._error_text(exc, 'error_model_bundle_failed'))
            return None
        options['model_path'] = resolved_model_path
        options['cluster_similarity_root'] = RuntimeBundleLoader.suggest_cluster_similarity_root(resolved_model_path)
        options['model_key'] = model_key
        return options

    def _start_inference_worker(
        self,
        *,
        model_path: str,
        model_key: str,
        cluster_similarity_root: str,
        classification_target: str,
        analysis_precision_label: str,
        ig_repeats: int,
        ig_n_steps: int,
        feature_overrides: dict[str, float] | None = None,
    ) -> None:
        if self.inference_worker is not None and self.inference_worker.isRunning():
            QMessageBox.information(self, self._t('inference_running_title'), self._t('inference_running_message'))
            return
        try:
            self.bundle_loader.configure(model_path=model_path, model_key=model_key)
            self.model_path = model_path
            self.cluster_similarity_root = os.path.abspath(cluster_similarity_root)
            self.cluster_similarity_service = ClusterSimilarityService(self.cluster_similarity_root)
        except Exception as exc:
            QMessageBox.critical(self, self._t('inference_error_title'), self._error_text(exc, 'error_model_bundle_failed'))
            return

        self._inference_cancel_requested = False
        self._prepare_for_new_inference_run()
        self.current_classification_target = normalize_classification_target(classification_target)
        self._set_controls_enabled(False)
        self._show_progress_dialog(self._t('inference_progress_title'), self._t('inference_preparing'), modal=True, close_cancels=True)
        if self.progress_dialog is not None:
            self.progress_dialog.setValue(0)

        debug_log('[MainWindow] Creating InferenceWorker.')
        self.inference_worker = InferenceWorker(
            self,
            self.current_native_path,
            model_path=model_path,
            model_key=model_key,
            analysis_precision_label=analysis_precision_label,
            ig_repeats=ig_repeats,
            ig_n_steps=ig_n_steps,
            classification_target=self.current_classification_target,
            feature_overrides=dict(feature_overrides or {}),
        )
        self.inference_worker.progress_changed.connect(self._on_inference_progress_changed)
        self.inference_worker.finished_success.connect(self._on_inference_finished)
        self.inference_worker.failed.connect(self._on_inference_failed)
        if hasattr(self.inference_worker, 'canceled'):
            self.inference_worker.canceled.connect(self._on_inference_canceled)
        self.inference_worker.finished.connect(self._on_inference_worker_stopped)
        debug_log('[MainWindow] Starting InferenceWorker thread.')
        self.inference_worker.start()

    def _show_progress_dialog(self, title: str, label_text: str, *, modal: bool, close_cancels: bool = False) -> None:
        if self.progress_dialog is None:
            self.progress_dialog = ControlledProgressDialog(label_text, None, 0, 100, self)
            self.progress_dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
            self.progress_dialog.setMinimumDuration(0)
            self.progress_dialog.setAutoClose(False)
            self.progress_dialog.setAutoReset(False)
            self.progress_dialog.setCancelButton(None)
            self.progress_dialog.close_requested.connect(self._on_progress_dialog_close_requested)
        self.progress_dialog.set_allow_programmatic_close(False)
        self.progress_dialog.set_close_requests_cancel(bool(close_cancels))
        self.progress_dialog.setWindowTitle(title)
        self.progress_dialog.setLabelText(label_text)
        self.progress_dialog.setWindowModality(Qt.WindowModal if modal else Qt.NonModal)
        self.progress_dialog.show()

    def _close_progress_dialog(self) -> None:
        if self.progress_dialog is not None:
            if hasattr(self.progress_dialog, 'set_allow_programmatic_close'):
                self.progress_dialog.set_allow_programmatic_close(True)
            self.progress_dialog.close()
            self.progress_dialog = None

    def _apply_cluster_refresh_results(self, combo_key: str, cluster_records: list[dict]) -> None:
        self._cluster_similarity_combo_cache[str(combo_key)] = self._clone_cluster_records(cluster_records)
        if self._refresh_cluster_similarity_annotations() and not self._cluster_refresh_initializing_result:
            self._refresh_constellation_visuals()
            self._refresh_result_panel()

    def _start_cluster_refresh_worker(self, *, initial_run: bool) -> None:
        if self.current_inference_result is None or self.current_explanation_result is None:
            return
        if self.cluster_refresh_worker is not None and self.cluster_refresh_worker.isRunning():
            self._cluster_refresh_pending = True
            return

        granularity, distance_limit, combo_key = self._current_combo_settings()
        if initial_run:
            if self.progress_dialog is not None:
                self.progress_dialog.setLabelText(self._t('progress_default_cluster_combo', combo_key=combo_key))
                self.progress_dialog.setValue(90)
        else:
            self._show_progress_dialog(self._t('cluster_refresh_title'), self._t('progress_current_cluster_combo', combo_key=combo_key), modal=False)
            if self.progress_dialog is not None:
                self.progress_dialog.setValue(0)

        self.cluster_refresh_worker = ClusterRefreshWorker(
            self,
            cluster_similarity_root=self.cluster_similarity_root,
            classification_target=str(getattr(self.current_inference_result, 'classification_target', self.current_classification_target)),
            model_key=str(self.current_inference_result.model_key),
            combo_key=str(combo_key),
            subject=str(self.current_inference_result.subject),
            explain_graph_payload=dict(self.current_inference_result.explain_graph_payload),
            roi_label_map=dict(self.current_inference_result.bundle.roi_label_map),
            gat_nodes=[dict(item) for item in (getattr(self.current_explanation_result, 'display_gat_nodes', []) or self.current_explanation_result.gat_nodes)],
            granularity_value=int(granularity),
            distance_limit=float(distance_limit),
            similarity_min_cluster_nodes=int(self.similarity_min_cluster_nodes),
        )
        self.cluster_refresh_worker.progress_changed.connect(self._on_cluster_refresh_progress_changed)
        self.cluster_refresh_worker.finished_success.connect(self._on_cluster_refresh_finished)
        self.cluster_refresh_worker.failed.connect(self._on_cluster_refresh_failed)
        if hasattr(self.cluster_refresh_worker, 'canceled'):
            self.cluster_refresh_worker.canceled.connect(self._on_cluster_refresh_canceled)
        self.cluster_refresh_worker.finished.connect(self._on_cluster_refresh_worker_stopped)
        self.cluster_refresh_worker.start()

    def _on_cluster_refresh_progress_changed(self, value: int, text: str) -> None:
        dialog = self.progress_dialog
        if dialog is None:
            return
        if self._cluster_refresh_initializing_result:
            scaled_value = 90 + int(round(max(0, min(100, int(value))) * 0.06))
        else:
            scaled_value = max(0, min(100, int(value)))
        self._set_progress_dialog_state(int(scaled_value), text)

    def _on_cluster_refresh_finished(self, combo_key: str, cluster_records: object) -> None:
        debug_log(f'[MainWindow] Cluster refresh finished. combo_key={combo_key}')
        records = [dict(item) for item in cluster_records] if isinstance(cluster_records, list) else []
        self._apply_cluster_refresh_results(str(combo_key), records)
        if self._cluster_refresh_initializing_result:
            debug_log('[MainWindow] Starting incremental overlay cache preload.')
            self._start_overlay_render_cache_preload()
            return
        self._finish_cluster_refresh_transaction()

    def _finish_cluster_refresh_transaction(self) -> None:
        """Apply the completed result and close the shared progress transaction."""
        if self._cluster_refresh_initializing_result:
            debug_log('[MainWindow] Applying initial inference result after incremental cache preload.')
            self.has_inference_result = True
            self._reset_left_panel_for_inference_result()
            self.roi_overlay.set_enabled(bool(self.roi_checkbox.isChecked()))
            self.constellation_overlay.set_enabled(bool(self.constellation_checkbox.isChecked()))
            self._refresh_overlays()
            self._refresh_result_panel()
            self._set_result_mode(self.RESULT_MODE_USER)
        self._cluster_refresh_initializing_result = False
        self._inference_cancel_requested = False
        self._set_progress_dialog_state(100, self._t('inference_completed'), process_events=False)
        self._close_progress_dialog()

    def _on_cluster_refresh_canceled(self, message: str) -> None:
        initializing_result = self._cluster_refresh_initializing_result
        self._cluster_refresh_initializing_result = False
        self._close_progress_dialog()
        if initializing_result:
            self._clear_inference_state(reset_runtime_preferences=False)
            self._reset_left_panel_for_loaded_case()
            self.result_summary_label.setText(self._t('inference_canceled_status'))
            self.result_text.setHtml(self._t('inference_canceled_html'))
        self._inference_cancel_requested = False

    def _on_cluster_refresh_failed(self, message: str) -> None:
        initializing_result = self._cluster_refresh_initializing_result
        self._cluster_refresh_initializing_result = False
        self._close_progress_dialog()
        if initializing_result:
            self._clear_inference_state(reset_runtime_preferences=False)
            self._reset_left_panel_for_loaded_case()
            QMessageBox.critical(self, self._t('inference_error_title'), self._worker_failure_text(message, 'error_inference_failed_generic'))
            return
        QMessageBox.warning(self, self._t('cluster_refresh_error_title'), self._worker_failure_text(message, 'error_cluster_refresh_failed_generic'))

    def _on_cluster_refresh_worker_stopped(self) -> None:
        if self.cluster_refresh_worker is not None:
            self.cluster_refresh_worker.deleteLater()
            self.cluster_refresh_worker = None
        if self._cluster_refresh_pending:
            self._cluster_refresh_pending = False
            self._cluster_refresh_timer.start(0)
            return
        if self.inference_worker is None and not self._combo_precompute_active and not self._overlay_preload_active:
            self._set_controls_enabled(True)

    def _on_dcm_to_nii_worker_stopped(self) -> None:
        if self.dcm_to_nii_worker is not None:
            self.dcm_to_nii_worker.deleteLater()
            self.dcm_to_nii_worker = None

    def _on_cat12_download_worker_stopped(self) -> None:
        if self.cat12_download_worker is not None:
            self.cat12_download_worker.deleteLater()
            self.cat12_download_worker = None

    def _on_cat12_segment_worker_stopped(self) -> None:
        worker = self.sender()
        task_id = None
        if isinstance(worker, Cat12SegmentWorker):
            task_id = str(worker.task_id)
        if task_id:
            self.cat12_workers.pop(task_id, None)
        if isinstance(worker, Cat12SegmentWorker):
            worker.deleteLater()
        self._refresh_current_segment_tasks_dialog()
        if self.inference_worker is None and self.cluster_refresh_worker is None and not self._combo_precompute_active:
            self._set_controls_enabled(True)

    def _set_controls_enabled(self, enabled: bool) -> None:
        controls = [
            self.color_combo,
            self.opacity_control,
            self.contrast_control,
            self.clip_x_control,
            self.clip_y_control,
            self.clip_z_control,
            self.axial_button,
            self.coronal_button,
            self.sagittal_button,
            self.reset_all_button,
            self.roi_checkbox,
            self.constellation_checkbox,
            self.cluster_distance_control,
            self.min_cluster_control,
            self.granularity_control,
            self.roi_brightness_control,
            self.constellation_brightness_control,
        ]
        for widget in controls:
            if widget is not None:
                widget.setEnabled(enabled)
        for action in self.menuBar().actions():
            action.setEnabled(enabled)

    def _on_inference_progress_changed(self, value: int, text: str) -> None:
        self._set_progress_dialog_state(int(value), text)

    def _on_inference_finished(self) -> None:
        debug_log('[MainWindow] _on_inference_finished entered.')
        if self._inference_cancel_requested:
            return
        worker = self.inference_worker
        if worker is None:
            raise LocalizedError('error_inference_worker_missing')
        loaded_case = getattr(worker, 'result_loaded_case', None)
        inference_result = getattr(worker, 'result_inference_result', None)
        explanation_result = getattr(worker, 'result_explanation_result', None)
        if loaded_case is None or inference_result is None or explanation_result is None:
            raise LocalizedError('error_inference_result_missing')

        debug_log('[MainWindow] Consuming worker result payloads.')
        self.current_inference_result = inference_result
        self.current_explanation_result = explanation_result
        self._active_overlay_space = ''
        self._configure_overlays_for_view_mode(self.current_view_mode)
        self._cluster_refresh_initializing_result = True
        self._cluster_refresh_pending = False
        debug_log('[MainWindow] Starting initial cluster refresh worker.')
        self._start_cluster_refresh_worker(initial_run=True)

    def _refresh_cluster_similarity_annotations(self) -> bool:
        if self.current_inference_result is None:
            return False

        cached_annotations = self._cached_cluster_annotations_for_current_settings()
        if cached_annotations is None:
            return False
        self.constellation_overlay.update_cluster_annotations(cached_annotations)
        return True

    def _set_progress_dialog_state(self, value: int, text: str, *, process_events: bool = True) -> None:
        """Update the shared progress dialog while keeping Qt responsive."""
        dialog = self.progress_dialog
        if dialog is None:
            return
        dialog.setLabelText(str(text))
        dialog.setValue(max(0, min(100, int(value))))
        dialog.repaint()
        if process_events:
            QApplication.processEvents()

    def _overlay_preload_slice_requests(self) -> list[tuple[str, tuple[int, int, int]]]:
        """Return representative 2D slice requests used for overlay warm-up."""
        shape = tuple(int(v) for v in getattr(self.scene_state, 'shape', (0, 0, 0)))
        cursor = tuple(int(v) for v in getattr(self.scene_state, 'cursor_ijk', (0, 0, 0)))
        if len(shape) != 3 or any(dim <= 0 for dim in shape):
            center = (0, 0, 0)
        else:
            center = tuple(max(0, min(shape[idx] - 1, cursor[idx])) for idx in range(3))
        return [
            ('axial', center),
            ('coronal', center),
            ('sagittal', center),
        ]

    def _overlay_render_cache_preload_steps(self, slice_requests, clip_bounds):
        """Yield bounded cache-build units so Qt can process input between operations."""
        yield 97, self._t('preload_roi_cache')
        for _step in self.roi_overlay.iter_warm_up_render_cache(slice_requests):
            yield 97, self._t('preload_roi_cache')

        yield 98, self._t('preload_constellation_cache')
        for _step in self.constellation_overlay.iter_warm_up_render_cache(slice_requests):
            yield 98, self._t('preload_constellation_cache')

        yield 99, self._t('preload_non_top_cache')
        for _step in self.surface_proxy_overlay.iter_warm_up_proxy_cache(clip_bounds):
            yield 99, self._t('preload_non_top_cache')

    def _start_overlay_render_cache_preload(self) -> None:
        """Start incremental cache preparation without blocking the Qt event loop."""
        if self._overlay_preload_active:
            return
        slice_requests = self._overlay_preload_slice_requests()
        clip_bounds = self.viewer.get_current_clip_bounds() if self.viewer is not None else None
        roi_enabled = bool(self.roi_overlay.enabled)
        constellation_enabled = bool(self.constellation_overlay.enabled)
        self._overlay_preload_restore_state = (roi_enabled, constellation_enabled)
        self.roi_overlay.set_enabled(True)
        self.constellation_overlay.set_enabled(True)
        self._overlay_preload_iterator = iter(self._overlay_render_cache_preload_steps(slice_requests, clip_bounds))
        self._overlay_preload_active = True
        QTimer.singleShot(0, self._run_overlay_render_cache_preload_step)

    def _run_overlay_render_cache_preload_step(self) -> None:
        """Execute one cache unit and immediately return control to Qt."""
        iterator = self._overlay_preload_iterator
        if not self._overlay_preload_active or iterator is None:
            return
        try:
            progress_value, progress_text = next(iterator)
        except StopIteration:
            self._finish_overlay_render_cache_preload()
            return
        except Exception as exc:
            warn_log(f'[MainWindow] Overlay cache preload continued after error: {exc}')
            self._finish_overlay_render_cache_preload()
            return
        self._set_progress_dialog_state(int(progress_value), str(progress_text), process_events=False)
        QTimer.singleShot(1, self._run_overlay_render_cache_preload_step)

    def _finish_overlay_render_cache_preload(self) -> None:
        """Restore overlay state and complete the inference transaction."""
        iterator = self._overlay_preload_iterator
        self._overlay_preload_iterator = None
        self._overlay_preload_active = False
        if iterator is not None and hasattr(iterator, 'close'):
            try:
                iterator.close()
            except Exception:
                pass
        restore_state = self._overlay_preload_restore_state
        self._overlay_preload_restore_state = None
        if isinstance(restore_state, tuple) and len(restore_state) == 2:
            self.roi_overlay.set_enabled(bool(restore_state[0]))
            self.constellation_overlay.set_enabled(bool(restore_state[1]))
        self._finish_cluster_refresh_transaction()
        if self.inference_worker is None and self.cluster_refresh_worker is None and not self._combo_precompute_active:
            self._set_controls_enabled(True)

    def _preload_overlay_render_caches(self) -> None:
        """Synchronous compatibility wrapper used outside the initial inference transaction."""
        slice_requests = self._overlay_preload_slice_requests()
        roi_enabled = bool(self.roi_overlay.enabled)
        constellation_enabled = bool(self.constellation_overlay.enabled)
        self.roi_overlay.set_enabled(True)
        self.constellation_overlay.set_enabled(True)
        try:
            clip_bounds = self.viewer.get_current_clip_bounds() if self.viewer is not None else None
            for progress_value, progress_text in self._overlay_render_cache_preload_steps(slice_requests, clip_bounds):
                self._set_progress_dialog_state(progress_value, progress_text, process_events=True)
        finally:
            self.roi_overlay.set_enabled(roi_enabled)
            self.constellation_overlay.set_enabled(constellation_enabled)

    def _schedule_cluster_refresh_pipeline(self, delay_ms: int | None = None) -> None:
        if not self.has_inference_result:
            return
        interval_ms = self.CLUSTER_REFRESH_DEBOUNCE_MS if delay_ms is None else max(0, int(delay_ms))
        if interval_ms <= 0:
            self._run_cluster_refresh_pipeline()
            return
        self._cluster_refresh_timer.start(interval_ms)

    def _run_cluster_refresh_pipeline(self) -> None:
        if not self.has_inference_result:
            return
        if self._refresh_cluster_similarity_annotations():
            self._refresh_constellation_visuals()
            self._refresh_result_panel()
            return
        if self.cluster_refresh_worker is not None and self.cluster_refresh_worker.isRunning():
            self._cluster_refresh_pending = True
            return
        self._start_cluster_refresh_worker(initial_run=False)

    def _on_inference_failed(self, message: str) -> None:
        error_log(f'[MainWindow] Inference failed: {message}')
        self._inference_cancel_requested = False
        self._close_progress_dialog()
        QMessageBox.critical(self, self._t('inference_error_title'), self._worker_failure_text(message, 'error_inference_failed_generic'))

    def _on_inference_canceled(self, message: str) -> None:
        debug_log(f'[MainWindow] Inference canceled: {message}')
        self._close_progress_dialog()
        self._cluster_refresh_timer.stop()
        self._cluster_refresh_pending = False
        self._cluster_refresh_initializing_result = False
        self._clear_inference_state(reset_runtime_preferences=False)
        self._reset_left_panel_for_loaded_case()
        self.result_summary_label.setText(self._t('inference_canceled_status'))
        self.result_text.setHtml(self._t('inference_canceled_html'))
        self._inference_cancel_requested = False

    def _on_inference_worker_stopped(self) -> None:
        debug_log('[MainWindow] Inference worker stopped.')
        late_cancel = bool(self._inference_cancel_requested)
        if self.inference_worker is not None:
            self.inference_worker.deleteLater()
            self.inference_worker = None
        if late_cancel and not (self.cluster_refresh_worker is not None and self.cluster_refresh_worker.isRunning()):
            self._close_progress_dialog()
            self._cluster_refresh_timer.stop()
            self._cluster_refresh_pending = False
            self._cluster_refresh_initializing_result = False
            self._clear_inference_state(reset_runtime_preferences=False)
            self._reset_left_panel_for_loaded_case()
            self.result_summary_label.setText(self._t('inference_canceled_status'))
            self.result_text.setHtml(self._t('inference_canceled_html'))
            self._inference_cancel_requested = False
        if (
            not self._combo_precompute_active
            and not self._overlay_preload_active
            and not (self.cluster_refresh_worker is not None and self.cluster_refresh_worker.isRunning())
        ):
            self._set_controls_enabled(True)

    def _refresh_result_panel(self) -> None:
        inf = self.current_inference_result
        exp = self.current_explanation_result
        if inf is None or exp is None:
            return

        def update_result_panel() -> None:
            bundle = inf.bundle
            model_dir_text = self._escape_html(bundle.model_dir)
            self.result_summary_label.setText(
                f'<b>{self._escape_html(self._t("result_classification_target"))}</b><br>'
                f'{self._escape_html(getattr(inf, "classification_target", self.current_classification_target))}<br><br>'
                f'<b>{self._escape_html(self._t("result_model_directory"))}</b><br>'
                f'{model_dir_text}<br><br>'
                f'<b>{self._escape_html(self._t("result_model_key"))}</b><br>'
                f'{self._escape_html(inf.model_key)}<br><br>'
                f'<b>{self._escape_html(self._t("result_predicted_class"))}</b><br>'
                f'{self._escape_html(inf.predicted_label)}<br><br>'
                f'<b>{self._escape_html(self._t("result_confidence"))}</b><br>'
                f'{inf.confidence * 100.0:.2f}%<br><br>'
                f'<b>{self._escape_html(self._t("result_precision"))}</b><br>'
                f'{self._escape_html(self._localized_precision_name(exp.analysis_precision_label))}'
            )

            sections = [
                self._format_result_list(
                    self._t('roi_attribution_findings'),
                    self._build_roi_result_items_html(exp),
                    self._t('no_roi_findings'),
                ),
                self._format_result_list(
                    self._t('structural_category_findings'),
                    self._build_category_result_items_html(exp),
                    self._t('no_category_findings'),
                ),
            ]

            cluster_summaries = self.constellation_overlay.build_cluster_summaries()
            self._refresh_user_mode_results(inf, exp, cluster_summaries)
            _, _, combo_key = self._current_combo_settings()
            cluster_section = [f'<h3 style="margin-bottom:6px;">{self._escape_html(self._t("cluster_summary"))}</h3>']
            if not self._similarity_analysis_enabled():
                cluster_section.append(self._format_result_notice(
                    self._t('cluster_macro_disabled_message', current=int(self.min_cluster_control.value()), threshold=int(self.similarity_min_cluster_nodes))
                ))
            elif inf is not None and not self._has_combo_bundle(inf.model_key, combo_key):
                cluster_section.append(self._format_result_notice(
                    self._t('cluster_macro_unavailable_inline', model_key=inf.model_key, combo_key=combo_key)
                ))

            cluster_items_html = self._build_cluster_result_items_html(cluster_summaries)
            if cluster_items_html:
                cluster_section.append('<ul style="margin-top:0;">' + ''.join(cluster_items_html) + '</ul>')
            else:
                cluster_section.append(f'<p style="margin-top:0;">{self._escape_html(self._t("no_clusters"))}</p>')
            sections.append(''.join(cluster_section))

            self.result_text.setHtml(''.join(sections))

            default_tip_lines = self._build_default_tip_lines(exp)
            self.viewer.set_default_tip_lines(default_tip_lines, render_now=False)
            self.viewer.set_tip_lines(default_tip_lines, render_now=False)
            if self.mpr_viewer is not None:
                self.mpr_viewer.set_default_tip_lines(default_tip_lines)

        self._preserve_splitter_sizes(update_result_panel)


    @staticmethod
    def _normalize_roi_label_map(roi_label_map: object) -> dict[int, str]:
        normalized_label_map: dict[int, str] = {}
        if isinstance(roi_label_map, dict):
            labels = roi_label_map.get('labels')
            if isinstance(labels, list):
                for item in labels:
                    if not isinstance(item, dict):
                        continue
                    roi_id = item.get('roi_id')
                    roi_name = item.get('roi_name')
                    try:
                        roi_int = int(roi_id)
                    except Exception:
                        continue
                    if roi_name not in {None, ''}:
                        normalized_label_map[roi_int] = str(roi_name)
                return normalized_label_map
            for key, value in roi_label_map.items():
                if isinstance(value, dict):
                    roi_id = value.get('roi_id', key)
                    roi_name = value.get('roi_name') or value.get('label') or value.get('name')
                else:
                    roi_id = key
                    roi_name = value
                try:
                    roi_int = int(roi_id)
                except Exception:
                    continue
                if roi_name not in {None, ''}:
                    normalized_label_map[roi_int] = str(roi_name)
        elif isinstance(roi_label_map, list):
            for item in roi_label_map:
                if not isinstance(item, dict):
                    continue
                roi_id = item.get('roi_id')
                roi_name = item.get('roi_name') or item.get('label') or item.get('name')
                try:
                    roi_int = int(roi_id)
                except Exception:
                    continue
                if roi_name not in {None, ''}:
                    normalized_label_map[roi_int] = str(roi_name)
        return normalized_label_map

    def _resolve_roi_name(self, roi_value: object) -> str:
        bundle = self.current_inference_result.bundle if self.current_inference_result is not None else None
        raw_label_map = (getattr(bundle, 'roi_label_map', None) or {}) if bundle is not None else {}
        label_map = self._normalize_roi_label_map(raw_label_map)
        try:
            roi_int = int(roi_value)
        except Exception:
            return str(roi_value) if roi_value not in {None, ''} else self._t('not_available')
        label = label_map.get(roi_int)
        if label:
            return str(label)
        return str(roi_int)

    def _resolve_roi_name_list(self, roi_values: object) -> list[str]:
        values = roi_values if isinstance(roi_values, (list, tuple)) else []
        return [self._resolve_roi_name(value) for value in values]

    def on_granularity_changed(self, value: int) -> None:
        self._sync_granularity_helper()
        self._apply_cluster_settings_to_overlay()
        self._schedule_cluster_refresh_pipeline(delay_ms=0)


    def _schedule_render_update(
        self,
        *,
        refresh_roi: bool = False,
        refresh_constellation: bool = False,
        refresh_mpr: bool = False,
        render_viewer: bool = False,
        update_legends: bool = False,
        delay_ms: int | None = None,
    ) -> None:
        self._pending_roi_overlay_refresh = self._pending_roi_overlay_refresh or bool(refresh_roi)
        self._pending_constellation_overlay_refresh = self._pending_constellation_overlay_refresh or bool(refresh_constellation)
        self._pending_mpr_refresh = self._pending_mpr_refresh or bool(refresh_mpr)
        self._pending_viewer_render = self._pending_viewer_render or bool(render_viewer)
        self._pending_overlay_legend_refresh = self._pending_overlay_legend_refresh or bool(update_legends)

        timer = self._overlay_refresh_timer
        if timer is None:
            self._flush_scheduled_render_updates()
            return
        interval_ms = self.GENERAL_SLIDER_RENDER_DEBOUNCE_MS if delay_ms is None else max(0, int(delay_ms))
        timer.start(interval_ms)

    def _flush_render_update_now(
        self,
        *,
        refresh_roi: bool = False,
        refresh_constellation: bool = False,
        refresh_mpr: bool = False,
        render_viewer: bool = False,
        update_legends: bool = False,
    ) -> None:
        self._pending_roi_overlay_refresh = self._pending_roi_overlay_refresh or bool(refresh_roi)
        self._pending_constellation_overlay_refresh = self._pending_constellation_overlay_refresh or bool(refresh_constellation)
        self._pending_mpr_refresh = self._pending_mpr_refresh or bool(refresh_mpr)
        self._pending_viewer_render = self._pending_viewer_render or bool(render_viewer)
        self._pending_overlay_legend_refresh = self._pending_overlay_legend_refresh or bool(update_legends)
        self._flush_scheduled_render_updates()

    def _schedule_overlay_refresh(self, delay_ms: int | None = None) -> None:
        self._schedule_render_update(
            refresh_roi=True,
            refresh_constellation=True,
            refresh_mpr=True,
            render_viewer=True,
            update_legends=True,
            delay_ms=delay_ms,
        )

    def _schedule_constellation_visual_refresh(self, delay_ms: int | None = None) -> None:
        self._schedule_render_update(
            refresh_constellation=True,
            refresh_mpr=True,
            render_viewer=True,
            update_legends=True,
            delay_ms=delay_ms,
        )

    def _flush_scheduled_render_updates(self) -> None:
        refresh_roi = bool(self._pending_roi_overlay_refresh)
        refresh_constellation = bool(self._pending_constellation_overlay_refresh)
        refresh_mpr = bool(self._pending_mpr_refresh)
        render_viewer = bool(self._pending_viewer_render)
        update_legends = bool(self._pending_overlay_legend_refresh)
        self._pending_roi_overlay_refresh = False
        self._pending_constellation_overlay_refresh = False
        self._pending_mpr_refresh = False
        self._pending_viewer_render = False
        self._pending_overlay_legend_refresh = False
        if not any((refresh_roi, refresh_constellation, refresh_mpr, render_viewer, update_legends)):
            return

        debug_log(
            '[MainWindow] Flushing scheduled render updates. '
            f'roi={refresh_roi}, constellation={refresh_constellation}, mpr={refresh_mpr}, '
            f'render_viewer={render_viewer}, legends={update_legends}'
        )
        started = time.perf_counter()

        if self.viewer is not None and self.viewer.renderer is not None:
            viewer_supports_overlays = self._viewer_supports_native_overlays()
            if viewer_supports_overlays:
                self._configure_overlays_for_view_mode(self.current_view_mode)
                clip_bounds = self.viewer.get_current_clip_bounds()
                self.roi_overlay.set_clip_bounds(clip_bounds)
                self.constellation_overlay.set_clip_bounds(clip_bounds)
                self.surface_proxy_overlay.set_clip_bounds(clip_bounds)
                self.surface_proxy_overlay.set_enabled(self._surface_proxy_enabled())
                if refresh_roi or refresh_constellation:
                    self.surface_proxy_overlay.set_interaction_preview(False)
                if refresh_roi:
                    debug_log('[MainWindow] Refreshing ROI overlay.')
                    roi_started = time.perf_counter()
                    self.roi_overlay.refresh(self._roi_overlay_renderer_target())
                    if self._surface_proxy_enabled():
                        self.surface_proxy_overlay.refresh_roi(self.viewer.get_roi_overlay_renderer())
                    else:
                        self.surface_proxy_overlay.clear_roi(self.viewer.get_roi_overlay_renderer())
                    debug_log(f'[MainWindow] ROI overlay refresh elapsed_ms={(time.perf_counter() - roi_started) * 1000.0:.1f}')
                elif not self._surface_proxy_enabled():
                    self.surface_proxy_overlay.clear_roi(self.viewer.get_roi_overlay_renderer())
                if refresh_constellation:
                    debug_log('[MainWindow] Refreshing constellation overlay.')
                    const_started = time.perf_counter()
                    self.constellation_overlay.refresh(self._constellation_overlay_renderer_target())
                    if self._surface_proxy_enabled():
                        self.surface_proxy_overlay.refresh_constellation(self.viewer.get_overlay_renderer())
                    else:
                        self.surface_proxy_overlay.clear_constellation(self.viewer.get_overlay_renderer())
                    debug_log(f'[MainWindow] Constellation overlay refresh elapsed_ms={(time.perf_counter() - const_started) * 1000.0:.1f}')
                elif not self._surface_proxy_enabled():
                    self.surface_proxy_overlay.clear_constellation(self.viewer.get_overlay_renderer())
                self._update_hover_pick_renderer_for_current_state()
            elif refresh_roi or refresh_constellation:
                self._clear_viewer_overlay_layers()

            if update_legends:
                self._update_overlay_legends()
            if render_viewer or refresh_roi or refresh_constellation or update_legends:
                self.viewer.render()

        if self.mpr_viewer is not None and refresh_mpr:
            if refresh_constellation and not refresh_roi:
                debug_log('[MainWindow] Refreshing MPR constellation overlay.')
                self.mpr_viewer.refresh_constellation_overlay()
            else:
                debug_log('[MainWindow] Refreshing MPR viewer.')
                self.mpr_viewer.refresh_view()

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        debug_log(f'[MainWindow] Scheduled render flush finished. elapsed_ms={elapsed_ms:.1f}')

    def _clear_viewer_overlay_layers(self) -> None:
        if self.viewer is None:
            return
        renderers = []
        for renderer in (self.viewer.renderer, self.viewer.get_roi_overlay_renderer(), self.viewer.get_overlay_renderer()):
            if renderer is None or renderer in renderers:
                continue
            renderers.append(renderer)
        for renderer in renderers:
            self.roi_overlay.clear(renderer)
            self.constellation_overlay.clear(renderer)
        self.surface_proxy_overlay.clear_all(self.viewer.get_roi_overlay_renderer(), self.viewer.get_overlay_renderer())
        roi_renderer = self.viewer.get_roi_overlay_renderer()
        overlay_renderer = self.viewer.get_overlay_renderer()
        if roi_renderer is not None and roi_renderer is not self.viewer.renderer:
            roi_renderer.RemoveAllViewProps()
        if overlay_renderer is not None and overlay_renderer is not self.viewer.renderer:
            overlay_renderer.RemoveAllViewProps()

    def _update_overlay_legends(self) -> None:
        if self.viewer is None:
            return
        viewer_allows_native_overlays = self._viewer_supports_native_overlays()
        has_roi_overlay = self.roi_checkbox.isChecked() and self.has_inference_result and bool(self.current_explanation_result and self.current_explanation_result.roi_items)
        has_constellation_overlay = self.constellation_checkbox.isChecked() and self.has_inference_result and bool(self.current_explanation_result and self.current_explanation_result.gat_nodes)
        self.viewer.set_volume_legend_title(self._active_volume_legend_title(), render_now=False)
        if has_roi_overlay:
            minimum, maximum = self.roi_overlay.get_importance_range()
            self.viewer.set_roi_legend(minimum, maximum, viewer_allows_native_overlays, brightness=self.roi_overlay.brightness, render_now=False, title=vtk_tr('legend_roi_attribution', self.language))
            if self.mpr_viewer is not None:
                self.mpr_viewer.set_roi_legend(minimum, maximum, True, brightness=self.roi_overlay.brightness)
        else:
            self.viewer.set_roi_legend(0.0, 1.0, False, render_now=False, title=vtk_tr('legend_roi_attribution', self.language))
            if self.mpr_viewer is not None:
                self.mpr_viewer.set_roi_legend(0.0, 1.0, False)
        if has_constellation_overlay:
            minimum, maximum = self.constellation_overlay.get_importance_range()
            self.viewer.set_cluster_risk_legend(-1.0, 1.0, viewer_allows_native_overlays, brightness=self.constellation_overlay.brightness, render_now=False, title=vtk_tr('legend_cluster_risk', self.language))
            self.viewer.set_constellation_legend(minimum, maximum, viewer_allows_native_overlays, brightness=self.constellation_overlay.brightness, render_now=False, title=vtk_tr('legend_voxel_attribution', self.language))
            if self.mpr_viewer is not None:
                self.mpr_viewer.set_constellation_legend(minimum, maximum, True, brightness=self.constellation_overlay.brightness)
        else:
            self.viewer.set_cluster_risk_legend(-1.0, 1.0, False, render_now=False, title=vtk_tr('legend_cluster_risk', self.language))
            self.viewer.set_constellation_legend(0.0, 1.0, False, render_now=False, title=vtk_tr('legend_voxel_attribution', self.language))
            if self.mpr_viewer is not None:
                self.mpr_viewer.set_constellation_legend(0.0, 1.0, False)

    def _refresh_constellation_visuals(self) -> None:
        self._schedule_render_update(refresh_constellation=True, refresh_mpr=True, render_viewer=True, update_legends=True)

    def _refresh_overlays(self) -> None:
        self._schedule_render_update(refresh_roi=True, refresh_constellation=True, refresh_mpr=True, render_viewer=True, update_legends=True)

    def on_color_preset_changed(self, _index: int) -> None:
        preset_name = self.color_combo.currentData() if self.color_combo is not None else None
        if preset_name:
            self.viewer.apply_color_preset(str(preset_name))

    def on_opacity_slider_changed(self, value: int) -> None:
        self.viewer.set_opacity_scale(value, render_now=False)
        self._schedule_render_update(render_viewer=True)

    def on_contrast_slider_changed(self, value: int) -> None:
        if self.native_volume_data.raw_array is None and self.gm_volume_data.raw_array is None:
            return
        if self.native_volume_data.raw_array is not None:
            self.native_volume_data.set_contrast_value(value)
            self.scene_state.mpr_volume_data.set_contrast_value(value)
        if self.gm_volume_data.raw_array is not None:
            self.gm_volume_data.set_contrast_value(value)
        self.viewer.refresh_from_current_volume(render_now=False)
        self.metadata_label.setText(self._build_loaded_case_metadata_text())
        self._flush_render_update_now(refresh_mpr=True, render_viewer=True)

    def _sync_overlay_clip_bounds_fast(self) -> None:
        if self.viewer is None:
            return
        clip_bounds = self.viewer.get_current_clip_bounds()
        self.roi_overlay.set_clip_bounds(clip_bounds)
        self.constellation_overlay.set_clip_bounds(clip_bounds)
        self.surface_proxy_overlay.set_clip_bounds(clip_bounds)

    def _handle_clip_value_changed(self) -> None:
        self._clip_interaction_active = True
        surface_proxy_mode = self._surface_proxy_enabled()
        if surface_proxy_mode:
            self.roi_overlay.set_interaction_preview(True)
            self.constellation_overlay.set_interaction_preview(True)
            self.surface_proxy_overlay.set_interaction_preview(True)
        else:
            self._sync_overlay_clip_bounds_fast()
        if self.viewer is not None:
            self.viewer.set_clip_interaction_preview(True)
        self._schedule_render_update(
            render_viewer=True,
            delay_ms=self.CLIP_INTERACTIVE_RENDER_DEBOUNCE_MS,
        )
        if self._clip_finalize_timer is not None:
            self._clip_finalize_timer.start(self.CLIP_INTERACTION_SETTLE_MS)

    def on_clip_x_changed(self, value: int) -> None:
        self.viewer.apply_clip_planes(x_percent=value, render_now=False)
        self._handle_clip_value_changed()

    def on_clip_y_changed(self, value: int) -> None:
        self.viewer.apply_clip_planes(y_percent=value, render_now=False)
        self._handle_clip_value_changed()

    def on_clip_z_changed(self, value: int) -> None:
        self.viewer.apply_clip_planes(z_percent=value, render_now=False)
        self._handle_clip_value_changed()

    def _finalize_clip_interaction_from_timer(self) -> None:
        self.on_clip_interaction_finished(0)

    def on_clip_interaction_finished(self, _value: int = 0) -> None:
        if self._clip_finalize_timer is not None:
            self._clip_finalize_timer.stop()
        if not self._clip_interaction_active:
            return
        self._clip_interaction_active = False
        self._sync_overlay_clip_bounds_fast()
        self.roi_overlay.set_interaction_preview(False)
        self.constellation_overlay.set_interaction_preview(False)
        self.surface_proxy_overlay.set_interaction_preview(False)
        if self.viewer is not None:
            self.viewer.set_clip_interaction_preview(False)
        refresh_roi = bool(
            self.has_inference_result
            and self.roi_checkbox is not None
            and self.roi_checkbox.isChecked()
        )
        refresh_constellation = bool(
            self.has_inference_result
            and self.constellation_checkbox is not None
            and self.constellation_checkbox.isChecked()
        )
        if self.viewer is not None and self._surface_proxy_enabled():
            self.surface_proxy_overlay.set_enabled(True)
            if refresh_roi:
                self.surface_proxy_overlay.refresh_roi(self.viewer.get_roi_overlay_renderer())
            else:
                self.surface_proxy_overlay.clear_roi(self.viewer.get_roi_overlay_renderer())
            if refresh_constellation:
                self.surface_proxy_overlay.refresh_constellation(self.viewer.get_overlay_renderer())
            else:
                self.surface_proxy_overlay.clear_constellation(self.viewer.get_overlay_renderer())
            self._update_hover_pick_renderer_for_current_state()
        self._flush_render_update_now(render_viewer=True)

    def viewer_set_axial(self) -> None:
        self.viewer.set_axial_view()

    def viewer_set_coronal(self) -> None:
        self.viewer.set_coronal_view()

    def viewer_set_sagittal(self) -> None:
        self.viewer.set_sagittal_view()

    def on_reset_all_clicked(self) -> None:
        self._apply_default_ui_state()
        if self.native_volume_data.raw_array is not None:
            self.native_volume_data.set_contrast_value(self.default_contrast_value)
            self.scene_state.mpr_volume_data.set_contrast_value(self.default_contrast_value)
        if self.gm_volume_data.raw_array is not None:
            self.gm_volume_data.set_contrast_value(self.default_contrast_value)
        if self.viewer is not None and (self.native_volume_data.raw_array is not None or self.gm_volume_data.raw_array is not None):
            self.viewer.refresh_from_current_volume()
            self.metadata_label.setText(self._build_loaded_case_metadata_text())
        self.viewer.reset_clipping()
        self.viewer.reset_camera()
        self._refresh_overlays()

    def on_roi_overlay_toggled(self, checked: bool) -> None:
        self.roi_overlay.set_enabled(checked)
        self._sync_overlay_control_visibility()
        self._schedule_render_update(refresh_roi=True, refresh_mpr=True, render_viewer=True, update_legends=True)

    def on_constellation_overlay_toggled(self, checked: bool) -> None:
        debug_log(f'[MainWindow] Voxel constellation toggled: checked={bool(checked)}')
        self.constellation_overlay.set_enabled(checked)
        self._sync_overlay_control_visibility()
        try:
            self._schedule_render_update(refresh_constellation=True, refresh_mpr=True, render_viewer=True, update_legends=True)
        except Exception as exc:
            warn_log(f'[MainWindow] Constellation refresh failed: {exc}')
            raise

    def on_overlay_always_on_top_toggled(self, checked: bool) -> None:
        self._clear_viewer_overlay_layers()
        self._refresh_overlays()

    def on_roi_brightness_changed(self, value: int) -> None:
        self.roi_overlay.set_brightness(value / 100.0)
        self._schedule_render_update(refresh_roi=True, refresh_mpr=True, render_viewer=True, update_legends=True)

    def on_constellation_brightness_changed(self, value: int) -> None:
        self.constellation_overlay.set_brightness(value / 100.0)
        self._schedule_render_update(refresh_constellation=True, refresh_mpr=True, render_viewer=True, update_legends=True)

    def on_cluster_distance_changed(self, value: int) -> None:
        self._sync_distance_helper()
        self._apply_cluster_settings_to_overlay()
        self._schedule_cluster_refresh_pipeline(delay_ms=0)

    def on_min_cluster_changed(self, value: int) -> None:
        self._apply_cluster_settings_to_overlay()
        self._schedule_cluster_refresh_pipeline(delay_ms=0)
