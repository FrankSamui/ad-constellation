"""Dialog windows used by the desktop interface."""

from .inference_options_dialog import InferenceOptionsDialog, PRECISION_PRESETS
from .current_segment_tasks_dialog import CurrentSegmentTasksDialog
from .missing_feature_input_dialog import MissingFeatureInputDialog
from .cat12_segment_dialog import Cat12SegmentDialog
from .cat12_xml_to_xlsx_dialog import Cat12XmlToXlsxDialog
from .default_paths_dialog import DefaultPathsDialog
from .cat12_download_progress_dialog import Cat12DownloadProgressDialog
from .manual_cat12_setup_dialog import ManualCat12SetupDialog
from .patient_report_dialog import PatientReportDialog

__all__ = [
    'InferenceOptionsDialog',
    'PRECISION_PRESETS',
    'CurrentSegmentTasksDialog',
    'MissingFeatureInputDialog',
    'Cat12SegmentDialog',
    'Cat12XmlToXlsxDialog',
    'DefaultPathsDialog',
    'Cat12DownloadProgressDialog',
    'ManualCat12SetupDialog',
    'PatientReportDialog',
]
