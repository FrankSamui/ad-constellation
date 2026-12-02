"""Convert one CAT12 report XML and one ROI XML into a tolerant VBM workbook."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re

import pandas as pd

from utils.cat12_excel import build_single_subject_xlsx


class Cat12XmlToXlsxError(ValueError):
    """Raised when CAT12 XML inputs cannot be identified or written."""


@dataclass(frozen=True)
class Cat12XmlToXlsxResult:
    """Result metadata returned after a successful conversion."""

    subject: str
    output_path: str
    covariate_matched: bool = False


def _subject_from_report_name(path: Path) -> str:
    stem = path.stem.strip()
    prefix = 'cat_'
    if not stem.lower().startswith(prefix):
        raise Cat12XmlToXlsxError(f'The report XML filename must start with "cat_": {path.name}')
    subject = stem[len(prefix):].strip()
    if not subject:
        raise Cat12XmlToXlsxError(f'The report XML filename does not contain a subject identifier: {path.name}')
    return subject


def _subject_from_roi_name(path: Path) -> str:
    stem = path.stem.strip()
    prefix = 'catROI_'
    if not stem.lower().startswith(prefix.lower()):
        raise Cat12XmlToXlsxError(f'The ROI XML filename must start with "catROI_": {path.name}')
    subject = stem[len(prefix):].strip()
    if not subject:
        raise Cat12XmlToXlsxError(f'The ROI XML filename does not contain a subject identifier: {path.name}')
    return subject


def extract_subject_from_cat12_xml(report_xml_path: str | Path, roi_xml_path: str | Path) -> str:
    """Extract and validate the shared subject identifier from CAT12 XML filenames."""
    report_path = Path(report_xml_path)
    roi_path = Path(roi_xml_path)
    report_subject = _subject_from_report_name(report_path)
    roi_subject = _subject_from_roi_name(roi_path)
    if report_subject != roi_subject:
        raise Cat12XmlToXlsxError(
            'The CAT12 XML files refer to different subjects: '
            f'{report_path.name} -> {report_subject}, {roi_path.name} -> {roi_subject}.'
        )
    return report_subject


def _output_directory_for_xmls(report_path: Path, roi_path: Path) -> Path:
    """Return the nearest shared directory for the two selected XML files."""
    if report_path.parent == roi_path.parent:
        return report_path.parent
    shared_directory = Path(os.path.commonpath([str(report_path.parent), str(roi_path.parent)]))
    if shared_directory == Path(report_path.anchor):
        return report_path.parent
    return shared_directory


def _next_output_path(output_directory: Path) -> Path:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    candidate = output_directory / f'vbm_data_{timestamp}.xlsx'
    sequence = 1
    while candidate.exists():
        candidate = output_directory / f'vbm_data_{timestamp}_{sequence:02d}.xlsx'
        sequence += 1
    return candidate


def _normalize_subject(value: object) -> str:
    text = str(value if value is not None else '').strip().casefold()
    if re.fullmatch(r'[+-]?\d+\.0+', text):
        text = text.split('.', 1)[0]
    return text


def _matched_covariate_row(covariate_path: Path, subject: str) -> pd.Series | None:
    """Return the first exact subject row, or None when the workbook cannot be matched."""
    try:
        dataframe = pd.read_excel(covariate_path)
    except Exception:
        return None
    if dataframe.empty:
        return None
    subject_column = next((column for column in dataframe.columns if str(column).strip().casefold() == 'subject'), None)
    if subject_column is None:
        return None
    target = _normalize_subject(subject)
    matches = dataframe[dataframe[subject_column].map(_normalize_subject) == target]
    if matches.empty:
        return None
    row = matches.iloc[0].copy()
    if subject_column != 'subject':
        row['subject'] = row.get(subject_column)
    return row


def convert_cat12_xml_to_xlsx(
    report_xml_path: str | Path,
    roi_xml_path: str | Path,
    covariate_xlsx_path: str | Path,
) -> Cat12XmlToXlsxResult:
    """Create a timestamped workbook while preserving blank values for unavailable CAT12 fields."""
    report_path = Path(report_xml_path).expanduser().resolve()
    roi_path = Path(roi_xml_path).expanduser().resolve()
    covariate_path = Path(covariate_xlsx_path).expanduser().resolve()

    for label, path in (
        ('CAT12 report XML', report_path),
        ('CAT12 ROI XML', roi_path),
        ('covariate Excel', covariate_path),
    ):
        if not path.is_file():
            raise Cat12XmlToXlsxError(f'The selected {label} file does not exist: {path}')

    subject = extract_subject_from_cat12_xml(report_path, roi_path)
    covariate_row = _matched_covariate_row(covariate_path, subject)
    output_path = _next_output_path(_output_directory_for_xmls(report_path, roi_path))
    build_single_subject_xlsx(
        report_path,
        roi_path,
        output_path,
        subject=subject,
        covariate_row=covariate_row,
        tolerant=True,
    )
    return Cat12XmlToXlsxResult(
        subject=subject,
        output_path=str(output_path),
        covariate_matched=covariate_row is not None,
    )
