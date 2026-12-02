from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Mapping

import pandas as pd
from openpyxl import Workbook

LPBA40_SUFFIXES = [
    'lSupFroG', 'rSupFroG', 'lMidFroG', 'rMidFroG', 'lInfFroG', 'rInfFroG',
    'lPrcG', 'rPrcG', 'lMidOrbG', 'rMidOrbG', 'lLatOrbG', 'rLatOrbG',
    'lRecG', 'rRecG', 'lPoCG', 'rPoCG', 'lSupParG', 'rSupParG',
    'lSupMarG', 'rSupMarG', 'lAngG', 'rAngG', 'lPCu', 'rPCu',
    'lSupOccG', 'rSupOccG', 'lMidOccG', 'rMidOccG', 'lInfOccG', 'rInfOccG',
    'lCun', 'rCun', 'lSupTemG', 'rSupTemG', 'lMidTemG', 'rMidTemG',
    'lInfTemG', 'rInfTemG', 'lParHipG', 'rParHipG', 'lLinG', 'rLinG',
    'lFusG', 'rFusG', 'lIns', 'rIns', 'lCinG', 'rCinG',
    'lCau', 'rCau', 'lPut', 'rPut', 'lHip', 'rHip', 'bCBeL', 'bBst',
]

DIST_INNER3_COUNT = 9
DIST_OUTER2_COUNT = 6
FLOAT_PATTERN = re.compile(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?')

REPORT_COLUMNS = (
    ['vol_rel_WMH', 'surf_TSA', 'vol_TIV', 'vol_rel_csf', 'vol_rel_gm', 'vol_rel_wm']
    + [f'dist_thickness_{index}' for index in range(1, 3)]
    + [f'dist_thickness_kmeans_inner3_{index}' for index in range(1, DIST_INNER3_COUNT + 1)]
    + [f'dist_thickness_kmeans_outer2_{index}' for index in range(1, DIST_OUTER2_COUNT + 1)]
)
ROI_COLUMNS = [f'Vgm{suffix}' for suffix in LPBA40_SUFFIXES] + [f'Vwm{suffix}' for suffix in LPBA40_SUFFIXES]
FIXED_COLUMNS = ['subject', *REPORT_COLUMNS, *ROI_COLUMNS]


class Cat12ExcelError(ValueError):
    """Raised when CAT12 XML outputs cannot be converted into a feature table."""


def _local_name(tag: object) -> str:
    return str(tag or '').rsplit('}', 1)[-1]


def _find_descendant(root: ET.Element | None, name: str) -> ET.Element | None:
    if root is None:
        return None
    target = str(name).strip().lower()
    for node in root.iter():
        if _local_name(node.tag).lower() == target:
            return node
    return None


def _find_child(root: ET.Element | None, name: str) -> ET.Element | None:
    if root is None:
        return None
    target = str(name).strip().lower()
    for node in list(root):
        if _local_name(node.tag).lower() == target:
            return node
    return None


def _node_text(node: ET.Element | None) -> str:
    if node is None:
        return ''
    return ' '.join(part.strip() for part in node.itertext() if str(part).strip())


def _parse_number_list(text: str | None) -> list[float]:
    if text is None:
        return []
    values: list[float] = []
    for token in FLOAT_PATTERN.findall(str(text)):
        try:
            values.append(float(token))
        except (TypeError, ValueError):
            continue
    return values


def _parse_single_number(node: ET.Element | None) -> float | None:
    values = _parse_number_list(_node_text(node))
    return values[0] if values else None


def _load_xml_root(path: Path, *, strict: bool) -> ET.Element | None:
    try:
        return ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        if strict:
            raise Cat12ExcelError(f'Unable to parse {path.name}: {exc}') from exc
        return None


def parse_report_xml(report_xml_path: str | Path, *, strict: bool = True) -> dict[str, float | None]:
    """Parse CAT12 report measures, leaving unavailable fields blank in tolerant mode."""
    report_xml = Path(report_xml_path)
    data: dict[str, float | None] = {column: None for column in REPORT_COLUMNS}
    root = _load_xml_root(report_xml, strict=strict)
    subject_measures = _find_descendant(root, 'subjectmeasures')
    if subject_measures is None:
        if strict:
            raise Cat12ExcelError(f'{report_xml.name} is missing the subjectmeasures node.')
        return data

    for key in ('vol_rel_WMH', 'surf_TSA', 'vol_TIV'):
        value = _parse_single_number(_find_child(subject_measures, key) or _find_descendant(subject_measures, key))
        if value is None and strict:
            raise Cat12ExcelError(f'{report_xml.name} is missing the {key} value.')
        data[key] = value

    vol_rel_cgw = _parse_number_list(_node_text(_find_child(subject_measures, 'vol_rel_CGW') or _find_descendant(subject_measures, 'vol_rel_CGW')))
    for index, key in enumerate(('vol_rel_csf', 'vol_rel_gm', 'vol_rel_wm')):
        if index < len(vol_rel_cgw):
            data[key] = vol_rel_cgw[index]
        elif strict:
            raise Cat12ExcelError(f'{report_xml.name} contains fewer than three vol_rel_CGW values.')

    thickness_node = _find_child(subject_measures, 'dist_thickness') or _find_descendant(subject_measures, 'dist_thickness')
    thickness_values = _parse_number_list(_node_text(thickness_node))
    for index in range(2):
        key = f'dist_thickness_{index + 1}'
        if index < len(thickness_values):
            data[key] = thickness_values[index]
        elif strict:
            raise Cat12ExcelError(f'{report_xml.name} contains fewer than two dist_thickness values.')

    inner_values = _parse_number_list(_node_text(_find_child(subject_measures, 'dist_thickness_kmeans_inner3') or _find_descendant(subject_measures, 'dist_thickness_kmeans_inner3')))
    for index in range(DIST_INNER3_COUNT):
        key = f'dist_thickness_kmeans_inner3_{index + 1}'
        if index < len(inner_values):
            data[key] = inner_values[index]
        elif strict:
            raise Cat12ExcelError(
                f'{report_xml.name} contains fewer than {DIST_INNER3_COUNT} dist_thickness_kmeans_inner3 values.'
            )

    outer_values = _parse_number_list(_node_text(_find_child(subject_measures, 'dist_thickness_kmeans_outer2') or _find_descendant(subject_measures, 'dist_thickness_kmeans_outer2')))
    for index in range(DIST_OUTER2_COUNT):
        key = f'dist_thickness_kmeans_outer2_{index + 1}'
        if index < len(outer_values):
            data[key] = outer_values[index]
        elif strict:
            raise Cat12ExcelError(
                f'{report_xml.name} contains fewer than {DIST_OUTER2_COUNT} dist_thickness_kmeans_outer2 values.'
            )
    return data


def _item_texts(node: ET.Element | None) -> list[str]:
    if node is None:
        return []
    items = [str(item.text).strip() for item in node.iter() if _local_name(item.tag).lower() == 'item' and item.text]
    if items:
        return items
    text = _node_text(node)
    return [part for part in re.split(r'[\s,;]+', text) if part]


def parse_label_xml(label_xml_path: str | Path, *, strict: bool = True) -> dict[str, float | None]:
    """Parse LPBA40 ROI measures, leaving unavailable fields blank in tolerant mode."""
    label_xml = Path(label_xml_path)
    data: dict[str, float | None] = {column: None for column in ROI_COLUMNS}
    root = _load_xml_root(label_xml, strict=strict)
    lpba40 = _find_descendant(root, 'lpba40')
    if lpba40 is None:
        if strict:
            raise Cat12ExcelError(f'{label_xml.name} is missing the lpba40 node.')
        return data

    names_node = _find_descendant(lpba40, 'names')
    names = _item_texts(names_node)
    data_node = _find_descendant(lpba40, 'data')
    vgm_values = _parse_number_list(_node_text(_find_child(data_node, 'Vgm') or _find_descendant(data_node, 'Vgm')))
    vwm_values = _parse_number_list(_node_text(_find_child(data_node, 'Vwm') or _find_descendant(data_node, 'Vwm')))

    if names:
        for index, raw_name in enumerate(names):
            suffix = str(raw_name).strip()
            if not suffix:
                continue
            vgm_key = f'Vgm{suffix}'
            vwm_key = f'Vwm{suffix}'
            if vgm_key in data and index < len(vgm_values):
                data[vgm_key] = vgm_values[index]
            if vwm_key in data and index < len(vwm_values):
                data[vwm_key] = vwm_values[index]
    else:
        for index, suffix in enumerate(LPBA40_SUFFIXES):
            if index < len(vgm_values):
                data[f'Vgm{suffix}'] = vgm_values[index]
            if index < len(vwm_values):
                data[f'Vwm{suffix}'] = vwm_values[index]

    if strict:
        missing = [column for column in ROI_COLUMNS if data[column] is None]
        if missing:
            raise Cat12ExcelError(f'{label_xml.name} is missing LPBA40 values: {", ".join(missing[:8])}.')
    return data


def build_single_subject_xlsx(
    report_xml_path: str | Path,
    label_xml_path: str | Path,
    output_xlsx_path: str | Path,
    *,
    subject: str,
    covariate_row: Mapping[str, object] | pd.Series | None = None,
    tolerant: bool = False,
) -> str:
    """Build one fixed-schema CAT12 row and optionally append matched covariates."""
    row_data: dict[str, object] = {'subject': str(subject).strip()}
    row_data.update(parse_report_xml(report_xml_path, strict=not tolerant))
    row_data.update(parse_label_xml(label_xml_path, strict=not tolerant))

    extra_columns: list[str] = []
    if covariate_row is not None:
        if isinstance(covariate_row, pd.Series):
            covariate_items = covariate_row.to_dict().items()
        else:
            covariate_items = dict(covariate_row).items()
        for raw_name, raw_value in covariate_items:
            column_name = str(raw_name).strip()
            if not column_name or column_name.lower() in {'subject', 'label'}:
                continue
            if column_name in row_data:
                continue
            row_data[column_name] = raw_value
            extra_columns.append(column_name)

    output_columns = list(FIXED_COLUMNS) + extra_columns
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = 'data'
    worksheet.append(output_columns)
    worksheet.append([row_data.get(column) for column in output_columns])

    output_path = Path(output_xlsx_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    return str(output_path)
