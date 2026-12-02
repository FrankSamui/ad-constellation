from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np


COVARIATE_NAMES = {'age', 'sex', 'vol_TIV'}
GLOBAL_CATEGORY_FEATURES = {'vol_rel_gm', 'vol_rel_wm', 'vol_rel_csf', 'surf_TSA'}
NON_LOCALIZED_ROI_KEYWORDS = (
    'cortex',
    'cortical',
    'total',
    'global',
    'whole brain',
    'gray matter',
    'white matter',
    'cerebrospinal fluid',
    'wmh',
    'hyperintensity',
)


def attribution_alpha_denominator(attributions: np.ndarray) -> float:
    """Return the L1 denominator used to normalize signed attribution values."""
    values = np.asarray(attributions, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return 0.0
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return 0.0
    return float(np.sum(np.abs(finite_values)))


def normalized_attribution_alpha(score_signed: float, denominator: float) -> float:
    """Normalize one signed attribution against the full attribution L1 mass."""
    denominator = float(denominator)
    if not np.isfinite(denominator) or denominator <= 1e-12:
        return 0.0
    score = float(score_signed)
    if not np.isfinite(score):
        return 0.0
    return float(max(-1.0, min(1.0, score / denominator)))


def _is_localized_roi_feature(feature_name: str, entry: Dict[str, Any]) -> bool:
    if feature_name in COVARIATE_NAMES or feature_name in GLOBAL_CATEGORY_FEATURES:
        return False
    if feature_name.startswith('dist_') or 'WMH' in feature_name:
        return False
    roi_id = entry.get('roi_id')
    if roi_id is None or int(roi_id) <= 0:
        return False
    roi_name = str(entry.get('roi_name', '')).strip().lower()
    if not roi_name:
        return False
    return not any(keyword in roi_name for keyword in NON_LOCALIZED_ROI_KEYWORDS)


def aggregate_tab_by_roi(
    feature_columns: List[str],
    attributions: np.ndarray,
    significance_mask: np.ndarray,
    roi_feature_map: Dict[str, Any],
    alpha_denominator: float | None = None,
) -> List[Dict[str, Any]]:
    """Aggregate localized tabular attribution by ROI and dominant tissue."""
    denominator = attribution_alpha_denominator(attributions) if alpha_denominator is None else float(alpha_denominator)
    roi_scores: Dict[int, Dict[str, Any]] = defaultdict(
        lambda: {
            'gray_matter_signed': 0.0,
            'white_matter_signed': 0.0,
            'gray_matter_members': [],
            'white_matter_members': [],
            'roi_name': None,
            'roi_id': None,
        }
    )
    feature_entries = roi_feature_map.get('features', [])
    flat_attributions = np.asarray(attributions).reshape(-1)
    flat_mask = np.asarray(significance_mask).reshape(-1)

    for idx, feature_name in enumerate(feature_columns):
        if idx >= len(feature_entries) or idx >= flat_attributions.size or idx >= flat_mask.size or not bool(flat_mask[idx]):
            continue
        entry = feature_entries[idx]
        if not _is_localized_roi_feature(feature_name, entry):
            continue
        roi_id = int(entry.get('roi_id'))
        tissue_type = str(entry.get('tissue_type', '')).strip()
        if tissue_type not in {'gray_matter', 'white_matter'}:
            continue
        score_signed = float(flat_attributions[idx])
        if not np.isfinite(score_signed):
            continue
        bucket = roi_scores[roi_id]
        bucket['roi_id'] = roi_id
        bucket['roi_name'] = entry.get('roi_name')
        bucket[f'{tissue_type}_signed'] += score_signed
        bucket[f'{tissue_type}_members'].append(feature_name)

    results: List[Dict[str, Any]] = []
    for item in roi_scores.values():
        tissue_candidates = [
            ('gray_matter', float(item['gray_matter_signed']), list(item['gray_matter_members'])),
            ('white_matter', float(item['white_matter_signed']), list(item['white_matter_members'])),
        ]
        tissue_candidates = [candidate for candidate in tissue_candidates if candidate[2]]
        if not tissue_candidates:
            continue
        dominant_tissue, score_signed, members = max(tissue_candidates, key=lambda value: abs(value[1]))
        results.append(
            {
                'roi_id': item['roi_id'],
                'roi_name': item['roi_name'],
                'score_signed': score_signed,
                'score_abs': abs(score_signed),
                'score_alpha': normalized_attribution_alpha(score_signed, denominator),
                'dominant_tissue': dominant_tissue,
                'members': members,
            }
        )
    results.sort(key=lambda item: abs(float(item.get('score_signed', 0.0))), reverse=True)
    return results


def aggregate_tab_categories(
    feature_columns: List[str],
    attributions: np.ndarray,
    significance_mask: np.ndarray,
    roi_feature_map: Dict[str, Any],
    alpha_denominator: float | None = None,
) -> List[Dict[str, Any]]:
    """Aggregate structural categories using signed sums and alpha normalization."""
    denominator = attribution_alpha_denominator(attributions) if alpha_denominator is None else float(alpha_denominator)
    groups = {
        'Cortical thickness': lambda name: name.startswith('dist_'),
        'White matter hyperintensity': lambda name: 'WMH' in name,
        'Relative gray matter volume': lambda name: name == 'vol_rel_gm',
        'Relative white matter volume': lambda name: name == 'vol_rel_wm',
        'Relative CSF volume': lambda name: name == 'vol_rel_csf',
        'Total surface area': lambda name: name == 'surf_TSA',
        'CSF p-tau181': lambda name: name == 'PTAU',
        'CSF p-tau181/Aβ42': lambda name: name == 'PTAU/Aβ42',
    }
    results: List[Dict[str, Any]] = []
    feature_entries = roi_feature_map.get('features', [])
    flat_attributions = np.asarray(attributions).reshape(-1)
    flat_mask = np.asarray(significance_mask).reshape(-1)

    localized_tissue_groups = {
        'Gray matter by ROIs': 'gray_matter',
        'White matter by ROIs': 'white_matter',
    }
    for label, tissue_type in localized_tissue_groups.items():
        members: List[str] = []
        signed_sum = 0.0
        for idx, name in enumerate(feature_columns):
            if idx >= len(feature_entries) or idx >= flat_attributions.size or idx >= flat_mask.size:
                continue
            if name in COVARIATE_NAMES or not bool(flat_mask[idx]):
                continue
            entry = feature_entries[idx]
            if not _is_localized_roi_feature(name, entry) or entry.get('tissue_type') != tissue_type:
                continue
            score_signed = float(flat_attributions[idx])
            if not np.isfinite(score_signed):
                continue
            signed_sum += score_signed
            members.append(name)
        if members:
            results.append(
                {
                    'category': label,
                    'score_signed': signed_sum,
                    'score_abs': abs(signed_sum),
                    'score_alpha': normalized_attribution_alpha(signed_sum, denominator),
                    'members': members,
                }
            )

    for label, predicate in groups.items():
        members: List[str] = []
        signed_sum = 0.0
        for idx, name in enumerate(feature_columns):
            if idx >= flat_attributions.size or idx >= flat_mask.size:
                continue
            if name in COVARIATE_NAMES or not bool(flat_mask[idx]) or not predicate(name):
                continue
            score_signed = float(flat_attributions[idx])
            if not np.isfinite(score_signed):
                continue
            signed_sum += score_signed
            members.append(name)
        if members:
            results.append(
                {
                    'category': label,
                    'score_signed': signed_sum,
                    'score_abs': abs(signed_sum),
                    'score_alpha': normalized_attribution_alpha(signed_sum, denominator),
                    'members': members,
                }
            )
    results.sort(key=lambda item: abs(float(item.get('score_signed', 0.0))), reverse=True)
    return results
