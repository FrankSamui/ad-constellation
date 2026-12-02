"""Localization dedicated to text rendered inside native VTK viewports."""

from __future__ import annotations

from core.i18n import normalize_language


_VTK_TRANSLATIONS: dict[str, dict[str, str]] = {
    'en': {
        'zoom_factor': 'Zoom: {value:.2f}x',
        'legend_signal_intensity': 'Signal Intensity',
        'legend_volume': 'Volume',
        'legend_roi_attribution': 'ROI Attribution α (‰)',
        'legend_cluster_risk': 'Voxel Cluster Risk',
        'legend_voxel_attribution': 'Voxel Attribution α (‰)',
        'unknown_value': 'Unknown',
        'not_available': 'N/A',
        'result_alpha': 'α',
        'result_signed': 'signed value',
        'result_abs': 'abs',
        'no_category_tip': 'No significant whole-brain attribution findings',
        'cluster_tip_title': 'Voxel cluster {index}',
        'cluster_tip_nodes': 'Nodes: {count}',
        'cluster_tip_dominant_roi': 'Dominant ROI: {name}',
        'cluster_tip_similarity': 'Voxel cluster similarity: {value:.3f}',
        'cluster_tip_similarity_unavailable': 'Voxel cluster {index} similarity unavailable',
        'cluster_tip_predicted_label': 'Predicted label: {label}',
        'cluster_tip_predicted_confidence': 'Predicted confidence: {value:.3f}',
        'cluster_tip_macro_unavailable': 'Voxel cluster macro analysis is unavailable for the current settings.',
        'category_cortical_thickness': 'Cortical thickness',
        'category_white_matter_hyperintensity': 'White matter hyperintensity',
        'category_relative_gray_matter_volume': 'Relative gray matter volume',
        'category_relative_white_matter_volume': 'Relative white matter volume',
        'category_relative_csf_volume': 'Relative CSF volume',
        'category_total_surface_area': 'Total surface area',
        'category_csf_ptau181': 'CSF p-tau181',
        'category_csf_ptau181_abeta42': 'CSF p-tau181/Aβ42',
        'category_gray_matter_rois': 'Gray matter by ROIs',
        'category_white_matter_rois': 'White matter by ROIs',
    },
    'zh': {
        'zoom_factor': '缩放：{value:.2f}x',
        'legend_signal_intensity': '信号强度',
        'legend_volume': '体数据',
        'legend_roi_attribution': '脑区归因 α（‰）',
        'legend_cluster_risk': '体素簇风险',
        'legend_voxel_attribution': '体素归因 α（‰）',
        'unknown_value': '未知',
        'not_available': '不可用',
        'result_alpha': 'α',
        'result_signed': '有符号值',
        'result_abs': '绝对值',
        'no_category_tip': '未发现显著全脑归因结果',
        'cluster_tip_title': '体素簇 {index}',
        'cluster_tip_nodes': '节点数：{count}',
        'cluster_tip_dominant_roi': '主导脑区：{name}',
        'cluster_tip_similarity': '体素簇相似度：{value:.3f}',
        'cluster_tip_similarity_unavailable': '体素簇 {index} 的相似度不可用',
        'cluster_tip_predicted_label': '预测标签：{label}',
        'cluster_tip_predicted_confidence': '预测置信度：{value:.3f}',
        'cluster_tip_macro_unavailable': '当前设置下无法进行体素簇宏观分析。',
        'category_cortical_thickness': '皮层厚度',
        'category_white_matter_hyperintensity': '白质高信号',
        'category_relative_gray_matter_volume': '相对灰质体积',
        'category_relative_white_matter_volume': '相对白质体积',
        'category_relative_csf_volume': '相对脑脊液体积',
        'category_total_surface_area': '总表面积',
        'category_csf_ptau181': '脑脊液 p-tau181',
        'category_csf_ptau181_abeta42': '脑脊液 p-tau181/Aβ42',
        'category_gray_matter_rois': '脑区灰质',
        'category_white_matter_rois': '脑区白质',
    },
}

_CATEGORY_KEY_BY_CANONICAL_NAME = {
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
}

_LEGEND_KEYS = {
    'legend_signal_intensity',
    'legend_volume',
    'legend_roi_attribution',
    'legend_cluster_risk',
    'legend_voxel_attribution',
}


def vtk_tr(key: str, language: str, **kwargs) -> str:
    """Return text from the VTK-only translation table."""
    normalized_language = normalize_language(language)
    language_key = 'zh' if normalized_language.startswith('zh') else 'en'
    template = _VTK_TRANSLATIONS.get(language_key, _VTK_TRANSLATIONS['en']).get(key)
    if template is None:
        template = _VTK_TRANSLATIONS['en'].get(key, key)
    try:
        return template.format(**kwargs)
    except (KeyError, ValueError):
        return template


def vtk_localize_category(category: object, language: str) -> str:
    """Translate one canonical structural category for a VTK annotation."""
    canonical_name = str(category or '')
    key = _CATEGORY_KEY_BY_CANONICAL_NAME.get(canonical_name)
    if key is None:
        return canonical_name or vtk_tr('unknown_value', language)
    return vtk_tr(key, language)


def vtk_legend_key_from_text(value: object) -> str | None:
    """Resolve a known VTK legend key from either language or the key itself."""
    text = str(value or '').strip()
    if text in _LEGEND_KEYS:
        return text
    for translations in _VTK_TRANSLATIONS.values():
        for key in _LEGEND_KEYS:
            if text == translations.get(key):
                return key
    return None
