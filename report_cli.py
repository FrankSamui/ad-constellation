"""Run one CAT12 case and write an English PDF without opening the desktop UI."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.config import UI_DEFAULTS
from core.i18n import localize_error
from data.volume_data import VolumeData
from model_runtime.runtime_bundle import RuntimeBundleLoader
from services.case_loader import CaseLoaderService
from services.cluster_similarity_service import ClusterSimilarityService
from services.explanation_service import ExplanationService
from services.inference_service import InferenceService
from services.patient_report_service import PatientReportPayload, ReportAttributionItem, generate_patient_report_pdf
from services.report_render_process import ReportRenderJob, ReportVolumeSnapshot, capture_report_views
from utils.app_paths import APP_PATHS
from utils.cluster_combo import combo_key
from utils.nii_utils import (
    backproject_roi_ids_to_native_masks,
    build_local_support_coords,
    load_nii_array_and_affine,
    map_packed_voxel_set_raw_to_display,
    packed_voxel_set_centroid,
    project_atlas_support_to_native_voxel_set,
    validate_atlas_compatibility,
)
from visualization.overlay_constellation import ConstellationOverlayController


def attribution_items(items, label, confidence=lambda _: '', dominant_roi=lambda _: ''):
    ordered = sorted(items, key=lambda item: abs(float(item.get('score_alpha', 0))), reverse=True)
    return tuple(
        ReportAttributionItem(label(item), float(item.get('score_alpha', 0)), confidence(item), dominant_roi(item))
        for item in ordered[:8]
    )


def report_nodes(case, volume, atlas, nodes):
    native_shape = case.native_array.shape
    valid_atlas = atlas > 0
    for node in nodes:
        center = np.asarray(node['coord'], dtype=np.int64)
        support = build_local_support_coords(center, atlas.shape, radius=1, validity_mask=valid_atlas)
        if not support.size:
            support = center.reshape(1, 3)
        native_set = project_atlas_support_to_native_voxel_set(support, case.y_array, case.native_affine, native_shape)
        display_set = map_packed_voxel_set_raw_to_display(native_set, volume)
        center = packed_voxel_set_centroid(display_set)
        if center is not None:
            yield {
                **node,
                'coord': np.rint(center).astype(int).tolist(),
                'coord_float': center.tolist(),
                'display_voxel_set': {
                    'flat_index': display_set.flat_index,
                    'shape': display_set.shape,
                    'bbox_min': display_set.bbox_min,
                    'bbox_max': display_set.bbox_max,
                },
            }


def write_report(args):
    defaults = UI_DEFAULTS
    case_loader = CaseLoaderService()
    case_loader.load_excel(str(args.features))
    case = case_loader.build_case(str(args.nifti))
    bundles = RuntimeBundleLoader(str(args.model_dir), args.model_key)
    target = 'pMCI/sMCI' if args.model_dir.name.lower() == 'pmci_smci' else 'AD/MCI'
    result = InferenceService(bundles).run_case(case, classification_target=args.target or target)
    bundle = result.bundle
    explanation = ExplanationService(repeats=args.precision, n_steps=args.precision).explain(result)
    volume = VolumeData()
    volume.load_from_nii(case.native_path)
    atlas, atlas_affine = load_nii_array_and_affine(bundle.atlas_path)
    validate_atlas_compatibility(case.gm_array, atlas, case.gm_affine, atlas_affine)

    raw_masks = backproject_roi_ids_to_native_masks(
        atlas, [item['roi_id'] for item in explanation.roi_items],
        case.y_array, case.native_affine, case.native_array.shape,
    )
    masks = {key: volume.reorient_array_raw_to_display(mask) for key, mask in raw_masks.items()}
    nodes = list(report_nodes(case, volume, atlas, explanation.gat_nodes))
    overlay = ConstellationOverlayController()
    overlay.configure(result.explain_graph_payload, bundle.roi_label_map, display_spacing=volume.spacing)
    overlay.update_nodes(nodes)
    overlay.set_granularity(defaults.granularity_value)
    overlay.set_distance_limit(defaults.cluster_distance)
    overlay.set_min_cluster_nodes(defaults.min_cluster_nodes)
    clusters = overlay.build_cluster_records(subject=case.subject)
    similarity = ClusterSimilarityService(str(bundles.resolve_cluster_similarity_root(bundle.model_path)))
    combo = combo_key(defaults.granularity_value, defaults.cluster_distance)
    if clusters and similarity.has_bundle(bundle.model_key, combo):
        clusters = similarity.annotate_clusters(
            bundle.model_key, combo, clusters, classification_target=result.classification_target,
        )
    overlay.update_cluster_annotations(clusters)
    summaries = overlay.build_cluster_summaries()

    payload = PatientReportPayload(
        language='en',
        patient_name=args.patient_name or case.subject,
        patient_id=args.patient_id or case.subject,
        generated_at=datetime.now(),
        nifti_path=Path(case.native_path).name,
        nifti_shape=tuple(volume.source_shape),
        model_directory=Path(bundle.model_path).name,
        model_key=bundle.model_key,
        classification_result=result.predicted_label,
        confidence_label='Confidence',
        confidence_probability=result.confidence,
        roi_items=attribution_items(explanation.roi_items, lambda item: item['roi_name']),
        whole_brain_items=attribution_items(explanation.category_items, lambda item: item['category']),
        constellation_items=attribution_items(
            summaries,
            lambda item: f"Constellation {item['cluster_index']}",
            confidence=lambda item: (
                f"{item['cluster_predicted_confidence']:.3f}"
                if item.get('cluster_predicted_confidence') is not None else ''
            ),
            dominant_roi=lambda item: str(item.get('dominant_roi_name') or ''),
        ),
    )

    with TemporaryDirectory(prefix='ad_constellation_report_') as images:
        job = ReportRenderJob(
            volume=ReportVolumeSnapshot(
                volume.display_array, volume.spacing, defaults.contrast_value, volume.shape, volume.source_shape,
            ),
            language='en',
            color_preset=defaults.color_preset,
            opacity_scale=defaults.opacity_scale,
            smoothing_enabled=defaults.smoothing_enabled,
            roi_items=explanation.roi_items,
            roi_masks=masks,
            atlas_path=bundle.atlas_path,
            roi_label_map=bundle.roi_label_map,
            graph_payload=result.explain_graph_payload,
            graph_nodes=nodes,
            cluster_annotations=clusters,
            granularity=defaults.granularity_value,
            distance_limit=defaults.cluster_distance,
            min_cluster_nodes=defaults.min_cluster_nodes,
            roi_brightness=defaults.roi_brightness_scale / 100,
            constellation_brightness=defaults.constellation_brightness_scale / 100,
            report_payload=payload,
            output_pdf_path=str(args.output),
            image_output_directory=images,
        )
        captures = capture_report_views(job)
        payload = replace(payload, **{f'{key}_image_path': value for key, value in captures.items()})
        generate_patient_report_pdf(payload, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nifti', required=True, type=Path, help='Original T1 NIfTI beside its CAT12 outputs')
    parser.add_argument('--features', required=True, type=Path, help='XLSX workbook with one matching subject row')
    parser.add_argument('--output', required=True, type=Path, help='Destination PDF')
    parser.add_argument('--model-dir', type=Path, default=APP_PATHS.model_dir / 'pmci_smci')
    parser.add_argument('--model-key', default='gat_1024')
    parser.add_argument('--target', choices=('pMCI/sMCI', 'AD/MCI'), help='Classification target for a custom bundle')
    parser.add_argument('--precision', type=int, choices=(16, 32, 64), default=32, help='Integrated gradients repeats and steps')
    parser.add_argument('--patient-name')
    parser.add_argument('--patient-id')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.pdf':
        parser.error('--output must end in .pdf')
    if args.output.exists():
        parser.error('--output already exists')
    try:
        write_report(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'{localize_error(exc, "en")}\n')


if __name__ == '__main__':
    main()

