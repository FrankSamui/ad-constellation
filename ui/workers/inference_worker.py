"""Background worker that prepares inference and display-space explanation payloads."""

from __future__ import annotations

import nibabel as nib
import numpy as np
from core.i18n import DEFAULT_LANGUAGE, tr
from PyQt5.QtCore import QThread, pyqtSignal

from utils.debug_utils import debug_log, error_log, warn_log
from utils.nii_utils import (
    PackedVoxelSet,
    backproject_roi_ids_to_native_masks,
    build_local_support_coords,
    clamp_voxel_coord,
    map_gm_coords_to_native_voxels_batch,
    map_packed_voxel_set_raw_to_display,
    pack_integer_voxel_coords,
    packed_voxel_set_centroid,
    project_atlas_support_to_native_voxel_set,
    validate_atlas_compatibility,
)


class InferenceCanceledError(RuntimeError):
    """Raised when the user cancels an active inference run."""



class InferenceWorker(QThread):
    """Execute case loading, model inference, explanation generation, and display-space mapping off the UI thread."""

    CASE_STAGE_START = 0
    NODE_DEBUG_SAMPLE_LIMIT = 10
    ROI_DEBUG_SAMPLE_LIMIT = 8
    NODE_SUPPORT_RADIUS = 1
    CASE_STAGE_END = 6
    INFERENCE_STAGE_START = 6
    INFERENCE_STAGE_END = 24
    ATLAS_STAGE_START = 24
    ATLAS_STAGE_END = 30
    EXPLANATION_STAGE_START = 30
    EXPLANATION_STAGE_END = 68
    MAPPING_STAGE_START = 68
    MAPPING_STAGE_END = 90

    progress_changed = pyqtSignal(int, str)
    finished_success = pyqtSignal()
    failed = pyqtSignal(str)
    canceled = pyqtSignal(str)

    def __init__(
        self,
        main_window: 'MainWindow',
        nii_path: str,
        *,
        model_path: str,
        model_key: str,
        analysis_precision_label: str,
        ig_repeats: int,
        ig_n_steps: int,
        classification_target: str,
        feature_overrides: dict[str, float] | None = None,
    ) -> None:
        super().__init__(main_window)
        self.main_window = main_window
        self.nii_path = nii_path
        self.model_path = model_path
        self.model_key = model_key
        self.analysis_precision_label = analysis_precision_label
        self.ig_repeats = int(ig_repeats)
        self.ig_n_steps = int(ig_n_steps)
        self.classification_target = str(classification_target)
        self.feature_overrides = dict(feature_overrides or {})
        self.result_loaded_case = None
        self.result_inference_result = None
        self.result_explanation_result = None
        self._cancel_requested = False

    def request_cancel(self) -> None:
        """Request cooperative cancellation at the next safe checkpoint."""
        self._cancel_requested = True

    def _check_cancel(self) -> None:
        if self._cancel_requested:
            raise InferenceCanceledError(self._t('inference_canceled_message'))

    def _t(self, key: str, **kwargs) -> str:
        language = getattr(self.main_window, 'language', DEFAULT_LANGUAGE)
        return tr(key, language, **kwargs)

    def _emit_scaled_progress(
        self,
        stage_start: int,
        stage_end: int,
        local_value: int | float,
        local_min: int | float,
        local_max: int | float,
        text: str,
    ) -> None:
        self._check_cancel()
        lower = float(local_min)
        upper = float(local_max)
        current = float(local_value)
        if upper <= lower:
            scaled = int(stage_end)
        else:
            ratio = (current - lower) / (upper - lower)
            ratio = min(max(ratio, 0.0), 1.0)
            scaled = int(round(stage_start + ratio * (stage_end - stage_start)))
        self.progress_changed.emit(int(scaled), str(text))
        self._check_cancel()

    def _serialize_voxel_set(self, voxel_set: PackedVoxelSet) -> dict:
        return {
            'flat_index': np.asarray(voxel_set.flat_index, dtype=np.int64),
            'shape': tuple(int(v) for v in voxel_set.shape[:3]),
            'bbox_min': tuple(int(v) for v in voxel_set.bbox_min[:3]),
            'bbox_max': tuple(int(v) for v in voxel_set.bbox_max[:3]),
        }

    def _build_node_support(self, atlas_array: np.ndarray, gm_coord: np.ndarray) -> np.ndarray:
        atlas = np.asarray(atlas_array)
        center = np.asarray(gm_coord, dtype=np.int64).reshape(-1)[:3]
        valid_atlas = np.asarray(atlas > 0, dtype=np.uint8)
        support = build_local_support_coords(center, atlas.shape[:3], radius=self.NODE_SUPPORT_RADIUS, validity_mask=valid_atlas)
        if support.size == 0:
            support = build_local_support_coords(center, atlas.shape[:3], radius=0, validity_mask=valid_atlas)
        if support.size == 0:
            support = np.asarray(center, dtype=np.int64).reshape(1, 3)
        return np.asarray(support, dtype=np.int64)

    def _project_node_highlights(self, loaded_case, atlas_array, explanation_result) -> tuple[list[dict], dict[int, PackedVoxelSet]]:
        nodes = list(explanation_result.gat_nodes)
        if not nodes:
            debug_log('[InferenceWorker] No significant GAT nodes were available for highlight projection.')
            return [], {}

        display_volume = getattr(self.main_window, 'native_volume_data', None)
        raw_shape = tuple(int(v) for v in loaded_case.native_array.shape[:3])
        display_shape = tuple(int(v) for v in getattr(display_volume, 'shape', raw_shape)[:3])
        spacing = np.asarray(getattr(display_volume, 'spacing', (1.0, 1.0, 1.0)), dtype=np.float64)
        total_nodes = len(nodes)
        atlas_shape = tuple(int(v) for v in np.asarray(atlas_array).shape[:3])
        display_nodes: list[dict] = []
        display_voxel_sets: dict[int, PackedVoxelSet] = {}
        raw_centroids = []
        display_centroids = []

        for node_index, node in enumerate(nodes, start=1):
            self._check_cancel()
            gm_coord = np.asarray(node.get('coord', [0, 0, 0]), dtype=np.int64).reshape(-1)[:3]
            gm_coord = np.clip(gm_coord, [0, 0, 0], np.asarray(atlas_shape, dtype=np.int64) - 1)
            atlas_support = self._build_node_support(atlas_array, gm_coord)
            native_voxel_set = project_atlas_support_to_native_voxel_set(
                atlas_support,
                loaded_case.y_array,
                loaded_case.native_affine,
                raw_shape,
            )
            if native_voxel_set.is_empty():
                continue
            if display_volume is not None and hasattr(display_volume, 'map_raw_indices_to_display_indices_batch'):
                display_voxel_set = map_packed_voxel_set_raw_to_display(native_voxel_set, display_volume)
            else:
                display_voxel_set = native_voxel_set
            if display_voxel_set.is_empty():
                continue

            native_centroid = packed_voxel_set_centroid(native_voxel_set)
            display_centroid = packed_voxel_set_centroid(display_voxel_set)
            if native_centroid is None or display_centroid is None:
                continue

            mapped_node = dict(node)
            mapped_node['gm_coord'] = [int(v) for v in gm_coord]
            mapped_node['native_raw_coord_float'] = [float(v) for v in native_centroid]
            mapped_node['coord'] = clamp_voxel_coord(display_centroid, display_shape)
            mapped_node['coord_float'] = [float(v) for v in display_centroid]
            mapped_node['display_coord'] = list(mapped_node['coord'])
            mapped_node['display_coord_float'] = list(mapped_node['coord_float'])
            mapped_node['display_coord_3d'] = [float((display_centroid[idx] + 0.5) * spacing[idx]) for idx in range(3)]
            mapped_node['atlas_support_size'] = int(atlas_support.shape[0])
            mapped_node['native_voxel_count'] = int(np.asarray(native_voxel_set.flat_index).size)
            mapped_node['display_voxel_count'] = int(np.asarray(display_voxel_set.flat_index).size)
            mapped_node['native_voxel_set'] = self._serialize_voxel_set(native_voxel_set)
            mapped_node['display_voxel_set'] = self._serialize_voxel_set(display_voxel_set)
            display_nodes.append(mapped_node)
            display_voxel_sets[int(mapped_node.get('node_index', len(display_nodes) - 1))] = display_voxel_set
            raw_centroids.append(np.asarray(native_centroid, dtype=np.float64))
            display_centroids.append(np.asarray(display_centroid, dtype=np.float64))

            self._emit_scaled_progress(
                self.MAPPING_STAGE_START,
                self.MAPPING_STAGE_START + 6,
                node_index,
                0,
                total_nodes,
                self._t('worker_projecting_node_masks_count', current=node_index, total=total_nodes),
            )

        if raw_centroids:
            raw_stack = np.vstack(raw_centroids)
            debug_log(
                '[InferenceWorker] Node native centroid range: '
                f'min={np.min(raw_stack, axis=0).tolist()} max={np.max(raw_stack, axis=0).tolist()} raw_shape={raw_shape}'
            )
        if display_centroids:
            display_stack = np.vstack(display_centroids)
            debug_log(
                '[InferenceWorker] Node display centroid range: '
                f'min={np.min(display_stack, axis=0).tolist()} max={np.max(display_stack, axis=0).tolist()} display_shape={display_shape}'
            )
        debug_log(
            '[InferenceWorker] Node highlight projection completed. '
            f'kept={len(display_nodes)}, total={total_nodes}, support_radius={self.NODE_SUPPORT_RADIUS}'
        )
        return display_nodes, display_voxel_sets

    def _project_node_highlights_to_gm(self, atlas_array, explanation_result) -> tuple[list[dict], dict[int, PackedVoxelSet]]:
        nodes = list(explanation_result.gat_nodes)
        if not nodes:
            return [], {}

        gm_volume = getattr(self.main_window, 'gm_volume_data', None)
        atlas_shape = tuple(int(v) for v in np.asarray(atlas_array).shape[:3])
        if gm_volume is None or not hasattr(gm_volume, 'map_raw_indices_to_display_indices_batch'):
            return [], {}
        display_shape = tuple(int(v) for v in getattr(gm_volume, 'shape', atlas_shape)[:3])
        spacing = np.asarray(getattr(gm_volume, 'spacing', (1.0, 1.0, 1.0)), dtype=np.float64)
        display_nodes: list[dict] = []
        display_voxel_sets: dict[int, PackedVoxelSet] = {}

        for node in nodes:
            self._check_cancel()
            gm_coord = np.asarray(node.get('coord', [0, 0, 0]), dtype=np.int64).reshape(-1)[:3]
            gm_coord = np.clip(gm_coord, [0, 0, 0], np.asarray(atlas_shape, dtype=np.int64) - 1)
            atlas_support = self._build_node_support(atlas_array, gm_coord)
            display_coords = gm_volume.map_raw_indices_to_display_indices_batch(atlas_support)
            display_voxel_set = pack_integer_voxel_coords(display_coords, display_shape)
            display_centroid = packed_voxel_set_centroid(display_voxel_set)
            if display_voxel_set.is_empty() or display_centroid is None:
                continue

            mapped_node = dict(node)
            mapped_node['gm_coord'] = [int(v) for v in gm_coord]
            mapped_node['coord'] = clamp_voxel_coord(display_centroid, display_shape)
            mapped_node['coord_float'] = [float(v) for v in display_centroid]
            mapped_node['display_coord'] = list(mapped_node['coord'])
            mapped_node['display_coord_float'] = list(mapped_node['coord_float'])
            mapped_node['display_coord_3d'] = [float((display_centroid[idx] + 0.5) * spacing[idx]) for idx in range(3)]
            mapped_node['atlas_support_size'] = int(atlas_support.shape[0])
            mapped_node['display_voxel_count'] = int(np.asarray(display_voxel_set.flat_index).size)
            mapped_node['display_voxel_set'] = self._serialize_voxel_set(display_voxel_set)
            display_nodes.append(mapped_node)
            display_voxel_sets[int(mapped_node.get('node_index', len(display_nodes) - 1))] = display_voxel_set

        debug_log(f'[InferenceWorker] GM-view node highlight projection completed. kept={len(display_nodes)}, total={len(nodes)}')
        return display_nodes, display_voxel_sets

    @staticmethod
    def _format_coord(values, precision: int = 3) -> str:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        clipped = array[:3]
        if clipped.size == 0:
            return '[]'
        pieces = []
        for value in clipped:
            if not np.isfinite(value):
                pieces.append('nan')
            elif abs(float(value) - round(float(value))) < 1e-6:
                pieces.append(str(int(round(float(value)))))
            else:
                pieces.append(f'{float(value):.{precision}f}')
        return '[' + ', '.join(pieces) + ']'

    @staticmethod
    def _mask_centroid(mask: np.ndarray) -> np.ndarray | None:
        coords = np.argwhere(np.asarray(mask) > 0)
        if coords.size == 0:
            return None
        return np.mean(coords.astype(np.float64), axis=0)

    def _log_mapping_diagnostics(self, atlas_array, explanation_result, native_roi_masks_raw: dict[int, np.ndarray], native_roi_masks_display: dict[int, np.ndarray]) -> None:
        display_nodes = list(getattr(explanation_result, 'display_gat_nodes', []) or [])
        if not display_nodes:
            debug_log('[InferenceWorker] Mapping diagnostics skipped because no display nodes are available.')
            return

        centroid_raw_cache: dict[int, np.ndarray] = {}
        centroid_display_cache: dict[int, np.ndarray] = {}
        for roi_id, mask in native_roi_masks_raw.items():
            centroid = self._mask_centroid(mask)
            if centroid is not None:
                centroid_raw_cache[int(roi_id)] = centroid
        for roi_id, mask in native_roi_masks_display.items():
            centroid = self._mask_centroid(mask)
            if centroid is not None:
                centroid_display_cache[int(roi_id)] = centroid

        atlas = np.asarray(atlas_array)
        raw_delta_samples = []
        display_delta_samples = []
        atlas_match_count = 0
        atlas_mismatch_count = 0
        roi_centroid_match_count = 0

        for node in display_nodes:
            gm_coord = np.asarray(node.get('gm_coord', node.get('coord', [0, 0, 0])), dtype=np.int64).reshape(-1)[:3]
            if gm_coord.size < 3:
                continue
            gm_coord = np.clip(gm_coord, [0, 0, 0], np.asarray(atlas.shape[:3]) - 1)
            atlas_label = int(atlas[int(gm_coord[0]), int(gm_coord[1]), int(gm_coord[2])])
            roi_id = int(node.get('roi_id', 0))
            if atlas_label == roi_id:
                atlas_match_count += 1
            else:
                atlas_mismatch_count += 1

            raw_centroid = centroid_raw_cache.get(roi_id)
            display_centroid = centroid_display_cache.get(roi_id)
            native_raw_coord = np.asarray(node.get('native_raw_coord_float', []), dtype=np.float64).reshape(-1)[:3]
            display_coord = np.asarray(node.get('display_coord_float', node.get('coord_float', [])), dtype=np.float64).reshape(-1)[:3]
            if raw_centroid is not None and native_raw_coord.size == 3 and np.all(np.isfinite(native_raw_coord)):
                raw_delta_samples.append(native_raw_coord - raw_centroid)
            if display_centroid is not None and display_coord.size == 3 and np.all(np.isfinite(display_coord)):
                roi_centroid_match_count += 1
                display_delta_samples.append(display_coord - display_centroid)

        total_nodes = len(display_nodes)
        debug_log(
            '[InferenceWorker] Node-vs-atlas ROI agreement: '
            f'matched={atlas_match_count}/{total_nodes}, mismatched={atlas_mismatch_count}/{total_nodes}'
        )
        if raw_delta_samples:
            raw_delta = np.asarray(raw_delta_samples, dtype=np.float64)
            debug_log(
                '[InferenceWorker] Node-vs-ROI raw centroid delta summary: '
                f'mean={self._format_coord(np.mean(raw_delta, axis=0))}, '
                f'median={self._format_coord(np.median(raw_delta, axis=0))}, '
                f'matched_rois={len(raw_delta_samples)}'
            )
        if display_delta_samples:
            display_delta = np.asarray(display_delta_samples, dtype=np.float64)
            debug_log(
                '[InferenceWorker] Node-vs-ROI display centroid delta summary: '
                f'mean={self._format_coord(np.mean(display_delta, axis=0))}, '
                f'median={self._format_coord(np.median(display_delta, axis=0))}, '
                f'matched_rois={roi_centroid_match_count}'
            )

        sample_nodes = sorted(display_nodes, key=lambda item: float(item.get('score_abs', 0.0)), reverse=True)[: self.NODE_DEBUG_SAMPLE_LIMIT]
        for sample_index, node in enumerate(sample_nodes, start=1):
            gm_coord = np.asarray(node.get('gm_coord', node.get('coord', [0, 0, 0])), dtype=np.int64).reshape(-1)[:3]
            gm_coord = np.clip(gm_coord, [0, 0, 0], np.asarray(atlas.shape[:3]) - 1)
            roi_id = int(node.get('roi_id', 0))
            atlas_label = int(atlas[int(gm_coord[0]), int(gm_coord[1]), int(gm_coord[2])])
            raw_centroid = centroid_raw_cache.get(roi_id)
            display_centroid = centroid_display_cache.get(roi_id)
            native_raw_coord = np.asarray(node.get('native_raw_coord_float', []), dtype=np.float64).reshape(-1)[:3]
            display_coord = np.asarray(node.get('display_coord_float', node.get('coord_float', [])), dtype=np.float64).reshape(-1)[:3]
            raw_delta_text = 'n/a'
            display_delta_text = 'n/a'
            if raw_centroid is not None and native_raw_coord.size == 3 and np.all(np.isfinite(native_raw_coord)):
                raw_delta_text = self._format_coord(native_raw_coord - raw_centroid)
            if display_centroid is not None and display_coord.size == 3 and np.all(np.isfinite(display_coord)):
                display_delta_text = self._format_coord(display_coord - display_centroid)
            debug_log(
                '[InferenceWorker] NodeMapSample '
                f'{sample_index}/{len(sample_nodes)}: '
                f'node={int(node.get("node_index", -1))}, roi={roi_id}, atlas_label_at_gm={atlas_label}, '
                f'gm={self._format_coord(gm_coord, precision=0)}, '
                f'native_raw={self._format_coord(native_raw_coord)}, '
                f'display={self._format_coord(display_coord)}, '
                f'roi_raw_centroid={self._format_coord(raw_centroid) if raw_centroid is not None else "n/a"}, '
                f'roi_display_centroid={self._format_coord(display_centroid) if display_centroid is not None else "n/a"}, '
                f'raw_delta={raw_delta_text}, display_delta={display_delta_text}'
            )

        roi_items = sorted(list(getattr(explanation_result, 'roi_items', []) or []), key=lambda item: abs(float(item.get('score_signed', 0.0))), reverse=True)
        roi_samples = roi_items[: self.ROI_DEBUG_SAMPLE_LIMIT]
        for sample_index, item in enumerate(roi_samples, start=1):
            roi_id = int(item.get('roi_id', 0))
            raw_mask = native_roi_masks_raw.get(roi_id)
            display_mask = native_roi_masks_display.get(roi_id)
            raw_centroid = centroid_raw_cache.get(roi_id)
            display_centroid = centroid_display_cache.get(roi_id)
            raw_voxels = int(np.count_nonzero(raw_mask)) if raw_mask is not None else 0
            display_voxels = int(np.count_nonzero(display_mask)) if display_mask is not None else 0
            debug_log(
                '[InferenceWorker] ROIMappingSample '
                f'{sample_index}/{len(roi_samples)}: '
                f'roi={roi_id}, score_signed={float(item.get("score_signed", 0.0)):.5f}, '
                f'raw_voxels={raw_voxels}, display_voxels={display_voxels}, '
                f'raw_centroid={self._format_coord(raw_centroid) if raw_centroid is not None else "n/a"}, '
                f'display_centroid={self._format_coord(display_centroid) if display_centroid is not None else "n/a"}'
            )

    def run(self) -> None:
        try:
            debug_log('[InferenceWorker] run() entered.')
            self._check_cancel()
            self.main_window.bundle_loader.configure(model_path=self.model_path, model_key=self.model_key)
            self.main_window.explanation_service.configure_precision(self.ig_repeats, self.ig_n_steps)
            debug_log('[InferenceWorker] Runtime bundle and explanation precision configured.')

            self.progress_changed.emit(self.CASE_STAGE_START, self._t('worker_loading_case_data'))
            debug_log(f'[InferenceWorker] Building case from native file: {self.nii_path}')
            loaded_case = self.main_window.case_loader.build_case(self.nii_path, feature_overrides=self.feature_overrides)
            self._check_cancel()
            debug_log('[InferenceWorker] Case data loaded successfully.')
            if self.main_window.native_volume_data is not None and getattr(self.main_window.native_volume_data, 'spacing', None) is not None:
                loaded_case.native_spacing = tuple(float(v) for v in self.main_window.native_volume_data.spacing)

            debug_log('[InferenceWorker] Starting model inference.')
            inference_result = self.main_window.inference_service.run_case(
                loaded_case,
                progress_callback=lambda value, key, params: self._emit_scaled_progress(
                    self.INFERENCE_STAGE_START,
                    self.INFERENCE_STAGE_END,
                    int(value),
                    5,
                    75,
                    self._t(str(key), **dict(params)),
                ),
                classification_target=self.classification_target,
            )
            self._check_cancel()
            debug_log('[InferenceWorker] Model inference completed.')
            bundle = inference_result.bundle

            self.progress_changed.emit(self.ATLAS_STAGE_START, self._t('worker_loading_atlas_template'))
            debug_log(f'[InferenceWorker] Loading atlas: {bundle.atlas_path}')
            atlas_image = nib.load(bundle.atlas_path)
            atlas_array = atlas_image.get_fdata(dtype=float)
            atlas_affine = np.asarray(atlas_image.affine, dtype=np.float64)
            validate_atlas_compatibility(loaded_case.gm_array, atlas_array, loaded_case.gm_affine, atlas_affine)
            debug_log('[InferenceWorker] Atlas compatibility validated.')

            debug_log('[InferenceWorker] Starting explanation analysis.')
            explanation_result = self.main_window.explanation_service.explain(
                inference_result,
                progress_callback=lambda value, key, params: self._emit_scaled_progress(
                    self.EXPLANATION_STAGE_START,
                    self.EXPLANATION_STAGE_END,
                    int(value),
                    78,
                    98,
                    self._t(str(key), **dict(params)),
                ),
                analysis_precision_label=self.analysis_precision_label,
            )
            self._check_cancel()
            debug_log('[InferenceWorker] Explanation analysis completed.')

            debug_log('[InferenceWorker] Projecting node highlight masks.')
            self.progress_changed.emit(self.MAPPING_STAGE_START, self._t('worker_projecting_node_masks'))
            explanation_result.display_gat_nodes, explanation_result.display_node_voxel_sets = self._project_node_highlights(loaded_case, atlas_array, explanation_result)
            explanation_result.gm_display_gat_nodes, explanation_result.gm_display_node_voxel_sets = self._project_node_highlights_to_gm(atlas_array, explanation_result)
            debug_log(f'[InferenceWorker] Node highlight projection finished. display_nodes={len(explanation_result.display_gat_nodes)} gm_display_nodes={len(explanation_result.gm_display_gat_nodes)}')

            roi_ids = [int(item.get('roi_id', 0)) for item in explanation_result.roi_items if int(item.get('roi_id', 0)) > 0]
            debug_log(f'[InferenceWorker] Applying deformation field to ROI overlays. roi_count={len(roi_ids)}')
            self.progress_changed.emit(self.MAPPING_STAGE_START + 4, self._t('worker_applying_deformation_roi'))
            native_roi_masks_raw = backproject_roi_ids_to_native_masks(
                atlas_array=np.asarray(atlas_array, dtype=np.int32),
                roi_ids=roi_ids,
                y_array=loaded_case.y_array,
                native_affine=loaded_case.native_affine,
                native_shape=loaded_case.native_array.shape[:3],
                progress_callback=lambda done, total, key, params: self._emit_scaled_progress(
                    self.MAPPING_STAGE_START + 4,
                    self.MAPPING_STAGE_START + 16,
                    done,
                    0,
                    max(total, 1),
                    self._t(str(key), **dict(params)),
                ),
            )
            debug_log(f'[InferenceWorker] ROI backprojection finished. native_roi_masks={len(native_roi_masks_raw)}')

            display_volume = getattr(self.main_window, 'native_volume_data', None)
            if display_volume is not None and hasattr(display_volume, 'reorient_array_raw_to_display'):
                mask_items = list(native_roi_masks_raw.items())
                total_masks = max(1, len(mask_items))
                native_roi_masks_display = {}
                for index, (roi_id, mask) in enumerate(mask_items, start=1):
                    self._check_cancel()
                    self._emit_scaled_progress(
                        self.MAPPING_STAGE_START + 16,
                        self.MAPPING_STAGE_END,
                        index - 1,
                        0,
                        total_masks,
                        self._t('worker_reorienting_roi', current=index - 1, total=total_masks),
                    )
                    native_roi_masks_display[int(roi_id)] = display_volume.reorient_array_raw_to_display(mask)
                self._emit_scaled_progress(
                    self.MAPPING_STAGE_START + 16,
                    self.MAPPING_STAGE_END,
                    total_masks,
                    0,
                    total_masks,
                    self._t('worker_reorienting_roi', current=total_masks, total=total_masks),
                )
                explanation_result.native_roi_masks = native_roi_masks_display
            else:
                explanation_result.native_roi_masks = native_roi_masks_raw

            gm_display_volume = getattr(self.main_window, 'gm_volume_data', None)
            gm_roi_masks_display = {}
            if gm_display_volume is not None and hasattr(gm_display_volume, 'reorient_array_raw_to_display'):
                for roi_id in roi_ids:
                    self._check_cancel()
                    roi_int = int(roi_id)
                    atlas_mask = np.asarray(np.asarray(atlas_array, dtype=np.int32) == roi_int, dtype=np.uint8)
                    if int(np.count_nonzero(atlas_mask)) <= 0:
                        continue
                    gm_roi_masks_display[roi_int] = gm_display_volume.reorient_array_raw_to_display(atlas_mask)
            explanation_result.gm_roi_masks = gm_roi_masks_display
            debug_log('[InferenceWorker] ROI display-space preparation finished.')

            self._log_mapping_diagnostics(atlas_array, explanation_result, native_roi_masks_raw, dict(getattr(explanation_result, 'native_roi_masks', {}) or {}))

            self.result_loaded_case = loaded_case
            self.result_inference_result = inference_result
            self.result_explanation_result = explanation_result
            self.progress_changed.emit(self.MAPPING_STAGE_END, self._t('worker_preparing_default_cluster'))
            debug_log('[InferenceWorker] Emitting finished_success signal without payload.')
            self.finished_success.emit()
            debug_log('[InferenceWorker] finished_success emission returned.')
        except InferenceCanceledError as exc:
            debug_log(f'[InferenceWorker] run() canceled: {exc}')
            self.canceled.emit(str(exc))
        except Exception as exc:
            error_log(f'[InferenceWorker] run() failed: {exc}')
            self.failed.emit(str(exc))
