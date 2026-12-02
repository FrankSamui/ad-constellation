from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import time
import numpy as np
from utils.vtk_compat import vtk
from core.i18n import DEFAULT_LANGUAGE, normalize_language
from visualization.vtk_localization import vtk_tr
from ui.styled_text import StyledTextLine
from utils.classification_targets import is_negative_binary_label, is_positive_binary_label
from utils.debug_utils import debug_log, warn_log
from utils.nii_utils import PackedVoxelSet, map_packed_voxel_set_raw_to_display, packed_voxel_set_centroid, packed_voxel_set_to_cropped_mask, union_packed_voxel_sets, unpack_packed_voxel_set
from utils.vtk_utils import numpy_to_vtk_data_array

from visualization.color_maps import sample_constellation_rgba_signed, sample_constellation_risk_rgba_signed
from visualization.leiden_cluster import LeidenClusterer


class ConstellationOverlayController:
    """Builds node-edge-cluster overlays for significant graph nodes."""

    def __init__(self, *, language: str = DEFAULT_LANGUAGE) -> None:
        self.language = normalize_language(language)
        self.enabled = False
        self.node_items: List[dict] = []
        self.distance_limit = 12.0
        self.min_cluster_nodes = 5
        self.granularity_value = 2
        self.brightness = 5.0
        self.edge_index: Optional[np.ndarray] = None
        self.family_edge_weight: Optional[np.ndarray] = None
        self.roi_label_map: dict = {}
        self._actors: List[vtk.vtkProp] = []
        self._clusterer = LeidenClusterer(distance_limit=self.distance_limit, min_cluster_nodes=self.min_cluster_nodes, granularity_value=self.granularity_value)
        self._clusters_cache: Optional[List[List[dict]]] = None
        self._cluster_annotations: List[dict] = []
        self._signed_range_cache: Optional[tuple[float, float]] = None
        self._alpha_range_cache: Optional[tuple[float, float]] = None
        self._hover_text_by_actor_key: dict[str, tuple[StyledTextLine, ...]] = {}
        self._hover_summary_by_actor_key: dict[str, dict] = {}
        self._raw_payload: Dict[str, object] = {}
        self._cluster_edge_lookup_cache: Optional[Dict[Tuple[int, int], float]] = None
        self._cluster_records_cache: Optional[List[dict]] = None
        self._cluster_records_subject: str = ''
        self._max_family_edge_weight_cache: float = 1.0
        self._display_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._display_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._slice_cache: dict[tuple, np.ndarray] = {}
        self._slice_primitives_cache: dict[tuple, dict] = {}
        self._surface_proxy_slice_cache: dict[tuple, dict] = {}
        self._cluster_voxel_union_cache: dict[tuple[int, ...], PackedVoxelSet] = {}
        self._clip_bounds: Optional[tuple[float, float, float, float, float, float]] = None
        self._clip_planes: list[vtk.vtkPlane] = []
        self._clip_attached_mapper_keys: set[str] = set()
        self._cluster_actor_cache: dict[tuple, list[vtk.vtkActor]] = {}
        self._packed_coords_cache: dict[int, np.ndarray] = {}
        self._interaction_preview_active = False


    def set_language(self, language: str) -> None:
        """Refresh localized cluster text without discarding geometry caches."""
        self.language = normalize_language(language)
        self._hover_text_by_actor_key = {
            actor_key: self._build_hover_text(summary)
            for actor_key, summary in self._hover_summary_by_actor_key.items()
        }
        self._slice_primitives_cache = {}
        self._surface_proxy_slice_cache = {}

    def _clear_slice_caches(self) -> None:
        self._slice_cache = {}
        self._slice_primitives_cache = {}
        self._surface_proxy_slice_cache = {}
        self._cluster_voxel_union_cache = {}
        self._packed_coords_cache = {}

    @staticmethod
    def _slice_index_for_orientation(orientation: str, cursor_ijk: tuple[int, int, int]) -> int:
        axis = {'sagittal': 0, 'coronal': 1, 'axial': 2}.get(str(orientation).lower(), 2)
        return int(cursor_ijk[axis])

    def _cluster_slice_signature(self, summaries: Iterable[dict]) -> tuple:
        return tuple(
            (
                int(summary.get('cluster_index', -1)),
                int(summary.get('node_count', 0)),
                round(float(summary.get('score_alpha', 0.0)), 6),
            )
            for summary in summaries
        )

    @staticmethod
    def _mapper_key(mapper: object | None) -> str:
        if mapper is None:
            return ''
        if hasattr(mapper, 'GetAddressAsString'):
            return mapper.GetAddressAsString('vtkMapper')
        return str(id(mapper))

    def _ensure_clip_planes(self) -> list[vtk.vtkPlane]:
        if len(self._clip_planes) == 6:
            return self._clip_planes
        normals = (
            (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
        )
        self._clip_planes = []
        for normal in normals:
            plane = vtk.vtkPlane()
            plane.SetNormal(*normal)
            self._clip_planes.append(plane)
        return self._clip_planes

    def _update_clip_plane_origins(self) -> None:
        if self._clip_bounds is None:
            return
        x_min, x_max, y_min, y_max, z_min, z_max = [float(v) for v in self._clip_bounds]
        origins = (
            (x_min, 0.0, 0.0), (x_max, 0.0, 0.0),
            (0.0, y_min, 0.0), (0.0, y_max, 0.0),
            (0.0, 0.0, z_min), (0.0, 0.0, z_max),
        )
        for plane, origin in zip(self._ensure_clip_planes(), origins):
            plane.SetOrigin(*origin)

    def set_clip_bounds(self, clip_bounds: Optional[tuple[float, float, float, float, float, float]]) -> None:
        self._clip_bounds = None if clip_bounds is None else tuple(float(v) for v in clip_bounds)
        if self._clip_bounds is None:
            for actors in self._cluster_actor_cache.values():
                for actor in actors:
                    mapper = actor.GetMapper() if actor is not None else None
                    if mapper is not None and hasattr(mapper, 'RemoveAllClippingPlanes'):
                        mapper.RemoveAllClippingPlanes()
            self._clip_attached_mapper_keys.clear()
            return
        self._update_clip_plane_origins()

    def _apply_mapper_clip_bounds(self, actor: vtk.vtkActor) -> None:
        mapper = actor.GetMapper() if actor is not None else None
        if mapper is None or self._clip_bounds is None:
            return
        mapper_key = self._mapper_key(mapper)
        if mapper_key in self._clip_attached_mapper_keys:
            return
        if hasattr(mapper, 'RemoveAllClippingPlanes'):
            mapper.RemoveAllClippingPlanes()
        for plane in self._ensure_clip_planes():
            mapper.AddClippingPlane(plane)
        self._clip_attached_mapper_keys.add(mapper_key)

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

    @staticmethod
    def _to_numpy(value, dtype=None):
        if value is None:
            return None
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        array = np.asarray(value, dtype=dtype)
        return array

    def configure(self, explain_graph_payload: Optional[dict], roi_label_map: dict, display_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0), display_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        explain_graph_payload = explain_graph_payload or {}
        edge_index = self._to_numpy(explain_graph_payload.get('edge_index'), dtype=np.int64)
        if edge_index is not None and edge_index.ndim == 2 and edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
            edge_index = edge_index.T
        self.edge_index = edge_index
        self.family_edge_weight = None
        self.roi_label_map = self._normalize_roi_label_map(roi_label_map)
        self._display_spacing = tuple(float(v) for v in display_spacing[:3])
        self._display_origin = tuple(float(v) for v in display_origin[:3])
        self._raw_payload = {
            'graph_encoder_type': str(explain_graph_payload.get('graph_encoder_type', 'gcn')).lower().strip(),
            'base_edge_attr': self._to_numpy(explain_graph_payload.get('base_edge_attr'), dtype=np.float32),
            'effective_edge_weight': self._to_numpy(explain_graph_payload.get('effective_edge_weight'), dtype=np.float32),
            'attention_payload': explain_graph_payload.get('attention_payload') or {},
            'relation_payload': explain_graph_payload.get('relation_payload') or {},
        }
        self._actors = []
        self._hover_text_by_actor_key = {}
        self._hover_summary_by_actor_key = {}
        self._clusters_cache = None
        self._cluster_annotations = []
        self._signed_range_cache = None
        self._alpha_range_cache = None
        self._cluster_edge_lookup_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ''
        self._max_family_edge_weight_cache = 1.0
        self._cluster_actor_cache = {}
        self._clip_planes = []
        self._clip_attached_mapper_keys = set()
        self._clear_slice_caches()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def set_interaction_preview(self, active: bool) -> None:
        active_value = bool(active)
        if self._interaction_preview_active == active_value:
            return
        self._interaction_preview_active = active_value
        visible = not self._interaction_preview_active
        for actor in self._actors:
            actor.SetVisibility(visible)

    def set_distance_limit(self, value: float) -> None:
        self.distance_limit = float(value)
        self._clusterer.distance_limit = self.distance_limit
        self._clusters_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ''
        self._cluster_actor_cache = {}
        self._clear_slice_caches()

    def set_min_cluster_nodes(self, value: int) -> None:
        self.min_cluster_nodes = int(value)
        self._clear_slice_caches()

    def set_granularity(self, value: int) -> None:
        self.granularity_value = int(max(1, min(5, value)))
        self._clusterer.set_granularity(self.granularity_value)
        self._clusters_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ''
        self._cluster_actor_cache = {}
        self._clear_slice_caches()

    def set_brightness(self, value: float) -> None:
        self.brightness = max(0.2, float(value))
        self._cluster_actor_cache = {}
        self._clear_slice_caches()

    def update_nodes(self, node_items: Iterable[dict]) -> None:
        self.node_items = list(node_items)
        self.family_edge_weight = self._compute_family_edge_weight()
        self._clusters_cache = None
        self._cluster_annotations = []
        self._signed_range_cache = None
        self._alpha_range_cache = None
        self._hover_text_by_actor_key = {}
        self._hover_summary_by_actor_key = {}
        self._cluster_edge_lookup_cache = None
        self._cluster_records_cache = None
        self._cluster_records_subject = ''
        self._cluster_actor_cache = {}
        self._clear_slice_caches()
        if self.family_edge_weight is not None and np.size(self.family_edge_weight) > 0:
            self._max_family_edge_weight_cache = float(max(np.max(self.family_edge_weight), 1e-6))
        else:
            self._max_family_edge_weight_cache = 1.0

    def update_cluster_annotations(self, cluster_records: Iterable[dict]) -> None:
        self._cluster_annotations = self._bind_cluster_annotations_to_current_nodes(cluster_records)
        self._cluster_actor_cache = {}
        self._clear_slice_caches()

    def _bind_cluster_annotations_to_current_nodes(self, cluster_records: Iterable[dict]) -> List[dict]:
        bound_records: List[dict] = []
        node_lookup: Dict[int, dict] = {
            int(item.get('node_index', -1)): dict(item)
            for item in self.node_items
            if isinstance(item, dict) and int(item.get('node_index', -1)) >= 0
        }
        for record in cluster_records:
            if not isinstance(record, dict):
                continue
            bound_record = dict(record)
            source_nodes = record.get('nodes')
            if isinstance(source_nodes, list):
                rebound_nodes: List[dict] = []
                for source_node in source_nodes:
                    if not isinstance(source_node, dict):
                        continue
                    node_index = int(source_node.get('node_index', -1))
                    current_node = node_lookup.get(node_index)
                    rebound_nodes.append(dict(current_node) if current_node is not None else dict(source_node))
                bound_record['nodes'] = rebound_nodes
                if rebound_nodes:
                    display_coords = np.asarray([self._display_coord(item) for item in rebound_nodes], dtype=np.float32)
                    gm_coords = np.asarray([item.get('gm_coord', item.get('coord', [0.0, 0.0, 0.0])) for item in rebound_nodes], dtype=np.float32)
                    signed_scores = [float(item.get('score_signed', 0.0)) for item in rebound_nodes]
                    alpha_scores = [float(item.get('score_alpha', 0.0)) for item in rebound_nodes]
                    bound_record['display_center'] = [float(v) for v in np.mean(display_coords, axis=0)]
                    bound_record['center'] = [float(v) for v in np.mean(gm_coords, axis=0)]
                    bound_record['mean_signed_score'] = float(np.mean(signed_scores))
                    bound_record['score_signed_sum'] = float(np.sum(signed_scores))
                    bound_record['score_alpha'] = float(np.sum(alpha_scores))
            bound_records.append(bound_record)
        return bound_records

    def clear(self, renderer: Optional[vtk.vtkRenderer] = None) -> None:
        if renderer is not None:
            for actor in self._actors:
                renderer.RemoveActor(actor)
        self._actors = []
        self._hover_text_by_actor_key = {}
        self._hover_summary_by_actor_key = {}

    def refresh(self, renderer: Optional[vtk.vtkRenderer]) -> None:
        started = time.perf_counter()
        if renderer is None:
            warn_log('[Constellation] Refresh skipped because renderer is None.')
            return
        debug_log(f'[Constellation] Refresh requested. enabled={self.enabled}, node_count={len(self.node_items)}')
        self.clear(renderer)
        if not self.enabled or not self.node_items:
            debug_log('[Constellation] Refresh finished without rendering because overlay is disabled or empty.')
            return
        summaries = self._render_cluster_records()
        debug_log(f'[Constellation] Cluster summary count={len(summaries)}')
        for summary in summaries:
            cluster_index = int(summary.get('cluster_index', -1))
            node_count = int(summary.get('node_count', 0))
            cache_key = self._cluster_actor_cache_key(summary)
            cluster_actors = self._cluster_actor_cache.get(cache_key)
            if cluster_actors is None:
                debug_log(f'[Constellation] Building actors for cluster={cluster_index}, nodes={node_count}')
                cluster_actors = self._build_cluster_actors(summary)
                self._cluster_actor_cache[cache_key] = list(cluster_actors)
                debug_log(f'[Constellation] Built {len(cluster_actors)} actor(s) for cluster={cluster_index}')
            for actor in cluster_actors:
                self._apply_mapper_clip_bounds(actor)
                self._attach_hover(actor, summary)
                actor.SetVisibility(not self._interaction_preview_active)
                renderer.AddActor(actor)
            self._actors.extend(cluster_actors)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        debug_log(f'[Constellation] Refresh completed. Render actor count={len(self._actors)} elapsed_ms={elapsed_ms:.1f}')

    def get_slice_primitives(self, orientation: str, cursor_ijk: tuple[int, int, int], thickness: float = 0.75) -> dict:
        if not self.enabled or not self.node_items:
            return {'nodes': [], 'edges': [], 'hulls': []}

        fixed_axis = {'sagittal': 0, 'coronal': 1, 'axial': 2}.get(str(orientation).lower(), 2)
        slice_index = float(cursor_ijk[fixed_axis])
        summaries = self._render_cluster_records()
        cluster_signature = self._cluster_slice_signature(summaries)
        cache_key = (
            str(orientation),
            int(self._slice_index_for_orientation(orientation, cursor_ijk)),
            round(float(thickness), 3),
            round(float(self.brightness), 3),
            cluster_signature,
        )
        cached = self._slice_primitives_cache.get(cache_key)
        if cached is not None:
            return {
                'nodes': [dict(item) for item in cached.get('nodes', [])],
                'edges': [dict(item) for item in cached.get('edges', [])],
                'hulls': [dict(item) for item in cached.get('hulls', [])],
            }

        max_abs = self._max_abs_score()
        alpha_max_abs = self._alpha_max_abs()
        max_edge_weight = max(float(self._max_family_edge_weight_cache), 1e-6)
        result = {'nodes': [], 'edges': [], 'hulls': []}

        for summary in summaries:
            cluster = self._record_nodes(summary)
            if not cluster:
                continue

            cluster_index = int(summary.get('cluster_index', -1))
            hover_text = self._build_hover_text(summary)
            cluster_rgba = self._cluster_visual_rgba(summary)
            cluster_rgba_uint8 = (
                int(max(0, min(255, round(cluster_rgba[0] * 255.0)))),
                int(max(0, min(255, round(cluster_rgba[1] * 255.0)))),
                int(max(0, min(255, round(cluster_rgba[2] * 255.0)))),
                int(max(72, min(255, round(cluster_rgba[3] * 255.0)))),
            )

            plane_node_lookup: Dict[int, tuple[list[float], dict]] = {}
            for node in cluster:
                coord = np.asarray(self._display_coord(node), dtype=np.float32)
                if coord.size < 3:
                    continue
                if abs(float(coord[fixed_axis]) - slice_index) > float(thickness):
                    continue
                node_rgba = sample_constellation_rgba_signed(float(node.get('score_alpha', 0.0)), alpha_max_abs, self.brightness)
                node_rgba_uint8 = (
                    int(max(0, min(255, round(node_rgba[0] * 255.0)))),
                    int(max(0, min(255, round(node_rgba[1] * 255.0)))),
                    int(max(0, min(255, round(node_rgba[2] * 255.0)))),
                    int(max(80, min(255, round(node_rgba[3] * 255.0)))),
                )
                radius = 2.2 + 2.8 * max(0.0, min(1.0, float(node.get('score_abs', 0.0)) / max_abs))
                coord_list = [float(coord[0]), float(coord[1]), float(coord[2])]
                node_index = int(node.get('node_index', -1))
                if node_index >= 0:
                    plane_node_lookup[node_index] = (coord_list, dict(node))
                result['nodes'].append({
                    'coord': coord_list,
                    'rgba': node_rgba_uint8,
                    'radius': radius,
                    'cluster_index': cluster_index,
                    'hover_text': hover_text,
                    'tip_text': self._build_tip_text(summary),
                })

            edges = self._record_edges(summary)
            family_density = max(0.0, min(1.0, float(summary.get('family_density', 0.0))))
            rendered_pairs = set()
            for edge in edges:
                src = int(edge.get('src', -1))
                dst = int(edge.get('dst', -1))
                pair = tuple(sorted((src, dst)))
                if pair[0] == pair[1] or pair in rendered_pairs:
                    continue
                rendered_pairs.add(pair)
                src_payload = plane_node_lookup.get(src)
                dst_payload = plane_node_lookup.get(dst)
                if src_payload is None or dst_payload is None:
                    continue
                family_weight = max(0.0, float(edge.get('family_weight', 0.0)))
                if family_weight <= 0.0:
                    continue
                weight_ratio = max(0.0, min(1.0, family_weight / max_edge_weight))
                result['edges'].append({
                    'coord_a': list(src_payload[0]),
                    'coord_b': list(dst_payload[0]),
                    'rgba': cluster_rgba_uint8,
                    'width': 1.6 + 2.6 * max(family_density, weight_ratio),
                    'cluster_index': cluster_index,
                    'hover_text': hover_text,
                    'tip_text': self._build_tip_text(summary),
                })

        cached_result = {
            'nodes': [dict(item) for item in result['nodes']],
            'edges': [dict(item) for item in result['edges']],
            'hulls': [dict(item) for item in result['hulls']],
        }
        self._slice_primitives_cache[cache_key] = cached_result
        return {
            'nodes': [dict(item) for item in cached_result['nodes']],
            'edges': [dict(item) for item in cached_result['edges']],
            'hulls': [dict(item) for item in cached_result['hulls']],
        }

    def get_surface_proxy_slice_payload(self, orientation: str, cursor_ijk: tuple[int, int, int], thickness: float = 0.75) -> dict:
        if not self.enabled or not self.node_items:
            return {
                'rgba': None,
                'hit_map': None,
                'cluster_tip_text_by_id': {},
                'cluster_hover_text_by_id': {},
                'primitives': {'nodes': [], 'edges': [], 'hulls': []},
            }

        summaries = self._render_cluster_records()
        if not summaries:
            return {
                'rgba': None,
                'hit_map': None,
                'cluster_tip_text_by_id': {},
                'cluster_hover_text_by_id': {},
                'primitives': {'nodes': [], 'edges': [], 'hulls': []},
            }

        cluster_signature = self._cluster_slice_signature(summaries)
        slice_index = self._slice_index_for_orientation(orientation, cursor_ijk)
        cache_key = (
            str(orientation),
            int(slice_index),
            round(float(thickness), 3),
            round(float(self.brightness), 3),
            cluster_signature,
        )
        cached = self._surface_proxy_slice_cache.get(cache_key)
        if cached is not None:
            rgba = cached.get('rgba')
            hit_map = cached.get('hit_map')
            return {
                'rgba': None if rgba is None else np.asarray(rgba, dtype=np.uint8),
                'hit_map': None if hit_map is None else np.asarray(hit_map, dtype=np.int32),
                'cluster_tip_text_by_id': dict(cached.get('cluster_tip_text_by_id', {})),
                'cluster_hover_text_by_id': dict(cached.get('cluster_hover_text_by_id', {})),
                'primitives': {
                    'nodes': [dict(item) for item in cached.get('primitives', {}).get('nodes', [])],
                    'edges': [dict(item) for item in cached.get('primitives', {}).get('edges', [])],
                    'hulls': [dict(item) for item in cached.get('primitives', {}).get('hulls', [])],
                },
            }

        primitives = self.get_slice_primitives(orientation, cursor_ijk, thickness=thickness)
        rgba = self.get_slice_rgba(orientation, cursor_ijk)
        cluster_tip_text_by_id: dict[int, str] = {}
        cluster_hover_text_by_id: dict[int, tuple[StyledTextLine, ...]] = {}

        reference_shape = None
        for summary in summaries:
            voxel_set = self._cluster_display_voxel_set(summary)
            if voxel_set is not None:
                reference_shape = tuple(int(v) for v in voxel_set.shape[:3])
                break

        hit_map = None
        if reference_shape is not None:
            orientation_value = str(orientation).lower()
            if orientation_value == 'axial':
                hit_shape = (reference_shape[1], reference_shape[0])
            elif orientation_value == 'coronal':
                hit_shape = (reference_shape[2], reference_shape[0])
            else:
                hit_shape = (reference_shape[2], reference_shape[1])
            hit_map = np.zeros(hit_shape, dtype=np.int32)
            alpha_strength = np.zeros(hit_shape, dtype=np.uint8)
            for summary in summaries:
                cluster_index = int(summary.get('cluster_index', -1))
                if cluster_index <= 0:
                    continue
                voxel_set = self._cluster_display_voxel_set(summary)
                if voxel_set is None or voxel_set.is_empty():
                    continue
                slice_mask = self._slice_mask_from_voxel_set(voxel_set, orientation, cursor_ijk)
                if slice_mask.size == 0 or not np.any(slice_mask):
                    continue
                cluster_rgba = self._cluster_visual_rgba(summary)
                cluster_alpha = int(max(72, min(255, round(cluster_rgba[3] * 255.0))))
                update_mask = np.logical_and(slice_mask.astype(bool), cluster_alpha >= alpha_strength)
                if np.any(update_mask):
                    hit_map[update_mask] = cluster_index
                    alpha_strength[update_mask] = cluster_alpha
                cluster_tip_text_by_id[cluster_index] = self._build_tip_text(summary)
                cluster_hover_text_by_id[cluster_index] = self._build_hover_text(summary)

        cached_payload = {
            'rgba': None if rgba is None else np.asarray(rgba, dtype=np.uint8),
            'hit_map': None if hit_map is None else np.asarray(hit_map, dtype=np.int32),
            'cluster_tip_text_by_id': dict(cluster_tip_text_by_id),
            'cluster_hover_text_by_id': dict(cluster_hover_text_by_id),
            'primitives': {
                'nodes': [dict(item) for item in primitives.get('nodes', [])],
                'edges': [dict(item) for item in primitives.get('edges', [])],
                'hulls': [dict(item) for item in primitives.get('hulls', [])],
            },
        }
        self._surface_proxy_slice_cache[cache_key] = cached_payload
        return {
            'rgba': None if cached_payload['rgba'] is None else np.asarray(cached_payload['rgba'], dtype=np.uint8),
            'hit_map': None if cached_payload['hit_map'] is None else np.asarray(cached_payload['hit_map'], dtype=np.int32),
            'cluster_tip_text_by_id': dict(cached_payload['cluster_tip_text_by_id']),
            'cluster_hover_text_by_id': dict(cached_payload['cluster_hover_text_by_id']),
            'primitives': {
                'nodes': [dict(item) for item in cached_payload['primitives']['nodes']],
                'edges': [dict(item) for item in cached_payload['primitives']['edges']],
                'hulls': [dict(item) for item in cached_payload['primitives']['hulls']],
            },
        }

    def get_slice_rgba(self, orientation: str, cursor_ijk: tuple[int, int, int]) -> Optional[np.ndarray]:
        if not self.enabled or not self.node_items:
            return None

        summaries = self._render_cluster_records()
        if not summaries:
            return None
        cluster_signature = self._cluster_slice_signature(summaries)
        slice_index = self._slice_index_for_orientation(orientation, cursor_ijk)
        cache_key = (str(orientation), int(slice_index), round(float(self.brightness), 3), cluster_signature)
        cached = self._slice_cache.get(cache_key)
        if cached is not None:
            return np.asarray(cached, dtype=np.uint8)

        reference_shape = None
        for summary in summaries:
            voxel_set = self._cluster_display_voxel_set(summary)
            if voxel_set is not None:
                reference_shape = tuple(int(v) for v in voxel_set.shape[:3])
                break
        if reference_shape is None:
            return None

        if orientation == 'axial':
            overlay_shape = (reference_shape[1], reference_shape[0], 4)
        elif orientation == 'coronal':
            overlay_shape = (reference_shape[2], reference_shape[0], 4)
        else:
            overlay_shape = (reference_shape[2], reference_shape[1], 4)
        overlay = np.zeros(overlay_shape, dtype=np.uint8)

        for summary in summaries:
            voxel_set = self._cluster_display_voxel_set(summary)
            if voxel_set is None or voxel_set.is_empty():
                continue
            slice_mask = self._slice_mask_from_voxel_set(voxel_set, orientation, cursor_ijk)
            if slice_mask.size == 0 or not np.any(slice_mask):
                continue
            rgba = self._cluster_visual_rgba(summary)
            rgba_uint8 = np.array([
                int(max(0, min(255, round(rgba[0] * 255.0)))),
                int(max(0, min(255, round(rgba[1] * 255.0)))),
                int(max(0, min(255, round(rgba[2] * 255.0)))),
                int(max(0, min(255, round(rgba[3] * 255.0)))),
            ], dtype=np.uint8)
            overlay[slice_mask.astype(bool)] = rgba_uint8

        self._slice_cache[cache_key] = np.asarray(overlay, dtype=np.uint8)
        return overlay

    @staticmethod
    def _orientation_plane_coords(orientation: str, coord: object) -> tuple[float, float, float]:
        values = np.asarray(coord, dtype=np.float32).reshape(-1)
        x_val = float(values[0]) if values.size > 0 else 0.0
        y_val = float(values[1]) if values.size > 1 else 0.0
        z_val = float(values[2]) if values.size > 2 else 0.0
        orientation = str(orientation).lower()
        if orientation == 'axial':
            return x_val, y_val, z_val
        if orientation == 'coronal':
            return x_val, z_val, y_val
        return y_val, z_val, x_val

    @classmethod
    def _convex_hull_points(cls, orientation: str, coords: Iterable[object]) -> List[list[float]]:
        plane_points = []
        for coord in coords:
            u_val, v_val, fixed_val = cls._orientation_plane_coords(orientation, coord)
            plane_points.append((u_val, v_val, fixed_val))
        if len(plane_points) < 3:
            return []

        unique_uv = []
        seen = set()
        for u_val, v_val, fixed_val in plane_points:
            key = (round(float(u_val), 4), round(float(v_val), 4))
            if key in seen:
                continue
            seen.add(key)
            unique_uv.append((float(u_val), float(v_val), float(fixed_val)))
        if len(unique_uv) < 3:
            return []

        def cross(o_pt, a_pt, b_pt):
            return (a_pt[0] - o_pt[0]) * (b_pt[1] - o_pt[1]) - (a_pt[1] - o_pt[1]) * (b_pt[0] - o_pt[0])

        sorted_pts = sorted(unique_uv, key=lambda item: (item[0], item[1]))
        lower = []
        for point in sorted_pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)
        upper = []
        for point in reversed(sorted_pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)
        hull = lower[:-1] + upper[:-1]
        if len(hull) < 3:
            return []

        reconstructed = []
        orientation = str(orientation).lower()
        for u_val, v_val, fixed_val in hull:
            if orientation == 'axial':
                reconstructed.append([u_val, v_val, fixed_val])
            elif orientation == 'coronal':
                reconstructed.append([u_val, fixed_val, v_val])
            else:
                reconstructed.append([fixed_val, u_val, v_val])
        return reconstructed

    def build_cluster_records(self, subject: Optional[str] = None) -> List[dict]:
        subject_text = str(subject) if subject is not None else ''
        if self._cluster_records_cache is not None and subject_text == self._cluster_records_subject:
            return [dict(record) for record in self._cluster_records_cache]

        records: List[dict] = []
        clusters = self._get_clusters()
        undirected_edges: List[Tuple[int, int, float]] = []
        edge_lookup = self._cluster_edge_lookup()
        undirected_seen = set()
        for (src, dst), family_weight in edge_lookup.items():
            key = tuple(sorted((int(src), int(dst))))
            if key[0] == key[1] or key in undirected_seen:
                continue
            undirected_seen.add(key)
            undirected_edges.append((int(key[0]), int(key[1]), float(family_weight)))

        cluster_index_by_node: Dict[int, int] = {}
        for idx, cluster in enumerate(clusters, start=1):
            for item in cluster:
                cluster_index_by_node[int(item['node_index'])] = idx

        cluster_edges_by_index: Dict[int, List[dict]] = {idx: [] for idx in range(1, len(clusters) + 1)}
        for src, dst, family_weight in undirected_edges:
            src_cluster = cluster_index_by_node.get(src)
            dst_cluster = cluster_index_by_node.get(dst)
            if src_cluster is None or src_cluster != dst_cluster:
                continue
            cluster_edges_by_index[src_cluster].append({'src': src, 'dst': dst, 'family_weight': family_weight})

        for idx, cluster in enumerate(clusters, start=1):
            cluster_edges = cluster_edges_by_index.get(idx, [])
            scores_abs = [float(item.get('score_abs', 0.0)) for item in cluster]
            scores_signed = [float(item.get('score_signed', 0.0)) for item in cluster]
            scores_alpha = [float(item.get('score_alpha', 0.0)) for item in cluster]
            roi_ids = [int(item.get('roi_id', 0)) for item in cluster]
            dominant_roi = max(set(roi_ids), key=roi_ids.count) if roi_ids else 0
            dominant_roi_name = self._resolve_roi_name(dominant_roi)
            top_rois = self._top_rois(cluster)
            top_roi_names = [self._resolve_roi_name(roi_id) for roi_id in top_rois]
            gm_coords = np.asarray([item.get('gm_coord', item.get('coord', [0.0, 0.0, 0.0])) for item in cluster], dtype=np.float32)
            display_coords = np.asarray([self._display_coord(item) for item in cluster], dtype=np.float32)
            records.append(
                {
                    'subject': subject_text,
                    'cluster_index': idx,
                    'node_count': len(cluster),
                    'nodes': [dict(item) for item in cluster],
                    'edges': cluster_edges,
                    'family_density': float(len(cluster_edges) / max(len(cluster) * max(len(cluster) - 1, 1) / 2.0, 1.0)),
                    'dominant_roi_id': dominant_roi,
                    'dominant_roi_name': dominant_roi_name,
                    'top_rois': top_rois,
                    'top_roi_names': top_roi_names,
                    'mean_signed_score': float(np.mean(scores_signed)) if scores_signed else 0.0,
                    'score_signed_sum': float(np.sum(scores_signed)) if scores_signed else 0.0,
                    'score_alpha': float(np.sum(scores_alpha)) if scores_alpha else 0.0,
                    'mean_abs_score': float(np.mean(scores_abs)) if scores_abs else 0.0,
                    'peak_abs_score': float(max(scores_abs)) if scores_abs else 0.0,
                    'center': [float(v) for v in np.mean(gm_coords, axis=0)],
                    'display_center': [float(v) for v in np.mean(display_coords, axis=0)],
                }
            )
        self._cluster_records_cache = [dict(record) for record in records]
        self._cluster_records_subject = subject_text
        return [dict(record) for record in records]

    def build_cluster_summaries(self) -> List[dict]:
        return self._render_cluster_records()


    @staticmethod
    def _display_coord(node: dict) -> list[float]:
        coord = node.get('display_coord', node.get('coord', [0.0, 0.0, 0.0]))
        values = np.asarray(coord, dtype=np.float32).reshape(-1)
        return [
            float(values[0]) if values.size > 0 else 0.0,
            float(values[1]) if values.size > 1 else 0.0,
            float(values[2]) if values.size > 2 else 0.0,
        ]

    @staticmethod
    def _display_coord_3d(node: dict) -> list[float]:
        coord = node.get('display_coord_3d', node.get('display_coord', node.get('coord', [0.0, 0.0, 0.0])))
        values = np.asarray(coord, dtype=np.float32).reshape(-1)
        return [
            float(values[0]) if values.size > 0 else 0.0,
            float(values[1]) if values.size > 1 else 0.0,
            float(values[2]) if values.size > 2 else 0.0,
        ]

    @staticmethod
    def _packed_voxel_set_from_payload(payload: object) -> Optional[PackedVoxelSet]:
        if isinstance(payload, PackedVoxelSet):
            return payload
        if not isinstance(payload, dict):
            return None
        flat_index = np.asarray(payload.get('flat_index', []), dtype=np.int64).reshape(-1)
        shape = tuple(int(v) for v in payload.get('shape', (0, 0, 0))[:3])
        bbox_min = tuple(int(v) for v in payload.get('bbox_min', (0, 0, 0))[:3])
        bbox_max = tuple(int(v) for v in payload.get('bbox_max', (0, 0, 0))[:3])
        return PackedVoxelSet(flat_index=flat_index, shape=shape, bbox_min=bbox_min, bbox_max=bbox_max)

    @classmethod
    def _node_display_voxel_set(cls, node: dict) -> Optional[PackedVoxelSet]:
        return cls._packed_voxel_set_from_payload(node.get('display_voxel_set'))

    def _cluster_display_voxel_set(self, summary: dict) -> Optional[PackedVoxelSet]:
        cluster = self._record_nodes(summary)
        node_indices = tuple(sorted(int(node.get('node_index', -1)) for node in cluster if int(node.get('node_index', -1)) >= 0))
        if not node_indices:
            return None
        cached = self._cluster_voxel_union_cache.get(node_indices)
        if cached is not None:
            return cached
        voxel_sets = [self._node_display_voxel_set(node) for node in cluster]
        voxel_sets = [item for item in voxel_sets if isinstance(item, PackedVoxelSet) and not item.is_empty()]
        if not voxel_sets:
            return None
        merged = union_packed_voxel_sets(voxel_sets, shape=voxel_sets[0].shape)
        self._cluster_voxel_union_cache[node_indices] = merged
        return merged

    def _packed_voxel_coords(self, voxel_set: PackedVoxelSet) -> np.ndarray:
        cache_key = id(voxel_set)
        cached = self._packed_coords_cache.get(cache_key)
        if cached is not None:
            return cached
        coords = np.asarray(unpack_packed_voxel_set(voxel_set), dtype=np.int32)
        self._packed_coords_cache[cache_key] = coords
        return coords

    def _slice_mask_from_voxel_set(self, voxel_set: PackedVoxelSet, orientation: str, cursor_ijk: tuple[int, int, int]) -> np.ndarray:
        coords = self._packed_voxel_coords(voxel_set)
        dims = tuple(int(v) for v in voxel_set.shape[:3])
        if coords.size == 0 or len(dims) != 3:
            return np.zeros((0, 0), dtype=bool)
        i_val, j_val, k_val = [int(v) for v in cursor_ijk]
        orientation_value = str(orientation).lower()
        if orientation_value == 'axial':
            selected = coords[coords[:, 2] == k_val]
            output = np.zeros((dims[1], dims[0]), dtype=bool)
            if selected.size:
                output[dims[1] - 1 - selected[:, 1], selected[:, 0]] = True
            return output
        if orientation_value == 'coronal':
            selected = coords[coords[:, 1] == j_val]
            output = np.zeros((dims[2], dims[0]), dtype=bool)
            if selected.size:
                output[dims[2] - 1 - selected[:, 2], selected[:, 0]] = True
            return output
        selected = coords[coords[:, 0] == i_val]
        output = np.zeros((dims[2], dims[1]), dtype=bool)
        if selected.size:
            output[dims[2] - 1 - selected[:, 2], selected[:, 1]] = True
        return output

    @staticmethod
    def _finite_coord(coord: object) -> list[float] | None:
        values = np.asarray(coord, dtype=np.float64).reshape(-1)
        if values.size < 3 or not np.all(np.isfinite(values[:3])):
            return None
        return [float(values[0]), float(values[1]), float(values[2])]

    def _cluster_actor_cache_key(self, summary: dict) -> tuple:
        nodes = self._record_nodes(summary)
        node_indices = tuple(sorted(int(node.get('node_index', -1)) for node in nodes if int(node.get('node_index', -1)) >= 0))
        return (
            int(summary.get('cluster_index', -1)),
            int(summary.get('node_count', 0)),
            tuple(round(float(summary.get(name, 0.0)), 5) for name in ('mean_signed_score', 'score_signed_sum', 'score_alpha', 'mean_abs_score', 'peak_abs_score')),
            str(summary.get('similarity_analysis', '')),
            int(summary.get('cluster_predicted_label', -1)) if str(summary.get('cluster_predicted_label', 'n/a')).isdigit() else str(summary.get('cluster_predicted_label', 'n/a')),
            round(float(summary.get('cluster_predicted_confidence', 0.0)), 5),
            round(float(summary.get('cluster_positive_probability', 0.0)), 5),
            round(float(self.brightness), 3),
            node_indices,
        )

    def iter_warm_up_render_cache(
        self,
        slice_requests: Optional[Iterable[tuple[str, tuple[int, int, int]]]] = None,
    ):
        """Incrementally populate heavy caches without monopolizing the Qt event loop."""
        summaries = self._render_cluster_records()
        for summary in summaries:
            cache_key = self._cluster_actor_cache_key(summary)
            if cache_key not in self._cluster_actor_cache:
                self._cluster_actor_cache[cache_key] = list(self._build_cluster_actors(summary))
            yield ('cluster', int(summary.get('cluster_index', -1)))
        for orientation, cursor_ijk in list(slice_requests or []):
            cursor = tuple(int(v) for v in cursor_ijk[:3])
            try:
                self.get_slice_primitives(str(orientation), cursor)
                self.get_surface_proxy_slice_payload(str(orientation), cursor)
            except Exception:
                pass
            yield ('slice', str(orientation))

    def warm_up_render_cache(self, slice_requests: Optional[Iterable[tuple[str, tuple[int, int, int]]]] = None) -> None:
        """Populate heavy actor and slice caches before the user first toggles the overlay."""
        for _step in self.iter_warm_up_render_cache(slice_requests):
            pass

    def _render_cluster_records(self) -> List[dict]:
        if self._cluster_annotations:
            threshold = max(1, int(self.min_cluster_nodes))
            return [
                dict(record)
                for record in self._cluster_annotations
                if isinstance(record, dict) and int(record.get('node_count', 0)) >= threshold
            ]
        return self.build_cluster_records()

    @staticmethod
    def _record_nodes(summary: dict) -> List[dict]:
        nodes = summary.get('nodes')
        if not isinstance(nodes, list):
            return []
        return [dict(node) for node in nodes if isinstance(node, dict)]

    @staticmethod
    def _record_edges(summary: dict) -> List[dict]:
        edges = summary.get('edges')
        if not isinstance(edges, list):
            return []
        return [dict(edge) for edge in edges if isinstance(edge, dict)]

    def _get_alpha_range(self) -> tuple[float, float]:
        if self._alpha_range_cache is not None:
            return self._alpha_range_cache
        values = [abs(float(item.get('score_alpha', 0.0))) for item in self.node_items]
        max_abs = max(max(values, default=0.0), 1e-6)
        self._alpha_range_cache = (-float(max_abs), float(max_abs))
        return self._alpha_range_cache

    def _alpha_max_abs(self) -> float:
        low, high = self._get_alpha_range()
        return max(abs(low), abs(high), 1e-6)

    def get_importance_range(self) -> tuple[float, float]:
        alpha_max_abs = self._alpha_max_abs()
        per_mille_max = 1000.0 * alpha_max_abs
        return -float(per_mille_max), float(per_mille_max)

    def _get_clusters(self) -> List[List[dict]]:
        if self._clusters_cache is None:
            self._clusters_cache = self._clusterer.cluster(self.node_items, self.edge_index, self.family_edge_weight)
        return self._clusters_cache

    def _score_lookup(self) -> Dict[int, float]:
        return {int(item['node_index']): float(item.get('score_signed', 0.0)) for item in self.node_items}

    def _attention_lookup(self, layer_payload: dict) -> Dict[Tuple[int, int], float]:
        edge_index = self._to_numpy(layer_payload.get('edge_index'), dtype=np.int64)
        weights = self._to_numpy(layer_payload.get('weights'), dtype=np.float32)
        lookup: Dict[Tuple[int, int], float] = {}
        if edge_index is None or weights is None:
            return lookup
        if edge_index.ndim == 2 and edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
            edge_index = edge_index.T
        for edge_id, (src, dst) in enumerate(edge_index.T):
            if edge_id >= len(weights):
                break
            lookup[(int(src), int(dst))] = float(abs(weights[edge_id]))
        return lookup

    def _lookup_edge_scalar(self, lookup: Dict[Tuple[int, int], float], src: int, dst: int) -> float:
        if (src, dst) in lookup:
            return float(lookup[(src, dst)])
        if (dst, src) in lookup:
            return float(lookup[(dst, src)])
        return 0.0

    def _compute_family_edge_weight(self) -> Optional[np.ndarray]:
        if self.edge_index is None or not self.node_items:
            return None
        payload = dict(self._raw_payload)
        graph_encoder_type = str(payload.get('graph_encoder_type', 'gcn')).lower().strip()
        base_edge_attr = payload.get('base_edge_attr')
        effective_edge_weight = payload.get('effective_edge_weight')
        if base_edge_attr is not None:
            base_edge_attr = np.asarray(base_edge_attr, dtype=np.float32).reshape(-1)
        if effective_edge_weight is not None:
            effective_edge_weight = np.asarray(effective_edge_weight, dtype=np.float32).reshape(-1)
        edge_index = np.asarray(self.edge_index, dtype=np.int64)
        score_lookup = self._score_lookup()
        weights = np.zeros(edge_index.shape[1], dtype=np.float32)

        if graph_encoder_type == 'gat':
            attention_payload = payload.get('attention_payload') or {}
            lambda_attention = float(attention_payload.get('lambda_attention', 0.5))
            beta = float(attention_payload.get('beta', 1.0))
            gamma = float(attention_payload.get('gamma', 1.0))
            attn1 = self._attention_lookup(attention_payload.get('layer1') or {})
            attn2 = self._attention_lookup(attention_payload.get('layer2') or {})
            for edge_id, (src, dst) in enumerate(edge_index.T):
                src_i = int(src)
                dst_i = int(dst)
                base_value = abs(float(base_edge_attr[edge_id])) if base_edge_attr is not None and edge_id < base_edge_attr.size else 1.0
                a1 = self._lookup_edge_scalar(attn1, src_i, dst_i)
                a2 = self._lookup_edge_scalar(attn2, src_i, dst_i)
                if a1 > 0.0 and a2 > 0.0:
                    attention_value = lambda_attention * a1 + (1.0 - lambda_attention) * a2
                else:
                    attention_value = max(a1, a2)
                score_term = np.sqrt(abs(score_lookup.get(src_i, 0.0) * score_lookup.get(dst_i, 0.0)))
                weights[edge_id] = float((abs(base_value) ** beta) * (max(attention_value, 0.0) ** gamma) * score_term)
        else:
            relation_payload = payload.get('relation_payload') or {}
            mu = float(relation_payload.get('mu', 0.5))
            beta = float(relation_payload.get('beta', 1.0))
            gamma = float(relation_payload.get('gamma', 1.0))
            relation_l1 = self._to_numpy(relation_payload.get('layer1'), dtype=np.float32)
            relation_l2 = self._to_numpy(relation_payload.get('layer2'), dtype=np.float32)
            for edge_id, (src, dst) in enumerate(edge_index.T):
                src_i = int(src)
                dst_i = int(dst)
                effective_value = abs(float(effective_edge_weight[edge_id])) if effective_edge_weight is not None and edge_id < effective_edge_weight.size else 1.0
                k1 = float(relation_l1[edge_id]) if relation_l1 is not None and edge_id < relation_l1.size else 0.0
                k2 = float(relation_l2[edge_id]) if relation_l2 is not None and edge_id < relation_l2.size else 0.0
                kappa = mu * k1 + (1.0 - mu) * k2
                score_term = np.sqrt(abs(score_lookup.get(src_i, 0.0) * score_lookup.get(dst_i, 0.0)))
                weights[edge_id] = float((abs(effective_value) ** beta) * (max(kappa, 0.0) ** gamma) * score_term)
        return weights

    def _cluster_edge_lookup(self) -> Dict[Tuple[int, int], float]:
        if self._cluster_edge_lookup_cache is not None:
            return self._cluster_edge_lookup_cache
        lookup = {}
        if self.edge_index is None or self.family_edge_weight is None:
            self._cluster_edge_lookup_cache = lookup
            return lookup
        for edge_id, (src, dst) in enumerate(np.asarray(self.edge_index).T):
            if edge_id >= len(self.family_edge_weight):
                continue
            src_i = int(src)
            dst_i = int(dst)
            weight = float(self.family_edge_weight[edge_id])
            if weight <= 0.0:
                continue
            lookup[(src_i, dst_i)] = weight
            if (dst_i, src_i) not in lookup:
                lookup[(dst_i, src_i)] = weight
        self._cluster_edge_lookup_cache = lookup
        return lookup

    def _get_signed_score_range(self) -> tuple[float, float]:
        if self._signed_range_cache is not None:
            return self._signed_range_cache
        if not self.node_items:
            self._signed_range_cache = (-1.0, 1.0)
            return self._signed_range_cache
        values = [float(item.get('score_signed', 0.0)) for item in self.node_items]
        max_abs = max(max(abs(value) for value in values), 1e-6)
        self._signed_range_cache = (-float(max_abs), float(max_abs))
        return self._signed_range_cache

    def _max_abs_score(self) -> float:
        low, high = self._get_signed_score_range()
        return max(abs(low), abs(high), 1e-6)

    @staticmethod
    def _top_rois(cluster: List[dict]) -> List[int]:
        roi_ids = [int(item.get('roi_id', 0)) for item in cluster]
        ordered = sorted(set(roi_ids), key=roi_ids.count, reverse=True)
        return [int(v) for v in ordered[:3]]

    def _resolve_roi_name(self, roi_value: object) -> str:
        try:
            roi_int = int(roi_value)
        except Exception:
            return str(roi_value) if roi_value not in {None, ''} else vtk_tr('not_available', self.language)
        label = self.roi_label_map.get(roi_int)
        if label:
            return str(label)
        return str(roi_int)

    @staticmethod
    def _cluster_similarity_value(summary: dict) -> float | None:
        if str(summary.get('similarity_analysis', '')).lower() != 'available':
            return None
        try:
            return max(0.0, min(1.0, float(summary.get('cluster_positive_probability', 0.5))))
        except Exception:
            return None

    def _cluster_visual_rgba(self, summary: dict) -> tuple[float, float, float, float]:
        similarity = self._cluster_similarity_value(summary)
        signed_value = 0.0 if similarity is None else (2.0 * similarity - 1.0)
        return sample_constellation_risk_rgba_signed(float(signed_value), 1.0, self.brightness)

    def _build_tip_text(self, summary: dict) -> str:
        """Build the compact cluster tip shown in the viewer corner."""
        similarity_state = str(summary.get('similarity_analysis', '')).lower()
        confidence_value = summary.get('cluster_predicted_confidence')
        if similarity_state != 'available' or confidence_value in {None, ''}:
            return vtk_tr('cluster_tip_macro_unavailable', self.language)
        try:
            confidence = max(0.0, min(1.0, float(confidence_value)))
        except Exception:
            return vtk_tr('cluster_tip_macro_unavailable', self.language)
        return vtk_tr('cluster_tip_predicted_confidence', self.language, value=confidence)

    @staticmethod
    def _cluster_tip_color_hex(summary: dict) -> str:
        label_value = summary.get('cluster_predicted_label_raw', summary.get('cluster_predicted_label', 'n/a'))
        if is_positive_binary_label(label_value):
            return '#ec4e4e'
        if is_negative_binary_label(label_value):
            return '#7ec8ff'
        return '#d8d8d8'

    def _build_hover_text(self, summary: dict) -> tuple[StyledTextLine, ...]:
        dominant_roi_name = str(summary.get('dominant_roi_name') or self._resolve_roi_name(summary.get('dominant_roi_id', 0)))
        color_hex = self._cluster_tip_color_hex(summary)
        lines = [
            StyledTextLine(vtk_tr('cluster_tip_title', self.language, index=int(summary.get('cluster_index', 0))), color_hex),
            StyledTextLine(vtk_tr('cluster_tip_nodes', self.language, count=int(summary.get('node_count', 0))), color_hex),
            StyledTextLine(vtk_tr('cluster_tip_dominant_roi', self.language, name=dominant_roi_name), color_hex),
        ]
        similarity_state = str(summary.get('similarity_analysis', '')).lower()
        confidence_value = summary.get('cluster_predicted_confidence')
        if similarity_state in {'disabled', 'unavailable'} or confidence_value in {None, ''}:
            lines.append(StyledTextLine(vtk_tr('cluster_tip_macro_unavailable', self.language), color_hex))
            return tuple(lines)

        predicted_label = summary.get('cluster_predicted_label', vtk_tr('not_available', self.language))
        lines.extend([
            StyledTextLine(vtk_tr('cluster_tip_predicted_label', self.language, label=predicted_label), color_hex),
            StyledTextLine(
                vtk_tr('cluster_tip_predicted_confidence', self.language, value=float(confidence_value)),
                color_hex,
            ),
        ])
        return tuple(lines)

    def _attach_hover(self, actor: vtk.vtkProp, summary: dict) -> None:
        actor_key = actor.GetAddressAsString('vtkProp') if hasattr(actor, 'GetAddressAsString') else str(id(actor))
        self._hover_summary_by_actor_key[actor_key] = dict(summary)
        self._hover_text_by_actor_key[actor_key] = self._build_hover_text(summary)

    def resolve_hover_text(self, actor: Optional[vtk.vtkProp]) -> tuple[StyledTextLine, ...]:
        if actor is None:
            return ()
        actor_key = actor.GetAddressAsString('vtkProp') if hasattr(actor, 'GetAddressAsString') else str(id(actor))
        return tuple(self._hover_text_by_actor_key.get(actor_key, ()))

    def _build_cluster_actors(self, summary: dict) -> List[vtk.vtkActor]:
        actors: List[vtk.vtkActor] = []
        cluster = self._record_nodes(summary)
        if not cluster:
            return actors

        max_abs = self._max_abs_score()
        alpha_max_abs = self._alpha_max_abs()
        cluster_rgba = self._cluster_visual_rgba(summary)
        cluster_color = cluster_rgba[:3]
        cluster_opacity = min(0.98, max(0.18, cluster_rgba[3]))

        support_actor = self._build_cluster_support_actor(summary, cluster_color, cluster_opacity)
        if support_actor is not None:
            self._attach_hover(support_actor, summary)
            actors.append(support_actor)

        edge_actor = self._build_cluster_edge_actor(summary, cluster_color, cluster_opacity)
        if edge_actor is not None:
            self._attach_hover(edge_actor, summary)
            actors.append(edge_actor)

        anchor_actor = self._build_cluster_anchor_actor(cluster, max_abs, alpha_max_abs)
        if anchor_actor is not None:
            self._attach_hover(anchor_actor, summary)
            actors.append(anchor_actor)
        return actors

    def _build_cluster_edge_actor(
        self,
        summary: dict,
        cluster_color: tuple[float, float, float],
        cluster_opacity: float,
    ) -> Optional[vtk.vtkActor]:
        cluster = self._record_nodes(summary)
        edges = self._record_edges(summary)
        coord_lookup: Dict[int, list[float]] = {}
        for node in cluster:
            if 'coord' not in node:
                continue
            node_index = int(node.get('node_index', -1))
            coord = self._finite_coord(self._display_coord_3d(node))
            if coord is None:
                warn_log(f'[Constellation] Skipping invalid edge coordinate for node={node_index}.')
                continue
            coord_lookup[node_index] = coord
        if not coord_lookup or not edges:
            return None

        points = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        point_index_by_node: Dict[int, int] = {}
        rendered_pairs = set()
        edge_count = 0

        for edge in edges:
            src = int(edge.get('src', -1))
            dst = int(edge.get('dst', -1))
            family_weight = float(edge.get('family_weight', 0.0))
            pair = tuple(sorted((src, dst)))
            if pair in rendered_pairs or pair[0] == pair[1]:
                continue
            if src not in coord_lookup or dst not in coord_lookup or family_weight <= 0.0:
                continue
            rendered_pairs.add(pair)
            src_idx = point_index_by_node.get(src)
            if src_idx is None:
                src_idx = points.InsertNextPoint(*coord_lookup[src])
                point_index_by_node[src] = src_idx
            dst_idx = point_index_by_node.get(dst)
            if dst_idx is None:
                dst_idx = points.InsertNextPoint(*coord_lookup[dst])
                point_index_by_node[dst] = dst_idx
            line = vtk.vtkLine()
            line.GetPointIds().SetId(0, int(src_idx))
            line.GetPointIds().SetId(1, int(dst_idx))
            lines.InsertNextCell(line)
            edge_count += 1

        if edge_count == 0:
            return None

        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetLines(lines)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*cluster_color)
        edge_opacity = min(0.30, max(0.08, float(cluster_opacity) * 0.38))
        prop.SetOpacity(edge_opacity)
        width = 1.6 + 2.4 * max(0.0, min(1.0, float(summary.get('family_density', 0.0))))
        prop.SetLineWidth(width)
        if hasattr(prop, 'RenderLinesAsTubesOn'):
            prop.RenderLinesAsTubesOn()
        return actor

    def _build_cluster_support_actor(self, summary: dict, cluster_color: tuple[float, float, float], cluster_opacity: float) -> Optional[vtk.vtkActor]:
        voxel_set = self._cluster_display_voxel_set(summary)
        if voxel_set is None or voxel_set.is_empty():
            return None
        cropped = packed_voxel_set_to_cropped_mask(voxel_set)
        mask = np.asarray(cropped.mask, dtype=np.uint8)
        if mask.size == 0 or int(np.count_nonzero(mask)) == 0:
            return None

        image = vtk.vtkImageData()
        image.SetDimensions(mask.shape)
        image.SetSpacing(self._display_spacing)
        image.SetOrigin(
            float(self._display_origin[0] + cropped.bbox_min[0] * self._display_spacing[0]),
            float(self._display_origin[1] + cropped.bbox_min[1] * self._display_spacing[1]),
            float(self._display_origin[2] + cropped.bbox_min[2] * self._display_spacing[2]),
        )
        vtk_array = numpy_to_vtk_data_array(mask.astype(np.uint8))
        vtk_array.SetName('ConstellationClusterMask')
        image.GetPointData().SetScalars(vtk_array)

        contour = vtk.vtkDiscreteMarchingCubes()
        contour.SetInputData(image)
        contour.GenerateValues(1, 1, 1)
        contour.Update()

        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetInputConnection(contour.GetOutputPort())
        smoother.SetNumberOfIterations(8)
        smoother.BoundarySmoothingOff()
        smoother.FeatureEdgeSmoothingOff()
        smoother.SetPassBand(0.08)
        smoother.NonManifoldSmoothingOn()
        smoother.NormalizeCoordinatesOn()
        smoother.Update()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(smoother.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*cluster_color)
        prop.SetOpacity(min(0.84, max(0.18, float(cluster_opacity))))
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.36)
        prop.SetDiffuse(0.62)
        prop.SetSpecular(0.08)
        prop.SetSpecularPower(10.0)
        return actor

    def _build_cluster_anchor_actor(self, cluster: List[dict], max_abs: float, alpha_max_abs: float) -> Optional[vtk.vtkActor]:
        if not cluster:
            return None

        points = vtk.vtkPoints()
        scales = vtk.vtkFloatArray()
        scales.SetName('glyph_scale')
        colors = vtk.vtkUnsignedCharArray()
        colors.SetName('glyph_color')
        colors.SetNumberOfComponents(4)

        valid_node_count = 0
        for node in cluster:
            coord = self._finite_coord(self._display_coord_3d(node))
            if coord is None:
                continue
            points.InsertNextPoint(float(coord[0]), float(coord[1]), float(coord[2]))
            radius = 0.35 + 0.12 * max(0.0, min(1.0, float(node.get('score_abs', 0.0)) / max_abs))
            scales.InsertNextValue(float(radius))
            node_rgba = sample_constellation_rgba_signed(float(node.get('score_alpha', 0.0)), alpha_max_abs, self.brightness)
            colors.InsertNextTuple4(
                int(max(0, min(255, round(node_rgba[0] * 255.0)))),
                int(max(0, min(255, round(node_rgba[1] * 255.0)))),
                int(max(0, min(255, round(node_rgba[2] * 255.0)))),
                int(max(36, min(255, round(node_rgba[3] * 255.0)))),
            )
            valid_node_count += 1

        if valid_node_count == 0:
            return None

        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.GetPointData().SetScalars(colors)
        poly.GetPointData().AddArray(scales)
        poly.GetPointData().SetActiveScalars('glyph_color')

        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(1.0)
        sphere.SetThetaResolution(10)
        sphere.SetPhiResolution(10)

        mapper = vtk.vtkGlyph3DMapper()
        mapper.SetInputData(poly)
        mapper.SetSourceConnection(sphere.GetOutputPort())
        mapper.SetScalarModeToUsePointData()
        mapper.ScalarVisibilityOn()
        mapper.SetColorModeToDirectScalars()
        mapper.SetScaleModeToScaleByMagnitude()
        mapper.SetScaleArray('glyph_scale')
        mapper.ScalingOn()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetOpacity(0.92)
        return actor

    @classmethod
    def _build_cluster_hull(cls, cluster: List[dict], cluster_color: tuple[float, float, float], cluster_opacity: float) -> Optional[vtk.vtkActor]:
        valid_points = []
        for node in cluster:
            coord = cls._finite_coord(cls._display_coord_3d(node))
            if coord is not None:
                valid_points.append(coord)

        if len(valid_points) < 4:
            debug_log(f'[Constellation] Hull skipped because only {len(valid_points)} valid point(s) are available.')
            return None

        unique_points = np.unique(np.asarray(valid_points, dtype=np.float64), axis=0)
        if unique_points.shape[0] < 4:
            debug_log(f'[Constellation] Hull skipped because only {unique_points.shape[0]} unique point(s) are available.')
            return None

        centered = unique_points - np.mean(unique_points, axis=0, keepdims=True)
        if np.linalg.matrix_rank(centered) < 3:
            debug_log('[Constellation] Hull skipped because points are coplanar or degenerate in 3D.')
            return None

        max_hull_points = 256
        if unique_points.shape[0] > max_hull_points:
            sample_indices = np.linspace(0, unique_points.shape[0] - 1, max_hull_points, dtype=np.int64)
            unique_points = unique_points[sample_indices]
            debug_log(f'[Constellation] Hull point set down-sampled to {len(unique_points)} points for stability.')

        points = vtk.vtkPoints()
        for point in unique_points:
            points.InsertNextPoint(float(point[0]), float(point[1]), float(point[2]))

        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        glyph = vtk.vtkVertexGlyphFilter()
        glyph.SetInputData(poly)
        glyph.Update()
        debug_log(f'[Constellation] Running vtkDelaunay3D on {points.GetNumberOfPoints()} hull point(s).')
        delaunay = vtk.vtkDelaunay3D()
        delaunay.SetInputConnection(glyph.GetOutputPort())
        delaunay.SetTolerance(0.01)
        delaunay.SetAlpha(0.0)
        delaunay.Update()
        surface = vtk.vtkDataSetSurfaceFilter()
        surface.SetInputConnection(delaunay.GetOutputPort())
        surface.Update()
        if surface.GetOutput().GetNumberOfCells() == 0:
            debug_log('[Constellation] Hull surface skipped because vtkDataSetSurfaceFilter returned no cells.')
            return None
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(surface.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*cluster_color)
        prop.SetOpacity(min(0.72, max(0.18, float(cluster_opacity))))
        prop.SetRepresentationToSurface()
        return actor
