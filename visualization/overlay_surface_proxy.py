from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable, Optional

from ui.styled_text import DEFAULT_TIP_COLOR, StyledTextLine, coerce_styled_text_lines

import numpy as np
from utils.vtk_compat import vtk
from vtkmodules.util import numpy_support

from utils.debug_utils import debug_log


@dataclass(frozen=True)
class SurfacePlaneSpec:
    orientation: str
    axis: int
    side: str
    slice_index: int
    plane_position: float
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    z_range: tuple[float, float]

    @property
    def key(self) -> tuple:
        return (
            self.orientation,
            self.axis,
            self.side,
            int(self.slice_index),
            round(float(self.plane_position), 4),
            *(round(float(v), 4) for v in self.x_range),
            *(round(float(v), 4) for v in self.y_range),
            *(round(float(v), 4) for v in self.z_range),
        )


@dataclass(frozen=True)
class SurfaceLayerSpec:
    plane: SurfacePlaneSpec
    layer_index: int
    slice_index: int
    plane_position: float
    alpha_weight: float

    @property
    def axis(self) -> int:
        return int(self.plane.axis)

    @property
    def orientation(self) -> str:
        return str(self.plane.orientation)

    @property
    def side(self) -> str:
        return str(self.plane.side)

    @property
    def key(self) -> tuple:
        return self.plane.key + (
            int(self.layer_index),
            int(self.slice_index),
            round(float(self.plane_position), 4),
            round(float(self.alpha_weight), 4),
        )


class SurfaceProxyController:
    """Render lightweight cut-surface proxy overlays for 3D views."""

    DEFAULT_PROXY_THICKNESS_MM = 2.5
    MAX_PROXY_LAYERS = 3
    FRONT_PRIMITIVE_LAYERS = 1
    ROI_LAYER_ALPHA = 0.96
    CONSTELLATION_LAYER_ALPHA = 0.88
    PRIMITIVE_THICKNESS_VOXELS = 0.75

    def __init__(self, roi_overlay=None, constellation_overlay=None) -> None:
        self.enabled = False
        self.roi_overlay = roi_overlay
        self.constellation_overlay = constellation_overlay
        self.shape: tuple[int, int, int] = ()
        self.spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.proxy_thickness_mm = float(self.DEFAULT_PROXY_THICKNESS_MM)
        self.max_proxy_layers = int(self.MAX_PROXY_LAYERS)
        self.front_primitive_layers = int(self.FRONT_PRIMITIVE_LAYERS)
        self._clip_bounds: Optional[tuple[float, float, float, float, float, float]] = None
        self._roi_actors: list[vtk.vtkProp] = []
        self._constellation_actors: list[vtk.vtkProp] = []
        self._hover_payload_by_actor_key: dict[str, dict] = {}
        self._constellation_proxy_active = False
        self._interaction_preview_active = False
        self._clip_planes: list[vtk.vtkPlane] = []
        self._texture_image_cache: OrderedDict[tuple, vtk.vtkImageData] = OrderedDict()
        self._texture_image_cache_limit = 256

    def configure(
        self,
        *,
        shape: Iterable[int] | None,
        spacing: Iterable[float] | None,
        origin: Iterable[float] | None = None,
        roi_overlay=None,
        constellation_overlay=None,
    ) -> None:
        shape_values = tuple(int(v) for v in (shape or ()))
        self.shape = shape_values[:3] if len(shape_values) >= 3 else ()
        spacing_values = tuple(float(v) for v in (spacing or (1.0, 1.0, 1.0)))
        self.spacing = spacing_values[:3] if len(spacing_values) >= 3 else (1.0, 1.0, 1.0)
        origin_values = tuple(float(v) for v in (origin or (0.0, 0.0, 0.0)))
        self.origin = origin_values[:3] if len(origin_values) >= 3 else (0.0, 0.0, 0.0)
        if roi_overlay is not None:
            self.roi_overlay = roi_overlay
        if constellation_overlay is not None:
            self.constellation_overlay = constellation_overlay
        self._clip_planes = []
        self._texture_image_cache.clear()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self._constellation_proxy_active = False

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
        self._update_clip_plane_origins()

    def set_interaction_preview(self, active: bool) -> None:
        active_value = bool(active)
        if self._interaction_preview_active == active_value:
            return
        self._interaction_preview_active = active_value
        visible = not self._interaction_preview_active
        for actor in self._roi_actors:
            actor.SetVisibility(visible)
        for actor in self._constellation_actors:
            actor.SetVisibility(visible)

    def _apply_mapper_clip_bounds(self, mapper: object | None) -> None:
        if mapper is None or self._clip_bounds is None:
            return
        if hasattr(mapper, 'RemoveAllClippingPlanes'):
            mapper.RemoveAllClippingPlanes()
        for plane in self._ensure_clip_planes():
            mapper.AddClippingPlane(plane)

    def has_constellation_proxy_actors(self) -> bool:
        return bool(self._constellation_proxy_active and self._constellation_actors)

    def resolve_hover_text(self, actor: Optional[vtk.vtkProp], pick_position: object | None = None) -> tuple[StyledTextLine, ...]:
        if actor is None:
            return ()
        actor_key = self._actor_key(actor)
        payload = self._hover_payload_by_actor_key.get(actor_key)
        if not payload:
            return ()
        mode = str(payload.get('mode', 'fixed'))
        if mode == 'fixed':
            return payload.get('hover_text', ())
        if mode != 'hit_map':
            return ()
        hit_map = payload.get('hit_map')
        image_shape = payload.get('image_shape')
        layer_spec = payload.get('layer_spec')
        if hit_map is None or image_shape is None or layer_spec is None:
            return ()
        if pick_position is None:
            return ()
        pixel = self._world_to_texture_pixel(layer_spec, pick_position, image_shape)
        if pixel is None:
            return ()
        row_index, col_index = pixel
        hit_map_array = np.asarray(hit_map)
        if row_index < 0 or col_index < 0 or row_index >= hit_map_array.shape[0] or col_index >= hit_map_array.shape[1]:
            return ()
        cluster_id = int(hit_map_array[row_index, col_index])
        if cluster_id <= 0:
            return ()
        cluster_hover_text_by_id = payload.get('cluster_hover_text_by_id') or {}
        return cluster_hover_text_by_id.get(cluster_id, ())

    def iter_warm_up_proxy_cache(
        self,
        clip_bounds: Optional[tuple[float, float, float, float, float, float]] = None,
    ):
        """Incrementally populate cut-surface textures while keeping Qt responsive."""
        previous_clip_bounds = self._clip_bounds
        if clip_bounds is not None:
            self.set_clip_bounds(clip_bounds)
        try:
            requests: set[tuple[str, int, int]] = set()
            for plane_spec in self._build_plane_specs():
                for layer_spec in self._build_layer_specs(plane_spec):
                    requests.add((layer_spec.orientation, int(layer_spec.axis), int(layer_spec.slice_index)))
            orientation_by_axis = {0: 'sagittal', 1: 'coronal', 2: 'axial'}
            for axis, orientation in orientation_by_axis.items():
                dimension = int(self.shape[axis]) if len(self.shape) == 3 else 0
                if dimension <= 0:
                    continue
                for fraction in (0.25, 0.5, 0.75):
                    slice_index = max(0, min(dimension - 1, int(round((dimension - 1) * fraction))))
                    requests.add((orientation, axis, slice_index))
            for orientation, axis, slice_index in sorted(requests):
                cursor_ijk = self._cursor_for_slice(axis, slice_index)
                if self.roi_overlay is not None:
                    try:
                        rgba = self.roi_overlay.get_slice_rgba(orientation, cursor_ijk)
                        if rgba is not None and np.size(rgba) > 0:
                            rgba_array = np.asarray(rgba, dtype=np.uint8)
                            self._texture_image_from_rgba(
                                rgba_array,
                                cache_key=self._texture_cache_key_for_slice('roi', orientation, slice_index, rgba_array),
                            )
                    except Exception:
                        pass
                if self.constellation_overlay is not None:
                    try:
                        payload = self.constellation_overlay.get_surface_proxy_slice_payload(
                            orientation,
                            cursor_ijk,
                            thickness=float(self.PRIMITIVE_THICKNESS_VOXELS),
                        )
                        rgba = payload.get('rgba')
                        if rgba is not None and np.size(rgba) > 0:
                            rgba_array = np.asarray(rgba, dtype=np.uint8)
                            self._texture_image_from_rgba(
                                rgba_array,
                                cache_key=self._texture_cache_key_for_slice('constellation', orientation, slice_index, rgba_array),
                            )
                    except Exception:
                        pass
                yield (orientation, int(slice_index))
        finally:
            self._clip_bounds = previous_clip_bounds
            self._update_clip_plane_origins()

    def warm_up_proxy_cache(self, clip_bounds: Optional[tuple[float, float, float, float, float, float]] = None) -> None:
        """Populate common cut-surface textures before interactive clipping begins."""
        for _step in self.iter_warm_up_proxy_cache(clip_bounds):
            pass

    def clear_roi(self, renderer: Optional[vtk.vtkRenderer] = None) -> None:
        if renderer is not None:
            for actor in self._roi_actors:
                renderer.RemoveActor(actor)
        self._roi_actors = []

    def clear_constellation(self, renderer: Optional[vtk.vtkRenderer] = None) -> None:
        if renderer is not None:
            for actor in self._constellation_actors:
                renderer.RemoveActor(actor)
        self._constellation_actors = []
        self._hover_payload_by_actor_key = {}
        self._constellation_proxy_active = False

    def clear_all(self, roi_renderer: Optional[vtk.vtkRenderer] = None, constellation_renderer: Optional[vtk.vtkRenderer] = None) -> None:
        self.clear_roi(roi_renderer)
        self.clear_constellation(constellation_renderer)

    def refresh_roi(self, renderer: Optional[vtk.vtkRenderer]) -> None:
        self.clear_roi(renderer)
        if renderer is None or not self.enabled or self.roi_overlay is None:
            return
        plane_specs = self._build_plane_specs()
        if not plane_specs:
            return
        actors: list[vtk.vtkProp] = []
        for plane_spec in plane_specs:
            for layer_spec in self._build_layer_specs(plane_spec):
                cursor_ijk = self._cursor_for_slice(layer_spec.axis, layer_spec.slice_index)
                rgba = self.roi_overlay.get_slice_rgba(layer_spec.orientation, cursor_ijk)
                if rgba is None or np.size(rgba) == 0 or int(np.max(rgba[..., 3])) <= 0:
                    continue
                rgba_array = np.asarray(rgba, dtype=np.uint8)
                actor = self._build_texture_plane_actor(
                    layer_spec,
                    rgba_array,
                    alpha_scale=float(layer_spec.alpha_weight) * float(self.ROI_LAYER_ALPHA),
                    cache_key=self._texture_cache_key('roi', layer_spec, rgba_array),
                )
                if actor is None:
                    continue
                actor.SetVisibility(not self._interaction_preview_active)
                renderer.AddActor(actor)
                actors.append(actor)
        self._roi_actors = actors
        debug_log(f'[SurfaceProxy] ROI proxy refresh actor_count={len(self._roi_actors)}')

    def refresh_constellation(self, renderer: Optional[vtk.vtkRenderer]) -> None:
        self.clear_constellation(renderer)
        if renderer is None or not self.enabled or self.constellation_overlay is None:
            return
        plane_specs = self._build_plane_specs()
        if not plane_specs:
            return
        actors: list[vtk.vtkProp] = []
        hover_payloads: dict[str, dict] = {}
        for plane_spec in plane_specs:
            layer_specs = self._build_layer_specs(plane_spec)
            if not layer_specs:
                continue
            for layer_spec in layer_specs:
                cursor_ijk = self._cursor_for_slice(layer_spec.axis, layer_spec.slice_index)
                surface_payload = self.constellation_overlay.get_surface_proxy_slice_payload(
                    layer_spec.orientation,
                    cursor_ijk,
                    thickness=float(self.PRIMITIVE_THICKNESS_VOXELS),
                )
                rgba = surface_payload.get('rgba')
                hit_map = surface_payload.get('hit_map')
                rgba_array = None if rgba is None else np.asarray(rgba, dtype=np.uint8)
                hit_map_array = None if hit_map is None else np.asarray(hit_map, dtype=np.int32)
                if rgba_array is not None and np.size(rgba_array) > 0 and int(np.max(rgba_array[..., 3])) > 0:
                    support_actor = self._build_texture_plane_actor(
                        layer_spec,
                        rgba_array,
                        alpha_scale=float(layer_spec.alpha_weight) * float(self.CONSTELLATION_LAYER_ALPHA),
                        cache_key=self._texture_cache_key('constellation', layer_spec, rgba_array),
                    )
                    if support_actor is not None:
                        support_actor.SetVisibility(not self._interaction_preview_active)
                        renderer.AddActor(support_actor)
                        actors.append(support_actor)
                        self._attach_hit_map_hover(
                            hover_payloads,
                            support_actor,
                            layer_spec,
                            hit_map_array,
                            surface_payload.get('cluster_hover_text_by_id'),
                        )
                if int(layer_spec.layer_index) >= int(self.front_primitive_layers):
                    continue
                grouped = self._group_cluster_primitives(surface_payload.get('primitives') or {})
                for cluster_payload in grouped.values():
                    edge_actor = self._build_cluster_edge_actor(layer_spec, cluster_payload)
                    if edge_actor is not None:
                        edge_actor.SetVisibility(not self._interaction_preview_active)
                        renderer.AddActor(edge_actor)
                        actors.append(edge_actor)
                        self._attach_fixed_hover(hover_payloads, edge_actor, cluster_payload.get('hover_text'))
                    node_actor = self._build_cluster_node_actor(layer_spec, cluster_payload)
                    if node_actor is not None:
                        node_actor.SetVisibility(not self._interaction_preview_active)
                        renderer.AddActor(node_actor)
                        actors.append(node_actor)
                        self._attach_fixed_hover(hover_payloads, node_actor, cluster_payload.get('hover_text'))
        self._constellation_actors = actors
        self._hover_payload_by_actor_key = hover_payloads
        self._constellation_proxy_active = bool(actors)
        debug_log(f'[SurfaceProxy] Constellation proxy refresh actor_count={len(self._constellation_actors)}')

    def _build_plane_specs(self) -> list[SurfacePlaneSpec]:
        if len(self.shape) != 3 or self._clip_bounds is None:
            return []
        full_bounds = self._full_bounds()
        if full_bounds is None:
            return []
        clip = self._clip_bounds
        epsilon = max(max(self.spacing), 1.0) * 1e-3
        plane_specs: list[SurfacePlaneSpec] = []
        for axis in range(3):
            full_low = float(full_bounds[axis * 2])
            full_high = float(full_bounds[axis * 2 + 1])
            clip_low = float(clip[axis * 2])
            clip_high = float(clip[axis * 2 + 1])
            if clip_low > (full_low + epsilon):
                plane_specs.append(self._make_plane_spec(axis, 'min', clip_low, clip))
            if clip_high < (full_high - epsilon):
                plane_specs.append(self._make_plane_spec(axis, 'max', clip_high, clip))
        return plane_specs

    def _make_plane_spec(self, axis: int, side: str, plane_position: float, clip_bounds: tuple[float, ...]) -> SurfacePlaneSpec:
        orientation_by_axis = {0: 'sagittal', 1: 'coronal', 2: 'axial'}
        origin_axis = float(self.origin[axis])
        spacing_axis = max(float(self.spacing[axis]), 1e-6)
        max_index = max(int(self.shape[axis]) - 1, 0)
        slice_index = int(round((float(plane_position) - origin_axis) / spacing_axis))
        slice_index = max(0, min(max_index, slice_index))
        return SurfacePlaneSpec(
            orientation=orientation_by_axis[axis],
            axis=int(axis),
            side=str(side),
            slice_index=int(slice_index),
            plane_position=float(plane_position),
            x_range=(float(clip_bounds[0]), float(clip_bounds[1])),
            y_range=(float(clip_bounds[2]), float(clip_bounds[3])),
            z_range=(float(clip_bounds[4]), float(clip_bounds[5])),
        )

    def _build_layer_specs(self, plane_spec: SurfacePlaneSpec) -> list[SurfaceLayerSpec]:
        if len(self.shape) != 3:
            return []
        axis = int(plane_spec.axis)
        spacing_axis = max(float(self.spacing[axis]), 1e-6)
        max_index = max(int(self.shape[axis]) - 1, 0)
        if max_index < 0:
            return []
        requested_layers = int(np.floor(max(self.proxy_thickness_mm, 0.0) / spacing_axis + 1e-6)) + 1
        layer_count = max(1, min(int(self.max_proxy_layers), requested_layers))
        alpha_weights = self._layer_alpha_weights(layer_count)
        direction = 1 if str(plane_spec.side).lower() == 'min' else -1
        offset = 0.02 * max(spacing_axis, 1.0)
        layer_specs: list[SurfaceLayerSpec] = []
        used_slice_indices: set[int] = set()
        for layer_index in range(layer_count):
            slice_index = int(plane_spec.slice_index + direction * layer_index)
            slice_index = max(0, min(max_index, slice_index))
            if slice_index in used_slice_indices:
                continue
            used_slice_indices.add(slice_index)
            plane_position = float(plane_spec.plane_position + direction * (offset + layer_index * spacing_axis))
            layer_specs.append(
                SurfaceLayerSpec(
                    plane=plane_spec,
                    layer_index=int(layer_index),
                    slice_index=int(slice_index),
                    plane_position=plane_position,
                    alpha_weight=float(alpha_weights[min(layer_index, len(alpha_weights) - 1)]),
                )
            )
        return layer_specs

    @staticmethod
    def _layer_alpha_weights(layer_count: int) -> tuple[float, ...]:
        if layer_count <= 1:
            return (1.0,)
        if layer_count == 2:
            return (1.0, 0.42)
        return (1.0, 0.58, 0.28)

    @staticmethod
    def _cursor_for_slice(axis: int, slice_index: int) -> tuple[int, int, int]:
        values = [0, 0, 0]
        values[int(axis)] = int(slice_index)
        return int(values[0]), int(values[1]), int(values[2])

    def _full_bounds(self) -> Optional[tuple[float, float, float, float, float, float]]:
        if len(self.shape) != 3:
            return None
        bounds = []
        for axis in range(3):
            start = float(self.origin[axis])
            stop = float(self.origin[axis] + max(self.shape[axis] - 1, 0) * self.spacing[axis])
            bounds.extend([start, stop])
        return tuple(bounds)

    def _group_cluster_primitives(self, primitives: dict) -> dict[int, dict]:
        grouped: dict[int, dict] = {}
        for node in primitives.get('nodes', []) or []:
            cluster_index = int(node.get('cluster_index', -1))
            bucket = grouped.setdefault(
                cluster_index,
                {'nodes': [], 'edges': [], 'hover_text': self._normalize_hover_text(node.get('hover_text')), 'tip_text': str(node.get('tip_text', ''))},
            )
            bucket['nodes'].append(dict(node))
            if not bucket.get('hover_text'):
                bucket['hover_text'] = self._normalize_hover_text(node.get('hover_text'))
            if not bucket.get('tip_text'):
                bucket['tip_text'] = str(node.get('tip_text', ''))
        for edge in primitives.get('edges', []) or []:
            cluster_index = int(edge.get('cluster_index', -1))
            bucket = grouped.setdefault(
                cluster_index,
                {'nodes': [], 'edges': [], 'hover_text': self._normalize_hover_text(edge.get('hover_text')), 'tip_text': str(edge.get('tip_text', ''))},
            )
            bucket['edges'].append(dict(edge))
            if not bucket.get('hover_text'):
                bucket['hover_text'] = self._normalize_hover_text(edge.get('hover_text'))
            if not bucket.get('tip_text'):
                bucket['tip_text'] = str(edge.get('tip_text', ''))
        return grouped

    @staticmethod
    def _texture_cache_key_for_slice(prefix: str, orientation: str, slice_index: int, rgba: np.ndarray) -> tuple:
        array = np.asarray(rgba, dtype=np.uint8)
        data_pointer = int(array.__array_interface__['data'][0]) if array.size else 0
        return (
            str(prefix), str(orientation), int(slice_index),
            tuple(int(v) for v in array.shape), data_pointer,
        )

    @classmethod
    def _texture_cache_key(cls, prefix: str, layer_spec: SurfaceLayerSpec, rgba: np.ndarray) -> tuple:
        return cls._texture_cache_key_for_slice(prefix, layer_spec.orientation, layer_spec.slice_index, rgba)

    def _texture_image_from_rgba(self, rgba: np.ndarray, cache_key: Optional[tuple] = None) -> Optional[vtk.vtkImageData]:
        array = np.asarray(rgba, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 4:
            return None
        if cache_key is not None:
            cached = self._texture_image_cache.get(cache_key)
            if cached is not None:
                self._texture_image_cache.move_to_end(cache_key)
                return cached
        contiguous = np.ascontiguousarray(array)
        height, width = contiguous.shape[:2]
        image = vtk.vtkImageData()
        image.SetDimensions(int(width), int(height), 1)
        image.SetExtent(0, int(width) - 1, 0, int(height) - 1, 0, 0)
        vtk_array = numpy_support.numpy_to_vtk(
            num_array=contiguous.reshape(-1, 4),
            deep=True,
            array_type=vtk.VTK_UNSIGNED_CHAR,
        )
        vtk_array.SetNumberOfComponents(4)
        image.GetPointData().SetScalars(vtk_array)
        if cache_key is not None:
            self._texture_image_cache[cache_key] = image
            self._texture_image_cache.move_to_end(cache_key)
            while len(self._texture_image_cache) > int(self._texture_image_cache_limit):
                self._texture_image_cache.popitem(last=False)
        return image

    def _build_texture_plane_actor(
        self,
        layer_spec: SurfaceLayerSpec,
        rgba: np.ndarray,
        alpha_scale: float = 1.0,
        cache_key: Optional[tuple] = None,
    ) -> Optional[vtk.vtkActor]:
        image = self._texture_image_from_rgba(rgba, cache_key=cache_key)
        if image is None:
            return None
        plane = vtk.vtkPlaneSource()
        origin, point1, point2 = self._plane_geometry(layer_spec)
        plane.SetOrigin(*origin)
        plane.SetPoint1(*point1)
        plane.SetPoint2(*point2)
        plane.SetXResolution(1)
        plane.SetYResolution(1)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(plane.GetOutputPort())
        self._apply_mapper_clip_bounds(mapper)
        texture = vtk.vtkTexture()
        texture.SetInputData(image)
        texture.InterpolateOn()
        if hasattr(texture, 'EdgeClampOn'):
            texture.EdgeClampOn()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.SetTexture(texture)
        actor.GetProperty().LightingOff()
        actor.GetProperty().SetOpacity(max(0.0, min(1.0, float(alpha_scale))))
        return actor

    def _project_coord_to_layer(self, layer_spec: SurfaceLayerSpec, coord: object) -> Optional[list[float]]:
        values = np.asarray(coord, dtype=np.float64).reshape(-1)
        if values.size < 3 or not np.all(np.isfinite(values[:3])):
            return None
        projected = [
            float(self.origin[0] + (values[0] + 0.5) * self.spacing[0]),
            float(self.origin[1] + (values[1] + 0.5) * self.spacing[1]),
            float(self.origin[2] + (values[2] + 0.5) * self.spacing[2]),
        ]
        axis = int(layer_spec.axis)
        projected[axis] = float(layer_spec.plane_position)
        return projected

    def _build_cluster_edge_actor(self, layer_spec: SurfaceLayerSpec, payload: dict) -> Optional[vtk.vtkActor]:
        edges = list(payload.get('edges', []) or [])
        if not edges:
            return None
        points = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        line_width = 1.6
        line_rgba = (255, 196, 0, 180)
        point_lookup: dict[tuple[float, float, float], int] = {}
        edge_count = 0
        for edge in edges:
            point_a = self._project_coord_to_layer(layer_spec, edge.get('coord_a'))
            point_b = self._project_coord_to_layer(layer_spec, edge.get('coord_b'))
            if point_a is None or point_b is None:
                continue
            if not self._point_in_exposed_plane(layer_spec, point_a) or not self._point_in_exposed_plane(layer_spec, point_b):
                continue
            key_a = tuple(round(float(v), 5) for v in point_a)
            key_b = tuple(round(float(v), 5) for v in point_b)
            if key_a == key_b:
                continue
            index_a = point_lookup.get(key_a)
            if index_a is None:
                index_a = points.InsertNextPoint(*point_a)
                point_lookup[key_a] = index_a
            index_b = point_lookup.get(key_b)
            if index_b is None:
                index_b = points.InsertNextPoint(*point_b)
                point_lookup[key_b] = index_b
            cell = vtk.vtkLine()
            cell.GetPointIds().SetId(0, int(index_a))
            cell.GetPointIds().SetId(1, int(index_b))
            lines.InsertNextCell(cell)
            line_width = max(line_width, float(edge.get('width', 1.6)))
            rgba = edge.get('rgba')
            if isinstance(rgba, (list, tuple)) and len(rgba) >= 4:
                line_rgba = tuple(int(max(0, min(255, rgba[i]))) for i in range(4))
            edge_count += 1
        if edge_count <= 0:
            return None
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetLines(lines)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(line_rgba[0] / 255.0, line_rgba[1] / 255.0, line_rgba[2] / 255.0)
        prop.SetOpacity(line_rgba[3] / 255.0)
        prop.SetLineWidth(float(line_width))
        prop.LightingOff()
        if hasattr(prop, 'RenderLinesAsTubesOn'):
            prop.RenderLinesAsTubesOn()
        return actor

    def _build_cluster_node_actor(self, layer_spec: SurfaceLayerSpec, payload: dict) -> Optional[vtk.vtkActor]:
        nodes = list(payload.get('nodes', []) or [])
        if not nodes:
            return None
        points = vtk.vtkPoints()
        scales = vtk.vtkFloatArray()
        scales.SetName('glyph_scale')
        colors = vtk.vtkUnsignedCharArray()
        colors.SetName('glyph_color')
        colors.SetNumberOfComponents(4)
        valid_node_count = 0
        for node in nodes:
            coord = self._project_coord_to_layer(layer_spec, node.get('coord'))
            if coord is None:
                continue
            if not self._point_in_exposed_plane(layer_spec, coord):
                continue
            points.InsertNextPoint(*coord)
            scales.InsertNextValue(float(max(0.18, float(node.get('radius', 1.0)) * 0.16)))
            rgba = node.get('rgba') or (255, 196, 0, 220)
            colors.InsertNextTuple4(
                int(max(0, min(255, rgba[0]))),
                int(max(0, min(255, rgba[1]))),
                int(max(0, min(255, rgba[2]))),
                int(max(32, min(255, rgba[3]))),
            )
            valid_node_count += 1
        if valid_node_count <= 0:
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
        actor.GetProperty().SetOpacity(0.96)
        actor.GetProperty().LightingOff()
        return actor

    def _attach_fixed_hover(self, payload_lookup: dict[str, dict], actor: vtk.vtkProp, hover_text: object) -> None:
        normalized_hover_text = self._normalize_hover_text(hover_text)
        if not normalized_hover_text:
            return
        payload_lookup[self._actor_key(actor)] = {'mode': 'fixed', 'hover_text': normalized_hover_text}

    def _attach_hit_map_hover(
        self,
        payload_lookup: dict[str, dict],
        actor: vtk.vtkProp,
        layer_spec: SurfaceLayerSpec,
        hit_map: object,
        cluster_hover_text_by_id: object,
    ) -> None:
        if hit_map is None or cluster_hover_text_by_id is None:
            return
        hit_map_array = np.asarray(hit_map, dtype=np.int32)
        if hit_map_array.ndim != 2 or hit_map_array.size == 0 or int(np.max(hit_map_array)) <= 0:
            return
        payload_lookup[self._actor_key(actor)] = {
            'mode': 'hit_map',
            'layer_spec': layer_spec,
            'hit_map': hit_map_array,
            'image_shape': tuple(int(v) for v in hit_map_array.shape[:2]),
            'cluster_hover_text_by_id': {int(k): self._normalize_hover_text(v) for k, v in dict(cluster_hover_text_by_id).items()},
        }


    @staticmethod
    def _normalize_hover_text(value: object) -> tuple[StyledTextLine, ...]:
        """Normalize hover text payloads so styled line metadata survives proxy rendering."""
        return coerce_styled_text_lines(value, default_color=DEFAULT_TIP_COLOR)

    @staticmethod
    def _actor_key(actor: object | None) -> str:
        if actor is None:
            return ''
        if hasattr(actor, 'GetAddressAsString'):
            return actor.GetAddressAsString('vtkProp')
        return str(id(actor))

    def _plane_geometry(self, layer_spec: SurfaceLayerSpec) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        full_bounds = self._full_bounds()
        if full_bounds is None:
            plane = layer_spec.plane
            full_bounds = (plane.x_range[0], plane.x_range[1], plane.y_range[0], plane.y_range[1], plane.z_range[0], plane.z_range[1])
        x_min, x_max, y_min, y_max, z_min, z_max = [float(v) for v in full_bounds]
        if layer_spec.orientation == 'axial':
            z_pos = float(layer_spec.plane_position)
            return (x_min, y_max, z_pos), (x_max, y_max, z_pos), (x_min, y_min, z_pos)
        if layer_spec.orientation == 'coronal':
            y_pos = float(layer_spec.plane_position)
            return (x_min, y_pos, z_max), (x_max, y_pos, z_max), (x_min, y_pos, z_min)
        x_pos = float(layer_spec.plane_position)
        return (x_pos, y_min, z_max), (x_pos, y_max, z_max), (x_pos, y_min, z_min)


    def _point_in_exposed_plane(self, layer_spec: SurfaceLayerSpec, coord: object, margin_voxels: float = 1.0) -> bool:
        values = np.asarray(coord, dtype=np.float64).reshape(-1)
        if values.size < 3 or not np.all(np.isfinite(values[:3])):
            return False
        margin_x = max(float(self.spacing[0]), 1.0) * float(margin_voxels)
        margin_y = max(float(self.spacing[1]), 1.0) * float(margin_voxels)
        margin_z = max(float(self.spacing[2]), 1.0) * float(margin_voxels)
        plane = layer_spec.plane
        return (
            (float(plane.x_range[0]) - margin_x) <= float(values[0]) <= (float(plane.x_range[1]) + margin_x)
            and (float(plane.y_range[0]) - margin_y) <= float(values[1]) <= (float(plane.y_range[1]) + margin_y)
            and (float(plane.z_range[0]) - margin_z) <= float(values[2]) <= (float(plane.z_range[1]) + margin_z)
        )

    def _crop_slice_image(self, layer_spec: SurfaceLayerSpec, image: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if image is None:
            return None
        row_slice, col_slice = self._slice_crop_indices(layer_spec, tuple(int(v) for v in image.shape[:2]))
        if row_slice is None or col_slice is None:
            return np.asarray(image)
        cropped = np.asarray(image)[row_slice, col_slice]
        return None if cropped.size == 0 else np.ascontiguousarray(cropped)

    def _crop_slice_mask(self, layer_spec: SurfaceLayerSpec, mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if mask is None:
            return None
        row_slice, col_slice = self._slice_crop_indices(layer_spec, tuple(int(v) for v in mask.shape[:2]))
        if row_slice is None or col_slice is None:
            return np.asarray(mask)
        cropped = np.asarray(mask)[row_slice, col_slice]
        return None if cropped.size == 0 else np.ascontiguousarray(cropped)

    def _slice_crop_indices(self, layer_spec: SurfaceLayerSpec, image_shape: tuple[int, int]) -> tuple[Optional[slice], Optional[slice]]:
        rows = max(int(image_shape[0]), 0)
        cols = max(int(image_shape[1]), 0)
        if rows <= 0 or cols <= 0:
            return None, None
        plane = layer_spec.plane
        orientation = str(layer_spec.orientation).lower()
        if orientation == 'axial':
            col_start, col_stop = self._world_range_to_index_span(plane.x_range[0], plane.x_range[1], self.origin[0], self.spacing[0], cols)
            y_start, y_stop = self._world_range_to_index_span(plane.y_range[0], plane.y_range[1], self.origin[1], self.spacing[1], rows)
            row_start = max(0, rows - 1 - y_stop)
            row_stop = min(rows - 1, rows - 1 - y_start)
        elif orientation == 'coronal':
            col_start, col_stop = self._world_range_to_index_span(plane.x_range[0], plane.x_range[1], self.origin[0], self.spacing[0], cols)
            z_start, z_stop = self._world_range_to_index_span(plane.z_range[0], plane.z_range[1], self.origin[2], self.spacing[2], rows)
            row_start = max(0, rows - 1 - z_stop)
            row_stop = min(rows - 1, rows - 1 - z_start)
        else:
            col_start, col_stop = self._world_range_to_index_span(plane.y_range[0], plane.y_range[1], self.origin[1], self.spacing[1], cols)
            z_start, z_stop = self._world_range_to_index_span(plane.z_range[0], plane.z_range[1], self.origin[2], self.spacing[2], rows)
            row_start = max(0, rows - 1 - z_stop)
            row_stop = min(rows - 1, rows - 1 - z_start)
        if row_stop < row_start or col_stop < col_start:
            return None, None
        return slice(int(row_start), int(row_stop) + 1), slice(int(col_start), int(col_stop) + 1)

    @staticmethod
    def _world_range_to_index_span(world_min: float, world_max: float, axis_origin: float, axis_spacing: float, size: int) -> tuple[int, int]:
        if size <= 0:
            return 0, -1
        spacing_value = max(abs(float(axis_spacing)), 1e-6)
        lower = (float(world_min) - float(axis_origin)) / spacing_value
        upper = (float(world_max) - float(axis_origin)) / spacing_value
        start = int(np.floor(min(lower, upper) + 1e-6))
        stop = int(np.ceil(max(lower, upper) - 1e-6))
        start = max(0, min(size - 1, start))
        stop = max(0, min(size - 1, stop))
        if stop < start:
            stop = start
        return start, stop

    def _world_to_texture_pixel(
        self,
        layer_spec: SurfaceLayerSpec,
        pick_position: object,
        image_shape: tuple[int, int],
    ) -> Optional[tuple[int, int]]:
        values = np.asarray(pick_position, dtype=np.float64).reshape(-1)
        if values.size < 3 or not np.all(np.isfinite(values[:3])):
            return None
        rows = max(int(image_shape[0]), 1)
        cols = max(int(image_shape[1]), 1)
        full_bounds = self._full_bounds()
        if full_bounds is None:
            plane = layer_spec.plane
            full_bounds = (plane.x_range[0], plane.x_range[1], plane.y_range[0], plane.y_range[1], plane.z_range[0], plane.z_range[1])
        x_min, x_max, y_min, y_max, z_min, z_max = [float(v) for v in full_bounds]
        orientation = str(layer_spec.orientation).lower()
        if orientation == 'axial':
            col = self._normalized_index(float(values[0]), x_min, x_max, cols)
            row = self._normalized_index(float(values[1]), y_max, y_min, rows)
        elif orientation == 'coronal':
            col = self._normalized_index(float(values[0]), x_min, x_max, cols)
            row = self._normalized_index(float(values[2]), z_max, z_min, rows)
        else:
            col = self._normalized_index(float(values[1]), y_min, y_max, cols)
            row = self._normalized_index(float(values[2]), z_max, z_min, rows)
        if row is None or col is None:
            return None
        return int(row), int(col)

    @staticmethod
    def _normalized_index(value: float, start: float, stop: float, size: int) -> Optional[int]:
        if size <= 0:
            return None
        if abs(float(stop) - float(start)) <= 1e-6:
            return 0
        normalized = (float(value) - float(start)) / (float(stop) - float(start))
        if not np.isfinite(normalized):
            return None
        normalized = max(0.0, min(1.0, normalized))
        return int(round(normalized * max(size - 1, 0)))
