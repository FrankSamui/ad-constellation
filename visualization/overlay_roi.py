from __future__ import annotations

from typing import Iterable, List, Optional

import time
import nibabel as nib
import numpy as np
from utils.vtk_compat import vtk

from utils.debug_utils import debug_log, warn_log

from utils.vtk_utils import numpy_to_vtk_data_array
from visualization.color_maps import sample_roi_rgba_signed


class ROIOverlayController:
    """Creates ROI mask actors for significant regions in the current display space."""

    def __init__(self) -> None:
        self.enabled = False
        self.roi_items: List[dict] = []
        self._atlas_path: Optional[str] = None
        self._label_map: dict = {}
        self._atlas_array: Optional[np.ndarray] = None
        self._atlas_label_count_cache: dict[int, int] = {}
        self._native_roi_masks: dict[int, np.ndarray] = {}
        self._display_spacing = (1.0, 1.0, 1.0)
        self._display_origin = (0.0, 0.0, 0.0)
        self._actors: List[vtk.vtkActor] = []
        self._actor_cache: dict[int, vtk.vtkActor] = {}
        self._cached_clip_signature: Optional[tuple[float, ...]] = None
        self._clip_planes: list[vtk.vtkPlane] = []
        self._clip_attached_mapper_keys: set[str] = set()
        self._display_nonzero_voxels = 0
        self._mask_voxel_count_cache: dict[int, int] = {}
        self._slice_cache: dict[tuple, np.ndarray] = {}
        self._rgba_volume_cache: Optional[np.ndarray] = None
        self._renderable_items_cache: Optional[List[dict]] = None
        self._interaction_preview_active = False
        self.brightness = 0.5
        self._score_range_cache: tuple[float, float] = (-0.001, 0.001)
        self._clip_bounds: Optional[tuple[float, float, float, float, float, float]] = None

    def configure(
        self,
        atlas_path: str,
        label_map: dict,
        *,
        native_roi_masks: Optional[dict[int, np.ndarray]] = None,
        display_spacing: Optional[tuple[float, float, float]] = None,
    ) -> None:
        self._atlas_path = atlas_path
        self._label_map = label_map or {}
        self._atlas_array = None
        self._atlas_label_count_cache = {}
        self._actors = []
        self._actor_cache = {}
        self._cached_clip_signature = None
        self._clip_planes = []
        self._clip_attached_mapper_keys = set()
        self._native_roi_masks = {int(key): np.asarray(value, dtype=np.uint8) for key, value in (native_roi_masks or {}).items()}
        self._mask_voxel_count_cache = {int(key): int(np.count_nonzero(mask)) for key, mask in self._native_roi_masks.items()}
        self._display_nonzero_voxels = int(sum(self._mask_voxel_count_cache.values()))
        self._slice_cache = {}
        self._rgba_volume_cache = None
        self._renderable_items_cache = None
        if display_spacing is not None:
            self._display_spacing = tuple(float(display_spacing[i]) for i in range(3))
        else:
            self._display_spacing = (1.0, 1.0, 1.0)
        self._display_origin = (0.0, 0.0, 0.0)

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

    def set_brightness(self, value: float) -> None:
        self.brightness = max(0.2, float(value))
        self._slice_cache = {}
        self._rgba_volume_cache = None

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
        self._cached_clip_signature = self._clip_signature()
        if self._clip_bounds is None:
            for actor in self._actor_cache.values():
                mapper = actor.GetMapper() if actor is not None else None
                if mapper is not None and hasattr(mapper, 'RemoveAllClippingPlanes'):
                    mapper.RemoveAllClippingPlanes()
            self._clip_attached_mapper_keys.clear()
            return
        self._update_clip_plane_origins()

    def update_items(self, roi_items: Iterable[dict]) -> None:
        self.roi_items = list(roi_items)
        self._score_range_cache = self._compute_alpha_legend_range()
        self._slice_cache = {}
        self._rgba_volume_cache = None
        self._renderable_items_cache = None

    def clear(self, renderer: Optional[vtk.vtkRenderer] = None) -> None:
        if renderer is not None:
            for actor in self._actors:
                renderer.RemoveActor(actor)
        self._actors = []

    def _clip_signature(self) -> Optional[tuple[float, ...]]:
        if self._clip_bounds is None:
            return None
        return tuple(round(float(value), 3) for value in self._clip_bounds)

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
    def _apply_actor_style(actor: vtk.vtkActor, score_alpha: float, alpha_max_abs: float, brightness: float) -> None:
        prop = actor.GetProperty()
        rgba = sample_roi_rgba_signed(score_alpha, alpha_max_abs, brightness)
        prop.SetColor(*rgba[:3])
        prop.SetOpacity(rgba[3])
        prop.SetInterpolationToPhong()
        prop.SetAmbient(min(1.0, 0.42 + 0.08 * max(0.6, float(brightness))))
        prop.SetDiffuse(0.62)
        prop.SetSpecular(0.10)
        prop.SetSpecularPower(10.0)

    def refresh(self, renderer: Optional[vtk.vtkRenderer]) -> None:
        started = time.perf_counter()
        debug_log(f'[ROIOverlay] Refresh requested. enabled={self.enabled}, roi_items={len(self.roi_items)}')
        if renderer is None:
            warn_log('[ROIOverlay] Refresh skipped because renderer is None.')
            return
        self.clear(renderer)
        if not self.enabled or not self.roi_items:
            debug_log('[ROIOverlay] Refresh finished without rendering because overlay is disabled or empty.')
            return

        filtered_items = self._get_renderable_items()
        alpha_max_abs = self._alpha_max_abs()
        debug_log(f'[ROIOverlay] Renderable ROI count={len(filtered_items)} alpha_max_abs={alpha_max_abs:.8f}')
        for item in filtered_items:
            roi_id = item.get('roi_id')
            if roi_id is None:
                continue
            roi_int = int(roi_id)
            mask = self._get_mask_for_roi(roi_int)
            mask_voxels = self._mask_voxel_count_cache.get(roi_int, 0)
            if mask is None or int(mask_voxels) <= 0:
                continue
            score_alpha = float(item.get('score_alpha', 0.0))
            actor = self._actor_cache.get(roi_int)
            if actor is None:
                debug_log(f'[ROIOverlay] Building actor for roi_id={roi_int} voxels={int(mask_voxels)}')
                actor = self._build_actor(mask)
                self._actor_cache[roi_int] = actor
            self._apply_actor_style(actor, score_alpha, alpha_max_abs, self.brightness)
            self._apply_mapper_clip_bounds(actor)
            actor.SetVisibility(not self._interaction_preview_active)
            renderer.AddActor(actor)
            self._actors.append(actor)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        debug_log(f'[ROIOverlay] Refresh completed. actor_count={len(self._actors)} elapsed_ms={elapsed_ms:.1f}')

    def _get_mask_for_roi(self, roi_id: int) -> Optional[np.ndarray]:
        mask = self._native_roi_masks.get(int(roi_id))
        if mask is not None:
            return mask
        atlas = self._ensure_atlas_loaded()
        if atlas is None:
            return None
        mask = np.asarray(atlas == int(roi_id), dtype=np.uint8)
        self._native_roi_masks[int(roi_id)] = mask
        self._mask_voxel_count_cache[int(roi_id)] = int(np.count_nonzero(mask))
        return mask

    def _mask_voxel_count(self, roi_id: int) -> int:
        roi_int = int(roi_id)
        cached = self._mask_voxel_count_cache.get(roi_int)
        if cached is not None:
            return int(cached)
        atlas = self._ensure_atlas_loaded()
        if atlas is None:
            return 0
        count = int(self._atlas_label_count_cache.get(roi_int, 0))
        self._mask_voxel_count_cache[roi_int] = count
        return count

    def _filter_renderable_items(self, items: Iterable[dict]) -> List[dict]:
        renderable: List[dict] = []
        for item in items:
            roi_id = item.get('roi_id')
            if roi_id is None:
                continue
            mask_voxels = self._mask_voxel_count(int(roi_id))
            if mask_voxels <= 0:
                continue
            if self._display_nonzero_voxels > 0:
                fraction = mask_voxels / float(self._display_nonzero_voxels)
                if fraction >= 0.12:
                    continue
            renderable.append(item)
            if len(renderable) >= 12:
                break
        return renderable

    def _get_renderable_items(self) -> List[dict]:
        if self._renderable_items_cache is None:
            self._renderable_items_cache = self._filter_renderable_items(self.roi_items)
        return list(self._renderable_items_cache)

    def _alpha_max_abs(self, items: Optional[Iterable[dict]] = None) -> float:
        source_items = list(self.roi_items if items is None else items)
        values = [abs(float(item.get('score_alpha', 0.0))) for item in source_items]
        return max(max(values, default=0.0), 1e-6)

    def _compute_alpha_legend_range(self, items: Optional[Iterable[dict]] = None) -> tuple[float, float]:
        alpha_max_abs = self._alpha_max_abs(items)
        per_mille_max = 1000.0 * alpha_max_abs
        return -float(per_mille_max), float(per_mille_max)

    def get_importance_range(self, filtered_items: Optional[Iterable[dict]] = None) -> tuple[float, float]:
        items = self.roi_items if filtered_items is None else list(filtered_items)
        self._score_range_cache = self._compute_alpha_legend_range(items)
        return self._score_range_cache

    def _ensure_atlas_loaded(self) -> Optional[np.ndarray]:
        if self._atlas_array is not None:
            return self._atlas_array
        if not self._atlas_path:
            return None
        image = nib.load(self._atlas_path)
        self._atlas_array = np.asarray(image.get_fdata(), dtype=np.int16)
        labels, counts = np.unique(self._atlas_array, return_counts=True)
        self._atlas_label_count_cache = {
            int(label): int(count)
            for label, count in zip(labels.tolist(), counts.tolist())
            if int(label) != 0
        }
        if not self._native_roi_masks:
            zooms = image.header.get_zooms()
            self._display_spacing = tuple(float(zooms[i]) for i in range(3)) if len(zooms) >= 3 else (1.0, 1.0, 1.0)
            self._display_nonzero_voxels = int(np.count_nonzero(self._atlas_array))
        return self._atlas_array

    @staticmethod
    def _extract_display_slice(array: np.ndarray, orientation: str, cursor_ijk: tuple[int, int, int]) -> np.ndarray:
        i, j, k = cursor_ijk
        if orientation == 'axial':
            return np.flipud(np.asarray(array[:, :, int(k)]).T)
        if orientation == 'coronal':
            return np.flipud(np.asarray(array[:, int(j), :]).T)
        return np.flipud(np.asarray(array[int(i), :, :]).T)

    @staticmethod
    def _slice_index_for_orientation(orientation: str, cursor_ijk: tuple[int, int, int]) -> int:
        axis = {'sagittal': 0, 'coronal': 1, 'axial': 2}.get(str(orientation).lower(), 2)
        return int(cursor_ijk[axis])

    @staticmethod
    def _extract_display_rgba_slice(array: np.ndarray, orientation: str, cursor_ijk: tuple[int, int, int]) -> np.ndarray:
        i, j, k = cursor_ijk
        if orientation == 'axial':
            return np.flipud(np.transpose(np.asarray(array[:, :, int(k), :]), (1, 0, 2)))
        if orientation == 'coronal':
            return np.flipud(np.transpose(np.asarray(array[:, int(j), :, :]), (1, 0, 2)))
        return np.flipud(np.transpose(np.asarray(array[int(i), :, :, :]), (1, 0, 2)))

    def _build_rgba_volume_cache(self) -> Optional[np.ndarray]:
        if self._rgba_volume_cache is not None:
            return self._rgba_volume_cache
        filtered_items = self._get_renderable_items()
        if not filtered_items:
            return None
        reference_mask = None
        for item in filtered_items:
            roi_id = item.get('roi_id')
            if roi_id is None:
                continue
            reference_mask = self._get_mask_for_roi(int(roi_id))
            if reference_mask is not None:
                break
        if reference_mask is None:
            return None
        voxel_count = int(np.prod(reference_mask.shape, dtype=np.int64))
        required_bytes = voxel_count * 4
        if required_bytes > 512 * 1024 * 1024:
            warn_log(f'[ROIOverlay] Dense RGBA cache skipped because it requires {required_bytes / (1024 ** 2):.1f} MiB.')
            return None
        volume = np.zeros(tuple(int(v) for v in reference_mask.shape[:3]) + (4,), dtype=np.uint8)
        alpha_max_abs = self._alpha_max_abs()
        for item in filtered_items:
            roi_id = item.get('roi_id')
            if roi_id is None:
                continue
            mask = self._get_mask_for_roi(int(roi_id))
            if mask is None:
                continue
            if self._mask_voxel_count_cache.get(int(roi_id), 0) <= 0:
                continue
            mask_bool = np.asarray(mask, dtype=bool)
            rgba = sample_roi_rgba_signed(float(item.get('score_alpha', 0.0)), alpha_max_abs, self.brightness)
            volume[mask_bool] = np.asarray([
                int(max(0, min(255, round(rgba[0] * 255.0)))),
                int(max(0, min(255, round(rgba[1] * 255.0)))),
                int(max(0, min(255, round(rgba[2] * 255.0)))),
                int(max(0, min(255, round(rgba[3] * 255.0)))),
            ], dtype=np.uint8)
        self._rgba_volume_cache = volume
        debug_log(f'[ROIOverlay] Dense RGBA cache built. shape={volume.shape}, size_mib={volume.nbytes / (1024 ** 2):.1f}')
        return self._rgba_volume_cache

    def get_slice_rgba(self, orientation: str, cursor_ijk: tuple[int, int, int]) -> Optional[np.ndarray]:
        if not self.enabled or not self.roi_items:
            return None

        filtered_items = self._get_renderable_items()
        if not filtered_items:
            return None
        rgba_volume = self._build_rgba_volume_cache()
        if rgba_volume is not None:
            slice_index = self._slice_index_for_orientation(orientation, cursor_ijk)
            dense_cache_key = ('dense', str(orientation), int(slice_index), id(rgba_volume))
            cached_dense_slice = self._slice_cache.get(dense_cache_key)
            if cached_dense_slice is None:
                cached_dense_slice = np.ascontiguousarray(self._extract_display_rgba_slice(rgba_volume, orientation, cursor_ijk))
                self._slice_cache[dense_cache_key] = cached_dense_slice
            return np.asarray(cached_dense_slice, dtype=np.uint8)
        item_signature = tuple((int(item.get('roi_id', 0)), round(float(item.get('score_alpha', 0.0)), 6)) for item in filtered_items)
        slice_index = self._slice_index_for_orientation(orientation, cursor_ijk)
        cache_key = (str(orientation), int(slice_index), round(float(self.brightness), 3), item_signature)
        cached_overlay = self._slice_cache.get(cache_key)
        if cached_overlay is not None:
            return np.asarray(cached_overlay, dtype=np.uint8)

        reference_mask = None
        for item in filtered_items:
            roi_id = item.get('roi_id')
            if roi_id is None:
                continue
            reference_mask = self._get_mask_for_roi(int(roi_id))
            if reference_mask is not None:
                break
        if reference_mask is None:
            return None

        base_slice = self._extract_display_slice(np.zeros_like(reference_mask, dtype=np.uint8), orientation, cursor_ijk)
        overlay = np.zeros(base_slice.shape + (4,), dtype=np.uint8)
        alpha_max_abs = self._alpha_max_abs()
        for item in filtered_items:
            roi_id = item.get('roi_id')
            if roi_id is None:
                continue
            mask = self._get_mask_for_roi(int(roi_id))
            if mask is None:
                continue
            mask_slice = self._extract_display_slice(mask.astype(bool), orientation, cursor_ijk)
            if not np.any(mask_slice):
                continue
            score_alpha = float(item.get('score_alpha', 0.0))
            rgba = sample_roi_rgba_signed(score_alpha, alpha_max_abs, self.brightness)
            rgba_uint8 = np.array([
                int(max(0, min(255, round(rgba[0] * 255.0)))),
                int(max(0, min(255, round(rgba[1] * 255.0)))),
                int(max(0, min(255, round(rgba[2] * 255.0)))),
                int(max(0, min(255, round(rgba[3] * 255.0)))),
            ], dtype=np.uint8)
            overlay[mask_slice.astype(bool)] = rgba_uint8
        self._slice_cache[cache_key] = np.asarray(overlay, dtype=np.uint8)
        return overlay


    def iter_warm_up_render_cache(
        self,
        slice_requests: Optional[Iterable[tuple[str, tuple[int, int, int]]]] = None,
    ):
        """Incrementally pre-build ROI caches so the Qt event loop can remain responsive."""
        filtered_items = self._get_renderable_items()
        for item in filtered_items:
            roi_id = item.get('roi_id')
            if roi_id is None:
                continue
            roi_int = int(roi_id)
            if roi_int not in self._actor_cache:
                mask = self._get_mask_for_roi(roi_int)
                if mask is not None and int(np.count_nonzero(mask)) > 0:
                    self._actor_cache[roi_int] = self._build_actor(mask)
            yield ('actor', roi_int)

        if self._rgba_volume_cache is None and filtered_items:
            reference_mask = None
            for item in filtered_items:
                roi_id = item.get('roi_id')
                if roi_id is None:
                    continue
                reference_mask = self._get_mask_for_roi(int(roi_id))
                if reference_mask is not None:
                    break
            if reference_mask is not None:
                voxel_count = int(np.prod(reference_mask.shape, dtype=np.int64))
                required_bytes = voxel_count * 4
                if required_bytes <= 512 * 1024 * 1024:
                    volume = np.zeros(tuple(int(v) for v in reference_mask.shape[:3]) + (4,), dtype=np.uint8)
                    alpha_max_abs = self._alpha_max_abs()
                    for item in filtered_items:
                        roi_id = item.get('roi_id')
                        if roi_id is None:
                            continue
                        roi_int = int(roi_id)
                        mask = self._get_mask_for_roi(roi_int)
                        if mask is not None and self._mask_voxel_count_cache.get(roi_int, 0) > 0:
                            rgba = sample_roi_rgba_signed(float(item.get('score_alpha', 0.0)), alpha_max_abs, self.brightness)
                            volume[np.asarray(mask, dtype=bool)] = np.asarray([
                                int(max(0, min(255, round(rgba[0] * 255.0)))),
                                int(max(0, min(255, round(rgba[1] * 255.0)))),
                                int(max(0, min(255, round(rgba[2] * 255.0)))),
                                int(max(0, min(255, round(rgba[3] * 255.0)))),
                            ], dtype=np.uint8)
                        yield ('rgba', roi_int)
                    self._rgba_volume_cache = volume
                    debug_log(
                        f'[ROIOverlay] Dense RGBA cache built incrementally. '
                        f'shape={volume.shape}, size_mib={volume.nbytes / (1024 ** 2):.1f}'
                    )
                else:
                    warn_log(
                        f'[ROIOverlay] Dense RGBA cache skipped because it requires '
                        f'{required_bytes / (1024 ** 2):.1f} MiB.'
                    )

        for orientation, cursor_ijk in list(slice_requests or []):
            try:
                self.get_slice_rgba(str(orientation), tuple(int(v) for v in cursor_ijk[:3]))
            except Exception:
                pass
            yield ('slice', str(orientation))

    def warm_up_render_cache(self, slice_requests: Optional[Iterable[tuple[str, tuple[int, int, int]]]] = None) -> None:
        """Pre-build ROI geometry and optional slice overlays for the current display space."""
        for _step in self.iter_warm_up_render_cache(slice_requests):
            pass

    def _build_actor(self, mask: np.ndarray) -> vtk.vtkActor:
        image = vtk.vtkImageData()
        image.SetDimensions(mask.shape)
        image.SetSpacing(self._display_spacing)
        image.SetOrigin(self._display_origin)
        vtk_array = numpy_to_vtk_data_array(mask.astype(np.uint8))
        vtk_array.SetName('ROIOverlayMask')
        image.GetPointData().SetScalars(vtk_array)

        contour = vtk.vtkDiscreteMarchingCubes()
        contour.SetInputData(image)
        contour.GenerateValues(1, 1, 1)
        contour.Update()

        smoother = vtk.vtkWindowedSincPolyDataFilter()
        smoother.SetInputConnection(contour.GetOutputPort())
        smoother.SetNumberOfIterations(12)
        smoother.BoundarySmoothingOff()
        smoother.FeatureEdgeSmoothingOff()
        smoother.SetPassBand(0.05)
        smoother.NonManifoldSmoothingOn()
        smoother.NormalizeCoordinatesOn()
        smoother.Update()

        surface_output = smoother.GetOutputPort()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(surface_output)
        mapper.ScalarVisibilityOff()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        return actor
