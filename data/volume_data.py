from __future__ import annotations

"""Volume data container used by the VTK viewer.

The class loads a 3D NIfTI volume, preserves the source-grid metadata, and
reorients the display volume to a canonical anatomical orientation for stable
2D/3D visualization. Rendering-specific adjustments such as contrast are
applied without mutating the underlying display array.
"""

import os
from collections import OrderedDict
from dataclasses import dataclass, field

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, inv_ornt_aff, io_orientation, ornt_transform

from core.i18n import DEFAULT_LANGUAGE, LocalizedError, tr
from utils.vtk_utils import extract_spacing, normalize_to_uint8, sanitize_array




@dataclass
class SliceViewVolumeData:
    """Lightweight 2D slice model dedicated to the tri-planar T1 view."""

    display_array: np.ndarray | None = None
    shape: tuple[int, int, int] = ()
    contrast_value: int = 0
    value_range: tuple[float, float] = (0.0, 255.0)
    _orientation_views: dict[str, np.ndarray] = field(default_factory=dict)
    _slice_cache: OrderedDict = field(default_factory=OrderedDict)
    _slice_cache_limit: int = 24
    _lut_cache: dict[int, np.ndarray] = field(default_factory=dict)

    def configure_from_volume(self, volume_data: "VolumeData | None") -> None:
        self.display_array = None
        self.shape = ()
        self.contrast_value = 0
        self.value_range = (0.0, 255.0)
        self._orientation_views = {}
        self._slice_cache.clear()
        self._lut_cache.clear()

        if volume_data is None or volume_data.display_array is None:
            return

        self.display_array = np.asarray(volume_data.display_array, dtype=np.uint8)
        self.shape = tuple(int(v) for v in self.display_array.shape[:3])
        self.contrast_value = int(getattr(volume_data, 'contrast_value', 0))
        self.value_range = (0.0, 255.0)
        self._orientation_views = {
            'axial': np.transpose(self.display_array, (1, 0, 2))[::-1, :, :],
            'coronal': np.transpose(self.display_array, (2, 0, 1))[::-1, :, :],
            'sagittal': np.transpose(self.display_array, (2, 1, 0))[::-1, :, :],
        }

    @property
    def has_volume(self) -> bool:
        return bool(self.display_array is not None and len(self.shape) == 3)

    def set_contrast_value(self, slider_value: int) -> None:
        value = int(max(-100, min(100, slider_value)))
        if value == self.contrast_value:
            return
        self.contrast_value = value
        self._slice_cache.clear()

    def get_slice(self, orientation: str, cursor_ijk: tuple[int, int, int]) -> np.ndarray | None:
        if not self.has_volume:
            return None
        orientation_key = str(orientation).lower()
        orientation_view = self._orientation_views.get(orientation_key)
        if orientation_view is None:
            return None
        axis = {'sagittal': 0, 'coronal': 1, 'axial': 2}.get(orientation_key, 2)
        slice_index = int(cursor_ijk[axis])
        cache_key = (orientation_key, slice_index, int(self.contrast_value))
        cached = self._slice_cache.get(cache_key)
        if cached is not None:
            self._slice_cache.move_to_end(cache_key)
            return cached

        slice_array = np.asarray(orientation_view[:, :, slice_index], dtype=np.uint8)
        if self.contrast_value != 0:
            lut = self._contrast_lut(self.contrast_value)
            slice_array = np.take(lut, slice_array, mode='clip')
        slice_array = np.ascontiguousarray(slice_array, dtype=np.uint8)
        self._slice_cache[cache_key] = slice_array
        while len(self._slice_cache) > self._slice_cache_limit:
            self._slice_cache.popitem(last=False)
        return slice_array

    def get_rgb_slice(self, orientation: str, cursor_ijk: tuple[int, int, int]) -> np.ndarray | None:
        slice_array = self.get_slice(orientation, cursor_ijk)
        if slice_array is None:
            return None
        return np.repeat(slice_array[..., None], 3, axis=2)

    def _contrast_lut(self, contrast_value: int) -> np.ndarray:
        contrast_key = int(max(-100, min(100, contrast_value)))
        lut = self._lut_cache.get(contrast_key)
        if lut is not None:
            return lut
        if contrast_key == 0:
            lut = np.arange(256, dtype=np.uint8)
        else:
            factor = (259.0 * (contrast_key + 255.0)) / (255.0 * (259.0 - contrast_key))
            values = factor * (np.arange(256, dtype=np.float32) - 128.0) + 128.0
            lut = np.clip(values, 0.0, 255.0).astype(np.uint8)
        self._lut_cache[contrast_key] = lut
        return lut


class VolumeData:
    """Represent a loaded NIfTI volume and its render-ready state."""

    def __init__(self) -> None:
        self.file_path = ''
        self.raw_array: np.ndarray | None = None
        self.display_array: np.ndarray | None = None
        self.spacing = (1.0, 1.0, 1.0)
        self.shape: tuple[int, ...] = ()
        self.value_range = (0.0, 0.0)
        self.dtype_name = ''
        self.contrast_value = 0

        self.source_shape: tuple[int, ...] = ()
        self.source_spacing = (1.0, 1.0, 1.0)
        self.source_affine: np.ndarray | None = None
        self.display_affine: np.ndarray | None = None
        self._raw_to_display_ornt: np.ndarray | None = None
        self._raw_to_display_aff: np.ndarray | None = None

    def clear(self) -> None:
        """Reset the volume container to an empty state."""
        self.file_path = ''
        self.raw_array = None
        self.display_array = None
        self.spacing = (1.0, 1.0, 1.0)
        self.shape = ()
        self.value_range = (0.0, 0.0)
        self.dtype_name = ''
        self.contrast_value = 0
        self.source_shape = ()
        self.source_spacing = (1.0, 1.0, 1.0)
        self.source_affine = None
        self.display_affine = None
        self._raw_to_display_ornt = None
        self._raw_to_display_aff = None

    def load_from_nii(self, file_path: str) -> None:
        """Load a 3D NIfTI file and prepare the canonical display array."""
        if not file_path.lower().endswith('.nii'):
            raise LocalizedError('error_only_nii_supported')

        image = nib.load(file_path)
        source_data = sanitize_array(image.get_fdata(dtype=np.float32))
        if source_data.ndim != 3:
            raise LocalizedError('error_only_3d_nii_supported', dimension=source_data.ndim)

        canonical_image = nib.as_closest_canonical(image)
        display_data = sanitize_array(canonical_image.get_fdata(dtype=np.float32))
        if display_data.ndim != 3:
            raise LocalizedError('error_only_3d_canonical_supported', dimension=display_data.ndim)

        self.file_path = os.path.abspath(file_path)
        self.source_shape = tuple(int(v) for v in source_data.shape)
        self.source_spacing = extract_spacing(image.header)
        self.source_affine = np.asarray(image.affine, dtype=np.float64)
        self.display_affine = np.asarray(canonical_image.affine, dtype=np.float64)
        self._raw_to_display_ornt = np.asarray(
            ornt_transform(io_orientation(self.source_affine), io_orientation(self.display_affine)),
            dtype=np.float64,
        )
        display_to_raw_aff = inv_ornt_aff(self._raw_to_display_ornt, self.source_shape)
        self._raw_to_display_aff = np.linalg.inv(np.asarray(display_to_raw_aff, dtype=np.float64))

        self.raw_array = display_data
        self.spacing = extract_spacing(canonical_image.header)
        self.shape = tuple(int(v) for v in display_data.shape)
        self.value_range = (float(np.min(display_data)), float(np.max(display_data)))
        self.dtype_name = str(display_data.dtype)
        self.prepare_display_data()

    def validate_data(self) -> None:
        """Ensure that a valid 3D volume is available."""
        if self.raw_array is None:
            raise LocalizedError('error_no_volume_loaded')
        if self.raw_array.ndim != 3:
            raise LocalizedError('error_loaded_volume_not_3d')

    def prepare_display_data(self) -> None:
        """Create the normalized uint8 array used by the renderer."""
        self.validate_data()
        self.display_array = normalize_to_uint8(self.raw_array)

    def set_contrast_value(self, slider_value: int) -> None:
        """Store the contrast control value used for rendering."""
        self.contrast_value = int(max(-100, min(100, slider_value)))

    def _apply_contrast(self, array: np.ndarray) -> np.ndarray:
        """Apply display contrast to a render-ready uint8 array."""
        if self.contrast_value == 0:
            return np.array(array, copy=True)

        factor = (259.0 * (self.contrast_value + 255.0)) / (255.0 * (259.0 - self.contrast_value))
        result = factor * (array.astype(np.float32) - 128.0) + 128.0
        return np.clip(result, 0.0, 255.0).astype(np.uint8)

    def get_render_array(self) -> np.ndarray:
        """Return the contrast-adjusted array consumed by the renderer."""
        self.validate_data()
        return self._apply_contrast(self.display_array)

    def map_raw_to_display_coords_batch(self, coords_ijk: np.ndarray) -> np.ndarray:
        """Map source-grid voxel coordinates into the canonical display grid."""
        coords = np.asarray(coords_ijk, dtype=np.float64).reshape(-1, 3)
        if coords.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        transform = self._raw_to_display_aff
        if transform is None or len(self.source_shape) != 3:
            return np.asarray(coords, dtype=np.float64)

        ones = np.ones((coords.shape[0], 1), dtype=np.float64)
        raw_h = np.concatenate([coords, ones], axis=1)
        display_h = raw_h @ transform.T
        return np.asarray(display_h[:, :3], dtype=np.float64)

    def map_raw_indices_to_display_indices_batch(self, coords_ijk: np.ndarray) -> np.ndarray:
        """Map integer source-grid voxel indices into the canonical display grid using nibabel orientation semantics.

        The rows of ``_raw_to_display_ornt`` correspond to the *input/raw* axes, not the output/display axes.
        Each row says where a raw axis lands in display space and whether that axis is flipped.
        """
        coords = np.asarray(coords_ijk, dtype=np.int64).reshape(-1, 3)
        if coords.size == 0:
            return np.zeros((0, 3), dtype=np.int64)
        ornt = self._raw_to_display_ornt
        if ornt is None or len(self.source_shape) != 3:
            return np.asarray(coords, dtype=np.int64)

        mapped = np.zeros((coords.shape[0], 3), dtype=np.int64)
        source_shape = np.asarray(self.source_shape[:3], dtype=np.int64)
        for raw_axis in range(3):
            display_axis = int(ornt[raw_axis, 0])
            direction = int(ornt[raw_axis, 1])
            values = coords[:, raw_axis]
            if direction == 1:
                mapped[:, display_axis] = values
            else:
                mapped[:, display_axis] = (source_shape[raw_axis] - 1) - values
        return mapped

    def map_raw_coords_to_display_coords_via_splat_batch(self, coords_ijk: np.ndarray) -> np.ndarray:
        """Map floating-point source-grid voxel coordinates by mimicking the ROI mask splat-and-reorient path.

        Each point is expanded to the unique floor/ceil source voxels used by ROI backprojection, those integer
        voxels are transformed with the same orientation mapping as the ROI masks, and the display-space centroid
        of the resulting voxel set is returned."""
        coords = np.asarray(coords_ijk, dtype=np.float64).reshape(-1, 3)
        if coords.size == 0:
            return np.zeros((0, 3), dtype=np.float64)

        source_shape = np.asarray(self.source_shape[:3], dtype=np.int64)
        mapped = np.full((coords.shape[0], 3), np.nan, dtype=np.float64)

        for index, coord in enumerate(coords):
            if coord.size < 3 or not np.all(np.isfinite(coord[:3])):
                continue

            x0 = int(np.floor(coord[0]))
            y0 = int(np.floor(coord[1]))
            z0 = int(np.floor(coord[2]))
            x1 = int(np.ceil(coord[0]))
            y1 = int(np.ceil(coord[1]))
            z1 = int(np.ceil(coord[2]))

            raw_neighbors = np.asarray([
                [x0, y0, z0],
                [x1, y0, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y1, z0],
                [x1, y0, z1],
                [x0, y1, z1],
                [x1, y1, z1],
            ], dtype=np.int64)
            raw_neighbors = np.unique(raw_neighbors, axis=0)
            valid = np.all((raw_neighbors >= 0) & (raw_neighbors < source_shape), axis=1)
            raw_neighbors = raw_neighbors[valid]
            if raw_neighbors.size == 0:
                continue

            display_neighbors = self.map_raw_indices_to_display_indices_batch(raw_neighbors)
            mapped[index, :] = np.mean(display_neighbors.astype(np.float64), axis=0)

        return mapped

    def reorient_array_raw_to_display(self, array: np.ndarray) -> np.ndarray:
        """Reorient a source-grid array into the canonical display grid."""
        data = np.asarray(array)
        if data.ndim != 3:
            raise LocalizedError('error_only_3d_reorientation')
        ornt = self._raw_to_display_ornt
        if ornt is None:
            return np.ascontiguousarray(data)
        return np.ascontiguousarray(apply_orientation(data, ornt))

    def get_metadata_text(self, language: str = DEFAULT_LANGUAGE) -> str:
        """Build a localized human-readable summary for the control panel."""
        if self.raw_array is None:
            return tr('metadata_no_file_loaded', language)

        source_spacing = f'({self.source_spacing[0]:.3f}, {self.source_spacing[1]:.3f}, {self.source_spacing[2]:.3f})'
        display_spacing = f'({self.spacing[0]:.3f}, {self.spacing[1]:.3f}, {self.spacing[2]:.3f})'
        lines = [tr('metadata_file', language, name=os.path.basename(self.file_path))]
        if self.source_shape and self.shape and tuple(self.source_shape) != tuple(self.shape):
            lines.append(tr('metadata_source_shape', language, shape=self.source_shape))
            lines.append(tr('metadata_display_shape', language, shape=self.shape))
        else:
            lines.append(tr('metadata_shape', language, shape=self.shape))
        if tuple(self.source_spacing) != tuple(self.spacing):
            lines.append(tr('metadata_source_spacing', language, spacing=source_spacing))
            lines.append(tr('metadata_display_spacing', language, spacing=display_spacing))
        else:
            lines.append(tr('metadata_spacing', language, spacing=display_spacing))
        lines.append(tr('metadata_display_orientation', language))
        lines.append(tr('metadata_data_type', language, dtype=self.dtype_name))
        lines.append(
            tr(
                'metadata_intensity_range',
                language,
                minimum=self.value_range[0],
                maximum=self.value_range[1],
            )
        )
        return '\n'.join(lines)
