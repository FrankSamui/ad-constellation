from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import nibabel as nib
import numpy as np


class NiiValidationError(ValueError):
    """Raised when an input NIfTI volume does not meet runtime requirements."""


@dataclass(frozen=True)
class CaseFileSet:
    """Resolved file paths for one original/GM/deformation-field case."""

    subject: str
    native_path: str
    gm_path: str | None
    y_path: str | None

    @property
    def has_gm(self) -> bool:
        return bool(self.gm_path)

    @property
    def has_deformation_field(self) -> bool:
        return bool(self.y_path)

    @property
    def has_full_inference_inputs(self) -> bool:
        return self.has_gm and self.has_deformation_field


@dataclass(frozen=True)
class PackedVoxelSet:
    """Sparse voxel coordinates packed as sorted flat indices on a known 3D grid."""

    flat_index: np.ndarray
    shape: tuple[int, int, int]
    bbox_min: tuple[int, int, int]
    bbox_max: tuple[int, int, int]

    def is_empty(self) -> bool:
        return int(np.asarray(self.flat_index).size) == 0


@dataclass(frozen=True)
class CroppedVoxelMask:
    """Dense cropped binary mask reconstructed from a sparse voxel set."""

    mask: np.ndarray
    bbox_min: tuple[int, int, int]
    bbox_max: tuple[int, int, int]


def _require_nii_suffix(file_path: str) -> None:
    if not str(file_path).lower().endswith('.nii'):
        raise NiiValidationError('Only .nii files are supported in the current version.')


def extract_subject_from_path(file_path: str) -> str:
    _require_nii_suffix(file_path)
    file_name = os.path.basename(file_path)
    subject = file_name[:-4]
    lowered = subject.lower()
    if lowered.startswith('mwp1') or lowered.startswith('y_'):
        raise NiiValidationError('Please select the original image named as subject.nii, not the GM or deformation-field file.')
    if not subject:
        raise NiiValidationError('The selected NIfTI file name is invalid.')
    return subject


def resolve_case_file_set(native_file_path: str, *, require_full_set: bool = False) -> CaseFileSet:
    subject = extract_subject_from_path(native_file_path)
    native_path = str(Path(native_file_path).resolve())
    native_dir = str(Path(native_path).parent)
    gm_candidate = Path(native_dir) / f'mwp1{subject}.nii'
    y_candidate = Path(native_dir) / f'y_{subject}.nii'

    if not Path(native_path).exists():
        raise NiiValidationError(f'The selected original image was not found: {native_path}')

    gm_path = str(gm_candidate) if gm_candidate.exists() else None
    y_path = str(y_candidate) if y_candidate.exists() else None

    if require_full_set and (gm_path is None or y_path is None):
        missing_names = []
        if gm_path is None:
            missing_names.append(gm_candidate.name)
        if y_path is None:
            missing_names.append(y_candidate.name)
        raise NiiValidationError(
            'The selected case is incomplete for inference. Expected these files in the same folder: '
            f'{subject}.nii, mwp1{subject}.nii, y_{subject}.nii. Missing: {", ".join(missing_names)}.'
        )
    return CaseFileSet(subject=subject, native_path=native_path, gm_path=gm_path, y_path=y_path)


def load_nii_image(file_path: str) -> nib.spatialimages.SpatialImage:
    _require_nii_suffix(file_path)
    return nib.load(file_path)


def load_nii_array(file_path: str) -> np.ndarray:
    image = load_nii_image(file_path)
    array = image.get_fdata(dtype=np.float32)
    if array.ndim != 3:
        raise NiiValidationError(f'The NIfTI volume must be 3D. Current dimension: {array.ndim}.')
    return np.asarray(array, dtype=np.float32)


def load_nii_array_and_affine(file_path: str) -> tuple[np.ndarray, np.ndarray]:
    image = load_nii_image(file_path)
    array = image.get_fdata(dtype=np.float32)
    if array.ndim != 3:
        raise NiiValidationError(f'The NIfTI volume must be 3D. Current dimension: {array.ndim}.')
    return np.asarray(array, dtype=np.float32), np.asarray(image.affine, dtype=np.float64)


def normalize_y_field_shape(y_array: np.ndarray) -> np.ndarray:
    if y_array.ndim == 5 and y_array.shape[3] == 1 and y_array.shape[4] == 3:
        return np.asarray(y_array[:, :, :, 0, :], dtype=np.float32)
    if y_array.ndim == 4 and y_array.shape[3] == 3:
        return np.asarray(y_array, dtype=np.float32)
    raise NiiValidationError(
        f'The deformation field must have shape (X, Y, Z, 1, 3) or (X, Y, Z, 3). Current shape: {tuple(y_array.shape)}.'
    )


def load_deformation_field(file_path: str) -> tuple[np.ndarray, np.ndarray]:
    image = load_nii_image(file_path)
    array = image.get_fdata(dtype=np.float32)
    normalized = normalize_y_field_shape(np.asarray(array, dtype=np.float32))
    return normalized, np.asarray(image.affine, dtype=np.float64)


def validate_expected_shape(array: np.ndarray, expected_shape: Sequence[int]) -> None:
    expected = tuple(int(x) for x in expected_shape)
    if tuple(array.shape) != expected:
        raise NiiValidationError(f'NIfTI shape mismatch. Expected {expected}, received {tuple(array.shape)}.')


def validate_affine_close(reference_affine: np.ndarray, candidate_affine: np.ndarray, *, context: str, atol: float = 1e-4) -> None:
    ref = np.asarray(reference_affine, dtype=np.float64)
    cand = np.asarray(candidate_affine, dtype=np.float64)
    if ref.shape != (4, 4) or cand.shape != (4, 4):
        raise NiiValidationError(f'{context} affine must be 4x4. reference={ref.shape}, candidate={cand.shape}.')
    if not np.allclose(ref, cand, atol=float(atol)):
        raise NiiValidationError(
            f'{context} affine mismatch. The involved volumes do not share the same spatial grid within tolerance {atol}.'
        )


def validate_same_grid(
    reference_array: np.ndarray,
    candidate_array: np.ndarray,
    reference_affine: np.ndarray,
    candidate_affine: np.ndarray,
    *,
    context: str,
    atol: float = 1e-4,
) -> None:
    reference_shape = tuple(int(v) for v in np.asarray(reference_array).shape[:3])
    candidate_shape = tuple(int(v) for v in np.asarray(candidate_array).shape[:3])
    if reference_shape != candidate_shape:
        raise NiiValidationError(
            f'{context} shape mismatch. reference={reference_shape}, candidate={candidate_shape}.'
        )
    validate_affine_close(reference_affine, candidate_affine, context=context, atol=atol)


def validate_atlas_compatibility(
    gm_array: np.ndarray,
    atlas_array: np.ndarray,
    gm_affine: np.ndarray | None = None,
    atlas_affine: np.ndarray | None = None,
    *,
    atol: float = 1e-4,
) -> None:
    atlas_shape = tuple(int(v) for v in np.asarray(atlas_array).shape[:3])
    gm_shape = tuple(int(v) for v in np.asarray(gm_array).shape[:3])
    if gm_shape != atlas_shape:
        raise NiiValidationError(
            f'rlpba40.nii is incompatible with the current GM NIfTI volume or atlas space. atlas={atlas_shape}, gm={gm_shape}.'
        )
    if gm_affine is not None and atlas_affine is not None:
        validate_affine_close(gm_affine, atlas_affine, context='Atlas and GM', atol=atol)


def voxel_to_world(ijk: Sequence[float], affine: np.ndarray) -> np.ndarray:
    voxel_h = np.ones(4, dtype=np.float64)
    voxel_h[:3] = np.asarray(ijk, dtype=np.float64)[:3]
    return np.asarray(affine, dtype=np.float64) @ voxel_h


def world_to_voxel(xyz: Sequence[float], affine: np.ndarray) -> np.ndarray:
    world_h = np.ones(4, dtype=np.float64)
    world_h[:3] = np.asarray(xyz, dtype=np.float64)[:3]
    return np.linalg.inv(np.asarray(affine, dtype=np.float64)) @ world_h


def world_to_voxel_batch(world_xyz: np.ndarray, affine: np.ndarray) -> np.ndarray:
    coords = np.asarray(world_xyz, dtype=np.float64).reshape(-1, 3)
    affine_inv = np.linalg.inv(np.asarray(affine, dtype=np.float64))
    ones = np.ones((coords.shape[0], 1), dtype=np.float64)
    world_h = np.concatenate([coords, ones], axis=1)
    voxel_h = world_h @ affine_inv.T
    return np.asarray(voxel_h[:, :3], dtype=np.float64)


def map_gm_coords_to_native_voxels_batch(coords_ijk: np.ndarray, y_array: np.ndarray, native_affine: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords_ijk, dtype=np.int64).reshape(-1, 3)
    x_dim, y_dim, z_dim = y_array.shape[:3]
    coords = np.asarray(coords, dtype=np.int64)
    coords[:, 0] = np.clip(coords[:, 0], 0, max(0, x_dim - 1))
    coords[:, 1] = np.clip(coords[:, 1], 0, max(0, y_dim - 1))
    coords[:, 2] = np.clip(coords[:, 2], 0, max(0, z_dim - 1))
    native_world = np.asarray(y_array[coords[:, 0], coords[:, 1], coords[:, 2], :], dtype=np.float64)
    return world_to_voxel_batch(native_world, native_affine)


def splat_voxel_coords_to_mask(coords_ijk: np.ndarray, shape: Sequence[int], target_mask: np.ndarray | None = None) -> np.ndarray:
    dims = tuple(int(v) for v in shape[:3])
    mask = np.zeros(dims, dtype=np.uint8) if target_mask is None else np.asarray(target_mask, dtype=np.uint8)
    coords = np.asarray(coords_ijk, dtype=np.float64).reshape(-1, 3)
    if coords.size == 0:
        return mask

    finite_mask = np.all(np.isfinite(coords), axis=1)
    coords = coords[finite_mask]
    if coords.size == 0:
        return mask

    x0 = np.floor(coords[:, 0]).astype(np.int64)
    y0 = np.floor(coords[:, 1]).astype(np.int64)
    z0 = np.floor(coords[:, 2]).astype(np.int64)
    x1 = np.ceil(coords[:, 0]).astype(np.int64)
    y1 = np.ceil(coords[:, 1]).astype(np.int64)
    z1 = np.ceil(coords[:, 2]).astype(np.int64)

    neighbors = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y1, z0),
        (x1, y0, z1),
        (x0, y1, z1),
        (x1, y1, z1),
    ]
    for xi, yi, zi in neighbors:
        valid = (
            (xi >= 0) & (xi < dims[0]) &
            (yi >= 0) & (yi < dims[1]) &
            (zi >= 0) & (zi < dims[2])
        )
        if not np.any(valid):
            continue
        mask[xi[valid], yi[valid], zi[valid]] = 1
    return mask



def build_local_support_coords(center_ijk: Sequence[int], grid_shape: Sequence[int], radius: int = 1, validity_mask: np.ndarray | None = None) -> np.ndarray:
    """Build a local cubic support on a 3D grid around one seed coordinate."""
    dims = np.asarray(tuple(int(v) for v in grid_shape[:3]), dtype=np.int64)
    center = np.asarray(center_ijk, dtype=np.int64).reshape(-1)[:3]
    if center.size < 3:
        return np.zeros((0, 3), dtype=np.int64)
    radius_int = max(0, int(radius))
    lower = np.maximum(center - radius_int, 0)
    upper = np.minimum(center + radius_int, dims - 1)
    xs = np.arange(int(lower[0]), int(upper[0]) + 1, dtype=np.int64)
    ys = np.arange(int(lower[1]), int(upper[1]) + 1, dtype=np.int64)
    zs = np.arange(int(lower[2]), int(upper[2]) + 1, dtype=np.int64)
    mesh = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1).reshape(-1, 3)
    if validity_mask is not None:
        valid_mask = np.asarray(validity_mask)
        valid = valid_mask[mesh[:, 0], mesh[:, 1], mesh[:, 2]] > 0
        mesh = mesh[valid]
    return np.asarray(mesh, dtype=np.int64)


def pack_integer_voxel_coords(coords_ijk: np.ndarray, shape: Sequence[int]) -> PackedVoxelSet:
    """Pack integer voxel coordinates into a sparse sorted flat-index representation."""
    dims = tuple(int(v) for v in shape[:3])
    coords = np.asarray(coords_ijk, dtype=np.int64).reshape(-1, 3)
    if coords.size == 0:
        empty = np.zeros((0,), dtype=np.int64)
        zero_bbox = (0, 0, 0)
        return PackedVoxelSet(flat_index=empty, shape=dims, bbox_min=zero_bbox, bbox_max=zero_bbox)

    valid = np.all((coords >= 0) & (coords < np.asarray(dims, dtype=np.int64)), axis=1)
    coords = coords[valid]
    if coords.size == 0:
        empty = np.zeros((0,), dtype=np.int64)
        zero_bbox = (0, 0, 0)
        return PackedVoxelSet(flat_index=empty, shape=dims, bbox_min=zero_bbox, bbox_max=zero_bbox)

    flat_index = np.ravel_multi_index(coords.T, dims=dims, mode='raise')
    flat_index = np.unique(np.asarray(flat_index, dtype=np.int64))
    unpacked = np.column_stack(np.unravel_index(flat_index, dims)).astype(np.int64)
    bbox_min = tuple(int(v) for v in np.min(unpacked, axis=0))
    bbox_max = tuple(int(v) for v in np.max(unpacked, axis=0))
    return PackedVoxelSet(flat_index=flat_index, shape=dims, bbox_min=bbox_min, bbox_max=bbox_max)


def pack_splatted_voxel_coords(coords_ijk: np.ndarray, shape: Sequence[int]) -> PackedVoxelSet:
    """Pack floating-point coordinates after applying the same floor/ceil splat used by ROI masks."""
    dims = tuple(int(v) for v in shape[:3])
    coords = np.asarray(coords_ijk, dtype=np.float64).reshape(-1, 3)
    if coords.size == 0:
        return pack_integer_voxel_coords(np.zeros((0, 3), dtype=np.int64), dims)

    finite_mask = np.all(np.isfinite(coords), axis=1)
    coords = coords[finite_mask]
    if coords.size == 0:
        return pack_integer_voxel_coords(np.zeros((0, 3), dtype=np.int64), dims)

    x0 = np.floor(coords[:, 0]).astype(np.int64)
    y0 = np.floor(coords[:, 1]).astype(np.int64)
    z0 = np.floor(coords[:, 2]).astype(np.int64)
    x1 = np.ceil(coords[:, 0]).astype(np.int64)
    y1 = np.ceil(coords[:, 1]).astype(np.int64)
    z1 = np.ceil(coords[:, 2]).astype(np.int64)
    stacked = np.concatenate([
        np.stack([x0, y0, z0], axis=1),
        np.stack([x1, y0, z0], axis=1),
        np.stack([x0, y1, z0], axis=1),
        np.stack([x0, y0, z1], axis=1),
        np.stack([x1, y1, z0], axis=1),
        np.stack([x1, y0, z1], axis=1),
        np.stack([x0, y1, z1], axis=1),
        np.stack([x1, y1, z1], axis=1),
    ], axis=0)
    return pack_integer_voxel_coords(stacked, dims)


def unpack_packed_voxel_set(voxel_set: PackedVoxelSet) -> np.ndarray:
    """Recover integer voxel coordinates from a sparse flat-index representation."""
    flat_index = np.asarray(voxel_set.flat_index, dtype=np.int64).reshape(-1)
    if flat_index.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    coords = np.column_stack(np.unravel_index(flat_index, tuple(int(v) for v in voxel_set.shape[:3])))
    return np.asarray(coords, dtype=np.int64)


def union_packed_voxel_sets(voxel_sets: Sequence[PackedVoxelSet], shape: Sequence[int] | None = None) -> PackedVoxelSet:
    """Union multiple sparse voxel sets that live on the same 3D grid."""
    valid_sets = [item for item in voxel_sets if isinstance(item, PackedVoxelSet)]
    if not valid_sets:
        dims = tuple(int(v) for v in (shape[:3] if shape is not None else (0, 0, 0)))
        return pack_integer_voxel_coords(np.zeros((0, 3), dtype=np.int64), dims)
    dims = tuple(int(v) for v in (shape[:3] if shape is not None else valid_sets[0].shape[:3]))
    merged = np.concatenate([np.asarray(item.flat_index, dtype=np.int64).reshape(-1) for item in valid_sets], axis=0)
    merged = np.unique(merged)
    coords = np.column_stack(np.unravel_index(merged, dims)).astype(np.int64) if merged.size else np.zeros((0, 3), dtype=np.int64)
    return pack_integer_voxel_coords(coords, dims)


def packed_voxel_set_centroid(voxel_set: PackedVoxelSet) -> np.ndarray | None:
    """Return the centroid of a sparse voxel set in voxel-index coordinates."""
    coords = unpack_packed_voxel_set(voxel_set)
    if coords.size == 0:
        return None
    return np.mean(coords.astype(np.float64), axis=0)


def packed_voxel_set_to_cropped_mask(voxel_set: PackedVoxelSet) -> CroppedVoxelMask:
    """Rasterize a sparse voxel set into a cropped dense binary mask."""
    coords = unpack_packed_voxel_set(voxel_set)
    if coords.size == 0:
        empty = np.zeros((0, 0, 0), dtype=np.uint8)
        zero_bbox = (0, 0, 0)
        return CroppedVoxelMask(mask=empty, bbox_min=zero_bbox, bbox_max=zero_bbox)
    bbox_min = np.asarray(voxel_set.bbox_min, dtype=np.int64)
    bbox_max = np.asarray(voxel_set.bbox_max, dtype=np.int64)
    cropped_shape = tuple(int(v) for v in (bbox_max - bbox_min + 1))
    mask = np.zeros(cropped_shape, dtype=np.uint8)
    local = coords - bbox_min[None, :]
    mask[local[:, 0], local[:, 1], local[:, 2]] = 1
    return CroppedVoxelMask(mask=mask, bbox_min=tuple(int(v) for v in bbox_min), bbox_max=tuple(int(v) for v in bbox_max))


def map_packed_voxel_set_raw_to_display(voxel_set: PackedVoxelSet, display_volume) -> PackedVoxelSet:
    """Map a sparse native/raw voxel set into display-grid indices using integer reorientation."""
    coords = unpack_packed_voxel_set(voxel_set)
    if coords.size == 0:
        return pack_integer_voxel_coords(np.zeros((0, 3), dtype=np.int64), getattr(display_volume, 'shape', voxel_set.shape))
    mapped = display_volume.map_raw_indices_to_display_indices_batch(coords)
    return pack_integer_voxel_coords(mapped, getattr(display_volume, 'shape', voxel_set.shape))


def project_atlas_support_to_native_voxel_set(atlas_support_coords: np.ndarray, y_array: np.ndarray, native_affine: np.ndarray, native_shape: Sequence[int]) -> PackedVoxelSet:
    """Project an atlas-space support voxel set into native/raw sparse voxels via the deformation field."""
    native_coords = map_gm_coords_to_native_voxels_batch(atlas_support_coords, y_array, native_affine)
    return pack_splatted_voxel_coords(native_coords, native_shape)

def _roi_progress_payload(processed_blocks: int, total_blocks: int, roi_index: int, roi_total: int) -> tuple[str, dict[str, int]]:
    return (
        'worker_applying_deformation_roi_count',
        {
            'processed_blocks': int(processed_blocks),
            'total_blocks': int(total_blocks),
            'roi_index': int(roi_index),
            'roi_total': int(roi_total),
        },
    )


def backproject_roi_ids_to_native_masks(
    atlas_array: np.ndarray,
    roi_ids: Sequence[int],
    y_array: np.ndarray,
    native_affine: np.ndarray,
    native_shape: Sequence[int],
    progress_callback: Callable[[int, int, str, dict[str, object]], None] | None = None,
    *,
    block_size: int = 50000,
) -> dict[int, np.ndarray]:
    atlas = np.asarray(atlas_array)
    mask_dict: dict[int, np.ndarray] = {}
    roi_values = []
    for roi_id in roi_ids:
        try:
            roi_int = int(roi_id)
        except Exception:
            continue
        if roi_int <= 0 or roi_int in roi_values:
            continue
        roi_values.append(roi_int)

    native_dims = tuple(int(v) for v in native_shape[:3])
    if not roi_values:
        if progress_callback is not None:
            progress_callback(1, 1, 'worker_applying_deformation_roi_none', {})
        return mask_dict

    roi_coord_cache: dict[int, np.ndarray] = {}
    roi_block_totals: list[int] = []
    for roi_id in roi_values:
        gm_coords = np.argwhere(atlas == roi_id)
        roi_coord_cache[roi_id] = gm_coords
        roi_block_totals.append(max(1, int((len(gm_coords) + block_size - 1) // block_size)))

    total_blocks = max(1, int(sum(roi_block_totals)))
    processed_blocks = 0
    roi_total = len(roi_values)

    for roi_index, roi_id in enumerate(roi_values, start=1):
        gm_coords = roi_coord_cache.get(roi_id)
        if gm_coords is None or gm_coords.size == 0:
            mask_dict[roi_id] = np.zeros(native_dims, dtype=np.uint8)
            processed_blocks += 1
            if progress_callback is not None:
                key, params = _roi_progress_payload(processed_blocks, total_blocks, roi_index, roi_total)
                progress_callback(processed_blocks, total_blocks, key, params)
            continue

        mask = np.zeros(native_dims, dtype=np.uint8)
        for block_start in range(0, len(gm_coords), block_size):
            block_end = min(block_start + block_size, len(gm_coords))
            native_voxels = map_gm_coords_to_native_voxels_batch(gm_coords[block_start:block_end], y_array, native_affine)
            splat_voxel_coords_to_mask(native_voxels, native_dims, target_mask=mask)
            processed_blocks += 1
            if progress_callback is not None:
                key, params = _roi_progress_payload(processed_blocks, total_blocks, roi_index, roi_total)
                progress_callback(processed_blocks, total_blocks, key, params)
        mask_dict[roi_id] = mask

    if progress_callback is not None:
        key, params = _roi_progress_payload(total_blocks, total_blocks, roi_total, roi_total)
        progress_callback(total_blocks, total_blocks, key, params)
    return mask_dict


def map_gm_coord_to_native_voxel(coord_ijk: Sequence[float], y_array: np.ndarray, native_affine: np.ndarray) -> np.ndarray:
    coord = np.asarray(coord_ijk, dtype=np.int64).reshape(-1)
    if coord.size < 3:
        raise NiiValidationError('GM voxel coordinates must contain three values.')
    x_dim, y_dim, z_dim = y_array.shape[:3]
    x_val = int(max(0, min(x_dim - 1, coord[0])))
    y_val = int(max(0, min(y_dim - 1, coord[1])))
    z_val = int(max(0, min(z_dim - 1, coord[2])))
    native_world = np.asarray(y_array[x_val, y_val, z_val, :], dtype=np.float64).reshape(3)
    native_voxel_h = world_to_voxel(native_world, native_affine)
    return np.asarray(native_voxel_h[:3], dtype=np.float64)


def clamp_voxel_coord(coord_ijk: Sequence[float], shape: Sequence[int]) -> list[int]:
    coord = np.asarray(coord_ijk, dtype=np.float64).reshape(-1)
    dims = tuple(int(v) for v in shape[:3])
    result = []
    for axis in range(3):
        value = float(coord[axis]) if axis < coord.size else 0.0
        dim = max(1, int(dims[axis]))
        result.append(int(max(0, min(dim - 1, round(value)))))
    return result
