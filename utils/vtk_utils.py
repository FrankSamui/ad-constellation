from __future__ import annotations

from typing import Tuple

import numpy as np
from vtkmodules.util import numpy_support


def sanitize_array(array: np.ndarray) -> np.ndarray:
    """Return a finite floating-point array suitable for visualization."""
    result = np.asarray(array, dtype=np.float32)
    if not np.isfinite(result).all():
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    return result


def normalize_to_uint8(
    array: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> np.ndarray:
    """Normalize an array into the 0-255 range for stable volume rendering."""
    data = sanitize_array(array)
    if data.size == 0:
        return np.zeros((0,), dtype=np.uint8)

    finite_mask = np.isfinite(data)
    if not finite_mask.any():
        return np.zeros_like(data, dtype=np.uint8)

    valid = data[finite_mask]
    low = np.percentile(valid, lower_percentile)
    high = np.percentile(valid, upper_percentile)

    if high <= low:
        minimum = float(valid.min())
        maximum = float(valid.max())
        if maximum <= minimum:
            return np.zeros_like(data, dtype=np.uint8)
        clipped = np.clip(data, minimum, maximum)
        scaled = (clipped - minimum) / (maximum - minimum)
    else:
        clipped = np.clip(data, low, high)
        scaled = (clipped - low) / (high - low)

    scaled = np.clip(scaled * 255.0, 0.0, 255.0)
    return scaled.astype(np.uint8)


def extract_spacing(header) -> Tuple[float, float, float]:
    """Extract voxel spacing from a NIfTI header."""
    zooms = header.get_zooms()
    if len(zooms) >= 3:
        return float(zooms[0]), float(zooms[1]), float(zooms[2])
    return 1.0, 1.0, 1.0


def numpy_to_vtk_data_array(array: np.ndarray):
    """Convert a contiguous NumPy array into a VTK data array."""
    contiguous = np.ascontiguousarray(array)
    flat = contiguous.ravel(order="F")
    return numpy_support.numpy_to_vtk(
        num_array=flat,
        deep=True,
        array_type=numpy_support.get_vtk_array_type(contiguous.dtype),
    )
