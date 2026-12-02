"""VTK color and opacity presets used by the 3D volume renderer."""

from __future__ import annotations

from typing import Iterable

from utils.vtk_compat import vtk


COLOR_PRESET_POINTS: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    'Gray': (
        (0, 0.0, 0.0, 0.0),
        (64, 0.25, 0.25, 0.25),
        (128, 0.5, 0.5, 0.5),
        (192, 0.75, 0.75, 0.75),
        (255, 1.0, 1.0, 1.0),
    ),
    'Viridis': (
        (0, 0.267, 0.004, 0.329),
        (64, 0.283, 0.141, 0.458),
        (128, 0.254, 0.265, 0.530),
        (192, 0.207, 0.372, 0.553),
        (224, 0.164, 0.471, 0.558),
        (255, 0.993, 0.906, 0.144),
    ),
    'Heat': (
        (0, 0.0, 0.0, 0.0),
        (64, 0.45, 0.0, 0.0),
        (128, 0.9, 0.35, 0.0),
        (192, 1.0, 0.85, 0.2),
        (255, 1.0, 1.0, 1.0),
    ),
}

OPACITY_POINTS: tuple[tuple[float, float], ...] = (
    (0, 0.00),
    (50, 0.00),
    (95, 0.008),
    (145, 0.035),
    (205, 0.09),
    (255, 0.16),
)


def get_color_preset_names() -> list[str]:
    """Return the preset names exposed in the UI."""
    return list(COLOR_PRESET_POINTS.keys())


def _add_rgb_points(
    color_transfer_function: vtk.vtkColorTransferFunction,
    points: Iterable[tuple[float, float, float, float]],
) -> None:
    """Populate a VTK color transfer function with ordered control points."""
    for scalar, red, green, blue in points:
        color_transfer_function.AddRGBPoint(float(scalar), float(red), float(green), float(blue))


def build_color_transfer_function(name: str) -> vtk.vtkColorTransferFunction:
    """Build a color transfer function for the requested preset name."""
    preset_name = str(name).strip()
    points = COLOR_PRESET_POINTS.get(preset_name, COLOR_PRESET_POINTS['Heat'])
    color_transfer_function = vtk.vtkColorTransferFunction()
    _add_rgb_points(color_transfer_function, points)
    return color_transfer_function


def _scaled(value: float, opacity_scale: float) -> float:
    """Clamp the scaled opacity value to the valid VTK range."""
    return max(0.0, min(1.0, float(value) * float(opacity_scale)))


def build_opacity_function(opacity_scale: float = 1.0) -> vtk.vtkPiecewiseFunction:
    """Build the default scalar opacity mapping for volume rendering."""
    opacity_function = vtk.vtkPiecewiseFunction()
    for scalar, opacity in OPACITY_POINTS:
        opacity_function.AddPoint(float(scalar), _scaled(opacity, opacity_scale))
    return opacity_function


def get_default_shading_parameters() -> dict[str, float | bool]:
    """Return the default shading configuration for the volume mapper."""
    return {
        'shade': True,
        'ambient': 0.25,
        'diffuse': 0.78,
        'specular': 0.10,
        'specular_power': 10.0,
    }
