"""Minimal VTK import surface used by AD Constellation.

Application modules use ``from utils.vtk_compat import vtk`` and then access
required classes as ``vtk.vtkClassName``. Classes are resolved lazily from the
VTK module that provides them in VTK 9.x Windows wheels, with explicit
fallbacks for wheel layout differences.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


def _resolve_class(class_name: str, module_names: tuple[str, ...]) -> Any:
    last_error: Exception | None = None
    for module_name in module_names:
        try:
            module = import_module(module_name)
            return getattr(module, class_name)
        except (ImportError, AttributeError) as exc:
            last_error = exc
    raise ImportError(f'Unable to resolve VTK class {class_name} from {module_names}') from last_error


# Import rendering backends for side effects required by VTK render windows.
import_module('vtkmodules.vtkRenderingOpenGL2')
import_module('vtkmodules.vtkRenderingVolumeOpenGL2')


_CLASS_MODULES: dict[str, tuple[str, ...]] = {
    'VTK_UNSIGNED_CHAR': ('vtkmodules.vtkCommonCore',),
    'vtkActor': ('vtkmodules.vtkRenderingCore',),
    'vtkCamera': ('vtkmodules.vtkRenderingCore',),
    'vtkFixedPointVolumeRayCastMapper': ('vtkmodules.vtkRenderingVolume',),
    'vtkCellArray': ('vtkmodules.vtkCommonDataModel',),
    'vtkColorTransferFunction': ('vtkmodules.vtkRenderingCore',),
    'vtkDataSetSurfaceFilter': ('vtkmodules.vtkFiltersGeometry',),
    'vtkDelaunay3D': ('vtkmodules.vtkFiltersCore', 'vtkmodules.vtkFiltersPoints'),
    'vtkDiscreteMarchingCubes': ('vtkmodules.vtkFiltersGeneral',),
    'vtkFloatArray': ('vtkmodules.vtkCommonCore',),
    'vtkGPUVolumeRayCastMapper': ('vtkmodules.vtkRenderingVolumeOpenGL2', 'vtkmodules.vtkRenderingVolume'),
    'vtkGlyph3DMapper': ('vtkmodules.vtkRenderingCore',),
    'vtkImageData': ('vtkmodules.vtkCommonDataModel',),
    'vtkImageGaussianSmooth': ('vtkmodules.vtkImagingGeneral',),
    'vtkImageResample': ('vtkmodules.vtkImagingCore',),
    'vtkInteractorStyleTrackballCamera': ('vtkmodules.vtkInteractionStyle',),
    'vtkLine': ('vtkmodules.vtkCommonDataModel',),
    'vtkLookupTable': ('vtkmodules.vtkCommonCore',),
    'vtkObject': ('vtkmodules.vtkCommonCore',),
    'vtkOutputWindow': ('vtkmodules.vtkCommonCore',),
    'vtkPiecewiseFunction': ('vtkmodules.vtkCommonDataModel', 'vtkmodules.vtkRenderingCore'),
    'vtkPNGWriter': ('vtkmodules.vtkIOImage',),
    'vtkPlane': ('vtkmodules.vtkCommonDataModel',),
    'vtkPlaneSource': ('vtkmodules.vtkFiltersSources',),
    'vtkPoints': ('vtkmodules.vtkCommonCore',),
    'vtkPolyData': ('vtkmodules.vtkCommonDataModel',),
    'vtkPolyDataMapper': ('vtkmodules.vtkRenderingCore',),
    'vtkProp': ('vtkmodules.vtkRenderingCore',),
    'vtkPropPicker': ('vtkmodules.vtkRenderingCore',),
    'vtkRenderer': ('vtkmodules.vtkRenderingCore',),
    'vtkRenderWindow': ('vtkmodules.vtkRenderingCore',),
    'vtkRenderWindowInteractor': ('vtkmodules.vtkRenderingCore',),
    'vtkScalarBarActor': ('vtkmodules.vtkRenderingAnnotation',),
    'vtkSphereSource': ('vtkmodules.vtkFiltersSources',),
    'vtkTextActor': ('vtkmodules.vtkRenderingCore',),
    'vtkTexture': ('vtkmodules.vtkRenderingCore',),
    'vtkUnsignedCharArray': ('vtkmodules.vtkCommonCore',),
    'vtkVertexGlyphFilter': ('vtkmodules.vtkFiltersGeneral', 'vtkmodules.vtkFiltersCore'),
    'vtkVolume': ('vtkmodules.vtkRenderingCore',),
    'vtkVolumeProperty': ('vtkmodules.vtkRenderingCore',),
    'vtkWindowedSincPolyDataFilter': ('vtkmodules.vtkFiltersCore',),
    'vtkWindowToImageFilter': ('vtkmodules.vtkRenderingCore',),
}


class _VTKNamespace:
    """Lazy namespace that mimics the subset of the ``vtk`` package we use."""

    def __init__(self) -> None:
        self._resolved: dict[str, Any] = {}

    def __getattr__(self, class_name: str) -> Any:
        if class_name in self._resolved:
            return self._resolved[class_name]
        module_names = _CLASS_MODULES.get(class_name)
        if module_names is None:
            raise AttributeError(f'VTK class is not registered in utils.vtk_compat: {class_name}')
        resolved = _resolve_class(class_name, module_names)
        self._resolved[class_name] = resolved
        return resolved

    def __dir__(self) -> list[str]:
        return sorted(set(_CLASS_MODULES) | set(self._resolved))


vtk = _VTKNamespace()
