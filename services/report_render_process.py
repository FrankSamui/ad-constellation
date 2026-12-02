"""Isolated off-screen rendering process for patient PDF reports."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import pickle
import traceback
from typing import Any

import numpy as np

from core.config import UI_DEFAULTS
from services.patient_report_service import PatientReportPayload, generate_patient_report_pdf
from utils.vtk_compat import vtk
from visualization.overlay_constellation import ConstellationOverlayController
from visualization.overlay_roi import ROIOverlayController
from visualization.vtk_volume_viewer import VTKVolumeViewer


@dataclass
class ReportVolumeSnapshot:
    """Minimal render-ready volume representation used by the child process."""

    display_array: np.ndarray
    spacing: tuple[float, float, float]
    contrast_value: int
    shape: tuple[int, ...]
    source_shape: tuple[int, ...]
    file_path: str = ''

    def get_render_array(self) -> np.ndarray:
        array = np.asarray(self.display_array, dtype=np.uint8)
        contrast = int(max(-100, min(100, self.contrast_value)))
        if contrast == 0:
            return np.array(array, copy=True)
        factor = (259.0 * (contrast + 255.0)) / (255.0 * (259.0 - contrast))
        result = factor * (array.astype(np.float32) - 128.0) + 128.0
        return np.clip(result, 0.0, 255.0).astype(np.uint8)


@dataclass
class ReportRenderJob:
    """Serializable data required to generate one complete report."""

    volume: ReportVolumeSnapshot
    language: str
    color_preset: str
    opacity_scale: int
    smoothing_enabled: bool
    roi_items: list[dict[str, Any]]
    roi_masks: dict[int, np.ndarray]
    atlas_path: str
    roi_label_map: dict
    graph_payload: dict[str, Any]
    graph_nodes: list[dict[str, Any]]
    cluster_annotations: list[dict[str, Any]]
    granularity: int
    distance_limit: float
    min_cluster_nodes: int
    roi_brightness: float
    constellation_brightness: float
    report_payload: PatientReportPayload
    output_pdf_path: str
    image_output_directory: str
    image_width: int = 1600
    image_height: int = 1200


class _OffscreenRenderWidget:
    """Small adapter exposing the render-window method expected by the viewer."""

    def __init__(self, width: int, height: int) -> None:
        self.render_window = vtk.vtkRenderWindow()
        self.render_window.SetOffScreenRendering(1)
        self.render_window.SetSize(max(320, int(width)), max(240, int(height)))
        self.interactor = vtk.vtkRenderWindowInteractor()
        self.interactor.SetRenderWindow(self.render_window)

    def GetRenderWindow(self):
        return self.render_window

    def close(self) -> None:
        try:
            if self.interactor is not None:
                self.interactor.SetRenderWindow(None)
        except Exception:
            pass
        try:
            if self.render_window is not None:
                self.render_window.Finalize()
        except Exception:
            pass


class _ReportVolumeViewer(VTKVolumeViewer):
    """Viewer variant using a CPU volume mapper for stable off-screen capture."""

    def create_volume_pipeline(self) -> None:
        mapper = vtk.vtkFixedPointVolumeRayCastMapper()
        mapper.SetInputData(self.image_data)
        if hasattr(mapper, 'AutoAdjustSampleDistancesOff'):
            mapper.AutoAdjustSampleDistancesOff()
        if hasattr(mapper, 'SetSampleDistance'):
            mapper.SetSampleDistance(self._default_volume_sample_distance())
        if hasattr(mapper, 'SetImageSampleDistance'):
            mapper.SetImageSampleDistance(1.0)
        if hasattr(mapper, 'CroppingOn'):
            mapper.CroppingOn()
        if hasattr(mapper, 'SetCroppingRegionFlagsToSubVolume'):
            mapper.SetCroppingRegionFlagsToSubVolume()
        self.volume_mapper = mapper

        self.volume_property = vtk.vtkVolumeProperty()
        self.volume_property.SetIndependentComponents(True)
        self.volume_property.SetScalarOpacityUnitDistance(0.6)

        self.volume_actor = vtk.vtkVolume()
        self.volume_actor.SetMapper(self.volume_mapper)
        self.volume_actor.SetProperty(self.volume_property)


class ReportRenderError(RuntimeError):
    """Raised when the isolated report process cannot complete."""


def _status(queue, value: int, key: str, **kwargs: object) -> None:
    if queue is not None:
        queue.put({'type': 'progress', 'value': int(value), 'key': str(key), 'kwargs': dict(kwargs)})


def capture_report_views(job: ReportRenderJob) -> dict[str, str]:
    widget = _OffscreenRenderWidget(job.image_width, job.image_height)
    viewer = _ReportVolumeViewer(widget, language=job.language)
    try:
        viewer.initialize()
        viewer.set_smoothing_enabled(bool(job.smoothing_enabled), render_now=False)
        viewer.set_volume_data(job.volume, render_now=False)
        viewer.apply_color_preset(job.color_preset, render_now=False)
        viewer.set_opacity_scale(int(job.opacity_scale), render_now=False)
        viewer.apply_clip_planes(0, 0, 0, render_now=False)
        viewer.set_hover_enabled(False)

        roi_overlay = ROIOverlayController()
        roi_overlay.configure(
            job.atlas_path,
            job.roi_label_map,
            native_roi_masks={int(key): np.asarray(value, dtype=np.uint8) for key, value in job.roi_masks.items()},
            display_spacing=job.volume.spacing,
        )
        roi_overlay.update_items(job.roi_items)
        roi_overlay.set_brightness(float(job.roi_brightness))
        roi_overlay.set_enabled(True)
        roi_overlay.set_clip_bounds(None)
        roi_overlay.refresh(viewer.get_roi_overlay_renderer())

        constellation_overlay = ConstellationOverlayController(language=job.language)
        constellation_overlay.configure(
            job.graph_payload,
            job.roi_label_map,
            display_spacing=job.volume.spacing,
            display_origin=(0.0, 0.0, 0.0),
        )
        constellation_overlay.update_nodes(job.graph_nodes)
        constellation_overlay.set_granularity(int(job.granularity))
        constellation_overlay.set_distance_limit(float(job.distance_limit))
        constellation_overlay.set_min_cluster_nodes(int(job.min_cluster_nodes))
        constellation_overlay.set_brightness(float(job.constellation_brightness))
        constellation_overlay.update_cluster_annotations(job.cluster_annotations)
        constellation_overlay.set_enabled(True)
        constellation_overlay.set_clip_bounds(None)
        constellation_overlay.refresh(viewer.get_overlay_renderer())

        viewer.set_screen_annotations_visible(False, render_now=False)
        output_directory = Path(job.image_output_directory).expanduser().resolve()
        output_directory.mkdir(parents=True, exist_ok=True)
        captures: dict[str, str] = {}
        for orientation, setter in (
            ('axial', viewer.set_axial_view),
            ('coronal', viewer.set_coronal_view),
            ('sagittal', viewer.set_sagittal_view),
        ):
            setter()
            viewer.set_screen_annotations_visible(False, render_now=False)
            captures[orientation] = viewer.capture_png(output_directory / f'{orientation}.png', scale=1)
        return captures
    finally:
        try:
            viewer.clear_scene()
        except Exception:
            pass
        widget.close()


def run_report_render_job(job_file: str, status_queue=None) -> None:
    """Entry point executed in a spawned process."""
    try:
        if hasattr(vtk.vtkObject, 'GlobalWarningDisplayOff'):
            vtk.vtkObject.GlobalWarningDisplayOff()
        _status(status_queue, 12, 'report_loading_job')
        with Path(job_file).open('rb') as stream:
            job: ReportRenderJob = pickle.load(stream)
        _status(status_queue, 25, 'report_preparing_scene')
        _status(status_queue, 35, 'report_capturing_views')
        captures = capture_report_views(job)
        _status(status_queue, 72, 'report_writing_pdf')
        payload = replace(
            job.report_payload,
            axial_image_path=captures['axial'],
            coronal_image_path=captures['coronal'],
            sagittal_image_path=captures['sagittal'],
        )
        output_path = generate_patient_report_pdf(payload, job.output_pdf_path)
        _status(status_queue, 100, 'report_process_complete')
        if status_queue is not None:
            status_queue.put({'type': 'success', 'path': str(output_path)})
    except BaseException as exc:
        if status_queue is not None:
            status_queue.put({
                'type': 'error',
                'message': str(exc),
                'traceback': traceback.format_exc(),
            })
        raise
