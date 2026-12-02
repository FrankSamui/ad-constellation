from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from utils.vtk_compat import vtk

from core.config import UI_DEFAULTS
from core.i18n import normalize_language
from visualization.render_presets import (
    build_color_transfer_function,
    build_opacity_function,
    get_default_shading_parameters,
)
from utils.vtk_utils import numpy_to_vtk_data_array
from ui.styled_text import (
    DEFAULT_TIP_COLOR,
    StyledTextLine,
    coerce_styled_text_lines,
    hex_to_rgb_float,
)
from visualization.vtk_localization import vtk_legend_key_from_text, vtk_tr

from visualization.color_maps import (
    sample_constellation_rgba,
    sample_constellation_risk_rgba_signed,
    sample_roi_rgba,
)


@dataclass
class ScalarBarState:
    actor_attr_name: str
    title: str
    minimum: float
    maximum: float
    visible: bool
    rgba_sampler: Callable[[float], tuple[float, float, float, float]]


class VTKVolumeViewer:
    _SCALAR_BAR_ORDER = (
        'scalar_bar_actor',
        'roi_scalar_bar_actor',
        'cluster_risk_scalar_bar_actor',
        'constellation_scalar_bar_actor',
    )

    def __init__(self, vtk_widget, *, language: str):
        self.vtk_widget = vtk_widget
        self.language = normalize_language(language)
        self.renderer = None
        self.roi_overlay_renderer = None
        self.overlay_renderer = None
        self.render_window = None
        self.interactor = None
        self.interactor_style = None
        self.image_data = None
        self.volume_mapper = None
        self.volume_property = None
        self.volume_actor = None
        self.current_volume_data = None
        self.current_color_preset = "Gray"
        self._volume_legend_key = 'legend_signal_intensity'
        self.volume_scalar_bar_title = vtk_tr(self._volume_legend_key, self.language)
        self.current_color_function = None
        self.opacity_scale = UI_DEFAULTS.opacity_scale / 100.0
        self.smoothing_enabled = True
        self._clip_interaction_preview_active = False
        self.clip_x_percent = 0
        self.clip_y_percent = 0
        self.clip_z_percent = 0
        self.smoothing_factor = 2.2
        self.raw_image_data = None
        self.scalar_bar_actor = None
        self.zoom_text_actor = None
        self.base_camera_distance = None
        self.base_parallel_scale = None
        self.roi_scalar_bar_actor = None
        self.cluster_risk_scalar_bar_actor = None
        self.constellation_scalar_bar_actor = None
        self.tip_text_actors: list[vtk.vtkTextActor] = []
        self._scalar_bar_states: dict[str, ScalarBarState] = {}
        self._overlay_picker = None
        self._current_tip_lines: tuple[StyledTextLine, ...] = ()
        self._hover_text_provider = None
        self._default_tip_lines: tuple[StyledTextLine, ...] = ()
        self._hover_enabled = True
        self._hover_pick_renderer = None
        self._hover_interval_seconds = 0.04
        self._last_hover_pick_time = 0.0
        self._last_picked_actor_key = ""
        self._interaction_active = False
        self._render_suspend_depth = 0
        self._render_pending = False
        self._render_in_progress = False
        self._vtk_text_font_path = self._resolve_vtk_text_font_path()

    def initialize(self) -> None:
        self.render_window = self.vtk_widget.GetRenderWindow()
        self.render_window.SetMultiSamples(8)
        self.render_window.SetNumberOfLayers(3)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetLayer(0)
        self.renderer.SetBackground(0.12, 0.12, 0.14)
        self.roi_overlay_renderer = vtk.vtkRenderer()
        self.roi_overlay_renderer.SetLayer(1)
        self.overlay_renderer = vtk.vtkRenderer()
        self.overlay_renderer.SetLayer(2)
        self.roi_overlay_renderer.SetBackground(0.0, 0.0, 0.0)
        self.roi_overlay_renderer.SetBackgroundAlpha(0.0)
        self.overlay_renderer.SetBackground(0.0, 0.0, 0.0)
        self.overlay_renderer.SetBackgroundAlpha(0.0)
        if hasattr(self.renderer, "SetUseFXAA"):
            self.renderer.SetUseFXAA(True)
        elif hasattr(self.renderer, "UseFXAAOn"):
            self.renderer.UseFXAAOn()
        self.render_window.AddRenderer(self.renderer)
        self.render_window.AddRenderer(self.roi_overlay_renderer)
        self.render_window.AddRenderer(self.overlay_renderer)
        self.roi_overlay_renderer.SetActiveCamera(self.renderer.GetActiveCamera())
        self.overlay_renderer.SetActiveCamera(self.renderer.GetActiveCamera())
        self._hover_pick_renderer = self.overlay_renderer

        camera = self.renderer.GetActiveCamera()
        camera.ParallelProjectionOn()

        self.interactor = self.render_window.GetInteractor()
        self.interactor_style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(self.interactor_style)
        self.interactor_style.AutoAdjustCameraClippingRangeOn()
        if hasattr(self.interactor_style, "SetMotionFactor"):
            self.interactor_style.SetMotionFactor(8.0)
        self.interactor.Initialize()
        self._overlay_picker = vtk.vtkPropPicker()
        self.interactor.AddObserver("StartInteractionEvent", self._on_interaction_start)
        self.interactor.AddObserver("EndInteractionEvent", self._on_interaction_end)
        self.interactor.AddObserver("MouseMoveEvent", self._on_mouse_move)

    def clear_scene(self) -> None:
        if self.renderer is None:
            return
        self.renderer.RemoveAllViewProps()
        if self.roi_overlay_renderer is not None:
            self.roi_overlay_renderer.RemoveAllViewProps()
        if self.overlay_renderer is not None:
            self.overlay_renderer.RemoveAllViewProps()
        self.volume_mapper = None
        self.volume_property = None
        self.volume_actor = None
        self.image_data = None
        self.raw_image_data = None
        self.scalar_bar_actor = None
        self.roi_scalar_bar_actor = None
        self.cluster_risk_scalar_bar_actor = None
        self.constellation_scalar_bar_actor = None
        self.zoom_text_actor = None
        self.tip_text_actors = []
        self.base_parallel_scale = None
        self._scalar_bar_states = {}
        self._current_tip_lines: tuple[StyledTextLine, ...] = ()
        self._last_picked_actor_key = ""
        self._last_hover_pick_time = 0.0
        self._interaction_active = False

    def set_volume_data(self, volume_data, render_now: bool = True) -> None:
        self.current_volume_data = volume_data
        render_array = volume_data.get_render_array()
        self.update_render_array(render_array, volume_data.spacing, reset_camera=True, render_now=render_now)

    def refresh_from_current_volume(self, render_now: bool = True) -> None:
        if self.current_volume_data is None:
            return
        render_array = self.current_volume_data.get_render_array()
        spacing = self.current_volume_data.spacing
        self.update_render_array(render_array, spacing, reset_camera=False, render_now=render_now)

    def update_render_array(self, render_array, spacing, reset_camera: bool = False, render_now: bool = True) -> None:
        self.clear_scene()
        self.raw_image_data = self.build_vtk_image_data(render_array, spacing)
        self.image_data = self._build_display_image_data(self.raw_image_data)
        self.create_volume_pipeline()
        self.apply_color_preset(self.current_color_preset, render_now=False)
        self._apply_opacity()
        self._apply_shading_parameters()
        self._apply_interpolation_settings()
        self._update_scalar_bar(render_now=False)
        self._update_zoom_overlay(initial=True)
        if self._default_tip_lines:
            self.set_tip_lines(self._default_tip_lines, render_now=False)

        self.renderer.AddVolume(self.volume_actor)
        if self.zoom_text_actor is not None:
            self.renderer.AddActor2D(self.zoom_text_actor)
        if self.overlay_renderer is not None:
            self.overlay_renderer.SetActiveCamera(self.renderer.GetActiveCamera())
        self.apply_clip_planes(self.clip_x_percent, self.clip_y_percent, self.clip_z_percent, render_now=False)
        if reset_camera:
            self.renderer.ResetCamera()
            self._update_zoom_overlay(initial=True)
        if render_now:
            self.render()

    def build_vtk_image_data(self, numpy_array, spacing):
        if numpy_array.ndim != 3:
            raise ValueError("VTK volume rendering requires a 3D array.")

        depth_x, depth_y, depth_z = numpy_array.shape
        vtk_image = vtk.vtkImageData()
        vtk_image.SetDimensions(depth_x, depth_y, depth_z)
        vtk_image.SetSpacing(spacing)
        vtk_image.SetOrigin(0.0, 0.0, 0.0)

        vtk_array = numpy_to_vtk_data_array(numpy_array)
        vtk_array.SetName("VoxelIntensity")
        vtk_image.GetPointData().SetScalars(vtk_array)
        return vtk_image

    def _build_display_image_data(self, image_data):
        if image_data is None:
            return None
        if not self.smoothing_enabled:
            return image_data

        resample = vtk.vtkImageResample()
        resample.SetInputData(image_data)
        resample.SetInterpolationModeToLinear()
        resample.SetAxisMagnificationFactor(0, self.smoothing_factor)
        resample.SetAxisMagnificationFactor(1, self.smoothing_factor)
        resample.SetAxisMagnificationFactor(2, self.smoothing_factor)
        resample.Update()

        gaussian = vtk.vtkImageGaussianSmooth()
        gaussian.SetInputConnection(resample.GetOutputPort())
        gaussian.SetStandardDeviations(0.7, 0.7, 0.7)
        gaussian.SetRadiusFactors(1.4, 1.4, 1.4)
        gaussian.Update()
        return gaussian.GetOutput()

    def _default_volume_sample_distance(self) -> float:
        return 0.35 if self.smoothing_enabled else 0.6

    def set_clip_interaction_preview(self, active: bool) -> None:
        active_value = bool(active)
        if self._clip_interaction_preview_active == active_value:
            return
        self._clip_interaction_preview_active = active_value
        if self.volume_mapper is None:
            return
        if self._clip_interaction_preview_active:
            self.volume_mapper.SetSampleDistance(max(1.15, self._default_volume_sample_distance() * 2.5))
            self.volume_mapper.SetImageSampleDistance(1.75)
        else:
            self.volume_mapper.SetSampleDistance(self._default_volume_sample_distance())
            self.volume_mapper.SetImageSampleDistance(1.0)

    def create_volume_pipeline(self) -> None:
        self.volume_mapper = vtk.vtkGPUVolumeRayCastMapper()
        self.volume_mapper.SetInputData(self.image_data)
        self.volume_mapper.AutoAdjustSampleDistancesOff()
        self.volume_mapper.SetSampleDistance(self._default_volume_sample_distance())
        self.volume_mapper.SetImageSampleDistance(1.0)
        self.volume_mapper.CroppingOn()
        self.volume_mapper.SetCroppingRegionFlagsToSubVolume()

        self.volume_property = vtk.vtkVolumeProperty()
        self.volume_property.SetIndependentComponents(True)
        self.volume_property.SetScalarOpacityUnitDistance(0.6)

        self.volume_actor = vtk.vtkVolume()
        self.volume_actor.SetMapper(self.volume_mapper)
        self.volume_actor.SetProperty(self.volume_property)

    def apply_color_preset(self, preset_name: str, render_now: bool = True) -> None:
        self.current_color_preset = preset_name
        if self.volume_property is None:
            return
        color_function = build_color_transfer_function(preset_name)
        self.current_color_function = color_function
        self.volume_property.SetColor(color_function)
        self._update_scalar_bar(render_now=False)
        if render_now:
            self.render()

    def _map_scalar_for_display(self, scalar_value: float) -> float:
        """Map a scalar value through the current contrast transform.

        The scalar bar should reflect the same display transform that is applied
        to the render-ready array. This keeps the legend synchronized with the
        current contrast setting instead of showing a static color ramp.
        """
        contrast_value = 0
        if self.current_volume_data is not None:
            contrast_value = int(getattr(self.current_volume_data, "contrast_value", 0))

        if contrast_value == 0:
            return max(0.0, min(255.0, scalar_value))

        factor = (259.0 * (contrast_value + 255.0)) / (255.0 * (259.0 - contrast_value))
        mapped_value = factor * (float(scalar_value) - 128.0) + 128.0
        return max(0.0, min(255.0, mapped_value))

    def _build_lookup_table(self, color_function):
        lookup_table = vtk.vtkLookupTable()
        lookup_table.SetNumberOfTableValues(256)
        lookup_table.SetRange(0.0, 255.0)
        lookup_table.Build()

        opacity_function = build_opacity_function(self.opacity_scale)
        for index in range(256):
            mapped_scalar = self._map_scalar_for_display(float(index))
            rgb = color_function.GetColor(mapped_scalar)
            alpha = opacity_function.GetValue(mapped_scalar)
            lookup_table.SetTableValue(index, rgb[0], rgb[1], rgb[2], alpha)

        return lookup_table

    @staticmethod
    def _resolve_vtk_text_font_path() -> str:
        """Locate a system font that can render both Chinese and Latin scalar-bar text."""
        windows_dir = Path(os.environ.get('WINDIR', r'C:\Windows'))
        candidates = (
            windows_dir / 'Fonts' / 'msyh.ttc',
            windows_dir / 'Fonts' / 'msyhbd.ttc',
            windows_dir / 'Fonts' / 'simhei.ttf',
            windows_dir / 'Fonts' / 'simsun.ttc',
            Path('/System/Library/Fonts/PingFang.ttc'),
            Path('/System/Library/Fonts/Hiragino Sans GB.ttc'),
            Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
            Path('/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf'),
            Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'),
        )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return ''

    def _apply_scalar_bar_text_property(self, text_property) -> None:
        self._apply_vtk_text_property(text_property, font_size=12)

    def _refresh_scalar_bar_text_properties(self) -> None:
        for actor in self._iter_scalar_bar_actors():
            self._apply_scalar_bar_text_property(actor.GetTitleTextProperty())
            self._apply_scalar_bar_text_property(actor.GetLabelTextProperty())

    def _build_scalar_bar_actor(self, title: str):
        actor = vtk.vtkScalarBarActor()
        actor.SetOrientationToVertical()
        actor.SetWidth(0.08)
        actor.SetHeight(0.19)
        actor.SetNumberOfLabels(4)
        actor.UnconstrainedFontSizeOn()
        actor.SetMaximumWidthInPixels(120)
        actor.SetMaximumHeightInPixels(180)
        actor.SetTitle(title)
        self._apply_scalar_bar_text_property(actor.GetTitleTextProperty())
        self._apply_scalar_bar_text_property(actor.GetLabelTextProperty())
        return actor

    def _iter_scalar_bar_actors(self) -> list[vtk.vtkScalarBarActor]:
        return [
            actor
            for attr_name in self._SCALAR_BAR_ORDER
            for actor in [getattr(self, attr_name)]
            if actor is not None
        ]

    def _position_scalar_bars(self) -> None:
        actors = self._iter_scalar_bar_actors()
        if not actors:
            return

        base_x = 0.90
        bottom_y = 0.03
        gap = 0.015
        bar_height = 0.19
        top_y = bottom_y + len(actors) * bar_height + max(0, len(actors) - 1) * gap

        for index, actor in enumerate(actors):
            y_pos = top_y - (index + 1) * bar_height - index * gap
            actor.SetPosition(base_x, y_pos)
            actor.SetWidth(0.08)
            actor.SetHeight(bar_height)

    def _update_scalar_bar(self, *, render_now: bool = False) -> None:
        if self.renderer is None or self.volume_property is None:
            return

        color_function = self.current_color_function
        if color_function is None:
            return

        opacity_function = build_opacity_function(self.opacity_scale)
        self._apply_scalar_bar_state(
            'volume',
            ScalarBarState(
                actor_attr_name='scalar_bar_actor',
                title=str(self.volume_scalar_bar_title),
                minimum=0.0,
                maximum=255.0,
                visible=True,
                rgba_sampler=lambda normalized: self._sample_volume_rgba(normalized, color_function, opacity_function),
            ),
            render_now=render_now,
        )

    def _sample_volume_rgba(self, normalized_value: float, color_function, opacity_function) -> tuple[float, float, float, float]:
        scalar_value = 255.0 * float(normalized_value)
        mapped_scalar = self._map_scalar_for_display(scalar_value)
        rgb = color_function.GetColor(mapped_scalar)
        alpha = opacity_function.GetValue(mapped_scalar)
        return float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)

    def set_volume_legend_title(self, title: str, render_now: bool = True) -> None:
        requested_title = str(title).strip()
        legend_key = vtk_legend_key_from_text(requested_title)
        if legend_key in {'legend_signal_intensity', 'legend_volume'}:
            self._volume_legend_key = legend_key
            self.volume_scalar_bar_title = vtk_tr(legend_key, self.language)
        else:
            self.volume_scalar_bar_title = requested_title or vtk_tr(self._volume_legend_key, self.language)
        if self.renderer is None:
            return
        if self.current_color_function is None or self.volume_property is None:
            return
        self._update_scalar_bar(render_now=render_now)

    def _get_camera_distance(self):
        if self.renderer is None:
            return None
        camera = self.renderer.GetActiveCamera()
        if camera is None:
            return None
        position = camera.GetPosition()
        focal = camera.GetFocalPoint()
        return math.sqrt(
            (position[0] - focal[0]) ** 2 +
            (position[1] - focal[1]) ** 2 +
            (position[2] - focal[2]) ** 2
        )

    def _get_parallel_scale(self):
        if self.renderer is None:
            return None
        camera = self.renderer.GetActiveCamera()
        if camera is None:
            return None
        return float(camera.GetParallelScale())

    def _apply_vtk_text_property(
        self,
        text_property,
        *,
        font_size: int,
        color: tuple[float, float, float] = (0.95, 0.95, 0.95),
        bold: bool = True,
    ) -> None:
        if text_property is None:
            return
        text_property.SetColor(*color)
        text_property.SetFontSize(int(font_size))
        if bold:
            text_property.BoldOn()
        else:
            text_property.BoldOff()
        if not self._vtk_text_font_path:
            return
        set_family_to_file = getattr(text_property, 'SetFontFamilyToFile', None)
        if callable(set_family_to_file):
            set_family_to_file()
        else:
            text_property.SetFontFamily(int(getattr(vtk, 'VTK_FONT_FILE', 4)))
        text_property.SetFontFile(self._vtk_text_font_path)

    def _ensure_zoom_text_actor(self) -> None:
        if self.zoom_text_actor is not None:
            return
        actor = vtk.vtkTextActor()
        self._apply_vtk_text_property(actor.GetTextProperty(), font_size=16)
        actor.SetInput('')
        actor.SetDisplayPosition(14, 16)
        self.zoom_text_actor = actor

    def _ensure_tip_text_actor_count(self, count: int) -> None:
        count = max(0, int(count))
        while len(self.tip_text_actors) < count:
            actor = vtk.vtkTextActor()
            text_property = actor.GetTextProperty()
            self._apply_vtk_text_property(text_property, font_size=16)
            text_property.SetJustificationToRight()
            text_property.SetVerticalJustificationToTop()
            actor.SetInput('')
            position_coordinate = actor.GetPositionCoordinate()
            position_coordinate.SetCoordinateSystemToNormalizedViewport()
            actor.SetPosition(0.985, 0.972)
            self.tip_text_actors.append(actor)

    def _clear_tip_text_actors_from_renderer(self) -> None:
        if self.renderer is None:
            return
        for actor in self.tip_text_actors:
            self.renderer.RemoveActor2D(actor)

    def _refresh_native_text_fonts(self) -> None:
        if self.zoom_text_actor is not None:
            self._apply_vtk_text_property(self.zoom_text_actor.GetTextProperty(), font_size=16)
        for actor in self.tip_text_actors:
            text_property = actor.GetTextProperty()
            self._apply_vtk_text_property(text_property, font_size=16)
            text_property.SetJustificationToRight()
            text_property.SetVerticalJustificationToTop()
        self._refresh_scalar_bar_text_properties()

    def set_language(self, language: str) -> None:
        """Refresh all text rendered natively by VTK."""
        self.language = normalize_language(language)
        self.volume_scalar_bar_title = vtk_tr(self._volume_legend_key, self.language)
        translated_titles = {
            'volume': self.volume_scalar_bar_title,
            'roi': vtk_tr('legend_roi_attribution', self.language),
            'cluster_risk': vtk_tr('legend_cluster_risk', self.language),
            'constellation': vtk_tr('legend_voxel_attribution', self.language),
        }
        for key, state in self._scalar_bar_states.items():
            if key in translated_titles:
                state.title = translated_titles[key]
            actor = getattr(self, state.actor_attr_name, None)
            if actor is not None:
                actor.SetTitle(state.title)
        self._refresh_native_text_fonts()
        self._update_zoom_overlay(initial=False)

    def _update_zoom_overlay(self, initial: bool = False) -> None:
        if self.renderer is None:
            return
        self._ensure_zoom_text_actor()
        if self.volume_actor is None:
            self.zoom_text_actor.SetInput('')
            return
        camera = self.renderer.GetActiveCamera()
        if camera is None:
            return

        if camera.GetParallelProjection():
            parallel_scale = self._get_parallel_scale()
            if parallel_scale is None:
                return
            if initial or self.base_parallel_scale is None or self.base_parallel_scale <= 0.0:
                self.base_parallel_scale = parallel_scale
            zoom_factor = self.base_parallel_scale / max(parallel_scale, 1e-6)
        else:
            distance = self._get_camera_distance()
            if distance is None:
                return
            if initial or self.base_camera_distance is None or self.base_camera_distance <= 0.0:
                self.base_camera_distance = distance
            zoom_factor = self.base_camera_distance / max(distance, 1e-6)

        self.zoom_text_actor.SetInput(vtk_tr('zoom_factor', self.language, value=zoom_factor))
        self.zoom_text_actor.SetDisplayPosition(14, 16)
        self._update_tip_overlay_position()


    def begin_render_batch(self) -> None:
        """Suspend native VTK renders while several scene labels are updated."""
        self._render_suspend_depth += 1

    def end_render_batch(self, *, render_if_pending: bool = True) -> None:
        """Resume native rendering after a balanced batch update."""
        if self._render_suspend_depth <= 0:
            self._render_suspend_depth = 0
            return
        self._render_suspend_depth -= 1
        if self._render_suspend_depth != 0:
            return
        pending = self._render_pending
        self._render_pending = False
        if pending and render_if_pending:
            self.render()

    def set_hover_text_provider(self, provider: Callable[[object, tuple[float, float, float] | None], str | Sequence[StyledTextLine] | None] | None) -> None:
        self._hover_text_provider = provider

    def set_default_tip_text(self, text: str, render_now: bool = True) -> None:
        self.set_default_tip_lines(text, render_now=render_now)

    def set_default_tip_lines(self, lines: str | Sequence[StyledTextLine] | None, render_now: bool = True) -> None:
        self._default_tip_lines = coerce_styled_text_lines(lines, default_color=DEFAULT_TIP_COLOR)
        if not self._last_picked_actor_key:
            self.set_tip_lines(self._default_tip_lines, render_now=render_now)

    def set_hover_enabled(self, enabled: bool) -> None:
        self._hover_enabled = bool(enabled)
        if not self._hover_enabled:
            self._last_picked_actor_key = ""

    def set_hover_pick_renderer(self, renderer) -> None:
        self._hover_pick_renderer = renderer
        self._last_picked_actor_key = ""

    @staticmethod
    def _actor_key(actor: object | None) -> str:
        if actor is None:
            return ""
        if hasattr(actor, 'GetAddressAsString'):
            return actor.GetAddressAsString('vtkProp')
        return str(id(actor))

    def _on_mouse_move(self, obj, event) -> None:
        hover_renderer = self._hover_pick_renderer if self._hover_pick_renderer is not None else self.overlay_renderer
        if self.interactor is None or hover_renderer is None or self._overlay_picker is None:
            return
        if not self._hover_enabled or self._interaction_active:
            return
        if hover_renderer.GetViewProps().GetNumberOfItems() <= 0:
            if self._current_tip_lines != self._default_tip_lines:
                self._last_picked_actor_key = ''
                self.set_tip_lines(self._default_tip_lines, render_now=False)
                self.render()
            return
        now = time.monotonic()
        if (now - self._last_hover_pick_time) < self._hover_interval_seconds:
            return
        self._last_hover_pick_time = now
        x_pos, y_pos = self.interactor.GetEventPosition()
        self._overlay_picker.Pick(float(x_pos), float(y_pos), 0.0, hover_renderer)
        picked = self._overlay_picker.GetViewProp()
        actor_key = self._actor_key(picked)
        self._last_picked_actor_key = actor_key
        pick_position = None
        if picked is not None and hasattr(self._overlay_picker, 'GetPickPosition'):
            try:
                raw_pick_position = self._overlay_picker.GetPickPosition()
                if raw_pick_position is not None and len(raw_pick_position) >= 3:
                    pick_position = (float(raw_pick_position[0]), float(raw_pick_position[1]), float(raw_pick_position[2]))
            except Exception:
                pick_position = None
        lines = self._hover_text_provider(picked, pick_position) if self._hover_text_provider is not None else ()
        lines = coerce_styled_text_lines(lines, default_color=DEFAULT_TIP_COLOR)
        if not lines:
            lines = self._default_tip_lines
        if lines != self._current_tip_lines:
            self.set_tip_lines(lines, render_now=False)
            self.render()

    def _on_interaction_start(self, obj, event) -> None:
        self._interaction_active = True

    def _on_interaction_end(self, obj, event) -> None:
        self._interaction_active = False
        self._last_hover_pick_time = 0.0
        self._update_zoom_overlay(initial=False)
        self.render()

    def set_tip_text(self, text: str, render_now: bool = True) -> None:
        self.set_tip_lines(text, render_now=render_now)

    def set_tip_lines(self, lines: str | Sequence[StyledTextLine] | None, render_now: bool = True) -> None:
        if self.renderer is None:
            return
        normalized_lines = coerce_styled_text_lines(lines, default_color=DEFAULT_TIP_COLOR)
        if normalized_lines == self._current_tip_lines and self.tip_text_actors:
            return
        self._current_tip_lines = normalized_lines
        self._clear_tip_text_actors_from_renderer()
        if not normalized_lines:
            for actor in self.tip_text_actors:
                actor.SetInput('')
            if render_now:
                self.render()
            return
        self._ensure_tip_text_actor_count(len(normalized_lines))
        for index, line in enumerate(normalized_lines):
            actor = self.tip_text_actors[index]
            text_property = actor.GetTextProperty()
            self._apply_vtk_text_property(
                text_property,
                font_size=16,
                color=hex_to_rgb_float(line.color_hex),
            )
            text_property.SetJustificationToRight()
            text_property.SetVerticalJustificationToTop()
            actor.SetInput(str(line.text))
            self.renderer.AddActor2D(actor)
        for index in range(len(normalized_lines), len(self.tip_text_actors)):
            self.tip_text_actors[index].SetInput('')
        self._update_tip_overlay_position()
        if render_now:
            self.render()

    def _update_tip_overlay_position(self) -> None:
        if not self.tip_text_actors:
            return
        render_size = self.render_window.GetSize() if self.render_window is not None else (1200, 800)
        viewport_height = max(int(render_size[1]), 1)
        line_step = 22.0 / float(viewport_height)
        visible_index = 0
        for actor in self.tip_text_actors:
            if not actor.GetInput():
                continue
            position_coordinate = actor.GetPositionCoordinate()
            position_coordinate.SetCoordinateSystemToNormalizedViewport()
            actor.SetPosition(0.985, 0.972 - visible_index * line_step)
            visible_index += 1

    @staticmethod
    def _build_lookup_table_from_sampler(minimum: float, maximum: float, rgba_sampler: Callable[[float], tuple[float, float, float, float]]):
        lookup_table = vtk.vtkLookupTable()
        lookup_table.SetNumberOfTableValues(256)
        lookup_table.SetRange(float(minimum), float(maximum))
        lookup_table.Build()
        for index in range(256):
            normalized_value = index / 255.0
            rgba = rgba_sampler(normalized_value)
            lookup_table.SetTableValue(index, rgba[0], rgba[1], rgba[2], rgba[3])
        return lookup_table

    def _apply_scalar_bar_state(self, key: str, state: ScalarBarState, render_now: bool = True) -> None:
        if self.renderer is None:
            return
        self._scalar_bar_states[key] = state
        actor = getattr(self, state.actor_attr_name)
        if not state.visible:
            if actor is not None:
                self.renderer.RemoveActor2D(actor)
                setattr(self, state.actor_attr_name, None)
            self._position_scalar_bars()
            if render_now:
                self.render()
            return

        if actor is None:
            actor = self._build_scalar_bar_actor(state.title)
            setattr(self, state.actor_attr_name, actor)
            self.renderer.AddActor2D(actor)

        actor.SetTitle(state.title)
        self._apply_scalar_bar_text_property(actor.GetTitleTextProperty())
        self._apply_scalar_bar_text_property(actor.GetLabelTextProperty())
        actor.SetLookupTable(self._build_lookup_table_from_sampler(state.minimum, state.maximum, state.rgba_sampler))
        self._position_scalar_bars()
        if render_now:
            self.render()

    def set_roi_legend(self, minimum: float, maximum: float, visible: bool, brightness: float = 0.5, render_now: bool = True, title: str | None = None) -> None:
        self._apply_scalar_bar_state(
            'roi',
            ScalarBarState(
                actor_attr_name='roi_scalar_bar_actor',
                title=str(title).strip() if title else vtk_tr('legend_roi_attribution', self.language),
                minimum=float(minimum),
                maximum=float(maximum),
                visible=bool(visible),
                rgba_sampler=lambda normalized: sample_roi_rgba(normalized, brightness),
            ),
            render_now=render_now,
        )

    def set_cluster_risk_legend(self, minimum: float, maximum: float, visible: bool, brightness: float = 2.6, render_now: bool = True, title: str | None = None) -> None:
        self._apply_scalar_bar_state(
            'cluster_risk',
            ScalarBarState(
                actor_attr_name='cluster_risk_scalar_bar_actor',
                title=vtk_tr('legend_cluster_risk', self.language),
                minimum=float(minimum),
                maximum=float(maximum),
                visible=bool(visible),
                rgba_sampler=lambda normalized: sample_constellation_risk_rgba_signed(2.0 * float(normalized) - 1.0, 1.0, brightness),
            ),
            render_now=render_now,
        )

    def set_constellation_legend(self, minimum: float, maximum: float, visible: bool, brightness: float = 2.6, render_now: bool = True, title: str | None = None) -> None:
        self._apply_scalar_bar_state(
            'constellation',
            ScalarBarState(
                actor_attr_name='constellation_scalar_bar_actor',
                title=str(title).strip() if title else vtk_tr('legend_voxel_attribution', self.language),
                minimum=float(minimum),
                maximum=float(maximum),
                visible=bool(visible),
                rgba_sampler=lambda normalized: sample_constellation_rgba(normalized, brightness),
            ),
            render_now=render_now,
        )


    def snapshot_presentation_state(self) -> dict[str, object]:
        """Capture camera and 2D annotation visibility for temporary report rendering."""
        camera_copy = None
        if self.renderer is not None:
            camera = self.renderer.GetActiveCamera()
            if camera is not None:
                camera_copy = vtk.vtkCamera()
                camera_copy.DeepCopy(camera)
        return {
            'camera': camera_copy,
            'zoom_visibility': int(self.zoom_text_actor.GetVisibility()) if self.zoom_text_actor is not None else 1,
            'tip_visibility': [int(actor.GetVisibility()) for actor in self.tip_text_actors],
            'scalar_visibility': {
                'volume': int(self.scalar_bar_actor.GetVisibility()) if self.scalar_bar_actor is not None else 0,
                'roi': int(self.roi_scalar_bar_actor.GetVisibility()) if self.roi_scalar_bar_actor is not None else 0,
                'cluster_risk': int(self.cluster_risk_scalar_bar_actor.GetVisibility()) if self.cluster_risk_scalar_bar_actor is not None else 0,
                'constellation': int(self.constellation_scalar_bar_actor.GetVisibility()) if self.constellation_scalar_bar_actor is not None else 0,
            },
            'hover_enabled': bool(self._hover_enabled),
        }

    def set_screen_annotations_visible(self, visible: bool, *, render_now: bool = True) -> None:
        """Show or hide zoom text, corner text, and scalar bars without changing their content."""
        for actor in (
            self.zoom_text_actor,
            *self.tip_text_actors,
            self.scalar_bar_actor,
            self.roi_scalar_bar_actor,
            self.cluster_risk_scalar_bar_actor,
            self.constellation_scalar_bar_actor,
        ):
            if actor is not None:
                actor.SetVisibility(bool(visible))
        if render_now:
            self.render()

    def restore_presentation_state(self, state: dict[str, object], *, render_now: bool = True) -> None:
        """Restore a state previously returned by snapshot_presentation_state."""
        camera_copy = state.get('camera') if isinstance(state, dict) else None
        if camera_copy is not None and self.renderer is not None:
            camera = self.renderer.GetActiveCamera()
            if camera is not None:
                camera.DeepCopy(camera_copy)
                self.renderer.ResetCameraClippingRange()
        if self.zoom_text_actor is not None:
            self.zoom_text_actor.SetVisibility(bool(state.get('zoom_visibility', 1)))
        tip_visibility = list(state.get('tip_visibility', [])) if isinstance(state, dict) else []
        for index, actor in enumerate(self.tip_text_actors):
            actor.SetVisibility(bool(tip_visibility[index] if index < len(tip_visibility) else 1))
        scalar_visibility = dict(state.get('scalar_visibility', {})) if isinstance(state, dict) else {}
        for key, actor in (
            ('volume', self.scalar_bar_actor),
            ('roi', self.roi_scalar_bar_actor),
            ('cluster_risk', self.cluster_risk_scalar_bar_actor),
            ('constellation', self.constellation_scalar_bar_actor),
        ):
            if actor is not None:
                actor.SetVisibility(bool(scalar_visibility.get(key, actor.GetVisibility())))
        self.set_hover_enabled(bool(state.get('hover_enabled', True)) if isinstance(state, dict) else True)
        if render_now:
            self.render()

    def capture_png(self, output_path: str | Path, *, scale: int = 2) -> str:
        """Capture the current layered render window as a PNG image."""
        if self.render_window is None:
            raise RuntimeError('The VTK render window is not initialized.')
        target = Path(output_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        self.render()
        window_to_image = vtk.vtkWindowToImageFilter()
        window_to_image.SetInput(self.render_window)
        if hasattr(window_to_image, 'SetScale'):
            window_to_image.SetScale(max(1, int(scale)))
        window_to_image.SetInputBufferTypeToRGB()
        window_to_image.ReadFrontBufferOff()
        window_to_image.Update()
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(target))
        writer.SetInputConnection(window_to_image.GetOutputPort())
        writer.Write()
        if not target.is_file() or target.stat().st_size <= 0:
            raise RuntimeError(f'Unable to capture the VTK render window: {target}')
        return str(target)

    def get_roi_overlay_renderer(self):
        if self.roi_overlay_renderer is not None:
            return self.roi_overlay_renderer
        return self.renderer

    def get_overlay_renderer(self):
        return self.overlay_renderer if self.overlay_renderer is not None else self.renderer

    def get_current_clip_bounds(self) -> tuple[float, float, float, float, float, float] | None:
        if self.image_data is None:
            return None
        bounds = self.image_data.GetBounds()
        x_min, x_max, y_min, y_max, z_min, z_max = bounds
        x_low, x_high = self._compute_axis_clip_range(x_min, x_max, self.clip_x_percent)
        y_low, y_high = self._compute_axis_clip_range(y_min, y_max, self.clip_y_percent)
        z_low, z_high = self._compute_axis_clip_range(z_min, z_max, self.clip_z_percent)
        return x_low, x_high, y_low, y_high, z_low, z_high

    def _apply_opacity(self) -> None:
        if self.volume_property is None:
            return
        opacity_function = build_opacity_function(self.opacity_scale)
        self.volume_property.SetScalarOpacity(opacity_function)
        self._update_scalar_bar(render_now=False)

    def set_opacity_scale(self, slider_value: int, render_now: bool = True) -> None:
        minimum = UI_DEFAULTS.opacity_scale_min / 100.0
        maximum = UI_DEFAULTS.opacity_scale_max / 100.0
        self.opacity_scale = max(minimum, min(maximum, slider_value / 100.0))
        self._apply_opacity()
        if render_now:
            self.render()

    def _apply_shading_parameters(self) -> None:
        if self.volume_property is None:
            return

        params = get_default_shading_parameters()
        self.volume_property.SetShade(bool(params.get("shade", True)))
        self.volume_property.SetAmbient(float(params.get("ambient", 0.25)))
        self.volume_property.SetDiffuse(float(params.get("diffuse", 0.78)))
        self.volume_property.SetSpecular(float(params.get("specular", 0.10)))
        self.volume_property.SetSpecularPower(float(params.get("specular_power", 10.0)))

    def _apply_interpolation_settings(self) -> None:
        if self.volume_property is None:
            return
        if self.smoothing_enabled:
            self.volume_property.SetInterpolationTypeToLinear()
        else:
            self.volume_property.SetInterpolationTypeToNearest()

    def set_smoothing_enabled(self, enabled: bool, render_now: bool = True) -> None:
        previous_state = self.smoothing_enabled
        self.smoothing_enabled = bool(enabled)
        self._apply_interpolation_settings()

        needs_pipeline_refresh = previous_state != self.smoothing_enabled and self.current_volume_data is not None
        if needs_pipeline_refresh:
            self.refresh_from_current_volume(render_now=render_now)
            return

        if render_now:
            self.render()

    def apply_clip_planes(self, x_percent: int | None = None, y_percent: int | None = None, z_percent: int | None = None, render_now: bool = True) -> None:
        if x_percent is not None:
            self.clip_x_percent = int(max(-95, min(95, x_percent)))
        if y_percent is not None:
            self.clip_y_percent = int(max(-95, min(95, y_percent)))
        if z_percent is not None:
            self.clip_z_percent = int(max(-95, min(95, z_percent)))

        if self.volume_mapper is None or self.image_data is None:
            return

        bounds = self.image_data.GetBounds()
        x_min, x_max, y_min, y_max, z_min, z_max = bounds

        x_low, x_high = self._compute_axis_clip_range(x_min, x_max, self.clip_x_percent)
        y_low, y_high = self._compute_axis_clip_range(y_min, y_max, self.clip_y_percent)
        z_low, z_high = self._compute_axis_clip_range(z_min, z_max, self.clip_z_percent)

        self.volume_mapper.SetCroppingRegionPlanes(x_low, x_high, y_low, y_high, z_low, z_high)
        if render_now:
            self.render()

    def _compute_axis_clip_range(self, axis_min: float, axis_max: float, clip_percent: int) -> tuple[float, float]:
        span = axis_max - axis_min
        if span <= 0.0:
            return axis_min, axis_max

        if clip_percent >= 0:
            clipped_min = axis_min + span * (clip_percent / 100.0)
            return clipped_min, axis_max

        clipped_max = axis_max - span * (abs(clip_percent) / 100.0)
        return axis_min, clipped_max

    def reset_clipping(self) -> None:
        self.clip_x_percent = 0
        self.clip_y_percent = 0
        self.clip_z_percent = 0
        self.apply_clip_planes(0, 0, 0)

    def _set_camera(self, position, view_up) -> None:
        if self.renderer is None or self.image_data is None:
            return

        bounds = self.image_data.GetBounds()
        center = (
            0.5 * (bounds[0] + bounds[1]),
            0.5 * (bounds[2] + bounds[3]),
            0.5 * (bounds[4] + bounds[5]),
        )
        diagonal = max(
            bounds[1] - bounds[0],
            bounds[3] - bounds[2],
            bounds[5] - bounds[4],
            1.0,
        )

        camera = self.renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetFocalPoint(center)
        camera.SetPosition(
            center[0] + position[0] * diagonal,
            center[1] + position[1] * diagonal,
            center[2] + position[2] * diagonal,
        )
        camera.SetViewUp(view_up)
        self.renderer.ResetCamera()
        self._update_zoom_overlay(initial=True)
        self.render()

    def set_axial_view(self) -> None:
        self._set_camera((0.0, 0.0, 1.6), (0.0, 1.0, 0.0))

    def set_coronal_view(self) -> None:
        self._set_camera((0.0, 1.6, 0.0), (0.0, 0.0, 1.0))

    def set_sagittal_view(self) -> None:
        self._set_camera((1.6, 0.0, 0.0), (0.0, 0.0, 1.0))

    def reset_camera(self) -> None:
        if self.renderer is None:
            return
        self.renderer.ResetCamera()
        self._update_zoom_overlay(initial=True)
        self.render()

    def render(self) -> None:
        if self.render_window is None:
            return
        if self._render_suspend_depth > 0 or self._render_in_progress:
            self._render_pending = True
            return
        self._render_pending = False
        self._render_in_progress = True
        try:
            self._update_zoom_overlay(initial=False)
            self.render_window.Render()
        finally:
            self._render_in_progress = False
            self._render_pending = False
