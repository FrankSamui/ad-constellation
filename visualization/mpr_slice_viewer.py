from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Sequence

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFontMetrics, QImage, QLinearGradient, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import QFrame, QGridLayout, QSizePolicy, QWidget

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.styled_text import DEFAULT_TIP_COLOR, StyledTextLine, coerce_styled_text_lines, hex_to_rgb255
from utils.debug_utils import warn_log
from visualization.scene_state import VolumeSceneState


@dataclass
class SliceRenderState:
    pixmap: Optional[QPixmap]
    image_width: int
    image_height: int
    crosshair: tuple[float, float]
    nodes: list[dict]
    edges: list[dict]
    hulls: list[dict]


@dataclass
class LegendRenderState:
    title: str
    minimum: float
    maximum: float
    visible: bool
    rgba_sampler: Callable[[float], tuple[float, float, float, float]]


class SliceViewport(QFrame):
    cursor_changed = pyqtSignal(str, int, int)

    def __init__(self, orientation: str, title: str, empty_text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.orientation = orientation
        self.title = title
        self.empty_text = empty_text
        self._render_state = SliceRenderState(None, 0, 0, (0.0, 0.0), [], [], [])
        self._last_emitted_pixel: tuple[int, int] | None = None
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(220, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def set_render_state(self, state: SliceRenderState) -> None:
        self._render_state = state
        if state.pixmap is None or state.image_width <= 0 or state.image_height <= 0:
            self._last_emitted_pixel = None
        self.update()

    def set_texts(self, title: str, empty_text: str) -> None:
        """Update localized viewport labels."""
        self.title = str(title)
        self.empty_text = str(empty_text)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(22, 22, 24))

        title_rect = QRectF(8.0, 6.0, max(10.0, float(self.width() - 16)), 20.0)
        painter.setPen(QColor(228, 228, 228))
        painter.drawText(title_rect.toRect(), Qt.AlignLeft | Qt.AlignVCenter, self.title)

        state = self._render_state
        if state.pixmap is None or state.image_width <= 0 or state.image_height <= 0:
            painter.setPen(QColor(160, 160, 160))
            painter.drawText(self.rect(), Qt.AlignCenter, self.empty_text)
            painter.end()
            return

        target_rect = self._image_target_rect(state.image_width, state.image_height)
        painter.drawPixmap(target_rect.toRect(), state.pixmap)

        self._draw_hulls(painter, target_rect, state)
        self._draw_edges(painter, target_rect, state)
        self._draw_nodes(painter, target_rect, state)
        self._draw_crosshair(painter, target_rect, state)
        painter.end()

    def mousePressEvent(self, event) -> None:
        self._emit_cursor_event(event.x(), event.y())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.LeftButton:
            self._emit_cursor_event(event.x(), event.y())
        super().mouseMoveEvent(event)

    def _image_target_rect(self, image_width: int, image_height: int) -> QRectF:
        content_rect = self.rect().adjusted(8, 28, -8, -8)
        if image_width <= 0 or image_height <= 0 or content_rect.width() <= 0 or content_rect.height() <= 0:
            return QRectF()
        scale = min(content_rect.width() / float(image_width), content_rect.height() / float(image_height))
        width = image_width * scale
        height = image_height * scale
        x_pos = content_rect.x() + 0.5 * (content_rect.width() - width)
        y_pos = content_rect.y() + 0.5 * (content_rect.height() - height)
        return QRectF(x_pos, y_pos, width, height)

    def _emit_cursor_event(self, x_pos: int, y_pos: int) -> None:
        state = self._render_state
        if state.pixmap is None or state.image_width <= 0 or state.image_height <= 0:
            return
        target_rect = self._image_target_rect(state.image_width, state.image_height)
        if not target_rect.contains(QPointF(float(x_pos), float(y_pos))):
            return
        scale_x = state.image_width / max(target_rect.width(), 1.0)
        scale_y = state.image_height / max(target_rect.height(), 1.0)
        px = int((float(x_pos) - target_rect.x()) * scale_x)
        py = int((float(y_pos) - target_rect.y()) * scale_y)
        px = max(0, min(state.image_width - 1, px))
        py = max(0, min(state.image_height - 1, py))
        pixel = (px, py)
        if pixel == self._last_emitted_pixel:
            return
        self._last_emitted_pixel = pixel
        self.cursor_changed.emit(self.orientation, px, py)

    def _map_data_point(self, rect: QRectF, image_width: int, image_height: int, x_pos: float, y_pos: float) -> QPointF:
        scale_x = rect.width() / max(float(image_width), 1.0)
        scale_y = rect.height() / max(float(image_height), 1.0)
        return QPointF(rect.x() + (float(x_pos) + 0.5) * scale_x, rect.y() + (float(y_pos) + 0.5) * scale_y)

    def _draw_crosshair(self, painter: QPainter, rect: QRectF, state: SliceRenderState) -> None:
        pen = QPen(QColor(65, 215, 255, 210))
        pen.setWidth(1)
        painter.setPen(pen)
        x_pos, y_pos = state.crosshair
        point = self._map_data_point(rect, state.image_width, state.image_height, x_pos, y_pos)
        painter.drawLine(QPointF(point.x(), rect.top()), QPointF(point.x(), rect.bottom()))
        painter.drawLine(QPointF(rect.left(), point.y()), QPointF(rect.right(), point.y()))

    def _draw_nodes(self, painter: QPainter, rect: QRectF, state: SliceRenderState) -> None:
        for node in state.nodes:
            point = self._map_data_point(rect, state.image_width, state.image_height, node['x'], node['y'])
            rgba = node['rgba']
            color = QColor(int(rgba[0]), int(rgba[1]), int(rgba[2]), int(rgba[3]))
            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(point, float(node['radius']), float(node['radius']))

    def _draw_edges(self, painter: QPainter, rect: QRectF, state: SliceRenderState) -> None:
        for edge in state.edges:
            start = self._map_data_point(rect, state.image_width, state.image_height, edge['src'][0], edge['src'][1])
            end = self._map_data_point(rect, state.image_width, state.image_height, edge['dst'][0], edge['dst'][1])
            rgba = edge['rgba']
            pen = QPen(QColor(int(rgba[0]), int(rgba[1]), int(rgba[2]), int(rgba[3])))
            pen.setWidthF(float(edge['width']))
            painter.setPen(pen)
            painter.drawLine(start, end)

    def _draw_hulls(self, painter: QPainter, rect: QRectF, state: SliceRenderState) -> None:
        for hull in state.hulls:
            points = [self._map_data_point(rect, state.image_width, state.image_height, x_pos, y_pos) for x_pos, y_pos in hull['points']]
            if len(points) < 3:
                continue
            rgba = hull['rgba']
            fill_color = QColor(int(rgba[0]), int(rgba[1]), int(rgba[2]), int(rgba[3]))
            outline_color = QColor(int(rgba[0]), int(rgba[1]), int(rgba[2]), max(160, int(rgba[3])))
            painter.setPen(QPen(outline_color, 1.2))
            painter.setBrush(fill_color)
            painter.drawPolygon(QPolygonF(points))


class SliceInfoPanel(QFrame):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(220, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._cursor_text = 'Cursor: (0, 0, 0)'
        self._tip_lines: tuple[StyledTextLine, ...] = ()
        self._legends: list[LegendRenderState] = []

    def set_info_state(self, cursor_text: str, tip_lines: Sequence[StyledTextLine] | str | None, legends: list[LegendRenderState]) -> None:
        self._cursor_text = cursor_text or 'Cursor: (0, 0, 0)'
        self._tip_lines = coerce_styled_text_lines(tip_lines, default_color=DEFAULT_TIP_COLOR)
        self._legends = list(legends)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(22, 22, 24))

        content_rect = self.rect().adjusted(12, 10, -12, -10)
        painter.setPen(QColor(240, 240, 240))
        cursor_rect = QRectF(content_rect.x(), content_rect.y(), content_rect.width(), 24.0)
        painter.drawText(cursor_rect.toRect(), Qt.AlignLeft | Qt.AlignVCenter, self._cursor_text)

        current_y = cursor_rect.bottom() + 8.0
        if self._tip_lines:
            current_y = self._draw_tip_lines(painter, content_rect, current_y) + 10.0

        visible_legends = [legend for legend in self._legends if legend.visible]
        if not visible_legends:
            painter.end()
            return

        available_top = current_y
        available_height = max(80.0, content_rect.bottom() - available_top)
        legend_count = len(visible_legends)
        gap = 10.0
        legend_height = max(58.0, min(84.0, (available_height - gap * max(0, legend_count - 1)) / max(1, legend_count)))

        for index, legend in enumerate(visible_legends):
            top = available_top + index * (legend_height + gap)
            legend_rect = QRectF(content_rect.x(), top, content_rect.width(), legend_height)
            self._draw_legend(painter, legend_rect, legend)

        painter.end()

    def _draw_legend(self, painter: QPainter, rect: QRectF, legend: LegendRenderState) -> None:
        title_rect = QRectF(rect.x(), rect.y(), rect.width(), 18.0)
        painter.setPen(QColor(232, 232, 232))
        painter.drawText(title_rect.toRect(), Qt.AlignLeft | Qt.AlignVCenter, legend.title)

        bar_top = title_rect.bottom() + 8.0
        bar_height = 14.0
        bar_rect = QRectF(rect.x(), bar_top, rect.width(), bar_height)
        gradient = QLinearGradient(bar_rect.left(), bar_rect.top(), bar_rect.right(), bar_rect.top())
        for stop_index in range(11):
            t_value = stop_index / 10.0
            rgba = legend.rgba_sampler(t_value)
            gradient.setColorAt(t_value, QColor(
                int(max(0.0, min(1.0, rgba[0])) * 255.0),
                int(max(0.0, min(1.0, rgba[1])) * 255.0),
                int(max(0.0, min(1.0, rgba[2])) * 255.0),
                int(max(0.0, min(1.0, rgba[3])) * 255.0),
            ))
        painter.setBrush(gradient)
        painter.setPen(QPen(QColor(186, 186, 186), 1.0))
        painter.drawRect(bar_rect)

        painter.setPen(QColor(214, 214, 214))
        label_top = bar_rect.bottom() + 4.0
        min_text = self._format_legend_value(legend.minimum)
        max_text = self._format_legend_value(legend.maximum)
        painter.drawText(QRectF(rect.x(), label_top, rect.width() * 0.5, 18.0).toRect(), Qt.AlignLeft | Qt.AlignTop, min_text)
        painter.drawText(QRectF(rect.x(), label_top, rect.width(), 18.0).toRect(), Qt.AlignRight | Qt.AlignTop, max_text)

    @staticmethod
    def _format_legend_value(value: float) -> str:
        numeric_value = float(value)
        if numeric_value == 0.0:
            return '0'
        return format(numeric_value, '.5g')


    def _draw_tip_lines(self, painter: QPainter, content_rect: QRectF, top: float) -> float:
        metrics = painter.fontMetrics()
        max_height = max(52.0, min(120.0, content_rect.height() * 0.34))
        y_pos = float(top)
        for line in self._tip_lines:
            red, green, blue = hex_to_rgb255(line.color_hex)
            painter.setPen(QColor(red, green, blue))
            line_height = float(metrics.height()) + 2.0
            line_rect = QRectF(content_rect.x(), y_pos, content_rect.width(), line_height)
            painter.drawText(line_rect.toRect(), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, line.text)
            y_pos += line_height
            if (y_pos - top) >= max_height:
                break
        return y_pos


class MPRSliceViewer(QWidget):
    """Tri-planar 2D viewer with linked crosshair navigation."""

    cursor_changed = pyqtSignal(int, int, int)

    def __init__(self, scene_state: VolumeSceneState, parent: Optional[QWidget] = None, *, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(parent)
        self.scene_state = scene_state
        self.language = normalize_language(language)
        self._slice_states: Dict[str, SliceRenderState] = {}
        self._default_tip_lines: tuple[StyledTextLine, ...] = ()
        self._volume_legend = LegendRenderState(tr('legend_signal_intensity', self.language), 0.0, 255.0, True, self._sample_grayscale_rgba)
        self._roi_legend = LegendRenderState(tr('legend_roi_attribution', self.language), 0.0, 1.0, False, self._sample_grayscale_rgba)
        self._constellation_legend = LegendRenderState(tr('legend_voxel_attribution', self.language), 0.0, 1.0, False, self._sample_grayscale_rgba)
        self._build_ui()

    def _build_ui(self) -> None:
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)

        empty_text = tr('no_image_loaded', self.language)
        self.axial_view = SliceViewport('axial', tr('axial', self.language), empty_text)
        self.coronal_view = SliceViewport('coronal', tr('coronal', self.language), empty_text)
        self.sagittal_view = SliceViewport('sagittal', tr('sagittal', self.language), empty_text)
        self.info_panel = SliceInfoPanel()

        grid.addWidget(self.axial_view, 0, 0)
        grid.addWidget(self.coronal_view, 0, 1)
        grid.addWidget(self.sagittal_view, 1, 0)
        grid.addWidget(self.info_panel, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        self.axial_view.cursor_changed.connect(self._on_plane_cursor_changed)
        self.coronal_view.cursor_changed.connect(self._on_plane_cursor_changed)
        self.sagittal_view.cursor_changed.connect(self._on_plane_cursor_changed)
        self._update_info_panel()

    def set_language(self, language: str) -> None:
        """Refresh all localized labels without rebuilding viewer state."""
        self.language = normalize_language(language)
        empty_text = tr('no_image_loaded', self.language)
        self.axial_view.set_texts(tr('axial', self.language), empty_text)
        self.coronal_view.set_texts(tr('coronal', self.language), empty_text)
        self.sagittal_view.set_texts(tr('sagittal', self.language), empty_text)
        self._roi_legend = LegendRenderState(
            tr('legend_roi_attribution', self.language),
            self._roi_legend.minimum,
            self._roi_legend.maximum,
            self._roi_legend.visible,
            self._roi_legend.rgba_sampler,
        )
        self._constellation_legend = LegendRenderState(
            tr('legend_voxel_attribution', self.language),
            self._constellation_legend.minimum,
            self._constellation_legend.maximum,
            self._constellation_legend.visible,
            self._constellation_legend.rgba_sampler,
        )
        self._update_info_panel()

    def set_default_tip_text(self, text: str) -> None:
        self.set_default_tip_lines(text)

    def set_default_tip_lines(self, lines: str | Sequence[StyledTextLine] | None) -> None:
        self._default_tip_lines = coerce_styled_text_lines(lines, default_color=DEFAULT_TIP_COLOR)
        self._update_info_panel()

    def set_volume_legend(self, minimum: float, maximum: float, visible: bool = True, title: str = '') -> None:
        legend_title = str(title).strip() or tr('legend_signal_intensity', self.language)
        self._volume_legend = LegendRenderState(legend_title, float(minimum), float(maximum), bool(visible), self._sample_grayscale_rgba)
        self._update_info_panel()

    def set_roi_legend(self, minimum: float, maximum: float, visible: bool, brightness: float = 0.5) -> None:
        self._roi_legend = LegendRenderState(
            tr('legend_roi_attribution', self.language),
            float(minimum),
            float(maximum),
            bool(visible),
            lambda normalized: self._sample_roi_rgba(normalized, brightness),
        )
        self._update_info_panel()

    def set_constellation_legend(self, minimum: float, maximum: float, visible: bool, brightness: float = 5.0) -> None:
        self._constellation_legend = LegendRenderState(
            tr('legend_voxel_attribution', self.language),
            float(minimum),
            float(maximum),
            bool(visible),
            lambda normalized: self._sample_constellation_rgba(normalized, brightness),
        )
        self._update_info_panel()

    def refresh_view(self) -> None:
        if not self.scene_state.has_mpr_volume:
            empty_state = SliceRenderState(None, 0, 0, (0.0, 0.0), [], [], [])
            self._slice_states = {
                'axial': empty_state,
                'coronal': empty_state,
                'sagittal': empty_state,
            }
            self.axial_view.set_render_state(empty_state)
            self.coronal_view.set_render_state(empty_state)
            self.sagittal_view.set_render_state(empty_state)
            self._update_info_panel()
            return

        for orientation, viewport in self._viewport_items():
            state = self._build_slice_state(orientation)
            self._slice_states[orientation] = state
            viewport.set_render_state(state)
        self._update_info_panel()

    def refresh_cursor(self, previous_cursor_ijk: tuple[int, int, int] | None = None) -> None:
        if not self.scene_state.has_mpr_volume:
            self.refresh_view()
            return

        current_cursor = tuple(int(v) for v in self.scene_state.cursor_ijk)
        if previous_cursor_ijk is None or len(previous_cursor_ijk) != 3:
            self.refresh_view()
            return

        previous_cursor = tuple(int(v) for v in previous_cursor_ijk)
        if previous_cursor == current_cursor:
            self._update_info_panel()
            return

        for orientation, viewport in self._viewport_items():
            fixed_axis = self._fixed_axis_for_orientation(orientation)
            existing = self._slice_states.get(orientation)
            if (
                existing is None
                or existing.pixmap is None
                or previous_cursor[fixed_axis] != current_cursor[fixed_axis]
            ):
                state = self._build_slice_state(orientation)
            else:
                state = SliceRenderState(
                    pixmap=existing.pixmap,
                    image_width=existing.image_width,
                    image_height=existing.image_height,
                    crosshair=self._crosshair_display_point(orientation, current_cursor, self.scene_state.shape),
                    nodes=existing.nodes,
                    edges=existing.edges,
                    hulls=existing.hulls,
                )
            self._slice_states[orientation] = state
            viewport.set_render_state(state)
        self._update_info_panel()

    def refresh_constellation_overlay(self) -> None:
        if not self.scene_state.has_mpr_volume:
            self.refresh_view()
            return

        for orientation, viewport in (
            ('axial', self.axial_view),
            ('coronal', self.coronal_view),
            ('sagittal', self.sagittal_view),
        ):
            self._slice_states[orientation] = self._build_constellation_slice_state(orientation)
            viewport.set_render_state(self._slice_states[orientation])
        self._update_info_panel()


    def _viewport_items(self) -> tuple[tuple[str, SliceViewport], ...]:
        return (
            ('axial', self.axial_view),
            ('coronal', self.coronal_view),
            ('sagittal', self.sagittal_view),
        )

    @staticmethod
    def _fixed_axis_for_orientation(orientation: str) -> int:
        return {'sagittal': 0, 'coronal': 1, 'axial': 2}.get(str(orientation).lower(), 2)

    def _update_info_panel(self) -> None:
        has_volume = self.scene_state.has_mpr_volume
        i_value, j_value, k_value = self.scene_state.cursor_ijk
        cursor_text = (
            tr('cursor_coordinates', self.language, i=i_value, j=j_value, k=k_value)
            if has_volume
            else tr('cursor_unavailable', self.language)
        )
        legends = []
        volume_legend = LegendRenderState(
            self._volume_legend.title,
            self._volume_legend.minimum,
            self._volume_legend.maximum,
            bool(has_volume and self._volume_legend.visible),
            self._volume_legend.rgba_sampler,
        )
        legends.append(volume_legend)
        legends.append(self._roi_legend)
        legends.append(self._constellation_legend)
        self.info_panel.set_info_state(cursor_text, self._default_tip_lines, legends)

    @staticmethod
    def _sample_grayscale_rgba(normalized: float) -> tuple[float, float, float, float]:
        value = max(0.0, min(1.0, float(normalized)))
        return value, value, value, 1.0

    @staticmethod
    def _sample_roi_rgba(normalized: float, brightness: float) -> tuple[float, float, float, float]:
        from visualization.color_maps import sample_roi_rgba
        return sample_roi_rgba(float(normalized), float(brightness))

    @staticmethod
    def _sample_constellation_rgba(normalized: float, brightness: float) -> tuple[float, float, float, float]:
        from visualization.color_maps import sample_constellation_rgba
        return sample_constellation_rgba(float(normalized), float(brightness))

    def _build_constellation_slice_state(self, orientation: str) -> SliceRenderState:
        existing = self._slice_states.get(orientation)
        if existing is None or existing.pixmap is None:
            return self._build_slice_state(orientation)

        points = self._crosshair_display_point(orientation, self.scene_state.cursor_ijk, self.scene_state.shape)
        primitives = {'nodes': [], 'edges': [], 'hulls': []}
        if self.scene_state.constellation_overlay is not None:
            primitives = self.scene_state.constellation_overlay.get_slice_primitives(
                orientation,
                self.scene_state.cursor_ijk,
                thickness=0.0,
            )

        return SliceRenderState(
            pixmap=existing.pixmap,
            image_width=existing.image_width,
            image_height=existing.image_height,
            crosshair=points,
            nodes=self._project_nodes(orientation, primitives.get('nodes', [])),
            edges=self._project_edges(orientation, primitives.get('edges', [])),
            hulls=self._project_hulls(orientation, primitives.get('hulls', [])),
        )

    def _build_slice_state(self, orientation: str) -> SliceRenderState:
        base_rgb = self.scene_state.mpr_volume_data.get_rgb_slice(orientation, self.scene_state.cursor_ijk)
        if base_rgb is None:
            return SliceRenderState(None, 0, 0, (0.0, 0.0), [], [], [])

        roi_overlay = None
        if self.scene_state.roi_overlay is not None:
            roi_overlay = self.scene_state.roi_overlay.get_slice_rgba(orientation, self.scene_state.cursor_ijk)
        constellation_overlay_rgba = None
        if self.scene_state.constellation_overlay is not None and hasattr(self.scene_state.constellation_overlay, 'get_slice_rgba'):
            constellation_overlay_rgba = self.scene_state.constellation_overlay.get_slice_rgba(orientation, self.scene_state.cursor_ijk)
        composed = np.asarray(base_rgb, dtype=np.float32)

        def _blend_overlay(name: str, overlay_rgba: np.ndarray | None) -> np.ndarray | None:
            if overlay_rgba is None:
                return None
            if overlay_rgba.shape[:2] != composed.shape[:2]:
                if overlay_rgba.shape[0] == composed.shape[1] and overlay_rgba.shape[1] == composed.shape[0]:
                    overlay_rgba = np.transpose(overlay_rgba, (1, 0, 2))
                    warn_log(
                        f'[MPRSliceViewer] {name} overlay slice shape was transposed to match the base image for {orientation}. '
                        f'base={tuple(composed.shape[:2])}, overlay={tuple(overlay_rgba.shape[:2])}'
                    )
                else:
                    warn_log(
                        f'[MPRSliceViewer] {name} overlay slice shape mismatch for {orientation}. '
                        f'base={tuple(composed.shape[:2])}, overlay={tuple(overlay_rgba.shape[:2])}. Overlay skipped.'
                    )
                    return None
            return overlay_rgba

        roi_overlay = _blend_overlay('ROI', roi_overlay)
        constellation_overlay_rgba = _blend_overlay('Constellation', constellation_overlay_rgba)
        for overlay_rgba in (roi_overlay, constellation_overlay_rgba):
            if overlay_rgba is None:
                continue
            alpha = overlay_rgba[..., 3:4].astype(np.float32) / 255.0
            composed = composed * (1.0 - alpha) + overlay_rgba[..., :3].astype(np.float32) * alpha
        composed_uint8 = np.clip(composed, 0.0, 255.0).astype(np.uint8)

        image_height, image_width = composed_uint8.shape[:2]
        qimage = QImage(composed_uint8.data, image_width, image_height, image_width * 3, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage)

        points = self._crosshair_display_point(orientation, self.scene_state.cursor_ijk, self.scene_state.shape)
        primitives = {'nodes': [], 'edges': [], 'hulls': []}
        if self.scene_state.constellation_overlay is not None:
            primitives = self.scene_state.constellation_overlay.get_slice_primitives(
                orientation,
                self.scene_state.cursor_ijk,
                thickness=0.0,
            )

        return SliceRenderState(
            pixmap=pixmap,
            image_width=image_width,
            image_height=image_height,
            crosshair=points,
            nodes=self._project_nodes(orientation, primitives.get('nodes', [])),
            edges=self._project_edges(orientation, primitives.get('edges', [])),
            hulls=self._project_hulls(orientation, primitives.get('hulls', [])),
        )

    def _on_plane_cursor_changed(self, orientation: str, px: int, py: int) -> None:
        previous_cursor = tuple(int(v) for v in self.scene_state.cursor_ijk)
        cursor = self._cursor_from_plane(orientation, px, py)
        self.scene_state.set_cursor(*cursor)
        if tuple(int(v) for v in self.scene_state.cursor_ijk) == previous_cursor:
            return
        self.refresh_cursor(previous_cursor)
        self.cursor_changed.emit(*self.scene_state.cursor_ijk)

    @staticmethod
    def _extract_display_slice(array: np.ndarray, orientation: str, cursor_ijk: tuple[int, int, int]) -> np.ndarray:
        i, j, k = cursor_ijk
        if orientation == 'axial':
            return np.flipud(np.asarray(array[:, :, int(k)], dtype=np.uint8).T)
        if orientation == 'coronal':
            return np.flipud(np.asarray(array[:, int(j), :], dtype=np.uint8).T)
        return np.flipud(np.asarray(array[int(i), :, :], dtype=np.uint8).T)

    @staticmethod
    def _crosshair_display_point(orientation: str, cursor_ijk: tuple[int, int, int], shape: tuple[int, int, int]) -> tuple[float, float]:
        i, j, k = cursor_ijk
        x_dim, y_dim, z_dim = shape
        if orientation == 'axial':
            return float(i), float(max(0, y_dim - 1 - j))
        if orientation == 'coronal':
            return float(i), float(max(0, z_dim - 1 - k))
        return float(j), float(max(0, z_dim - 1 - k))

    def _cursor_from_plane(self, orientation: str, px: int, py: int) -> tuple[int, int, int]:
        i, j, k = self.scene_state.cursor_ijk
        x_dim, y_dim, z_dim = self.scene_state.shape
        if orientation == 'axial':
            return (
                max(0, min(x_dim - 1, int(px))),
                max(0, min(y_dim - 1, int(y_dim - 1 - py))),
                int(k),
            )
        if orientation == 'coronal':
            return (
                max(0, min(x_dim - 1, int(px))),
                int(j),
                max(0, min(z_dim - 1, int(z_dim - 1 - py))),
            )
        return (
            int(i),
            max(0, min(y_dim - 1, int(px))),
            max(0, min(z_dim - 1, int(z_dim - 1 - py))),
        )

    @staticmethod
    def _project_coord(orientation: str, coord: Iterable[float], shape: tuple[int, int, int]) -> tuple[float, float]:
        x_dim, y_dim, z_dim = shape
        coord_list = list(coord)
        x_val = float(coord_list[0]) if len(coord_list) > 0 else 0.0
        y_val = float(coord_list[1]) if len(coord_list) > 1 else 0.0
        z_val = float(coord_list[2]) if len(coord_list) > 2 else 0.0
        if orientation == 'axial':
            return x_val, float(max(0, y_dim - 1) - y_val)
        if orientation == 'coronal':
            return x_val, float(max(0, z_dim - 1) - z_val)
        return y_val, float(max(0, z_dim - 1) - z_val)

    def _project_nodes(self, orientation: str, nodes: Iterable[dict]) -> list[dict]:
        projected = []
        for node in nodes:
            x_pos, y_pos = self._project_coord(orientation, node.get('coord', (0.0, 0.0, 0.0)), self.scene_state.shape)
            projected.append({
                'x': x_pos,
                'y': y_pos,
                'radius': float(node.get('radius', 3.0)),
                'rgba': tuple(node.get('rgba', (255, 0, 0, 255))),
            })
        return projected

    def _project_edges(self, orientation: str, edges: Iterable[dict]) -> list[dict]:
        projected = []
        for edge in edges:
            src_coord = edge.get('src_coord', edge.get('coord_a', (0.0, 0.0, 0.0)))
            dst_coord = edge.get('dst_coord', edge.get('coord_b', (0.0, 0.0, 0.0)))
            src = self._project_coord(orientation, src_coord, self.scene_state.shape)
            dst = self._project_coord(orientation, dst_coord, self.scene_state.shape)
            projected.append({
                'src': src,
                'dst': dst,
                'width': float(edge.get('width', 1.4)),
                'rgba': tuple(edge.get('rgba', (255, 0, 0, 200))),
            })
        return projected

    def _project_hulls(self, orientation: str, hulls: Iterable[dict]) -> list[dict]:
        projected = []
        for hull in hulls:
            points = [self._project_coord(orientation, coord, self.scene_state.shape) for coord in hull.get('coords', [])]
            if len(points) < 3:
                continue
            projected.append({
                'points': points,
                'rgba': tuple(hull.get('rgba', (255, 0, 0, 72))),
            })
        return projected
