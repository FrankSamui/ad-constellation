"""Responsive horizontal bar chart for simplified attribution results."""

from __future__ import annotations

from typing import Iterable

from PyQt5.QtCore import QRect, QSize, Qt
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PyQt5.QtWidgets import QSizePolicy, QWidget


class AttributionBarChart(QWidget):
    """Render contribution bars with optional secondary confidence values."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[dict[str, object]] = []
        self._empty_text = ''
        self._value_title = ''
        self._extra_title = ''
        self._row_height = 46
        self._has_detail_rows = False
        self._header_height = 22
        self._chart_height = 120
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(160)
        self.setMinimumHeight(self._chart_height)

    def set_chart_data(
        self,
        items: Iterable[dict[str, object]],
        *,
        empty_text: str = '',
        value_title: str = '',
        extra_title: str = '',
    ) -> None:
        self._items = [dict(item) for item in items]
        self._empty_text = str(empty_text or '')
        self._value_title = str(value_title or '')
        self._extra_title = str(extra_title or '')
        self._has_detail_rows = any(str(item.get('detail_text', '') or '').strip() for item in self._items)
        self._row_height = 58 if self._has_detail_rows else 46
        row_count = max(1, len(self._items))
        self._chart_height = max(108, self._header_height + 10 + row_count * self._row_height)
        self.setMinimumHeight(self._chart_height)
        self.setMaximumHeight(self._chart_height)
        self.updateGeometry()
        self.update()

    def set_headers(self, value_title: str, extra_title: str = '') -> None:
        self._value_title = str(value_title or '')
        self._extra_title = str(extra_title or '')
        self.update()

    def clear(
        self,
        *,
        empty_text: str = '',
        value_title: str = '',
        extra_title: str = '',
    ) -> None:
        self.set_chart_data(
            [],
            empty_text=empty_text,
            value_title=value_title,
            extra_title=extra_title,
        )

    def sizeHint(self) -> QSize:
        return QSize(300, self._chart_height)

    def minimumSizeHint(self) -> QSize:
        return QSize(160, self._chart_height)

    @staticmethod
    def _column_width(metrics: QFontMetrics, title: str, values: list[str], minimum: int) -> int:
        candidates = [str(title or ''), *[str(value or '') for value in values]]
        measured = max((metrics.horizontalAdvance(value) for value in candidates), default=0)
        return max(int(minimum), measured + 8)

    def paintEvent(self, event) -> None:
        _ = event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor('#ffffff'))

        content = self.rect().adjusted(6, 4, -6, -4)
        if not self._items:
            painter.setPen(QPen(QColor('#7b8798')))
            painter.drawText(content, Qt.AlignCenter | Qt.TextWordWrap, self._empty_text)
            painter.end()
            return

        base_font = painter.font()
        header_font = QFont(base_font)
        header_font.setPointSize(max(9, header_font.pointSize() - 1))
        header_font.setBold(True)
        value_font = QFont(base_font)
        value_font.setBold(True)
        detail_font = QFont(base_font)
        detail_font.setPointSize(max(8, detail_font.pointSize() - 1))

        header_metrics = QFontMetrics(header_font)
        value_metrics = QFontMetrics(value_font)
        value_strings = [str(item.get('display_value', '')) for item in self._items]
        extra_strings = [str(item.get('extra_value', '')) for item in self._items if item.get('extra_value') not in {None, ''}]

        value_width = self._column_width(value_metrics, self._value_title, value_strings, 58)
        extra_width = self._column_width(value_metrics, self._extra_title, extra_strings, 52) if self._extra_title else 0
        column_gap = 12 if extra_width else 0
        values_total_width = value_width + extra_width + column_gap
        label_right = max(content.left() + 70, content.right() - values_total_width - 14)
        value_left = content.right() - values_total_width
        extra_left = content.right() - extra_width if extra_width else content.right()

        painter.setFont(header_font)
        painter.setPen(QPen(QColor('#77849a')))
        header_y = content.top()
        if self._value_title:
            painter.drawText(QRect(value_left, header_y, value_width, self._header_height), Qt.AlignRight | Qt.AlignVCenter, self._value_title)
        if self._extra_title:
            painter.drawText(QRect(extra_left, header_y, extra_width, self._header_height), Qt.AlignRight | Qt.AlignVCenter, self._extra_title)

        max_value = max(abs(float(item.get('value', 0.0))) for item in self._items)
        if max_value <= 0.0:
            max_value = 1.0

        row_top = content.top() + self._header_height + 4
        label_metrics = QFontMetrics(base_font)
        for index, item in enumerate(self._items):
            y = row_top + index * self._row_height
            label = str(item.get('label', ''))
            contribution = str(item.get('display_value', ''))
            extra_value = str(item.get('extra_value', '') or '')
            detail_text = str(item.get('detail_text', '') or '')
            value = abs(float(item.get('value', 0.0)))
            positive = bool(item.get('positive', True))

            label_width = max(40, label_right - content.left())
            label_rect = QRect(content.left(), y, label_width, 20)
            painter.setFont(base_font)
            painter.setPen(QPen(QColor('#24344d')))
            painter.drawText(
                label_rect,
                Qt.AlignLeft | Qt.AlignVCenter,
                label_metrics.elidedText(label, Qt.ElideRight, label_width),
            )
            if detail_text:
                detail_metrics = QFontMetrics(detail_font)
                painter.setFont(detail_font)
                painter.setPen(QPen(QColor('#6b7890')))
                painter.drawText(
                    QRect(content.left(), y + 18, label_width, 18),
                    Qt.AlignLeft | Qt.AlignVCenter,
                    detail_metrics.elidedText(detail_text, Qt.ElideRight, label_width),
                )

            painter.setFont(value_font)
            painter.setPen(QPen(QColor('#172033')))
            painter.drawText(QRect(value_left, y, value_width, 20), Qt.AlignRight | Qt.AlignVCenter, contribution)
            if extra_width:
                painter.setPen(QPen(QColor('#56667d')))
                painter.drawText(QRect(extra_left, y, extra_width, 20), Qt.AlignRight | Qt.AlignVCenter, extra_value)

            bar_rect = QRect(content.left(), y + (38 if detail_text else 25), content.width(), 12)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor('#e9eef5'))
            painter.drawRoundedRect(bar_rect, 6, 6)

            fill_width = int(round(bar_rect.width() * value / max_value)) if value > 0.0 else 0
            if fill_width > 0:
                fill_rect = QRect(bar_rect.left(), bar_rect.top(), max(2, fill_width), bar_rect.height())
                painter.setBrush(QColor('#e56761') if positive else QColor('#568bd5'))
                painter.drawRoundedRect(fill_rect, 6, 6)

        painter.end()
