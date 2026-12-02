"""Composite Qt slider widget with synchronized numeric text entry."""

from __future__ import annotations

from typing import Optional, Sequence

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.theme import set_ui_role


class NumericSliderControl(QWidget):
    """Bundle a slider, increment buttons, and editable numeric display."""

    valueChanged = pyqtSignal(int)
    interactionFinished = pyqtSignal(int)

    def __init__(
        self,
        title: str,
        minimum: int,
        maximum: int,
        value: int,
        *,
        step: int = 1,
        display_scale: float = 1.0,
        decimals: int = 0,
        suffix: str = '',
        display_values: Optional[Sequence[str]] = None,
        language: str = DEFAULT_LANGUAGE,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self._minimum = int(minimum)
        self._maximum = int(maximum)
        self._step = max(1, int(step))
        self._display_scale = float(display_scale)
        self._decimals = int(decimals)
        self._suffix = str(suffix)
        self._display_values = [str(item) for item in display_values] if display_values is not None else None
        self._block_emit = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self.title_label = QLabel(title)
        set_ui_role(self.title_label, 'subsectionTitle')
        layout.addWidget(self.title_label)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self.minus_button = QPushButton('−')
        self.minus_button.setFixedSize(28, 26)
        set_ui_role(self.minus_button, 'compact')
        row.addWidget(self.minus_button)

        self.slider = QSlider()
        self.slider.setOrientation(Qt.Horizontal)
        self.slider.setRange(self._minimum, self._maximum)
        self.slider.setSingleStep(self._step)
        self.slider.setPageStep(max(self._step, (self._maximum - self._minimum) // 10 or 1))
        self.slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        row.addWidget(self.slider)

        self.plus_button = QPushButton('+')
        self.plus_button.setFixedSize(28, 26)
        set_ui_role(self.plus_button, 'compact')
        row.addWidget(self.plus_button)

        self.value_edit = QLineEdit()
        self.value_edit.setFixedWidth(68)
        self.value_edit.setFixedHeight(30)
        self.value_edit.setAlignment(Qt.AlignCenter)
        row.addWidget(self.value_edit)

        layout.addLayout(row)

        self.helper_label = QLabel('')
        set_ui_role(self.helper_label, 'helper')
        layout.addWidget(self.helper_label)

        self.minus_button.clicked.connect(self._decrease)
        self.plus_button.clicked.connect(self._increase)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.value_edit.editingFinished.connect(self._on_edit_finished)

        self.set_value(value)

    def set_language(self, language: str) -> None:
        """Update localized helper and validation text."""
        self.language = normalize_language(language)
        self._update_texts(self.slider.value())

    def _clamp_slider_value(self, value: int) -> int:
        """Clamp a candidate slider value to the configured range."""
        return int(max(self._minimum, min(self._maximum, int(value))))

    def _format_display_value(self, slider_value: int) -> str:
        """Format the slider value for the numeric line edit."""
        clamped_value = self._clamp_slider_value(slider_value)
        if self._display_values is not None:
            index = clamped_value - self._minimum
            if 0 <= index < len(self._display_values):
                return f'{self._display_values[index]}{self._suffix}'
        display_value = clamped_value * self._display_scale
        if self._decimals > 0:
            return f'{display_value:.{self._decimals}f}{self._suffix}'
        return f'{int(round(display_value))}{self._suffix}'

    def _parse_text(self, text: str) -> int:
        """Parse a line-edit value into the slider's internal integer space."""
        cleaned = text.strip().replace(self._suffix, '')
        if cleaned == '':
            raise ValueError(tr('numeric_value_required', self.language))
        if self._display_values is not None:
            for offset, label in enumerate(self._display_values):
                if cleaned == str(label):
                    return self._clamp_slider_value(self._minimum + offset)
        numeric = float(cleaned)
        raw = round(numeric / self._display_scale)
        return self._clamp_slider_value(raw)

    def _helper_range_text(self) -> str:
        """Return the standardized helper text for the current slider range."""
        return tr(
            'range_helper',
            self.language,
            minimum=self._format_display_value(self._minimum),
            maximum=self._format_display_value(self._maximum),
        )

    def _update_texts(self, value: int) -> None:
        """Refresh the editable value display and helper text."""
        self.value_edit.setText(self._format_display_value(value))
        self.helper_label.setText(self._helper_range_text())

    def _on_slider_changed(self, value: int) -> None:
        """Propagate slider changes to the text controls and outward signal."""
        self._update_texts(value)
        if not self._block_emit:
            self.valueChanged.emit(int(value))

    def _emit_interaction_finished(self) -> None:
        """Emit the completion signal for higher-cost operations."""
        if not self._block_emit:
            self.interactionFinished.emit(int(self.slider.value()))

    def _on_slider_released(self) -> None:
        """Emit the completion signal when the slider handle is released."""
        self._emit_interaction_finished()

    def _on_edit_finished(self) -> None:
        """Commit a manually typed value when editing completes."""
        try:
            value = self._parse_text(self.value_edit.text())
        except (TypeError, ValueError):
            self._update_texts(self.slider.value())
            return
        self.set_value(value)
        self._emit_interaction_finished()

    def _decrease(self) -> None:
        """Step the slider toward the configured minimum."""
        self.set_value(self.slider.value() - self._step)
        self._emit_interaction_finished()

    def _increase(self) -> None:
        """Step the slider toward the configured maximum."""
        self.set_value(self.slider.value() + self._step)
        self._emit_interaction_finished()

    def set_value(self, value: int) -> None:
        """Set the control value while preserving the configured bounds."""
        bounded_value = self._clamp_slider_value(value)
        self.slider.setValue(bounded_value)
        self._update_texts(bounded_value)

    def value(self) -> int:
        """Return the current integer value stored by the slider."""
        return int(self.slider.value())

    def blockSignals(self, block: bool) -> bool:  # type: ignore[override]
        """Mirror Qt signal blocking while suppressing custom signal emission."""
        self._block_emit = bool(block)
        return super().blockSignals(block)

    def set_helper_text(self, text: str) -> None:
        """Override the helper label with caller-provided descriptive text."""
        self.helper_label.setText(text)
