"""Labeled read-only value field for compact status summaries."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from ui.theme import set_ui_role


class LabeledValueField(QWidget):
    """Display a bold field name above a visually distinct read-only value."""

    def __init__(self, name: str = '', value: str = '', parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self.name_label = QLabel(str(name), self)
        self.name_label.setWordWrap(True)
        set_ui_role(self.name_label, 'fieldName')
        layout.addWidget(self.name_label)

        self.value_label = QLabel(str(value), self)
        self.value_label.setWordWrap(True)
        self.value_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        set_ui_role(self.value_label, 'fieldValue')
        layout.addWidget(self.value_label)

    def set_name(self, name: str) -> None:
        self.name_label.setText(str(name))

    def set_value(self, value: str) -> None:
        self.value_label.setText(str(value))

    def value(self) -> str:
        return self.value_label.text()

    def set_value_tooltip(self, text: str) -> None:
        tooltip = str(text)
        self.value_label.setToolTip(tooltip)
        self.setToolTip(tooltip)
