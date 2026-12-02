"""Collapsible content section for compact control panels."""

from __future__ import annotations

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QPushButton, QVBoxLayout, QWidget

from ui.theme import set_ui_role


class CollapsibleSection(QWidget):
    """A titled section whose content can be expanded only when needed."""

    expandedChanged = pyqtSignal(bool)

    def __init__(self, title: str = '', parent: QWidget | None = None, *, expanded: bool = False) -> None:
        super().__init__(parent)
        self._title = str(title)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(6)

        self.toggle_button = QPushButton(self)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(bool(expanded))
        set_ui_role(self.toggle_button, 'collapsibleHeader')
        root_layout.addWidget(self.toggle_button)

        self.content_widget = QWidget(self)
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(8, 2, 4, 4)
        self.content_layout.setSpacing(8)
        root_layout.addWidget(self.content_widget)

        self.toggle_button.toggled.connect(self._apply_expanded_state)
        self._apply_expanded_state(bool(expanded), emit_signal=False)

    def title(self) -> str:
        return self._title

    def set_title(self, title: str) -> None:
        self._title = str(title)
        self._refresh_button_text()

    def is_expanded(self) -> bool:
        return bool(self.toggle_button.isChecked())

    def set_expanded(self, expanded: bool) -> None:
        self.toggle_button.setChecked(bool(expanded))

    def _apply_expanded_state(self, expanded: bool, *, emit_signal: bool = True) -> None:
        is_expanded = bool(expanded)
        self.content_widget.setVisible(is_expanded)
        self._refresh_button_text()
        if emit_signal:
            self.expandedChanged.emit(is_expanded)

    def _refresh_button_text(self) -> None:
        marker = '▾' if self.is_expanded() else '▸'
        self.toggle_button.setText(f'{marker}  {self._title}')
