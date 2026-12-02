"""Stable combo-box popup behavior for styled desktop interfaces."""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QTimer, Qt
from PyQt5.QtGui import QFontMetrics
from PyQt5.QtWidgets import QAbstractItemView, QApplication, QComboBox, QListView, QStyle


class ReliableComboBox(QComboBox):
    """QComboBox with an explicit item view and deterministic popup sizing."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        item_view = QListView(self)
        item_view.setUniformItemSizes(True)
        item_view.setVerticalScrollMode(QAbstractItemView.ScrollPerItem)
        item_view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        item_view.setTextElideMode(Qt.ElideRight)
        item_view.viewport().setAttribute(Qt.WA_StyledBackground, True)
        item_view.viewport().setAutoFillBackground(True)
        self.setView(item_view)
        self.setMaxVisibleItems(14)
        self.setMinimumContentsLength(10)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

    def showPopup(self) -> None:
        """Prepare the popup before Qt creates the transient popup window."""
        if self.count() <= 0:
            return
        self._prepare_popup_geometry()
        self.view().viewport().setUpdatesEnabled(True)
        super().showPopup()
        QTimer.singleShot(0, self._stabilize_popup)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in {QEvent.FontChange, QEvent.StyleChange, QEvent.PaletteChange}:
            self._prepare_popup_geometry()

    def _prepare_popup_geometry(self) -> None:
        item_view = self.view()
        if item_view is None:
            return

        font_metrics = QFontMetrics(item_view.font())
        width = max(self.width(), self.minimumSizeHint().width())
        for index in range(self.count()):
            text_width = font_metrics.horizontalAdvance(self.itemText(index))
            icon = self.itemIcon(index)
            icon_width = self.iconSize().width() + 8 if not icon.isNull() else 0
            width = max(width, text_width + icon_width + 42)

        style = self.style()
        scrollbar_width = style.pixelMetric(QStyle.PM_ScrollBarExtent, None, self) if style is not None else 16
        width += max(0, scrollbar_width)

        screen = self.screen()
        if screen is None:
            app = QApplication.instance()
            screen = app.primaryScreen() if app is not None else None
        if screen is not None:
            width = min(width, max(self.width(), screen.availableGeometry().width() - 32))

        item_view.setMinimumWidth(max(self.width(), width))
        item_view.setCurrentIndex(self.model().index(max(0, self.currentIndex()), self.modelColumn(), self.rootModelIndex()))
        item_view.doItemsLayout()
        item_view.viewport().update()

    def _stabilize_popup(self) -> None:
        item_view = self.view()
        if item_view is None or not item_view.isVisible():
            return
        current_index = item_view.currentIndex()
        if current_index.isValid():
            item_view.scrollTo(current_index, QAbstractItemView.PositionAtCenter)
        item_view.doItemsLayout()
        item_view.viewport().update()
        item_view.repaint()
