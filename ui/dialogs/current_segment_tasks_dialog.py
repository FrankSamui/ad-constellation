from __future__ import annotations

from typing import Callable

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from core.i18n import DEFAULT_LANGUAGE, normalize_language, tr
from ui.theme import set_ui_role


class CurrentSegmentTasksDialog(QDialog):
    """Display the currently running CAT12 segmentation tasks."""

    def __init__(
        self,
        parent,
        *,
        task_provider: Callable[[], list[dict]],
        terminate_callback: Callable[[str], None],
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        super().__init__(parent)
        self.language = normalize_language(language)
        self._task_provider = task_provider
        self._terminate_callback = terminate_callback
        self.setWindowTitle(self._t('current_segment_tasks_title'))
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(760, 320)

        layout = QVBoxLayout(self)
        self.info_label = QLabel(self._t('running_cat12_tasks'))
        layout.addWidget(self.info_label)

        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels([self._t('subject'), self._t('pid'), self._t('status'), self._t('t1_path')])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)

        button_layout = QHBoxLayout()
        button_layout.addStretch(1)
        self.refresh_button = QPushButton(self._t('refresh'), self)
        set_ui_role(self.refresh_button, 'primary')
        self.terminate_button = QPushButton(self._t('end_task'), self)
        self.close_button = QPushButton(self._t('close'), self)
        button_layout.addWidget(self.refresh_button)
        button_layout.addWidget(self.terminate_button)
        button_layout.addWidget(self.close_button)
        layout.addLayout(button_layout)

        self.refresh_button.clicked.connect(self.refresh_tasks)
        self.terminate_button.clicked.connect(self._terminate_selected_task)
        self.close_button.clicked.connect(self.close)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(1000)
        self._refresh_timer.timeout.connect(self.refresh_tasks)
        self._refresh_timer.start()

        self.refresh_tasks()

    def _t(self, key: str, **kwargs) -> str:
        return tr(key, self.language, **kwargs)


    def set_language(self, language: str) -> None:
        self.language = normalize_language(language)
        self.setWindowTitle(self._t('current_segment_tasks_title'))
        self.info_label.setText(self._t('running_cat12_tasks'))
        self.table.setHorizontalHeaderLabels([self._t('subject'), self._t('pid'), self._t('status'), self._t('t1_path')])
        self.refresh_button.setText(self._t('refresh'))
        self.terminate_button.setText(self._t('end_task'))
        self.close_button.setText(self._t('close'))
        self.refresh_tasks()

    def _status_text(self, status: str) -> str:
        value = str(status or '').strip()
        normalized = value.lower()
        if normalized == 'preparing':
            return self._t('task_status_preparing')
        if normalized == 'running':
            return self._t('task_status_running')
        if normalized == 'stopping':
            return self._t('task_status_stopping')
        return value

    def closeEvent(self, event) -> None:
        self._refresh_timer.stop()
        super().closeEvent(event)

    def refresh_tasks(self) -> None:
        tasks = list(self._task_provider() or [])
        self.table.setRowCount(len(tasks))
        for row, task in enumerate(tasks):
            task_id = str(task.get('task_id') or '')
            subject = str(task.get('subject') or '')
            pid_value = task.get('pid')
            status = self._status_text(str(task.get('status') or ''))
            native_path = str(task.get('native_path') or '')
            row_values = [subject, '' if pid_value is None else str(pid_value), status, native_path]
            for column, value in enumerate(row_values):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, task_id)
                self.table.setItem(row, column, item)
        if tasks:
            self.info_label.setText(self._t('running_cat12_tasks_count', count=len(tasks)))
            self.terminate_button.setEnabled(True)
        else:
            self.info_label.setText(self._t('no_cat12_tasks'))
            self.terminate_button.setEnabled(False)
        self.table.resizeColumnsToContents()

    def _selected_task_id(self) -> str | None:
        selected_items = self.table.selectedItems()
        if not selected_items:
            return None
        task_id = selected_items[0].data(Qt.UserRole)
        if not task_id:
            return None
        return str(task_id)

    def _terminate_selected_task(self) -> None:
        task_id = self._selected_task_id()
        if not task_id:
            return
        self._terminate_callback(task_id)
        self.refresh_tasks()
