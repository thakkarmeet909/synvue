"""Event History page — shows audit trail of alarm, closure, tracking, and gesture events."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from src.event_logger import EventLogger

log = logging.getLogger(__name__)

BG_SURFACE = "#FFFFFF"
BORDER     = "#E2E2D9"
SEC_TEXT   = "#6C726B"
DARK_TEXT  = "#252923"
PRIMARY    = "#245B45"
ACCENT     = "#2E7D57"


class HistoryPage(QWidget):
    def __init__(self, event_logger: Optional[EventLogger] = None, parent=None):
        super().__init__(parent)
        self._logger = event_logger
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        top_row = QHBoxLayout()
        title = QLabel("Event History")
        title.setStyleSheet(f"color:{DARK_TEXT}; font-size:18px; font-weight:700;")
        top_row.addWidget(title)
        top_row.addStretch()

        self._btn_refresh = QPushButton("⟳  Refresh")
        self._btn_refresh.setStyleSheet(
            f"background:{PRIMARY}; color:#FFF; border:none; border-radius:5px; padding:6px 14px; font-weight:600;"
        )
        self._btn_refresh.clicked.connect(self.refresh)
        top_row.addWidget(self._btn_refresh)

        self._btn_export = QPushButton("⭳  Export CSV")
        self._btn_export.setStyleSheet(
            f"background:{ACCENT}; color:#FFF; border:none; border-radius:5px; padding:6px 14px; font-weight:600;"
        )
        self._btn_export.clicked.connect(self._on_export)
        top_row.addWidget(self._btn_export)

        root.addLayout(top_row)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Time", "Category", "Message"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._table.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:6px; gridline-color:#EFEFEA;"
        )
        root.addWidget(self._table, stretch=1)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    @Slot()
    def refresh(self) -> None:
        self._table.setRowCount(0)
        if not self._logger:
            return

        events = self._logger.recent(100)
        self._table.setRowCount(len(events))

        color_map = {
            "alarm": QColor("#FCE8E6"),
            "closure": QColor("#FEF0E6"),
            "gesture": QColor("#EAF5EE"),
            "tracking": QColor("#F3F4F3"),
            "system": QColor("#FFFFFF"),
        }

        for row_idx, evt in enumerate(reversed(events)):
            t_str = time.strftime("%H:%M:%S", time.localtime(time.time() - (time.monotonic() - evt.timestamp)))
            bg = color_map.get(evt.category, QColor("#FFFFFF"))

            item_time = QTableWidgetItem(t_str)
            item_cat = QTableWidgetItem(evt.category.upper())
            item_msg = QTableWidgetItem(evt.message)

            for item in (item_time, item_cat, item_msg):
                item.setBackground(bg)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)

            self._table.setItem(row_idx, 0, item_time)
            self._table.setItem(row_idx, 1, item_cat)
            self._table.setItem(row_idx, 2, item_msg)

    @Slot()
    def _on_export(self) -> None:
        if not self._logger:
            QMessageBox.information(self, "Export", "No event logger attached.")
            return
        out_path = Path(__file__).resolve().parent.parent / "reports" / "events.csv"
        try:
            self._logger.export_csv(out_path)
            QMessageBox.information(self, "Export Successful", f"Saved events to {out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))

