"""Live camera preview widget.

Converts the RGB numpy frame from CameraService into a QPixmap and
displays it scaled to fit the widget.  Draws FPS and latency overlays.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QFont
from PySide6.QtWidgets import QLabel, QSizePolicy


class CameraView(QLabel):
    """Widget that displays a live RGB frame from CameraService."""

    _NO_SIGNAL_COLOR = QColor(30, 30, 30)
    _OVERLAY_COLOR   = QColor(240, 244, 240, 220)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 240)
        self.setStyleSheet("background-color: #1A1A1A; border-radius: 6px;")
        self._fps_text = ""
        self._latency_text = ""
        self._last_frame_t: Optional[float] = None
        self._show_no_signal()

    def update_frame(
        self,
        rgb: np.ndarray,
        fps: Optional[float] = None,
        latency_ms: Optional[float] = None,
    ) -> None:
        """Display an RGB numpy frame."""
        rgb = np.ascontiguousarray(rgb)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)
        self._fps_text = f"{fps:.1f} fps" if fps is not None else ""
        self._latency_text = f"{latency_ms:.1f} ms" if latency_ms is not None else ""
        self.update()

    def show_no_signal(self, message: str = "No camera signal") -> None:
        self._show_no_signal(message)

    def _show_no_signal(self, message: str = "No camera signal") -> None:
        # Create a plain dark pixmap with text
        w, h = max(self.width(), 640), max(self.height(), 360)
        pm = QPixmap(w, h)
        pm.fill(self._NO_SIGNAL_COLOR)
        painter = QPainter(pm)
        painter.setPen(QColor(120, 120, 120))
        painter.setFont(QFont("Segoe UI", 14))
        painter.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, message)
        painter.end()
        self.setPixmap(pm)
