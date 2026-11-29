"""Overview / home page — live camera feed with basic status."""
from __future__ import annotations

import time
import logging
from collections import deque
from typing import Optional

import numpy as np
from PySide6.QtCore import QTimer, Qt, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QSizePolicy,
)

from src.camera import CameraService, CameraStatus, CameraFrame
from ui.camera_view import CameraView

log = logging.getLogger(__name__)

BG_SURFACE = "#FFFFFF"
BORDER     = "#E2E2D9"
SEC_TEXT   = "#6C726B"
DARK_TEXT  = "#252923"
PRIMARY    = "#245B45"
WARNING    = "#C66A36"
SOFT_GREEN = "#E8EFE8"


class StatusCard(QFrame):
    def __init__(self, title: str, value: str = "—", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px;"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        self._title = QLabel(title)
        self._title.setStyleSheet(f"color:{SEC_TEXT}; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;")
        self._value = QLabel(value)
        self._value.setStyleSheet(f"color:{DARK_TEXT}; font-size:16px; font-weight:700;")
        layout.addWidget(self._title)
        layout.addWidget(self._value)

    def set_value(self, v: str, color: str = DARK_TEXT) -> None:
        self._value.setText(v)
        self._value.setStyleSheet(f"color:{color}; font-size:16px; font-weight:700;")


class OverviewPage(QWidget):
    def __init__(self, camera: CameraService, alarm_manager=None, parent=None):
        super().__init__(parent)
        self._camera = camera
        self._alarm = alarm_manager
        self._running = False
        self._fps_buf: deque = deque(maxlen=30)
        self._last_t: Optional[float] = None

        self._build_ui()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # ~30 Hz UI refresh

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        # --- Header row ----------------------------------------------------
        title = QLabel("Overview")
        title.setStyleSheet(f"color:{DARK_TEXT}; font-size:18px; font-weight:700;")

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self._btn_start = QPushButton("▶  Start")
        self._btn_start.setProperty("class", "action_btn")
        self._btn_start.setStyleSheet(
            f"background:{PRIMARY};color:#FFF;border:none;border-radius:5px;padding:7px 18px;font-weight:600;"
        )
        self._btn_start.clicked.connect(self._on_start)

        self._btn_pause = QPushButton("⏸  Pause")
        self._btn_pause.setEnabled(False)
        self._btn_pause.setStyleSheet(
            f"background:{BORDER};color:{SEC_TEXT};border:none;border-radius:5px;padding:7px 18px;"
        )
        self._btn_pause.clicked.connect(self._on_pause)

        self._btn_stop = QPushButton("■  Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.setStyleSheet(
            f"background:{WARNING};color:#FFF;border:none;border-radius:5px;padding:7px 18px;font-weight:600;"
        )
        self._btn_stop.clicked.connect(self._on_stop)

        btn_row.addWidget(self._btn_start)
        btn_row.addWidget(self._btn_pause)
        btn_row.addWidget(self._btn_stop)
        btn_row.addStretch()

        header_v = QVBoxLayout()
        header_v.setSpacing(10)
        header_v.addWidget(title)
        header_v.addLayout(btn_row)
        root.addLayout(header_v)

        # --- Body: camera + status cards -----------------------------------
        body = QHBoxLayout()
        body.setSpacing(16)

        self._cam_view = CameraView()
        self._cam_view.setMinimumWidth(560)
        body.addWidget(self._cam_view, stretch=3)

        # Status cards column
        cards_v = QVBoxLayout()
        cards_v.setSpacing(10)
        self._card_fps     = StatusCard("Frame Rate")
        self._card_latency = StatusCard("Latency")
        self._card_cam     = StatusCard("Camera")
        self._card_mode    = StatusCard("Mode", "Overview")
        for c in (self._card_fps, self._card_latency, self._card_cam, self._card_mode):
            cards_v.addWidget(c)
        cards_v.addStretch()
        body.addLayout(cards_v, stretch=1)

        root.addLayout(body, stretch=1)

    # ------------------------------------------------------------------ #
    #  Controls                                                            #
    # ------------------------------------------------------------------ #

    @Slot()
    def _on_start(self) -> None:
        if not self._running:
            ok = self._camera.start()
            if ok:
                self._running = True
                self._btn_start.setEnabled(False)
                self._btn_pause.setEnabled(True)
                self._btn_stop.setEnabled(True)
            else:
                self._cam_view.show_no_signal(
                    f"Camera failed to open\n{self._camera.last_error}"
                )

    @Slot()
    def _on_pause(self) -> None:
        if self._camera.status == CameraStatus.RUNNING:
            self._camera.pause()
            self._btn_pause.setText("▶  Resume")
        else:
            self._camera.resume()
            self._btn_pause.setText("⏸  Pause")

    @Slot()
    def _on_stop(self) -> None:
        self._camera.stop()
        self._running = False
        self._btn_start.setEnabled(True)
        self._btn_pause.setEnabled(False)
        self._btn_stop.setEnabled(False)
        self._btn_pause.setText("⏸  Pause")
        self._cam_view.show_no_signal("Camera stopped")

    # ------------------------------------------------------------------ #
    #  Tick                                                                #
    # ------------------------------------------------------------------ #

    @Slot()
    def _tick(self) -> None:
        if self.parent() is not None and not self.isVisible():
            return
        status = self._camera.status
        self._card_cam.set_value(status.name)

        frame: Optional[CameraFrame] = self._camera.read_frame()
        if frame is None:
            return

        now = time.monotonic()
        if self._last_t is not None:
            self._fps_buf.append(1.0 / max(now - self._last_t, 0.001))
        self._last_t = now

        fps = sum(self._fps_buf) / max(len(self._fps_buf), 1)
        latency_ms = (now - frame.timestamp) * 1000.0

        self._card_fps.set_value(f"{fps:.1f} fps")
        self._card_latency.set_value(f"{latency_ms:.1f} ms")
        self._cam_view.update_frame(frame.display, fps=fps, latency_ms=latency_ms)
