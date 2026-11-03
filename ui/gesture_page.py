"""Gesture Control page — displays live gesture detection status and actions."""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Optional

from PySide6.QtCore import QTimer, Qt, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QSizePolicy, QListWidget,
)

from src.gesture_model import GestureClassifier, UNKNOWN
from src.action_engine import ActionEngine, Action
from src.config import settings
from ui.camera_view import CameraView
from src.camera import CameraService

log = logging.getLogger(__name__)

# Palette
BG_SURFACE = "#FFFFFF"
BORDER     = "#E2E2D9"
SEC_TEXT   = "#6C726B"
DARK_TEXT  = "#252923"
PRIMARY    = "#245B45"
WARNING    = "#C66A36"
SOFT_GREEN = "#E8EFE8"
ACCENT     = "#2E7D57"


class _StatusCard(QFrame):
    def __init__(self, title: str, value: str = "—", large: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px;"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        self._title_lbl = QLabel(title)
        self._title_lbl.setStyleSheet(
            f"color:{SEC_TEXT}; font-size:11px; font-weight:600; text-transform:uppercase;"
        )
        value_size = "22px" if large else "16px"
        self._value_lbl = QLabel(value)
        self._value_lbl.setStyleSheet(
            f"color:{DARK_TEXT}; font-size:{value_size}; font-weight:700;"
        )
        layout.addWidget(self._title_lbl)
        layout.addWidget(self._value_lbl)

    def set_value(self, v: str, color: str = DARK_TEXT) -> None:
        self._value_lbl.setText(v)
        self._value_lbl.setStyleSheet(
            f"color:{color}; font-size:{self._value_lbl.font().pointSize()}px; font-weight:700;"
        )
        # Re-apply size from current style (preserve large flag via object name check)
        current_style = self._value_lbl.styleSheet()
        if "22px" not in current_style and "16px" not in current_style:
            return
        size = "22px" if "22px" in current_style else "16px"
        self._value_lbl.setStyleSheet(f"color:{color}; font-size:{size}; font-weight:700;")

    def set_value_sized(self, v: str, color: str = DARK_TEXT, size: str = "16px") -> None:
        self._value_lbl.setText(v)
        self._value_lbl.setStyleSheet(f"color:{color}; font-size:{size}; font-weight:700;")


class GesturePage(QWidget):
    def __init__(
        self,
        camera: CameraService,
        gesture_clf: Optional[GestureClassifier] = None,
        action_engine: Optional[ActionEngine] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._camera = camera
        self._clf = gesture_clf
        self._engine = action_engine
        self._gesture_enabled = True
        self._events: deque[str] = deque(maxlen=5)

        self._build_ui()

        self._model_timer = QTimer(self)
        self._model_timer.timeout.connect(self._check_model)
        self._model_timer.start(500)

    # ------------------------------------------------------------------ UI build

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        # --- Title row
        title_row = QHBoxLayout()
        title = QLabel("Gesture Control")
        title.setStyleSheet(f"color:{DARK_TEXT}; font-size:18px; font-weight:700;")
        self._model_status = QLabel("Model: Checking…")
        self._model_status.setStyleSheet(f"color:{SEC_TEXT}; font-size:12px;")
        title_row.addWidget(title)
        title_row.addStretch()
        title_row.addWidget(self._model_status)
        root.addLayout(title_row)

        # --- Status cards row
        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)

        self._card_gesture    = _StatusCard("Current Gesture", "—", large=True)
        self._card_confidence = _StatusCard("Confidence", "—")
        self._card_action     = _StatusCard("Action", "—")
        self._card_last_event = _StatusCard("Last Event", "—")

        for c in (self._card_gesture, self._card_confidence,
                  self._card_action, self._card_last_event):
            cards_row.addWidget(c)
        root.addLayout(cards_row)

        # --- Body: camera + right panel
        body = QHBoxLayout()
        body.setSpacing(16)

        self._cam_view = CameraView()
        self._cam_view.setMinimumSize(480, 320)
        self._cam_view.setMaximumSize(560, 380)
        body.addWidget(self._cam_view, stretch=3)

        # Right panel: controls + event list
        right_v = QVBoxLayout()
        right_v.setSpacing(12)

        # Controls
        controls_lbl = QLabel("Controls")
        controls_lbl.setStyleSheet(
            f"color:{SEC_TEXT}; font-size:11px; font-weight:600; text-transform:uppercase;"
        )
        right_v.addWidget(controls_lbl)

        self._btn_toggle = QPushButton("⏸  Disable Gesture Mode")
        self._btn_toggle.setProperty("class", "action_btn")
        self._btn_toggle.setStyleSheet(
            f"background:{PRIMARY};color:#FFF;border:none;border-radius:5px;"
            f"padding:7px 18px;font-weight:600;"
        )
        self._btn_toggle.clicked.connect(self._on_toggle_gesture)
        right_v.addWidget(self._btn_toggle)

        self._btn_stop = QPushButton("🛑  Emergency Stop")
        self._btn_stop.setProperty("class", "warning_btn")
        self._btn_stop.setStyleSheet(
            f"background:{WARNING};color:#FFF;border:none;border-radius:5px;"
            f"padding:7px 18px;font-weight:600;"
        )
        self._btn_stop.clicked.connect(self._on_emergency_stop)
        right_v.addWidget(self._btn_stop)

        self._btn_resume = QPushButton("▶  Resume")
        self._btn_resume.setProperty("class", "action_btn")
        self._btn_resume.setStyleSheet(
            f"background:{ACCENT};color:#FFF;border:none;border-radius:5px;"
            f"padding:7px 18px;font-weight:600;"
        )
        self._btn_resume.clicked.connect(self._on_resume)
        right_v.addWidget(self._btn_resume)

        # Gesture mode state label
        self._mode_lbl = QLabel("Mode: Enabled")
        self._mode_lbl.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")
        right_v.addWidget(self._mode_lbl)

        right_v.addSpacing(8)

        # Event list
        events_lbl = QLabel("Recent Events")
        events_lbl.setStyleSheet(
            f"color:{SEC_TEXT}; font-size:11px; font-weight:600; text-transform:uppercase;"
        )
        right_v.addWidget(events_lbl)

        self._event_list = QListWidget()
        self._event_list.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:6px;"
            f"color:{DARK_TEXT}; font-size:12px; padding:4px;"
        )
        self._event_list.setMaximumHeight(140)
        right_v.addWidget(self._event_list)

        right_v.addStretch()
        body.addLayout(right_v, stretch=1)
        root.addLayout(body, stretch=1)

    # ------------------------------------------------------------------ Slots

    @Slot()
    def _on_toggle_gesture(self) -> None:
        self._gesture_enabled = not self._gesture_enabled
        if self._engine:
            self._engine.set_enabled(self._gesture_enabled)
        if self._gesture_enabled:
            self._btn_toggle.setText("⏸  Disable Gesture Mode")
            self._btn_toggle.setStyleSheet(
                f"background:{PRIMARY};color:#FFF;border:none;border-radius:5px;"
                f"padding:7px 18px;font-weight:600;"
            )
            self._mode_lbl.setText("Mode: Enabled")
            self._mode_lbl.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")
        else:
            self._btn_toggle.setText("▶  Enable Gesture Mode")
            self._btn_toggle.setStyleSheet(
                f"background:{BORDER};color:{SEC_TEXT};border:none;border-radius:5px;"
                f"padding:7px 18px;font-weight:600;"
            )
            self._mode_lbl.setText("Mode: Disabled")
            self._mode_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:12px; font-weight:600;")

    @Slot()
    def _on_emergency_stop(self) -> None:
        if self._engine:
            self._engine.emergency_stop()
        self._mode_lbl.setText("Mode: EMERGENCY STOP")
        self._mode_lbl.setStyleSheet(f"color:{WARNING}; font-size:12px; font-weight:700;")
        self.add_event("⛔ Emergency stop activated")

    @Slot()
    def _on_resume(self) -> None:
        if self._engine:
            self._engine.resume()
        self._mode_lbl.setText("Mode: Enabled")
        self._mode_lbl.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")
        self._gesture_enabled = True
        self.add_event("▶ Resumed from emergency stop")

    @Slot()
    def _check_model(self) -> None:
        if self._clf is None or not self._clf.is_loaded:
            self._model_status.setText("Model: Not loaded")
            self._model_status.setStyleSheet(f"color:#B0413E; font-size:12px; font-weight:600;")
        else:
            self._model_status.setText("Model: Ready")
            self._model_status.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")

    # ------------------------------------------------------------------ Public API

    def update_gesture(
        self, label: str, confidence: float, action: str, accepted: bool
    ) -> None:
        """Update status cards with latest gesture result."""
        display_label = label if label != UNKNOWN else "—"
        conf_color = ACCENT if confidence >= 0.75 else (WARNING if confidence >= 0.55 else SEC_TEXT)

        self._card_gesture.set_value_sized(display_label, DARK_TEXT, "22px")
        self._card_confidence.set_value_sized(f"{confidence:.0%}", conf_color, "16px")
        self._card_action.set_value_sized(action if action else "—", ACCENT if accepted else SEC_TEXT, "16px")
        ts = time.strftime("%H:%M:%S")
        if accepted and action and action != "none":
            self._card_last_event.set_value_sized(f"{ts} {action}", DARK_TEXT, "13px")

    def add_event(self, evt_str: str) -> None:
        """Prepend an event string to the recent-events list (max 5)."""
        self._events.appendleft(evt_str)
        self._event_list.clear()
        for e in self._events:
            self._event_list.addItem(e)
