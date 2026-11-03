"""Combined Mode page — running Eye Alert and Gesture Control concurrently.

Both branches operate independently:
- Face / eye tracking triggers drowsiness alarm.
- Hand tracking triggers safe gesture action events.
"""
from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from src.camera import CameraService
from ui.camera_view import CameraView

log = logging.getLogger(__name__)

BG_SURFACE = "#FFFFFF"
BORDER     = "#E2E2D9"
SEC_TEXT   = "#6C726B"
DARK_TEXT  = "#252923"
PRIMARY    = "#245B45"
WARNING    = "#C66A36"
DANGER     = "#B0413E"
SOFT_GREEN = "#E8EFE8"
ACCENT     = "#2E7D57"


class _StatusCard(QFrame):
    def __init__(self, title: str, value: str = "—", parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px;"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        self._title = QLabel(title)
        self._title.setStyleSheet(
            f"color:{SEC_TEXT}; font-size:11px; font-weight:600; text-transform:uppercase;"
        )
        self._value = QLabel(value)
        self._value.setStyleSheet(f"color:{DARK_TEXT}; font-size:16px; font-weight:700;")
        layout.addWidget(self._title)
        layout.addWidget(self._value)

    def set_value(self, v: str, color: str = DARK_TEXT) -> None:
        self._value.setText(v)
        self._value.setStyleSheet(f"color:{color}; font-size:16px; font-weight:700;")


class CombinedPage(QWidget):
    def __init__(self, camera: CameraService, parent=None):
        super().__init__(parent)
        self._camera = camera
        self._active = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Title Row
        top_row = QHBoxLayout()
        title = QLabel("Combined Mode")
        title.setStyleSheet(f"color:{DARK_TEXT}; font-size:18px; font-weight:700;")
        top_row.addWidget(title)
        top_row.addStretch()

        self._btn_toggle = QPushButton("▶  Start Combined Monitoring")
        self._btn_toggle.setStyleSheet(
            f"background:{PRIMARY}; color:#FFF; border:none; border-radius:5px; padding:7px 18px; font-weight:600;"
        )
        self._btn_toggle.clicked.connect(self._on_toggle)
        top_row.addWidget(self._btn_toggle)
        root.addLayout(top_row)

        # Status Banner
        self._banner = QLabel("All systems nominal — branches running independently")
        self._banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._banner.setStyleSheet(
            f"background:{SOFT_GREEN}; color:{PRIMARY}; border:1px solid #C4D9CD; border-radius:6px; padding:8px; font-weight:600;"
        )
        root.addWidget(self._banner)

        # Status Cards: Left (Eye) & Right (Gesture)
        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)

        self._card_ear = _StatusCard("EAR Value", "—")
        self._card_eye_state = _StatusCard("Eye State", "—")
        self._card_closure_count = _StatusCard("Closures", "0")
        self._card_gesture = _StatusCard("Current Gesture", "—")
        self._card_confidence = _StatusCard("Confidence", "—")
        self._card_action = _StatusCard("Last Action", "—")

        for c in (
            self._card_ear,
            self._card_eye_state,
            self._card_closure_count,
            self._card_gesture,
            self._card_confidence,
            self._card_action,
        ):
            cards_row.addWidget(c)
        root.addLayout(cards_row)

        # Camera View & Info
        body_h = QHBoxLayout()
        body_h.setSpacing(16)

        self._cam_view = CameraView()
        self._cam_view.setMinimumSize(480, 320)
        self._cam_view.setMaximumSize(560, 380)
        body_h.addWidget(self._cam_view, stretch=3)

        info_box = QFrame()
        info_box.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px;"
        )
        info_l = QVBoxLayout(info_box)
        info_l.setContentsMargins(14, 14, 14, 14)
        info_l.setSpacing(10)

        info_title = QLabel("System Architecture")
        info_title.setStyleSheet(f"color:{DARK_TEXT}; font-size:13px; font-weight:700;")
        info_l.addWidget(info_title)

        info_desc = QLabel(
            "• Eye Alert & Gesture Control execute on independent inference branches.\n\n"
            "• Tracking failure in one branch never blocks or degrades the other.\n\n"
            "• Face detection maintains monotonic closure tracking.\n\n"
            "• Hand detection normalizes wrist relative coordinates and enforces safety cooldowns."
        )
        info_desc.setWordWrap(True)
        info_desc.setStyleSheet(f"color:{SEC_TEXT}; font-size:12px; line-height:1.4;")
        info_l.addWidget(info_desc)
        info_l.addStretch()

        body_h.addWidget(info_box, stretch=2)
        root.addLayout(body_h, stretch=1)

    @Slot()
    def _on_toggle(self) -> None:
        self._active = not self._active
        if self._active:
            self._btn_toggle.setText("⏸  Pause Combined Monitoring")
            self._btn_toggle.setStyleSheet(
                f"background:{WARNING}; color:#FFF; border:none; border-radius:5px; padding:7px 18px; font-weight:600;"
            )
            self._banner.setText("● Active — Monitoring Eyes & Gestures")
            self._banner.setStyleSheet(
                f"background:{SOFT_GREEN}; color:{ACCENT}; border:1px solid #C4D9CD; border-radius:6px; padding:8px; font-weight:600;"
            )
        else:
            self._btn_toggle.setText("▶  Start Combined Monitoring")
            self._btn_toggle.setStyleSheet(
                f"background:{PRIMARY}; color:#FFF; border:none; border-radius:5px; padding:7px 18px; font-weight:600;"
            )
            self._banner.setText("Paused — Monitoring Standby")
            self._banner.setStyleSheet(
                f"background:#F2F2EC; color:{SEC_TEXT}; border:1px solid {BORDER}; border-radius:6px; padding:8px; font-weight:600;"
            )

    def update_metrics(self, eye_data: dict, gesture_data: dict) -> None:
        """Update metrics from both branches."""
        ear = eye_data.get("ear", 0.0)
        state = eye_data.get("state", "—")
        closures = eye_data.get("closure_count", 0)
        alarm_active = eye_data.get("alarm_active", False)

        gesture = gesture_data.get("label", "—")
        conf = gesture_data.get("confidence", 0.0)
        action = gesture_data.get("action", "—")

        self._card_ear.set_value(f"{ear:.3f}" if ear > 0 else "—")
        state_color = DANGER if state == "closed" else (WARNING if state == "uncertain" else ACCENT)
        self._card_eye_state.set_value(state.upper(), state_color)
        self._card_closure_count.set_value(str(closures))

        self._card_gesture.set_value(gesture if gesture != "unknown_or_no_action" else "—")
        self._card_confidence.set_value(f"{conf:.0%}" if conf > 0 else "—")
        self._card_action.set_value(action if action else "—")

        if alarm_active:
            self._banner.setText("⚠️ DROWSINESS ALERT ACTIVE — WAKE UP!")
            self._banner.setStyleSheet(
                f"background:#FDE8E8; color:{DANGER}; border:1px solid #F8B4B4; border-radius:6px; padding:8px; font-weight:700;"
            )

