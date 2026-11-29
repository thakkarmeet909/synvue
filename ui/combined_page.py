"""Combined Mode page — running Eye Alert and Gesture Control concurrently.

Both branches operate independently on the same raw frame:
- Face / eye tracking triggers prolonged-closure drowsiness alarm.
- Hand tracking runs pretrained/custom gesture recognition and safe actions.
Failure or tracking loss in one branch never blocks or resets the other.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from src.action_engine import ActionEngine, Action
from src.camera import CameraFrame, CameraService, CameraStatus
from src.closure_tracker import ClosureState, ClosureTracker
from src.config import settings
from src.eye_state import EyeState, EyeStateEstimator
from src.face_landmarks import FaceLandmarkDetector, FaceResult, draw_face_landmarks
from src.gesture_model import GestureEngine, GestureResult, UNKNOWN
from src.hand_landmarks import HandResult, draw_hand_landmarks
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
    def __init__(
        self,
        camera: CameraService,
        alarm_manager=None,
        gesture_engine: Optional[GestureEngine] = None,
        action_engine: Optional[ActionEngine] = None,
        event_logger=None,
        parent=None,
    ):
        super().__init__(parent)
        self._camera = camera
        self._alarm_mgr = alarm_manager
        self._gesture_engine = gesture_engine
        self._action_engine = action_engine
        self._logger = event_logger
        self._active = False

        # Independent eye pipeline state
        self._face_detector: Optional[FaceLandmarkDetector] = None
        self._eye_estimator = EyeStateEstimator(
            ear_threshold=float(settings.eye_alert.get("ear_threshold", 0.22)),
            uncertain_low=float(settings.eye_alert.get("ear_uncertain_low", 0.18)),
            uncertain_high=float(settings.eye_alert.get("ear_uncertain_high", 0.25)),
        )
        self._tracker = ClosureTracker(
            threshold_sec=float(settings.eye_alert.get("closure_threshold_sec", 2.0)),
            tracking_loss_timeout_sec=float(settings.eye_alert.get("tracking_loss_timeout_sec", 1.5)),
        )
        self._closure_count = 0
        self._last_eye_state: Optional[ClosureState] = None
        self._fps_buf: deque[float] = deque(maxlen=30)
        self._last_t: Optional[float] = None

        self._build_ui()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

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

        self._btn_reset_alarm = QPushButton("↺  Reset Alarm")
        self._btn_reset_alarm.setEnabled(False)
        self._btn_reset_alarm.setStyleSheet(
            f"background:{WARNING}; color:#FFF; border:none; border-radius:5px; padding:7px 14px; font-weight:600;"
        )
        self._btn_reset_alarm.clicked.connect(self._on_reset_alarm)
        top_row.addWidget(self._btn_reset_alarm)

        self._btn_estop = QPushButton("🛑  Emergency Stop")
        self._btn_estop.setStyleSheet(
            f"background:{DANGER}; color:#FFF; border:none; border-radius:5px; padding:7px 14px; font-weight:600;"
        )
        self._btn_estop.clicked.connect(self._on_emergency_stop)
        top_row.addWidget(self._btn_estop)

        self._btn_toggle = QPushButton("▶  Start Combined Monitoring")
        self._btn_toggle.setStyleSheet(
            f"background:{PRIMARY}; color:#FFF; border:none; border-radius:5px; padding:7px 18px; font-weight:600;"
        )
        self._btn_toggle.clicked.connect(self._on_toggle)
        top_row.addWidget(self._btn_toggle)
        root.addLayout(top_row)

        # Status Banner
        self._banner = QLabel("Standby — press Start Combined Monitoring to run both branches")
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

        info_title = QLabel("Branch Diagnostics")
        info_title.setStyleSheet(f"color:{DARK_TEXT}; font-size:13px; font-weight:700;")
        info_l.addWidget(info_title)

        self._branch_eye_lbl = QLabel("Eye Branch: Standby")
        self._branch_eye_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:12px; font-weight:600;")
        info_l.addWidget(self._branch_eye_lbl)

        self._branch_gest_lbl = QLabel("Gesture Branch: Standby")
        self._branch_gest_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:12px; font-weight:600;")
        info_l.addWidget(self._branch_gest_lbl)

        info_desc = QLabel(
            "• Eye Alert & Gesture Control execute independently on the shared frame.\n\n"
            "• Tracking failure in one branch never blocks or degrades the other.\n\n"
            "• Gesture actions never reset the eye-closure monotonic timer."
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
            if self._camera.status not in (CameraStatus.RUNNING, CameraStatus.CONNECTED):
                self._camera.start()
            self._ensure_detectors()
            self._btn_toggle.setText("⏸  Pause Combined Monitoring")
            self._btn_toggle.setStyleSheet(
                f"background:{WARNING}; color:#FFF; border:none; border-radius:5px; padding:7px 18px; font-weight:600;"
            )
            self._banner.setText("● Active — Monitoring Eyes & Gestures Independently")
            self._banner.setStyleSheet(
                f"background:{SOFT_GREEN}; color:{ACCENT}; border:1px solid #C4D9CD; border-radius:6px; padding:8px; font-weight:600;"
            )
        else:
            if self._gesture_engine:
                self._gesture_engine.reset()
            self._btn_toggle.setText("▶  Start Combined Monitoring")
            self._btn_toggle.setStyleSheet(
                f"background:{PRIMARY}; color:#FFF; border:none; border-radius:5px; padding:7px 18px; font-weight:600;"
            )
            self._banner.setText("Paused — Monitoring Standby")
            self._banner.setStyleSheet(
                f"background:#F2F2EC; color:{SEC_TEXT}; border:1px solid {BORDER}; border-radius:6px; padding:8px; font-weight:600;"
            )

    @Slot()
    def _on_reset_alarm(self) -> None:
        self._tracker.reset_alarm()
        if self._alarm_mgr:
            self._alarm_mgr.stop()
        self._btn_reset_alarm.setEnabled(False)
        if self._active:
            self._banner.setText("● Active — Monitoring Eyes & Gestures Independently")
            self._banner.setStyleSheet(
                f"background:{SOFT_GREEN}; color:{ACCENT}; border:1px solid #C4D9CD; border-radius:6px; padding:8px; font-weight:600;"
            )
        if self._logger:
            self._logger.log("alarm", "Alarm reset in Combined Mode")

    @Slot()
    def _on_emergency_stop(self) -> None:
        if self._action_engine:
            self._action_engine.emergency_stop()
        self._card_action.set_value("STOPPED", DANGER)
        if self._logger:
            self._logger.log("system", "Emergency stop triggered from Combined Mode")

    @Slot()
    def _tick(self) -> None:
        if self.parent() is not None and not self.isVisible():
            return
        frame: Optional[CameraFrame] = self._camera.read_frame()
        if frame is None:
            return

        now = time.monotonic()
        if self._last_t is not None:
            self._fps_buf.append(1.0 / max(now - self._last_t, 0.001))
        self._last_t = now
        fps = sum(self._fps_buf) / max(len(self._fps_buf), 1)
        latency_ms = (now - frame.timestamp) * 1000.0

        display = frame.display.copy()
        if not self._active:
            self._cam_view.update_frame(display, fps=fps, latency_ms=latency_ms)
            return

        import cv2
        raw_rgb = cv2.cvtColor(frame.raw, cv2.COLOR_BGR2RGB)

        # ---- Branch 1: Eye Alert (completely independent) ----
        eye_data = {"ear": 0.0, "state": "inactive", "closure_count": self._closure_count, "alarm_active": False}
        try:
            if self._face_detector and self._face_detector.is_loaded:
                face_res = self._face_detector.detect(raw_rgb)
                draw_face_landmarks(display, face_res, mirrored=frame.is_mirrored)
                eye_res = self._eye_estimator.estimate(face_res)
                tracker_state = self._tracker.update(eye_res)

                if (
                    tracker_state.state == ClosureState.EYES_CLOSED
                    and self._last_eye_state == ClosureState.EYES_OPEN
                ):
                    self._closure_count += 1
                self._last_eye_state = tracker_state.state

                if tracker_state.alarm_triggered and self._alarm_mgr:
                    self._alarm_mgr.trigger(reason="prolonged_closure")
                    self._btn_reset_alarm.setEnabled(True)

                eye_data = {
                    "ear": eye_res.mean_ear or 0.0,
                    "state": eye_res.combined.name.lower(),
                    "closure_count": self._closure_count,
                    "alarm_active": tracker_state.alarm_triggered,
                }
                self._branch_eye_lbl.setText(
                    f"Eye Branch: {tracker_state.state.name} ({face_res.latency_ms:.1f} ms)"
                )
                self._branch_eye_lbl.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")
            else:
                self._branch_eye_lbl.setText("Eye Branch: Model not loaded")
                self._branch_eye_lbl.setStyleSheet(f"color:{DANGER}; font-size:12px; font-weight:600;")
        except Exception as exc:
            log.exception("Combined Eye branch error: %s", exc)
            self._branch_eye_lbl.setText(f"Eye Branch: Error ({exc})")
            self._branch_eye_lbl.setStyleSheet(f"color:{DANGER}; font-size:12px; font-weight:600;")

        # ---- Branch 2: Gesture Control (completely independent) ----
        gesture_data = {"label": UNKNOWN, "confidence": 0.0, "action": "—"}
        try:
            if self._gesture_engine and self._gesture_engine.is_loaded:
                raw_res, stable_res, hand_res = self._gesture_engine.process_frame(raw_rgb)
                draw_hand_landmarks(display, hand_res, mirrored=frame.is_mirrored)

                act_txt = Action.NONE.value
                if self._action_engine:
                    evt = self._action_engine.process(stable_res.label)
                    act_txt = evt.action
                    if evt.accepted and self._logger:
                        self._logger.log("gesture", f"{evt.gesture} → {evt.action}")

                shown_label = stable_res.label if stable_res.label != UNKNOWN else raw_res.label
                shown_conf = stable_res.confidence if stable_res.label != UNKNOWN else raw_res.confidence
                gesture_data = {
                    "label": shown_label,
                    "confidence": shown_conf,
                    "action": act_txt,
                }
                self._branch_gest_lbl.setText(
                    f"Gesture Branch: {self._gesture_engine.mode} ({raw_res.latency_ms:.1f} ms)"
                )
                self._branch_gest_lbl.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")
            else:
                err = self._gesture_engine.last_error if self._gesture_engine else "not configured"
                self._branch_gest_lbl.setText(f"Gesture Branch: Unavailable ({err})")
                self._branch_gest_lbl.setStyleSheet(f"color:{WARNING}; font-size:12px; font-weight:600;")
        except Exception as exc:
            log.exception("Combined Gesture branch error: %s", exc)
            self._branch_gest_lbl.setText(f"Gesture Branch: Error ({exc})")
            self._branch_gest_lbl.setStyleSheet(f"color:{DANGER}; font-size:12px; font-weight:600;")

        self.update_metrics(eye_data, gesture_data)
        self._cam_view.update_frame(display, fps=fps, latency_ms=latency_ms)

    def _ensure_detectors(self) -> None:
        if self._face_detector is None or not self._face_detector.is_loaded:
            face_path = settings.abs_path(settings.models.get("face_landmarker", "models/face_landmarker.task"))
            self._face_detector = FaceLandmarkDetector(face_path)
            self._face_detector.load()
        if self._gesture_engine is not None and not self._gesture_engine.is_loaded:
            self._gesture_engine.load()

    def apply_settings(self, eye_cfg: dict) -> None:
        if "closure_threshold_sec" in eye_cfg:
            self._tracker.threshold_sec = float(eye_cfg["closure_threshold_sec"])
        if "ear_threshold" in eye_cfg:
            self._eye_estimator.ear_threshold = float(eye_cfg["ear_threshold"])

    def close_resources(self) -> None:
        self._active = False
        if self._face_detector is not None:
            self._face_detector.close()
            self._face_detector = None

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
        elif self._active:
            self._banner.setText("● Active — Monitoring Eyes & Gestures Independently")
            self._banner.setStyleSheet(
                f"background:{SOFT_GREEN}; color:{ACCENT}; border:1px solid #C4D9CD; border-radius:6px; padding:8px; font-weight:600;"
            )

