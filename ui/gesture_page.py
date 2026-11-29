"""Gesture Control page — live hand recognition, smoothing, and safe actions."""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Optional

from PySide6.QtCore import QTimer, Qt, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QListWidget,
)

from src.gesture_model import GestureClassifier, GestureEngine, GestureResult, UNKNOWN
from src.hand_landmarks import draw_hand_landmarks, HandResult
from src.action_engine import ActionEngine, Action
from src.camera import CameraService, CameraStatus, CameraFrame
from src.config import settings
from ui.camera_view import CameraView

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
        self._font_size = "22px" if large else "16px"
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
        self._value_lbl = QLabel(value)
        self._value_lbl.setStyleSheet(
            f"color:{DARK_TEXT}; font-size:{self._font_size}; font-weight:700;"
        )
        layout.addWidget(self._title_lbl)
        layout.addWidget(self._value_lbl)

    def set_value(self, v: str, color: str = DARK_TEXT) -> None:
        self._value_lbl.setText(v)
        self._value_lbl.setStyleSheet(
            f"color:{color}; font-size:{self._font_size}; font-weight:700;"
        )

    def set_value_sized(self, v: str, color: str = DARK_TEXT, size: str = "16px") -> None:
        self._font_size = size
        self._value_lbl.setText(v)
        self._value_lbl.setStyleSheet(f"color:{color}; font-size:{size}; font-weight:700;")


class GesturePage(QWidget):
    def __init__(
        self,
        camera: CameraService,
        gesture_clf: Optional[GestureEngine | GestureClassifier] = None,
        action_engine: Optional[ActionEngine] = None,
        event_logger=None,
        parent=None,
    ):
        super().__init__(parent)
        self._camera = camera
        self._clf = gesture_clf
        self._engine = action_engine
        self._logger = event_logger
        self._running = False
        self._gesture_enabled = True
        self._events: deque[str] = deque(maxlen=5)
        self._fps_buf: deque[float] = deque(maxlen=30)
        self._last_t: Optional[float] = None

        self._build_ui()

        self._model_timer = QTimer(self)
        self._model_timer.timeout.connect(self._check_model)
        self._model_timer.start(500)

        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._tick)
        self._tick_timer.start(33)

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
        right_v.setSpacing(10)

        controls_lbl = QLabel("Controls")
        controls_lbl.setStyleSheet(
            f"color:{SEC_TEXT}; font-size:11px; font-weight:600; text-transform:uppercase;"
        )
        right_v.addWidget(controls_lbl)

        # Camera + inference start/stop row
        feed_row = QHBoxLayout()
        self._btn_start = QPushButton("▶  Start")
        self._btn_start.setStyleSheet(
            f"background:{PRIMARY};color:#FFF;border:none;border-radius:5px;padding:6px 14px;font-weight:600;"
        )
        self._btn_start.clicked.connect(self._on_start)

        self._btn_stop_feed = QPushButton("■  Stop")
        self._btn_stop_feed.setEnabled(False)
        self._btn_stop_feed.setStyleSheet(
            f"background:{BORDER};color:{SEC_TEXT};border:none;border-radius:5px;padding:6px 14px;"
        )
        self._btn_stop_feed.clicked.connect(self._on_stop_feed)
        feed_row.addWidget(self._btn_start)
        feed_row.addWidget(self._btn_stop_feed)
        right_v.addLayout(feed_row)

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

        # Status labels
        self._mode_lbl = QLabel("Mode: Enabled | Cursor: OFF")
        self._mode_lbl.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")
        right_v.addWidget(self._mode_lbl)

        self._perf_lbl = QLabel("FPS: — | Latency: —")
        self._perf_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:11px;")
        right_v.addWidget(self._perf_lbl)

        right_v.addSpacing(4)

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
        self._event_list.setMaximumHeight(130)
        right_v.addWidget(self._event_list)

        right_v.addStretch()
        body.addLayout(right_v, stretch=1)
        root.addLayout(body, stretch=1)

    # ------------------------------------------------------------------ Slots

    @Slot()
    def _on_start(self) -> None:
        if not self._running:
            if self._camera.status not in (CameraStatus.RUNNING, CameraStatus.CONNECTED):
                self._camera.start()
            self._ensure_model_loaded()
            self._running = True
            self._btn_start.setEnabled(False)
            self._btn_stop_feed.setEnabled(True)
            self._check_model()

    @Slot()
    def _on_stop_feed(self) -> None:
        self._running = False
        if self._clf is not None:
            self._clf.reset()
        self._btn_start.setEnabled(True)
        self._btn_stop_feed.setEnabled(False)

    @Slot()
    def _on_toggle_gesture(self) -> None:
        self._gesture_enabled = not self._gesture_enabled
        if self._engine:
            self._engine.set_enabled(self._gesture_enabled)
        self._refresh_mode_label()
        if self._gesture_enabled:
            self._btn_toggle.setText("⏸  Disable Gesture Mode")
            self._btn_toggle.setStyleSheet(
                f"background:{PRIMARY};color:#FFF;border:none;border-radius:5px;"
                f"padding:7px 18px;font-weight:600;"
            )
        else:
            self._btn_toggle.setText("▶  Enable Gesture Mode")
            self._btn_toggle.setStyleSheet(
                f"background:{BORDER};color:{SEC_TEXT};border:none;border-radius:5px;"
                f"padding:7px 18px;font-weight:600;"
            )

    @Slot()
    def _on_emergency_stop(self) -> None:
        if self._engine:
            self._engine.emergency_stop()
        self._mode_lbl.setText("Mode: EMERGENCY STOP")
        self._mode_lbl.setStyleSheet(f"color:{WARNING}; font-size:12px; font-weight:700;")
        self.add_event("⛔ Emergency stop activated")
        if self._logger:
            self._logger.log("system", "Gesture emergency stop activated")

    @Slot()
    def _on_resume(self) -> None:
        if self._engine:
            self._engine.resume()
            self._engine.set_enabled(True)
        self._gesture_enabled = True
        self._refresh_mode_label()
        self.add_event("▶ Resumed from emergency stop")
        if self._logger:
            self._logger.log("system", "Gesture actions resumed")

    def _refresh_mode_label(self) -> None:
        if self._engine and self._engine.is_stopped:
            self._mode_lbl.setText("Mode: EMERGENCY STOP")
            self._mode_lbl.setStyleSheet(f"color:{WARNING}; font-size:12px; font-weight:700;")
            return
        cursor_txt = "ON" if (self._engine and self._engine.cursor_active) else "OFF"
        if self._gesture_enabled:
            self._mode_lbl.setText(f"Mode: Enabled | Cursor: {cursor_txt}")
            self._mode_lbl.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")
        else:
            self._mode_lbl.setText(f"Mode: Disabled | Cursor: {cursor_txt}")
            self._mode_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:12px; font-weight:600;")

    @Slot()
    def _check_model(self) -> None:
        self._refresh_mode_label()
        if self._clf is None or not self._clf.is_loaded:
            err = getattr(self._clf, "last_error", "") if self._clf else ""
            msg = f"Model: Not loaded ({err})" if err else "Model: Not loaded"
            self._model_status.setText(msg)
            self._model_status.setStyleSheet("color:#B0413E; font-size:12px; font-weight:600;")
        else:
            label = getattr(self._clf, "mode_label", "Custom (Trained sklearn model)")
            self._model_status.setText(f"Model: {label}")
            self._model_status.setStyleSheet(f"color:{ACCENT}; font-size:12px; font-weight:600;")

    # ------------------------------------------------------------------ Tick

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
        self._perf_lbl.setText(f"FPS: {fps:.1f} | Latency: {latency_ms:.1f} ms")

        display = frame.display.copy()
        if not self._running or self._clf is None or not self._clf.is_loaded:
            self._cam_view.update_frame(display, fps=fps, latency_ms=latency_ms)
            return

        import cv2
        raw_rgb = cv2.cvtColor(frame.raw, cv2.COLOR_BGR2RGB)

        if isinstance(self._clf, GestureEngine):
            raw_res, stable_res, hand_res = self._clf.process_frame(raw_rgb)
        else:
            # Legacy GestureClassifier only fallback
            raw_res = GestureResult(label=UNKNOWN, valid=False)
            stable_res = raw_res
            hand_res = HandResult(detected=False)

        draw_hand_landmarks(display, hand_res, mirrored=frame.is_mirrored)

        action_name = Action.NONE.value
        accepted = False
        if self._engine:
            evt = self._engine.process(stable_res.label)
            action_name = evt.action
            accepted = evt.accepted
            if evt.accepted:
                ts = time.strftime("%H:%M:%S")
                self.add_event(f"{ts}  {evt.gesture} → {evt.action}")
                if self._logger:
                    self._logger.log("gesture", f"{evt.gesture} → {evt.action}", gesture=evt.gesture, action=evt.action)

        shown_label = stable_res.label if stable_res.label != UNKNOWN else raw_res.label
        shown_conf = stable_res.confidence if stable_res.label != UNKNOWN else raw_res.confidence
        self.update_gesture(shown_label, shown_conf, action_name, accepted)
        self._refresh_mode_label()
        self._cam_view.update_frame(display, fps=fps, latency_ms=latency_ms)

    def _ensure_model_loaded(self) -> None:
        if self._clf is None:
            self._clf = GestureEngine(
                mode=settings.models.get("gesture_mode", "pretrained"),
                pretrained_model_path=settings.abs_path(
                    settings.models.get("gesture_recognizer", "models/gesture_recognizer.task")
                ),
                hand_model_path=settings.abs_path(
                    settings.models.get("hand_landmarker", "models/hand_landmarker.task")
                ),
                custom_bundle_path=settings.abs_path(
                    settings.models.get("custom_gesture_bundle", "models/gesture_model.pkl")
                ),
                confidence_threshold=float(settings.gesture.get("confidence_threshold", 0.55)),
                smooth_window=int(settings.gesture.get("smooth_window", 7)),
                stable_duration_sec=float(settings.gesture.get("stable_duration_sec", 0.4)),
                pinch_ratio_threshold=float(settings.gesture.get("pinch_ratio_threshold", 0.28)),
            )
        if not self._clf.is_loaded:
            self._clf.load()

    # ------------------------------------------------------------------ Public API

    def update_gesture(
        self, label: str, confidence: float, action: str, accepted: bool
    ) -> None:
        """Update status cards with latest gesture result."""
        display_label = label if label != UNKNOWN else "—"
        conf_color = ACCENT if confidence >= 0.75 else (WARNING if confidence >= 0.55 else SEC_TEXT)

        self._card_gesture.set_value_sized(display_label, DARK_TEXT, "22px")
        self._card_confidence.set_value_sized(f"{confidence:.0%}" if confidence > 0 else "—", conf_color, "16px")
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
