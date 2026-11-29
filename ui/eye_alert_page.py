"""Eye Alert page — live EAR, closure duration, alarm state, calibration.

Wires together:
  CameraService → FaceLandmarkDetector → EyeStateEstimator → ClosureTracker → AlarmManager
All inference runs on the UI thread via a 30 Hz QTimer.
For a future version, inference can be moved to a worker thread.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QTimer, Qt, Slot
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget, QProgressBar,
    QGroupBox, QComboBox,
)

from src.camera import CameraService, CameraFrame
from src.face_landmarks import FaceLandmarkDetector, draw_face_landmarks
from src.eye_state import EyeStateEstimator, EyeState
from src.closure_tracker import ClosureTracker, ClosureState
from src.config import settings
from ui.camera_view import CameraView

log = logging.getLogger(__name__)

BG_SURFACE = "#FFFFFF"
BORDER     = "#E2E2D9"
SEC_TEXT   = "#6C726B"
DARK_TEXT  = "#252923"
PRIMARY    = "#245B45"
WARNING    = "#C66A36"
SOFT_GREEN = "#E8EFE8"
RED_ALARM  = "#B0413E"


def _label(text: str, size: int = 12, bold: bool = False, color: str = SEC_TEXT) -> QLabel:
    lbl = QLabel(text)
    weight = "700" if bold else "400"
    lbl.setStyleSheet(f"color:{color}; font-size:{size}px; font-weight:{weight};")
    return lbl


class ValueRow(QWidget):
    """A key: value pair row."""
    def __init__(self, key: str, value: str = "—", parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self._key = QLabel(key)
        self._key.setStyleSheet(f"color:{SEC_TEXT}; font-size:12px;")
        self._key.setFixedWidth(140)
        self._val = QLabel(value)
        self._val.setStyleSheet(f"color:{DARK_TEXT}; font-size:12px; font-weight:600;")
        h.addWidget(self._key)
        h.addWidget(self._val)
        h.addStretch()

    def set(self, text: str, color: str = DARK_TEXT) -> None:
        self._val.setText(text)
        self._val.setStyleSheet(f"color:{color}; font-size:12px; font-weight:600;")


class AlarmBanner(QFrame):
    """Flashing alarm banner — shown when alarm is active."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            f"background:{RED_ALARM}; border-radius:6px; padding:6px;"
        )
        self._lbl = QLabel("⚠  ALARM — Prolonged Eye Closure Detected")
        self._lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl.setStyleSheet("color:#FFFFFF; font-size:14px; font-weight:700;")
        QVBoxLayout(self).addWidget(self._lbl)
        self.setVisible(False)

    def set_alarm(self, active: bool, visual_fallback: bool = False) -> None:
        self.setVisible(active)
        if active:
            if visual_fallback:
                self._lbl.setText("⚠  ALARM — Prolonged Eye Closure (Visual Alert - Audio Unavailable)")
            else:
                self._lbl.setText("⚠  ALARM — Prolonged Eye Closure Detected")


class EyeAlertPage(QWidget):
    def __init__(
        self,
        camera: CameraService,
        alarm_manager=None,
        event_logger=None,
        parent=None,
    ):
        super().__init__(parent)
        self._camera = camera
        self._alarm_mgr = alarm_manager
        self._logger = event_logger
        self._running = False
        self._calibrating = False
        self._last_tracker_state: Optional[ClosureState] = None
        self._fps_buf: deque = deque(maxlen=30)
        self._last_t: Optional[float] = None

        # Detectors (lazy loaded)
        self._face_detector: Optional[FaceLandmarkDetector] = None
        self._eye_estimator = EyeStateEstimator(
            ear_threshold=settings.eye_alert.get("ear_threshold", 0.22),
            uncertain_low=settings.eye_alert.get("ear_uncertain_low", 0.18),
            uncertain_high=settings.eye_alert.get("ear_uncertain_high", 0.25),
        )
        self._tracker = ClosureTracker(
            threshold_sec=settings.eye_alert.get("closure_threshold_sec", 2.0),
            tracking_loss_timeout_sec=settings.eye_alert.get("tracking_loss_timeout_sec", 1.5),
        )

        self._build_ui()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    # ------------------------------------------------------------------ #
    #  UI construction                                                     #
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        title = QLabel("Eye Alert")
        title.setStyleSheet(f"color:{DARK_TEXT}; font-size:18px; font-weight:700;")
        root.addWidget(title)

        # Alarm banner
        self._banner = AlarmBanner()
        root.addWidget(self._banner)

        # Body
        body = QHBoxLayout()
        body.setSpacing(16)

        self._cam_view = CameraView()
        self._cam_view.setMinimumWidth(480)
        body.addWidget(self._cam_view, stretch=3)

        right = QVBoxLayout()
        right.setSpacing(12)

        # ---- Controls ----
        ctrl = self._make_controls_group()
        right.addWidget(ctrl)

        # ---- Status ----
        status_grp = self._make_status_group()
        right.addWidget(status_grp)

        # ---- Calibration ----
        cal_grp = self._make_calibration_group()
        right.addWidget(cal_grp)

        right.addStretch()
        body.addLayout(right, stretch=1)
        root.addLayout(body, stretch=1)

    def _make_controls_group(self) -> QGroupBox:
        grp = QGroupBox("Controls")
        grp.setStyleSheet(
            f"QGroupBox {{font-weight:700; color:{DARK_TEXT}; border:1px solid {BORDER}; "
            f"border-radius:7px; margin-top:10px; padding:10px;}}"
            f"QGroupBox::title {{subcontrol-origin:margin; left:10px; padding:0 4px;}}"
        )
        v = QVBoxLayout(grp)
        v.setSpacing(8)

        btn_row = QHBoxLayout()
        self._btn_start = QPushButton("▶  Start")
        self._btn_start.setStyleSheet(
            f"background:{PRIMARY};color:#FFF;border:none;border-radius:5px;padding:6px 14px;font-weight:600;"
        )
        self._btn_start.clicked.connect(self._on_start)

        self._btn_stop = QPushButton("■  Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.setStyleSheet(
            f"background:{BORDER};color:{SEC_TEXT};border:none;border-radius:5px;padding:6px 14px;"
        )
        self._btn_stop.clicked.connect(self._on_stop)

        self._btn_reset = QPushButton("↺  Reset Alarm")
        self._btn_reset.setEnabled(False)
        self._btn_reset.setStyleSheet(
            f"background:{WARNING};color:#FFF;border:none;border-radius:5px;padding:6px 14px;font-weight:600;"
        )
        self._btn_reset.clicked.connect(self._on_reset_alarm)

        self._btn_test = QPushButton("🔊  Test Sound")
        self._btn_test.setStyleSheet(
            f"background:{BG_SURFACE};color:{DARK_TEXT};border:1px solid {BORDER};border-radius:5px;padding:6px 14px;"
        )
        self._btn_test.clicked.connect(self._on_test_sound)

        btn_row.addWidget(self._btn_start)
        btn_row.addWidget(self._btn_stop)
        btn_row.addWidget(self._btn_reset)
        v.addLayout(btn_row)
        v.addWidget(self._btn_test)

        # Experimental threshold selector (1.0 s, 1.5 s, 2.0 s)
        thresh_row = QHBoxLayout()
        thresh_lbl = QLabel("Threshold:")
        thresh_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:12px; font-weight:600;")
        self._thresh_combo = QComboBox()
        self._thresh_combo.addItems(["1.0 s", "1.5 s", "2.0 s"])
        cur_t = float(self._tracker.threshold_sec)
        idx = 0 if cur_t <= 1.0 else (1 if cur_t <= 1.5 else 2)
        self._thresh_combo.setCurrentIndex(idx)
        self._thresh_combo.currentIndexChanged.connect(self._on_threshold_changed)
        thresh_row.addWidget(thresh_lbl)
        thresh_row.addWidget(self._thresh_combo)
        thresh_row.addStretch()
        v.addLayout(thresh_row)

        return grp

    def _make_status_group(self) -> QGroupBox:
        grp = QGroupBox("Live Status")
        grp.setStyleSheet(
            f"QGroupBox {{font-weight:700; color:{DARK_TEXT}; border:1px solid {BORDER}; "
            f"border-radius:7px; margin-top:10px; padding:10px;}}"
            f"QGroupBox::title {{subcontrol-origin:margin; left:10px; padding:0 4px;}}"
        )
        v = QVBoxLayout(grp)
        v.setSpacing(6)

        self._row_state    = ValueRow("Tracker State")
        self._row_eye      = ValueRow("Combined Eye")
        self._row_ear      = ValueRow("Mean EAR")
        self._row_duration = ValueRow("Closure Duration")
        self._row_thresh   = ValueRow("Threshold", f"{self._tracker.threshold_sec:.1f} s")
        self._row_fps      = ValueRow("Frame Rate")
        self._row_latency  = ValueRow("Latency")

        for row in (self._row_state, self._row_eye, self._row_ear,
                    self._row_duration, self._row_thresh,
                    self._row_fps, self._row_latency):
            v.addWidget(row)

        # Closure progress bar
        prog_lbl = QLabel("Closure Progress")
        prog_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:11px;")
        self._closure_bar = QProgressBar()
        self._closure_bar.setRange(0, 100)
        self._closure_bar.setValue(0)
        self._closure_bar.setTextVisible(False)
        self._closure_bar.setFixedHeight(8)
        self._closure_bar.setStyleSheet(
            f"QProgressBar {{background:{BORDER}; border-radius:4px;}}"
            f"QProgressBar::chunk {{background:{WARNING}; border-radius:4px;}}"
        )
        v.addWidget(prog_lbl)
        v.addWidget(self._closure_bar)

        return grp

    def _make_calibration_group(self) -> QGroupBox:
        grp = QGroupBox("EAR Calibration")
        grp.setStyleSheet(
            f"QGroupBox {{font-weight:700; color:{DARK_TEXT}; border:1px solid {BORDER}; "
            f"border-radius:7px; margin-top:10px; padding:10px;}}"
            f"QGroupBox::title {{subcontrol-origin:margin; left:10px; padding:0 4px;}}"
        )
        v = QVBoxLayout(grp)
        v.setSpacing(6)

        info = QLabel("Keep your eyes open and press Calibrate to set the EAR threshold for your face.")
        info.setWordWrap(True)
        info.setStyleSheet(f"color:{SEC_TEXT}; font-size:11px;")
        v.addWidget(info)

        self._cal_progress = QLabel("Samples: 0 / 60")
        self._cal_progress.setStyleSheet(f"color:{DARK_TEXT}; font-size:12px;")
        v.addWidget(self._cal_progress)

        self._btn_calibrate = QPushButton("Calibrate (60 frames)")
        self._btn_calibrate.setStyleSheet(
            f"background:{SOFT_GREEN};color:{PRIMARY};border:1px solid {PRIMARY};border-radius:5px;padding:6px 14px;font-weight:600;"
        )
        self._btn_calibrate.clicked.connect(self._on_calibrate)
        v.addWidget(self._btn_calibrate)

        self._cal_result = QLabel("")
        self._cal_result.setStyleSheet(f"color:{PRIMARY}; font-size:11px;")
        v.addWidget(self._cal_result)

        return grp

    # ------------------------------------------------------------------ #
    #  Controls                                                            #
    # ------------------------------------------------------------------ #

    @Slot()
    def _on_start(self) -> None:
        if not self._running:
            # Camera may already be running from the Overview page; just start if not
            from src.camera import CameraStatus
            if self._camera.status not in (CameraStatus.RUNNING, CameraStatus.CONNECTED):
                self._camera.start()
            self._load_face_detector()
            self._running = True
            self._btn_start.setEnabled(False)
            self._btn_stop.setEnabled(True)

    @Slot()
    def _on_stop(self) -> None:
        self._running = False
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._btn_reset.setEnabled(False)
        self._tracker.reset_alarm()
        if self._alarm_mgr:
            self._alarm_mgr.stop()
        self._banner.set_alarm(False)

    @Slot()
    def _on_reset_alarm(self) -> None:
        self._tracker.reset_alarm()
        if self._alarm_mgr:
            self._alarm_mgr.stop()
        self._banner.set_alarm(False)
        self._btn_reset.setEnabled(False)
        if self._logger:
            self._logger.log("alarm", "Eye alert alarm reset by user")

    @Slot(int)
    def _on_threshold_changed(self, idx: int) -> None:
        thresholds = [1.0, 1.5, 2.0]
        val = thresholds[min(max(0, idx), len(thresholds) - 1)]
        self._tracker.threshold_sec = val
        self._row_thresh.set(f"{val:.1f} s")
        log.info("Closure threshold changed to %.1f s", val)

    @Slot()
    def _on_test_sound(self) -> None:
        if self._alarm_mgr:
            self._alarm_mgr.test_beep()
        else:
            log.warning("No alarm manager available for test beep")

    @Slot()
    def _on_calibrate(self) -> None:
        self._calibrating = True
        self._eye_estimator.reset_calibration()
        self._cal_result.setText("Calibrating — keep eyes open…")
        self._btn_calibrate.setEnabled(False)

    # ------------------------------------------------------------------ #
    #  Tick (30 Hz)                                                        #
    # ------------------------------------------------------------------ #

    @Slot()
    def _tick(self) -> None:
        if self.parent() is not None and not self.isVisible():
            return
        from src.camera import CameraFrame
        frame: Optional[CameraFrame] = self._camera.read_frame()
        if frame is None:
            return

        now = time.monotonic()
        if self._last_t is not None:
            self._fps_buf.append(1.0 / max(now - self._last_t, 0.001))
        self._last_t = now
        fps = sum(self._fps_buf) / max(len(self._fps_buf), 1)
        latency_ms = (now - frame.timestamp) * 1000.0

        # Work on a copy for display; raw frame untouched for inference
        display = frame.display.copy()

        # ---- Inference ----
        if not self._running or self._face_detector is None:
            self._cam_view.update_frame(display, fps=fps, latency_ms=latency_ms)
            return

        # FaceLandmarker expects RGB; convert unmodified raw BGR frame to RGB for inference
        import cv2
        raw_rgb = cv2.cvtColor(frame.raw, cv2.COLOR_BGR2RGB)
        face_result = self._face_detector.detect(raw_rgb)

        # Draw overlays on display copy only
        draw_face_landmarks(display, face_result, mirrored=frame.is_mirrored)

        # Calibration
        if self._calibrating:
            self._eye_estimator.collect_open_sample(face_result)
            n = self._eye_estimator.calibration_count
            target = settings.eye_alert.get("calibration_frames", 60)
            self._cal_progress.setText(f"Samples: {n} / {target}")
            if n >= target:
                threshold = self._eye_estimator.finalize_calibration()
                self._calibrating = False
                self._btn_calibrate.setEnabled(True)
                if threshold is not None:
                    self._cal_result.setText(f"Calibrated EAR threshold: {threshold:.3f}")
                    if self._logger:
                        self._logger.log("system", f"EAR calibrated to {threshold:.3f}")
                else:
                    self._cal_result.setText("Calibration failed — using default")

        # Eye state
        eye_result = self._eye_estimator.estimate(face_result)

        # Tracker
        tracker_state = self._tracker.update(eye_result)
        if tracker_state.state != self._last_tracker_state:
            if self._logger:
                if tracker_state.state == ClosureState.TRACKING_LOST:
                    self._logger.log("tracking", "Face tracking lost (never counted as closed)")
                elif tracker_state.state == ClosureState.EYES_CLOSED:
                    self._logger.log("closure", "Eye closure started")
                elif tracker_state.state == ClosureState.ALARM_ACTIVE:
                    self._logger.log("alarm", f"Prolonged closure alarm ({tracker_state.closure_duration_sec:.2f}s)")
                elif (
                    self._last_tracker_state == ClosureState.TRACKING_LOST
                    and tracker_state.state == ClosureState.EYES_OPEN
                ):
                    self._logger.log("tracking", "Face tracking restored")
            self._last_tracker_state = tracker_state.state

        # Alarm
        if tracker_state.alarm_triggered and self._alarm_mgr:
            self._alarm_mgr.trigger(reason="prolonged_closure")
            is_fallback = self._alarm_mgr.visual_fallback_active
            self._banner.set_alarm(True, visual_fallback=is_fallback)
            self._btn_reset.setEnabled(True)
        elif not tracker_state.alarm_triggered:
            self._banner.set_alarm(False)

        # ---- Update status rows ----
        state_colors = {
            ClosureState.INITIALIZING: "#6C726B",
            ClosureState.EYES_OPEN:    "#245B45",
            ClosureState.EYES_CLOSED:  "#C66A36",
            ClosureState.ALARM_ACTIVE: "#B0413E",
            ClosureState.TRACKING_LOST: "#9B4D00",
        }
        eye_colors = {
            EyeState.OPEN:      "#245B45",
            EyeState.CLOSED:    "#B0413E",
            EyeState.UNCERTAIN: "#C66A36",
            EyeState.UNKNOWN:   "#6C726B",
        }

        self._row_state.set(
            tracker_state.state.name,
            state_colors.get(tracker_state.state, DARK_TEXT),
        )
        self._row_eye.set(
            eye_result.combined.name,
            eye_colors.get(eye_result.combined, DARK_TEXT),
        )
        ear_txt = f"{eye_result.mean_ear:.3f}" if eye_result.mean_ear is not None else "—"
        self._row_ear.set(ear_txt)

        dur = tracker_state.closure_duration_sec
        self._row_duration.set(
            f"{dur:.2f} s",
            "#B0413E" if dur > tracker_state.threshold_sec * 0.8 else DARK_TEXT,
        )
        self._row_fps.set(f"{fps:.1f} fps")
        self._row_latency.set(f"{latency_ms:.1f} ms")

        # Progress bar
        progress_pct = int(min(dur / max(tracker_state.threshold_sec, 0.01) * 100, 100))
        self._closure_bar.setValue(progress_pct)

        self._cam_view.update_frame(display, fps=fps, latency_ms=latency_ms)

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _load_face_detector(self) -> None:
        if self._face_detector is not None and self._face_detector.is_loaded:
            return
        model_path = settings.abs_path(settings.models.get("face_landmarker", "models/face_landmarker.task"))
        self._face_detector = FaceLandmarkDetector(model_path)
        ok = self._face_detector.load()
        if not ok:
            log.error("Face model not loaded — download models first")

    def apply_settings(self, eye_cfg: dict) -> None:
        """Apply updated eye_alert settings live."""
        if "closure_threshold_sec" in eye_cfg:
            val = float(eye_cfg["closure_threshold_sec"])
            self._tracker.threshold_sec = val
            self._row_thresh.set(f"{val:.1f} s")
        if "ear_threshold" in eye_cfg:
            self._eye_estimator.ear_threshold = float(eye_cfg["ear_threshold"])

    def close_resources(self) -> None:
        self._running = False
        if self._face_detector is not None:
            self._face_detector.close()
            self._face_detector = None
