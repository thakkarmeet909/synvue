"""End-to-end integration tests for Eye Alert mode + AlarmManager + UI controls."""
from __future__ import annotations

import time
from pathlib import Path
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.camera import CameraService, generate_test_video
from src.alarm_manager import AlarmManager
from src.eye_state import EyeStateResult, SingleEyeResult, EyeState
from src.closure_tracker import ClosureState
from ui.eye_alert_page import EyeAlertPage


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def mock_video(tmp_path):
    video_path = tmp_path / "eye_test.mp4"
    return generate_test_video(video_path, duration_sec=1.0, fps=20)


@pytest.fixture
def mock_camera(mock_video):
    return CameraService(device_index=-1, test_video=str(mock_video), queue_maxsize=2)


@pytest.fixture
def alarm_manager(tmp_path):
    wav = tmp_path / "alarm.wav"
    alarm = AlarmManager(sound_path=wav)
    alarm.initialize()
    return alarm


def _make_eye_result(state: EyeState, ear: float | None = None) -> EyeStateResult:
    return EyeStateResult(
        left=SingleEyeResult(state=state, ear=ear),
        right=SingleEyeResult(state=state, ear=ear),
        combined=state,
        mean_ear=ear,
        valid=state != EyeState.UNKNOWN,
    )


def test_eye_alert_page_creation_and_threshold_change(qtbot, mock_camera, alarm_manager):
    page = EyeAlertPage(mock_camera, alarm_manager)
    qtbot.addWidget(page)

    assert page._btn_start.isEnabled() is True
    assert page._btn_stop.isEnabled() is False
    assert page._btn_reset.isEnabled() is False
    assert page._banner.isVisible() is False

    # Test threshold selector change
    page._thresh_combo.setCurrentIndex(0)  # 1.0 s
    assert page._tracker.threshold_sec == 1.0
    assert "1.0 s" in page._row_thresh._val.text()

    page._thresh_combo.setCurrentIndex(1)  # 1.5 s
    assert page._tracker.threshold_sec == 1.5
    assert "1.5 s" in page._row_thresh._val.text()

    page._thresh_combo.setCurrentIndex(2)  # 2.0 s
    assert page._tracker.threshold_sec == 2.0
    assert "2.0 s" in page._row_thresh._val.text()


def test_eye_closure_alarm_trigger_and_reset_workflow(qtbot, mock_camera, alarm_manager):
    page = EyeAlertPage(mock_camera, alarm_manager)
    qtbot.addWidget(page)
    page.show()

    # Use fake clock in tracker for deterministic test
    now = [100.0]
    page._tracker._clock = lambda: now[0]
    page._tracker.threshold_sec = 1.5

    # 1. Initial open state
    page._tracker.update(_make_eye_result(EyeState.OPEN, 0.32))
    assert page._tracker.state == ClosureState.EYES_OPEN
    assert not alarm_manager.is_active

    # 2. Start closure
    now[0] = 101.0
    page._tracker.update(_make_eye_result(EyeState.CLOSED, 0.12))
    assert page._tracker.state == ClosureState.EYES_CLOSED
    assert not alarm_manager.is_active

    # 3. Exceed threshold (101.0 + 1.6s = 102.6s)
    now[0] = 102.6
    state = page._tracker.update(_make_eye_result(EyeState.CLOSED, 0.12))
    assert state.alarm_triggered is True
    assert page._tracker.state == ClosureState.ALARM_ACTIVE

    # Simulate UI tick reaction to alarm
    if state.alarm_triggered and page._alarm_mgr:
        page._alarm_mgr.trigger(reason="prolonged_closure")
        page._banner.set_alarm(True, visual_fallback=page._alarm_mgr.visual_fallback_active)
        page._btn_reset.setEnabled(True)

    assert alarm_manager.is_active is True
    assert page._banner.isVisible() is True
    assert page._btn_reset.isEnabled() is True

    # 4. User acknowledges/resets alarm
    page._btn_reset.click()
    assert alarm_manager.is_active is False
    assert page._banner.isVisible() is False
    assert page._btn_reset.isEnabled() is False
    assert page._tracker.state == ClosureState.EYES_OPEN


def test_short_blink_does_not_trigger_alarm(qtbot, mock_camera, alarm_manager):
    page = EyeAlertPage(mock_camera, alarm_manager)
    qtbot.addWidget(page)
    page.show()

    now = [10.0]
    page._tracker._clock = lambda: now[0]
    page._tracker.threshold_sec = 1.5

    # Open -> Closed for 0.25 s -> Open
    page._tracker.update(_make_eye_result(EyeState.OPEN, 0.30))
    now[0] = 10.5
    page._tracker.update(_make_eye_result(EyeState.CLOSED, 0.10))
    now[0] = 10.75  # 0.25 s blink
    state = page._tracker.update(_make_eye_result(EyeState.OPEN, 0.30))

    assert state.alarm_triggered is False
    assert not alarm_manager.is_active
    assert page._banner.isVisible() is False


def test_tracking_loss_does_not_trigger_alarm(qtbot, mock_camera, alarm_manager):
    page = EyeAlertPage(mock_camera, alarm_manager)
    qtbot.addWidget(page)
    page.show()

    now = [0.0]
    page._tracker._clock = lambda: now[0]
    page._tracker.threshold_sec = 1.0

    page._tracker.update(_make_eye_result(EyeState.OPEN, 0.30))
    # Face leaves the frame
    for t in [1.0, 2.0, 3.0, 5.0]:
        now[0] = t
        state = page._tracker.update(_make_eye_result(EyeState.UNKNOWN, None))

    assert page._tracker.state == ClosureState.TRACKING_LOST
    assert state.alarm_triggered is False
    assert not alarm_manager.is_active


def test_visual_fallback_integration(qtbot, mock_camera, tmp_path):
    # AlarmManager with broken audio
    bad_wav = tmp_path / "broken.wav"
    bad_wav.write_bytes(b"INVALID_HEADER")
    fallback_alarm = AlarmManager(sound_path=bad_wav)
    fallback_alarm.initialize()
    assert fallback_alarm.audio_ok is False

    page = EyeAlertPage(mock_camera, fallback_alarm)
    qtbot.addWidget(page)
    page.show()

    now = [0.0]
    page._tracker._clock = lambda: now[0]
    page._tracker.threshold_sec = 1.0

    page._tracker.update(_make_eye_result(EyeState.OPEN, 0.30))
    now[0] = 0.5
    page._tracker.update(_make_eye_result(EyeState.CLOSED, 0.10))
    now[0] = 1.6
    state = page._tracker.update(_make_eye_result(EyeState.CLOSED, 0.10))

    if state.alarm_triggered and page._alarm_mgr:
        page._alarm_mgr.trigger(reason="prolonged_closure")
        page._banner.set_alarm(True, visual_fallback=page._alarm_mgr.visual_fallback_active)
        page._btn_reset.setEnabled(True)

    assert fallback_alarm.is_active is True
    assert fallback_alarm.visual_fallback_active is True
    assert page._banner.isVisible() is True
    assert "Visual Alert" in page._banner._lbl.text()


def test_on_stop_clears_active_alarm(qtbot, mock_camera, alarm_manager):
    page = EyeAlertPage(mock_camera, alarm_manager)
    qtbot.addWidget(page)
    page.show()

    alarm_manager.trigger(reason="test")
    page._banner.set_alarm(True)
    page._running = True

    page._on_stop()

    assert page._running is False
    assert alarm_manager.is_active is False
    assert page._banner.isVisible() is False
    assert page._btn_reset.isEnabled() is False
