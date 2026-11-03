"""UI tests for PySide6 UI shell (MainWindow, Sidebar, Header, CameraView)."""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.camera import CameraService, CameraStatus, generate_test_video
from src.alarm_manager import AlarmManager
from ui.main_window import MainWindow, Sidebar, Header, BG_MAIN, PRIMARY
from ui.camera_view import CameraView


@pytest.fixture(scope="session")
def video_file(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("ui_media") / "test.mp4"
    return generate_test_video(p, duration_sec=1.0, fps=20)


@pytest.fixture
def mock_camera(video_file):
    return CameraService(device_index=-1, test_video=str(video_file), queue_maxsize=2)


@pytest.fixture
def mock_alarm(tmp_path):
    wav = tmp_path / "alarm.wav"
    alarm = AlarmManager(sound_path=wav)
    return alarm


def test_sidebar_navigation(qtbot):
    sidebar = Sidebar()
    qtbot.addWidget(sidebar)

    emitted_keys = []
    sidebar.page_requested.connect(emitted_keys.append)

    # Click Eye Alert button
    btn_eye = sidebar._buttons["eye_alert"]
    qtbot.mouseClick(btn_eye, Qt.MouseButton.LeftButton)

    assert "eye_alert" in emitted_keys
    assert btn_eye.property("active") == "true"
    assert sidebar._buttons["overview"].property("active") == "false"


def test_header_camera_status(qtbot):
    header = Header()
    qtbot.addWidget(header)

    header.set_camera_status(CameraStatus.RUNNING)
    assert "Running" in header._cam_status.text()

    header.set_camera_status(CameraStatus.DISCONNECTED)
    assert "Disconnected" in header._cam_status.text()

    header.set_camera_status(CameraStatus.ERROR)
    assert "Error" in header._cam_status.text()


def test_camera_view_update(qtbot):
    view = CameraView()
    qtbot.addWidget(view)

    # Initial state shows no signal
    assert view.pixmap() is not None

    # Update with an RGB frame
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :] = [36, 91, 69]  # forest green
    view.update_frame(frame, fps=29.8, latency_ms=12.4)

    assert view.pixmap() is not None
    assert not view.pixmap().isNull()
    assert view._fps_text == "29.8 fps"
    assert view._latency_text == "12.4 ms"


def test_main_window_lifecycle(qtbot, mock_camera, mock_alarm):
    window = MainWindow(mock_camera, mock_alarm)
    qtbot.addWidget(window)
    window.show()

    # Default page is overview
    assert window._stack.currentWidget() == window._pages["overview"]
    assert "Overview" in window._header._mode_label.text()

    # Switch to eye alert
    window._sidebar._buttons["eye_alert"].click()
    assert window._stack.currentWidget() == window._pages["eye_alert"]
    assert "Eye Alert" in window._header._mode_label.text()

    # Overview controls: Start and Stop
    overview = window._pages["overview"]
    overview._btn_start.click()
    assert mock_camera.status in (CameraStatus.RUNNING, CameraStatus.CONNECTED)
    assert overview._btn_start.isEnabled() is False
    assert overview._btn_stop.isEnabled() is True

    overview._btn_stop.click()
    assert mock_camera.status == CameraStatus.DISCONNECTED
    assert overview._btn_start.isEnabled() is True
    assert overview._btn_stop.isEnabled() is False

    # Switch to all integrated pages
    for key in ("gesture", "combined", "evaluation", "history", "settings"):
        window._sidebar._buttons[key].click()
        assert window._stack.currentWidget() == window._pages[key]

    window.close()
