"""Integration tests for GesturePage, CombinedPage, SettingsPage, HistoryPage, and AboutPage."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PySide6.QtWidgets import QLabel

from src.action_engine import ActionEngine
from src.alarm_manager import AlarmManager
from src.camera import CameraService, generate_test_video
from src.config import settings
from src.event_logger import EventLogger
from src.gesture_model import GestureEngine
from ui.about_page import AboutPage
from ui.combined_page import CombinedPage
from ui.gesture_page import GesturePage
from ui.history_page import HistoryPage
from ui.main_window import MainWindow
from ui.settings_page import SettingsPage


@pytest.fixture(scope="session")
def test_video_file(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("pages_media") / "test.mp4"
    return generate_test_video(p, duration_sec=1.0, fps=20)


@pytest.fixture
def camera(test_video_file) -> CameraService:
    return CameraService(device_index=-1, test_video=str(test_video_file), queue_maxsize=2)


def test_gesture_page_controls_and_updates(qtbot, camera, tmp_path):
    engine = GestureEngine(
        mode="pretrained",
        pretrained_model_path=settings.abs_path("models/gesture_recognizer.task"),
    )
    engine.load()
    action_eng = ActionEngine(cursor_enabled=False)
    logger = EventLogger()

    page = GesturePage(camera, gesture_clf=engine, action_engine=action_eng, event_logger=logger)
    qtbot.addWidget(page)
    page._check_model()

    assert "Pretrained" in page._model_status.text()
    assert action_eng.cursor_active is False

    page.update_gesture("open_palm", 0.92, "toggle_pause", True)
    assert page._card_gesture._value_lbl.text() == "open_palm"
    assert page._card_confidence._value_lbl.text() == "92%"
    assert page._card_action._value_lbl.text() == "toggle_pause"

    # Emergency stop locks out action engine
    page._btn_stop.click()
    assert action_eng.is_stopped is True
    assert "EMERGENCY STOP" in page._mode_lbl.text()

    # Resume restores
    page._btn_resume.click()
    assert action_eng.is_stopped is False

    # Disable & re-enable gesture mode
    page._btn_toggle.click()
    assert page._gesture_enabled is False
    page._btn_toggle.click()
    assert page._gesture_enabled is True

    engine.close()


def test_combined_page_independent_metrics_and_controls(qtbot, camera, tmp_path):
    alarm = AlarmManager(sound_path=tmp_path / "alarm.wav")
    alarm.initialize()
    action_eng = ActionEngine(cursor_enabled=False)
    logger = EventLogger()

    page = CombinedPage(
        camera,
        alarm_manager=alarm,
        action_engine=action_eng,
        event_logger=logger,
    )
    qtbot.addWidget(page)

    page._btn_toggle.click()
    assert page._active is True

    page.update_metrics(
        {"ear": 0.295, "state": "open", "closure_count": 1, "alarm_active": False},
        {"label": "thumbs_up", "confidence": 0.88, "action": "confirm"},
    )
    assert page._card_ear._value.text() == "0.295"
    assert page._card_eye_state._value.text() == "OPEN"
    assert page._card_gesture._value.text() == "thumbs_up"
    assert page._card_action._value.text() == "confirm"

    page._btn_estop.click()
    assert action_eng.is_stopped is True

    page._btn_toggle.click()
    assert page._active is False
    page.close_resources()


def test_settings_page_model_selector_and_save(qtbot, tmp_path):
    cfg_copy = tmp_path / "settings.json"
    orig_cfg = Path(__file__).resolve().parent.parent / "config" / "settings.json"
    shutil.copy2(orig_cfg, cfg_copy)

    action_eng = ActionEngine(cursor_enabled=False)
    gesture_eng = GestureEngine(
        mode="pretrained",
        pretrained_model_path=settings.abs_path("models/gesture_recognizer.task"),
        custom_bundle_path=tmp_path / "missing.pkl",
    )
    gesture_eng.load()

    page = SettingsPage(
        action_engine=action_eng,
        gesture_engine=gesture_eng,
        settings_path=cfg_copy,
    )
    qtbot.addWidget(page)
    page.show()

    # Cursor control defaults to OFF
    assert page._chk_cursor.isChecked() is False
    assert page._combo_gesture_model.currentData() == "pretrained"

    # Switch to custom shows missing model warning inline
    idx_custom = page._combo_gesture_model.findData("custom")
    page._combo_gesture_model.setCurrentIndex(idx_custom)
    assert page._model_warn_lbl.isVisible() is True

    # Switch back to pretrained and save
    idx_pre = page._combo_gesture_model.findData("pretrained")
    page._combo_gesture_model.setCurrentIndex(idx_pre)
    assert page._model_warn_lbl.isVisible() is False

    saved_signals = []
    page.settings_saved.connect(saved_signals.append)
    page._btn_save.click()

    assert len(saved_signals) == 1
    persisted = json.loads(cfg_copy.read_text(encoding="utf-8"))
    assert persisted["models"]["gesture_mode"] == "pretrained"
    assert persisted["gesture"]["cursor_enabled"] is False
    gesture_eng.close()


def test_all_pages_and_no_placeholders_in_main_window(qtbot, camera, tmp_path):
    alarm = AlarmManager(sound_path=tmp_path / "alarm.wav")
    alarm.initialize()
    win = MainWindow(camera, alarm)
    qtbot.addWidget(win)
    win.show()

    assert isinstance(win._pages["about"], AboutPage)
    for lbl in win._pages["about"].findChildren(QLabel):
        assert "Coming in Batch 2" not in lbl.text()

    # Log a sample event and verify HistoryPage shows it on switch
    win._event_logger.log("gesture", "open_palm -> toggle_pause")
    win._sidebar._buttons["history"].click()
    assert win._pages["history"]._table.rowCount() >= 1

    # Switch through Gesture Control & Combined Mode and run live frame tick
    win._sidebar._buttons["gesture"].click()
    g_page = win._pages["gesture"]
    g_page._on_start()
    qtbot.waitUntil(lambda: g_page._tick() is None and camera.status.name in ("RUNNING", "CONNECTED"), timeout=3000)
    for _ in range(3):
        qtbot.wait(40)
        g_page._tick()
    g_page._on_stop_feed()

    win._sidebar._buttons["combined"].click()
    c_page = win._pages["combined"]
    c_page._btn_toggle.click()
    for _ in range(3):
        qtbot.wait(40)
        c_page._tick()
    assert "Eye Branch:" in c_page._branch_eye_lbl.text()
    assert "Gesture Branch:" in c_page._branch_gest_lbl.text()
    c_page._btn_toggle.click()

    win.close()
