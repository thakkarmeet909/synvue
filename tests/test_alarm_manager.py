"""Unit tests for src/alarm_manager.py (PySide6 QtMultimedia audio + visual fallback)."""
from __future__ import annotations

import time
import wave
from pathlib import Path
import pytest
from PySide6.QtWidgets import QApplication

from src.alarm_manager import AlarmManager, _generate_alarm_wav


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_generate_alarm_wav_creates_valid_wav(tmp_path):
    wav_path = tmp_path / "test_alarm.wav"
    assert not wav_path.exists()
    _generate_alarm_wav(wav_path)
    assert wav_path.exists()

    with wave.open(str(wav_path), "r") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 22050
        assert wf.getnframes() > 0


def test_alarm_manager_initialization(qapp, tmp_path):
    wav_path = tmp_path / "alarm.wav"
    alarm = AlarmManager(sound_path=wav_path, volume=0.75)
    ok = alarm.initialize()
    assert ok is True
    assert alarm.audio_ok is True
    assert alarm.volume == pytest.approx(0.75)
    assert alarm.is_active is False
    assert alarm.visual_fallback_active is False


def test_alarm_manager_trigger_and_stop(qapp, tmp_path):
    wav_path = tmp_path / "alarm.wav"
    alarm = AlarmManager(sound_path=wav_path)
    alarm.initialize()

    # Trigger alarm
    alarm.trigger(reason="sustained_closure_test")
    assert alarm.is_active is True
    assert alarm.trigger_reason == "sustained_closure_test"
    assert alarm.trigger_time is not None
    first_trigger_time = alarm.trigger_time

    # Idempotent trigger
    time.sleep(0.01)
    alarm.trigger(reason="second_call")
    assert alarm.is_active is True
    assert alarm.trigger_time == first_trigger_time  # Unchanged

    # Stop alarm
    alarm.stop()
    assert alarm.is_active is False
    assert alarm.trigger_time is None
    assert alarm.trigger_reason == ""
    assert alarm.visual_fallback_active is False


def test_alarm_manager_test_beep(qapp, tmp_path):
    wav_path = tmp_path / "alarm.wav"
    alarm = AlarmManager(sound_path=wav_path)
    alarm.initialize()
    # Test beep should not crash
    alarm.test_beep()
    assert alarm.is_active is False


def test_alarm_manager_volume_clamping(qapp, tmp_path):
    wav_path = tmp_path / "alarm.wav"
    alarm = AlarmManager(sound_path=wav_path, volume=1.5)
    assert alarm.volume == 1.0

    alarm.set_volume(-0.5)
    assert alarm.volume == 0.0

    alarm.set_volume(0.6)
    assert alarm.volume == pytest.approx(0.6)


def test_alarm_manager_visual_fallback_on_failure(qapp, tmp_path):
    # Pass a path to a non-existent directory that cannot be written or invalid file
    bad_wav = tmp_path / "bad.wav"
    # Write invalid data so QSoundEffect fails to parse audio
    bad_wav.write_bytes(b"NOT_A_VALID_WAV_HEADER")

    alarm = AlarmManager(sound_path=bad_wav)
    ok = alarm.initialize()
    assert ok is False
    assert alarm.audio_ok is False
    assert alarm.visual_fallback_active is False

    # Trigger should activate visual fallback without raising an error
    alarm.trigger(reason="test_fallback")
    assert alarm.is_active is True
    assert alarm.visual_fallback_active is True

    # Stop resets visual fallback
    alarm.stop()
    assert alarm.is_active is False
    assert alarm.visual_fallback_active is False
