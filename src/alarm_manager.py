"""Alarm sound manager using PySide6 QtMultimedia.

Non-blocking.  Uses QSoundEffect for loopable WAV playback.
Falls back to a visible visual flag if audio fails.
"""
from __future__ import annotations

import logging
import struct
import wave
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


def _generate_alarm_wav(path: Path) -> None:
    """Write a simple 880 Hz beep WAV if the alarm file is missing."""
    import math
    sample_rate = 22050
    duration_sec = 0.8
    frequency = 880.0
    n_samples = int(sample_rate * duration_sec)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            t = i / sample_rate
            # Sine with fade-out envelope
            env = 1.0 - (i / n_samples)
            val = int(32767 * env * math.sin(2 * math.pi * frequency * t))
            wf.writeframes(struct.pack("<h", val))
    log.info("Generated alarm WAV: %s", path)


def _infinite_loop_val() -> int:
    """Return integer constant for infinite loop in QSoundEffect."""
    try:
        from PySide6.QtMultimedia import QSoundEffect
        if hasattr(QSoundEffect, "Loop"):
            return int(QSoundEffect.Loop.Infinite.value)
        if hasattr(QSoundEffect, "Infinite"):
            val = QSoundEffect.Infinite
            return int(val.value if hasattr(val, "value") else val)
    except Exception:
        pass
    return -2


class AlarmManager:
    """PySide6 audio alarm.  Must be initialised after QApplication exists."""

    def __init__(self, sound_path: str | Path, volume: float = 0.85) -> None:
        self._sound_path = Path(sound_path)
        self._volume = max(0.0, min(1.0, volume))
        self._sound = None          # QSoundEffect
        self._player = None         # QMediaPlayer fallback
        self._audio_ok = False
        self._alarm_active = False
        self._visual_fallback = False
        self._trigger_time: Optional[float] = None
        self._trigger_reason: str = ""

    def initialize(self) -> bool:
        """Set up QSoundEffect.  Call after QApplication is created."""
        # Ensure alarm WAV exists
        if not self._sound_path.exists():
            try:
                _generate_alarm_wav(self._sound_path)
            except Exception as exc:
                log.error("Could not generate alarm WAV: %s", exc)

        try:
            from PySide6.QtMultimedia import QSoundEffect
            from PySide6.QtCore import QUrl
            from PySide6.QtWidgets import QApplication

            if QApplication.instance() is None:
                raise RuntimeError("QApplication must exist before AlarmManager initialization")

            self._sound = QSoundEffect()
            self._sound.setSource(QUrl.fromLocalFile(str(self._sound_path.resolve())))
            self._sound.setVolume(self._volume)
            self._sound.setLoopCount(_infinite_loop_val())

            # Wait briefly for the source to load
            deadline = time.monotonic() + 2.0
            while self._sound.status() not in (
                QSoundEffect.Status.Ready, QSoundEffect.Status.Error
            ) and time.monotonic() < deadline:
                app_inst = QApplication.instance()
                if app_inst is not None:
                    app_inst.processEvents()
                time.sleep(0.02)

            if self._sound.status() == QSoundEffect.Status.Error:
                raise RuntimeError("QSoundEffect failed to load audio")

            self._audio_ok = True
            self._visual_fallback = False
            log.info("AlarmManager audio ready: %s", self._sound_path)
            return True
        except Exception as exc:
            log.warning("Audio init failed (%s); using visual fallback only.", exc)
            self._audio_ok = False
            self._visual_fallback = True
            return False

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def trigger(self, reason: str = "prolonged_closure") -> None:
        """Start the alarm (idempotent — safe to call every frame)."""
        if self._alarm_active:
            return
        self._alarm_active = True
        self._trigger_time = time.monotonic()
        self._trigger_reason = reason
        if self._audio_ok and self._sound:
            self._sound.setLoopCount(_infinite_loop_val())
            self._sound.play()
        self._visual_fallback = not self._audio_ok
        log.info("Alarm triggered: reason='%s' (visual_fallback=%s)", reason, self._visual_fallback)

    def stop(self) -> None:
        """Stop and reset the alarm."""
        self._alarm_active = False
        self._trigger_time = None
        self._trigger_reason = ""
        if self._sound and self._sound.isPlaying():
            self._sound.stop()
        self._visual_fallback = False
        log.info("Alarm stopped")

    def test_beep(self) -> None:
        """Play a single non-looping test beep."""
        if self._audio_ok and self._sound:
            self._sound.setLoopCount(1)
            self._sound.play()
        else:
            log.warning("Audio not available for test beep (visual fallback active)")

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, volume))
        if self._sound:
            self._sound.setVolume(self._volume)

    @property
    def volume(self) -> float:
        return self._volume

    @property
    def is_active(self) -> bool:
        return self._alarm_active

    @property
    def trigger_time(self) -> Optional[float]:
        return self._trigger_time

    @property
    def trigger_reason(self) -> str:
        return self._trigger_reason

    @property
    def visual_fallback_active(self) -> bool:
        return self._visual_fallback and self._alarm_active

    @property
    def audio_ok(self) -> bool:
        return self._audio_ok
