"""SYNVUE — application entry point.

Usage:
    python app.py

First-run: downloads MediaPipe .task models if missing.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# ---- Logging setup --------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("synvue.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("synvue.app")


def check_models() -> bool:
    """Download missing MediaPipe .task files.  Returns True if ready."""
    from src.model_downloader import ensure_models
    try:
        log.info("Checking MediaPipe models …")
        ensure_models()
        return True
    except Exception as exc:
        log.error("Model download failed: %s", exc)
        return False


def main() -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox
    from PySide6.QtCore import Qt

    app = QApplication(sys.argv)
    app.setApplicationName("SYNVUE")
    app.setOrganizationName("SYNVUE")
    app.setApplicationVersion("0.1.0")

    # Apply global stylesheet via main_window
    from ui.main_window import _apply_global_style
    _apply_global_style(app)

    # First-run model check (blocking startup dialog-free version)
    models_ok = check_models()
    if not models_ok:
        QMessageBox.warning(
            None, "SYNVUE — Model Download Failed",
            "Could not download MediaPipe models.\n"
            "Check your internet connection and restart the app.\n"
            "The application will start in limited mode.",
        )

    # Camera service
    from src.config import settings
    from src.camera import CameraService
    cam_cfg = settings.camera
    camera = CameraService(
        device_index=cam_cfg.get("device_index", 0),
        width=cam_cfg.get("width", 640),
        height=cam_cfg.get("height", 480),
        target_fps=cam_cfg.get("fps", 30),
        mirror=cam_cfg.get("mirror_preview", True),
        queue_maxsize=cam_cfg.get("queue_maxsize", 2),
        test_video=cam_cfg.get("test_video") or None,
    )

    # Alarm manager
    from src.alarm_manager import AlarmManager
    alarm_cfg = settings.alarm
    alarm = AlarmManager(
        sound_path=settings.abs_path(alarm_cfg.get("sound_file", "assets/alarm.wav")),
        volume=alarm_cfg.get("volume", 0.85),
    )
    alarm.initialize()

    # Main window
    from ui.main_window import MainWindow
    window = MainWindow(camera, alarm)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
