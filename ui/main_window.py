"""SYNVUE main window — PySide6 desktop UI.

Layout:
  Left sidebar (navigation)
  Top header (wordmark + status)
  Central stacked widget (pages)
  Right/bottom status panel
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QFont, QIcon, QColor
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSizePolicy, QStackedWidget,
    QVBoxLayout, QWidget, QFrame, QMessageBox,
)

from src.config import settings
from src.camera import CameraService, CameraStatus
from src.action_engine import ActionEngine, DEFAULT_MAPPING
from src.event_logger import EventLogger
from src.gesture_model import GestureEngine

log = logging.getLogger(__name__)

# ---- Palette ----------------------------------------------------------------
BG_MAIN    = "#F7F5EF"
BG_SURFACE = "#FFFFFF"
BG_SIDEBAR = "#1E4D3A"
PRIMARY    = "#245B45"
DARK_TEXT  = "#252923"
SEC_TEXT   = "#6C726B"
BORDER     = "#E2E2D9"
WARNING    = "#C66A36"
SOFT_GREEN = "#E8EFE8"
ACCENT     = "#2E7D57"

SIDEBAR_WIDTH = 200
HEADER_HEIGHT = 52


def _apply_global_style(app: QApplication) -> None:
    app.setStyleSheet(f"""
        QMainWindow, QWidget {{
            background-color: {BG_MAIN};
            color: {DARK_TEXT};
            font-family: 'Segoe UI', Arial, sans-serif;
            font-size: 13px;
        }}
        QFrame#sidebar {{
            background-color: {BG_SIDEBAR};
            border: none;
        }}
        QFrame#header {{
            background-color: {BG_SURFACE};
            border-bottom: 1px solid {BORDER};
        }}
        QPushButton.nav_btn {{
            background-color: transparent;
            color: #B8C9C1;
            border: none;
            border-radius: 6px;
            padding: 9px 16px;
            text-align: left;
            font-size: 13px;
        }}
        QPushButton.nav_btn:hover {{
            background-color: rgba(255,255,255,0.10);
            color: #FFFFFF;
        }}
        QPushButton.nav_btn[active=true] {{
            background-color: {ACCENT};
            color: #FFFFFF;
            font-weight: 600;
        }}
        QPushButton.action_btn {{
            background-color: {PRIMARY};
            color: #FFFFFF;
            border: none;
            border-radius: 5px;
            padding: 7px 18px;
            font-weight: 600;
        }}
        QPushButton.action_btn:hover {{
            background-color: {ACCENT};
        }}
        QPushButton.action_btn:disabled {{
            background-color: {BORDER};
            color: {SEC_TEXT};
        }}
        QPushButton.warning_btn {{
            background-color: {WARNING};
            color: #FFFFFF;
            border: none;
            border-radius: 5px;
            padding: 7px 18px;
            font-weight: 600;
        }}
        QPushButton.warning_btn:hover {{
            background-color: #A0522A;
        }}
        QLabel.section_title {{
            color: {DARK_TEXT};
            font-size: 15px;
            font-weight: 700;
        }}
        QLabel.meta_label {{
            color: {SEC_TEXT};
            font-size: 11px;
        }}
        QFrame.card {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER};
            border-radius: 8px;
        }}
    """)


class SidebarButton(QPushButton):
    def __init__(self, label: str, parent=None):
        super().__init__(label, parent)
        self.setProperty("class", "nav_btn")
        self.setCheckable(False)
        self.setMinimumWidth(SIDEBAR_WIDTH - 20)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_active(self, active: bool) -> None:
        self.setProperty("active", str(active).lower())
        self.style().unpolish(self)
        self.style().polish(self)


class Sidebar(QFrame):
    page_requested = Signal(str)

    _NAV_ITEMS = [
        ("overview",      "Overview"),
        ("eye_alert",     "Eye Alert"),
        ("gesture",       "Gesture Control"),
        ("combined",      "Combined Mode"),
        ("evaluation",    "Model & Evaluation"),
        ("history",       "Event History"),
        ("settings",      "Settings"),
        ("about",         "About"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.setFixedWidth(SIDEBAR_WIDTH)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 20, 10, 20)
        layout.setSpacing(4)

        # Wordmark
        wordmark = QLabel("SYNVUE")
        wordmark.setStyleSheet(
            f"color: #FFFFFF; font-size: 20px; font-weight: 800; "
            f"letter-spacing: 2px; padding: 0 6px 16px 6px;"
        )
        layout.addWidget(wordmark)

        self._buttons: dict[str, SidebarButton] = {}
        for key, label in self._NAV_ITEMS:
            btn = SidebarButton(label)
            btn.clicked.connect(lambda _, k=key: self._on_nav(k))
            layout.addWidget(btn)
            self._buttons[key] = btn

        layout.addStretch()

        version_lbl = QLabel("v0.1.0")
        version_lbl.setStyleSheet(f"color: #6A8A7A; font-size: 10px; padding: 0 6px;")
        layout.addWidget(version_lbl)

        self.set_active("overview")

    def _on_nav(self, key: str) -> None:
        self.set_active(key)
        self.page_requested.emit(key)

    def set_active(self, key: str) -> None:
        for k, btn in self._buttons.items():
            btn.set_active(k == key)


class Header(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("header")
        self.setFixedHeight(HEADER_HEIGHT)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 0, 20, 0)
        layout.setSpacing(16)

        self._mode_label = QLabel("Mode: —")
        self._mode_label.setStyleSheet(f"color: {SEC_TEXT}; font-size: 12px;")

        self._cam_status = QLabel("● Camera: initialising")
        self._cam_status.setStyleSheet(f"color: {SEC_TEXT}; font-size: 12px;")

        layout.addWidget(self._mode_label)
        layout.addStretch()
        layout.addWidget(self._cam_status)

    def set_camera_status(self, status: CameraStatus) -> None:
        colours = {
            CameraStatus.RUNNING:      ("#2E7D57", "Running"),
            CameraStatus.CONNECTED:    ("#2E7D57", "Connected"),
            CameraStatus.PAUSED:       ("#C66A36", "Paused"),
            CameraStatus.DISCONNECTED: ("#C66A36", "Disconnected"),
            CameraStatus.ERROR:        ("#B0413E", "Error"),
            CameraStatus.INITIALIZING: (SEC_TEXT,  "Initialising"),
        }
        color, label = colours.get(status, (SEC_TEXT, status.name))
        self._cam_status.setText(f"● Camera: {label}")
        self._cam_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")

    def set_mode(self, mode: str) -> None:
        self._mode_label.setText(f"Mode: {mode}")


class MainWindow(QMainWindow):
    def __init__(self, camera_service: CameraService, alarm_manager=None):
        super().__init__()
        self._camera = camera_service
        self._alarm = alarm_manager
        self._event_logger = EventLogger()

        gest_cfg = settings.gesture
        self._action_engine = ActionEngine(
            mapping=gest_cfg.get("action_mapping", DEFAULT_MAPPING),
            cursor_enabled=bool(gest_cfg.get("cursor_enabled", False)),
        )
        self._gesture_engine = GestureEngine(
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
            confidence_threshold=float(gest_cfg.get("confidence_threshold", 0.55)),
            smooth_window=int(gest_cfg.get("smooth_window", 7)),
            stable_duration_sec=float(gest_cfg.get("stable_duration_sec", 0.4)),
            pinch_ratio_threshold=float(gest_cfg.get("pinch_ratio_threshold", 0.28)),
        )
        if not self._gesture_engine.load():
            log.warning("Initial gesture engine load incomplete: %s", self._gesture_engine.last_error)

        self.setWindowTitle("SYNVUE — Real-Time CV System")
        self.resize(
            settings.ui.get("window_width", 1280),
            settings.ui.get("window_height", 800),
        )

        # ---- Build layout -------------------------------------------------
        central = QWidget()
        self.setCentralWidget(central)
        root_h = QHBoxLayout(central)
        root_h.setContentsMargins(0, 0, 0, 0)
        root_h.setSpacing(0)

        self._sidebar = Sidebar()
        self._sidebar.page_requested.connect(self._switch_page)
        root_h.addWidget(self._sidebar)

        right_v = QVBoxLayout()
        right_v.setContentsMargins(0, 0, 0, 0)
        right_v.setSpacing(0)

        self._header = Header()
        right_v.addWidget(self._header)

        self._stack = QStackedWidget()
        right_v.addWidget(self._stack)

        root_h.addLayout(right_v)

        # ---- Load pages lazily --------------------------------------------
        self._pages: dict[str, QWidget] = {}
        self._register_pages()
        self._switch_page("overview")

        # ---- Timer for camera status polling ------------------------------
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._poll_camera_status)
        self._status_timer.start(500)

    def _register_pages(self) -> None:
        from ui.overview_page import OverviewPage
        from ui.eye_alert_page import EyeAlertPage
        from ui.gesture_page import GesturePage
        from ui.combined_page import CombinedPage
        from ui.evaluation_page import EvaluationPage
        from ui.history_page import HistoryPage
        from ui.settings_page import SettingsPage
        from ui.about_page import AboutPage

        overview = OverviewPage(self._camera, self._alarm)
        self._stack.addWidget(overview)
        self._pages["overview"] = overview

        eye = EyeAlertPage(self._camera, self._alarm, event_logger=self._event_logger)
        self._stack.addWidget(eye)
        self._pages["eye_alert"] = eye

        gesture = GesturePage(
            self._camera,
            gesture_clf=self._gesture_engine,
            action_engine=self._action_engine,
            event_logger=self._event_logger,
        )
        self._stack.addWidget(gesture)
        self._pages["gesture"] = gesture

        combined = CombinedPage(
            self._camera,
            alarm_manager=self._alarm,
            gesture_engine=self._gesture_engine,
            action_engine=self._action_engine,
            event_logger=self._event_logger,
        )
        self._stack.addWidget(combined)
        self._pages["combined"] = combined

        evaluation = EvaluationPage()
        self._stack.addWidget(evaluation)
        self._pages["evaluation"] = evaluation

        history = HistoryPage(self._event_logger)
        self._stack.addWidget(history)
        self._pages["history"] = history

        settings_page = SettingsPage(
            action_engine=self._action_engine,
            gesture_engine=self._gesture_engine,
        )
        settings_page.settings_saved.connect(self._on_settings_saved)
        self._stack.addWidget(settings_page)
        self._pages["settings"] = settings_page

        about = AboutPage()
        self._stack.addWidget(about)
        self._pages["about"] = about

    @Slot(dict)
    def _on_settings_saved(self, data: dict) -> None:
        eye_cfg = data.get("eye_alert", {})
        self._pages["eye_alert"].apply_settings(eye_cfg)
        self._pages["combined"].apply_settings(eye_cfg)
        if self._alarm and "alarm" in data:
            self._alarm.set_volume(float(data["alarm"].get("volume", 0.85)))
        self._pages["evaluation"].refresh()
        self._pages["gesture"]._check_model()
        self._event_logger.log("system", "Configuration saved & applied")

    def _switch_page(self, key: str) -> None:
        page = self._pages.get(key)
        if page:
            self._stack.setCurrentWidget(page)
        self._header.set_mode(key.replace("_", " ").title())

    @Slot()
    def _poll_camera_status(self) -> None:
        self._header.set_camera_status(self._camera.status)

    def closeEvent(self, event) -> None:
        log.info("Main window closing — stopping camera and detectors")
        self._camera.stop()
        if self._alarm:
            self._alarm.stop()
        self._pages["eye_alert"].close_resources()
        self._pages["combined"].close_resources()
        self._gesture_engine.close()
        event.accept()
