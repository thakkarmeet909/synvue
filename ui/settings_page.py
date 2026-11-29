"""Settings page — configure Eye Alert, Gesture model/mappings, and Alarm."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QVBoxLayout, QWidget,
)

from src.action_engine import Action, ActionEngine, DEFAULT_MAPPING
from src.config import settings

log = logging.getLogger(__name__)

BG_SURFACE = "#FFFFFF"
BORDER     = "#E2E2D9"
SEC_TEXT   = "#6C726B"
DARK_TEXT  = "#252923"
PRIMARY    = "#245B45"
ACCENT     = "#2E7D57"
WARNING    = "#C66A36"


class SettingsPage(QWidget):
    settings_saved = Signal(dict)

    _MODE_PRETRAINED_LABEL = "Pretrained (MediaPipe GestureRecognizer)"
    _MODE_CUSTOM_LABEL     = "Custom (Trained sklearn model)"

    def __init__(
        self,
        action_engine: Optional[ActionEngine] = None,
        gesture_engine=None,
        settings_path: Optional[Path] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._engine = action_engine
        self._gesture_engine = gesture_engine
        self._root_dir = Path(__file__).resolve().parent.parent
        self._settings_path = settings_path or (self._root_dir / "config" / "settings.json")
        self._build_ui()
        self._load_values()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        title = QLabel("Settings")
        title.setStyleSheet(f"color:{DARK_TEXT}; font-size:18px; font-weight:700;")
        root.addWidget(title)

        grid = QGridLayout()
        grid.setSpacing(16)

        # ── Group 1: Eye Alert ─────────────────────────────────────────────
        grp_eye = QGroupBox("Eye Alert Configuration")
        grp_eye.setStyleSheet(
            f"QGroupBox{{background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px; font-weight:700; padding-top:16px; margin-top:8px;}}"
            f"QGroupBox::title{{subcontrol-origin: margin; left: 10px; padding: 0 4px; color:{DARK_TEXT};}}"
        )
        l_eye = QFormLayout(grp_eye)
        l_eye.setContentsMargins(14, 16, 14, 14)

        self._spin_closure_sec = QDoubleSpinBox()
        self._spin_closure_sec.setRange(0.5, 10.0)
        self._spin_closure_sec.setSingleStep(0.5)
        l_eye.addRow("Closure Duration (s):", self._spin_closure_sec)

        self._spin_ear_thresh = QDoubleSpinBox()
        self._spin_ear_thresh.setRange(0.10, 0.35)
        self._spin_ear_thresh.setSingleStep(0.01)
        self._spin_ear_thresh.setDecimals(2)
        l_eye.addRow("EAR Threshold:", self._spin_ear_thresh)

        grid.addWidget(grp_eye, 0, 0)

        # ── Group 2: Alarm ─────────────────────────────────────────────────
        grp_alarm = QGroupBox("Alarm Sound")
        grp_alarm.setStyleSheet(
            f"QGroupBox{{background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px; font-weight:700; padding-top:16px; margin-top:8px;}}"
            f"QGroupBox::title{{subcontrol-origin: margin; left: 10px; padding: 0 4px; color:{DARK_TEXT};}}"
        )
        l_alarm = QFormLayout(grp_alarm)
        l_alarm.setContentsMargins(14, 16, 14, 14)

        self._spin_volume = QDoubleSpinBox()
        self._spin_volume.setRange(0.0, 1.0)
        self._spin_volume.setSingleStep(0.05)
        self._spin_volume.setDecimals(2)
        l_alarm.addRow("Alarm Volume (0–1):", self._spin_volume)

        grid.addWidget(grp_alarm, 0, 1)

        # ── Group 3: Gesture Recognition & Action Mapping ──────────────────
        grp_gest = QGroupBox("Gesture Recognition & Action Mapping")
        grp_gest.setStyleSheet(
            f"QGroupBox{{background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px; font-weight:700; padding-top:16px; margin-top:8px;}}"
            f"QGroupBox::title{{subcontrol-origin: margin; left: 10px; padding: 0 4px; color:{DARK_TEXT};}}"
        )
        l_gest = QVBoxLayout(grp_gest)
        l_gest.setContentsMargins(14, 16, 14, 14)

        model_form = QFormLayout()
        self._combo_gesture_model = QComboBox()
        self._combo_gesture_model.addItem(self._MODE_PRETRAINED_LABEL, "pretrained")
        self._combo_gesture_model.addItem(self._MODE_CUSTOM_LABEL, "custom")
        self._combo_gesture_model.currentIndexChanged.connect(self._on_model_selection_changed)
        model_form.addRow("Gesture Model:", self._combo_gesture_model)
        l_gest.addLayout(model_form)

        self._model_warn_lbl = QLabel("")
        self._model_warn_lbl.setWordWrap(True)
        self._model_warn_lbl.setStyleSheet(f"color:{WARNING}; font-size:11px; font-weight:600;")
        self._model_warn_lbl.setVisible(False)
        l_gest.addWidget(self._model_warn_lbl)

        l_gest.addSpacing(4)
        self._chk_cursor = QCheckBox("Enable Cursor Control (Pointing & Pinch Click)")
        self._chk_cursor.setStyleSheet(f"font-weight:600; color:{DARK_TEXT};")
        self._chk_cursor.clicked.connect(self._on_cursor_clicked)
        self._chk_cursor.toggled.connect(self._on_cursor_toggled)
        l_gest.addWidget(self._chk_cursor)

        l_gest.addSpacing(6)
        mapping_form = QFormLayout()

        self._combo_map: dict[str, QComboBox] = {}
        target_gestures = ["open_palm", "thumbs_up", "two_fingers", "fist", "pointing", "pinch"]
        actions = [a.value for a in Action]

        for gest in target_gestures:
            cb = QComboBox()
            cb.addItems(actions)
            default_act = DEFAULT_MAPPING.get(gest, Action.NONE.value)
            cb.setCurrentText(default_act)
            mapping_form.addRow(f"{gest.replace('_', ' ').title()}:", cb)
            self._combo_map[gest] = cb

        l_gest.addLayout(mapping_form)
        grid.addWidget(grp_gest, 1, 0, 1, 2)

        root.addLayout(grid)

        # Bottom row: Save button & notification
        bot_row = QHBoxLayout()
        self._btn_save = QPushButton("💾  Save All Settings")
        self._btn_save.setStyleSheet(
            f"background:{PRIMARY}; color:#FFF; border:none; border-radius:5px; padding:8px 20px; font-weight:600;"
        )
        self._btn_save.clicked.connect(self._on_save)
        bot_row.addWidget(self._btn_save)

        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet(f"color:{ACCENT}; font-weight:600; font-size:12px;")
        bot_row.addWidget(self._status_lbl)
        bot_row.addStretch()

        root.addLayout(bot_row)
        root.addStretch()

    def _selected_gesture_mode(self) -> str:
        data = self._combo_gesture_model.currentData()
        return str(data) if data in ("pretrained", "custom") else "pretrained"

    @Slot(int)
    def _on_model_selection_changed(self, _idx: int) -> None:
        mode = self._selected_gesture_mode()
        engine_bundle = getattr(self._gesture_engine, "_custom_path", None)
        custom_bundle = Path(engine_bundle) if engine_bundle else (
            self._root_dir / settings.models.get("custom_gesture_bundle", "models/gesture_model.pkl")
        )
        if mode == "custom" and not custom_bundle.exists():
            self._model_warn_lbl.setText(
                f"Warning: Custom bundle ({custom_bundle.name}) does not exist yet. "
                "Collect samples with scripts/collect_gestures.py and run scripts/train_gesture.py first."
            )
            self._model_warn_lbl.setVisible(True)
        else:
            self._model_warn_lbl.setVisible(False)

    def _load_values(self) -> None:
        try:
            with open(self._settings_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            eye = data.get("eye_alert", {})
            self._spin_closure_sec.setValue(float(eye.get("closure_threshold_sec", 2.0)))
            self._spin_ear_thresh.setValue(float(eye.get("ear_threshold", 0.22)))

            alarm = data.get("alarm", {})
            self._spin_volume.setValue(float(alarm.get("volume", 0.85)))

            models = data.get("models", {})
            g_mode = models.get("gesture_mode", "pretrained")
            idx = self._combo_gesture_model.findData(g_mode)
            if idx >= 0:
                self._combo_gesture_model.setCurrentIndex(idx)
            self._on_model_selection_changed(self._combo_gesture_model.currentIndex())

            gest_cfg = data.get("gesture", {})
            self._chk_cursor.setChecked(bool(gest_cfg.get("cursor_enabled", False)))

            saved_map = gest_cfg.get("action_mapping", {})
            for gest, cb in self._combo_map.items():
                act = saved_map.get(gest, DEFAULT_MAPPING.get(gest, Action.NONE.value))
                if cb.findText(act) >= 0:
                    cb.setCurrentText(act)
        except Exception as exc:
            log.warning("Could not read settings.json: %s", exc)

    @Slot(bool)
    def _on_cursor_clicked(self, checked: bool) -> None:
        if checked:
            reply = QMessageBox.question(
                self,
                "Enable Cursor Control",
                "Cursor control allows Pointing and Pinch gestures to trigger cursor-mode actions.\n"
                "Enable cursor control?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self._chk_cursor.setChecked(False)

    @Slot(bool)
    def _on_cursor_toggled(self, checked: bool) -> None:
        if self._engine:
            self._engine.set_cursor_enabled(checked)

    @Slot()
    def _on_save(self) -> None:
        try:
            with open(self._settings_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}

        data.setdefault("eye_alert", {})
        data["eye_alert"]["closure_threshold_sec"] = self._spin_closure_sec.value()
        data["eye_alert"]["ear_threshold"] = self._spin_ear_thresh.value()

        data.setdefault("alarm", {})
        data["alarm"]["volume"] = self._spin_volume.value()

        selected_mode = self._selected_gesture_mode()
        data.setdefault("models", {})
        data["models"]["gesture_mode"] = selected_mode

        new_map = {gest: cb.currentText() for gest, cb in self._combo_map.items()}
        data.setdefault("gesture", {})
        data["gesture"]["cursor_enabled"] = self._chk_cursor.isChecked()
        data["gesture"]["action_mapping"] = new_map

        with open(self._settings_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        settings.reload()

        if self._engine:
            self._engine.update_mapping(new_map)
            self._engine.set_cursor_enabled(self._chk_cursor.isChecked())

        if self._gesture_engine:
            ok = self._gesture_engine.set_mode(selected_mode)
            if not ok:
                self._model_warn_lbl.setText(f"Warning: {self._gesture_engine.last_error}")
                self._model_warn_lbl.setVisible(True)
            else:
                self._model_warn_lbl.setVisible(False)

        self.settings_saved.emit(data)
        self._status_lbl.setText("✓ Settings saved successfully.")
        QTimer.singleShot(2500, lambda: self._status_lbl.setText(""))

