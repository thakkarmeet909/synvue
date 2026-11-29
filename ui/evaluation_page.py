"""Model & Evaluation page — displays trained gesture model performance and test evaluation."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

from src.config import settings

log = logging.getLogger(__name__)

BG_SURFACE = "#FFFFFF"
BORDER     = "#E2E2D9"
SEC_TEXT   = "#6C726B"
DARK_TEXT  = "#252923"
PRIMARY    = "#245B45"
ACCENT     = "#2E7D57"


class EvaluationPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._model_path = Path(__file__).resolve().parent.parent / "models" / "gesture_model.pkl"
        self._test_split_path = Path(__file__).resolve().parent.parent / "data" / "splits" / "test.jsonl"
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header
        top_row = QHBoxLayout()
        title = QLabel("Model & Evaluation")
        title.setStyleSheet(f"color:{DARK_TEXT}; font-size:18px; font-weight:700;")
        top_row.addWidget(title)
        top_row.addStretch()

        self._btn_refresh = QPushButton("⟳  Refresh")
        self._btn_refresh.setStyleSheet(
            f"background:{PRIMARY}; color:#FFF; border:none; border-radius:5px; padding:6px 14px; font-weight:600;"
        )
        self._btn_refresh.clicked.connect(self.refresh)
        top_row.addWidget(self._btn_refresh)
        root.addLayout(top_row)

        # Model Info Banner
        self._meta_box = QFrame()
        self._meta_box.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px;"
        )
        meta_l = QVBoxLayout(self._meta_box)
        meta_l.setContentsMargins(14, 12, 14, 12)
        meta_l.setSpacing(6)

        self._active_mode_lbl = QLabel("")
        self._active_mode_lbl.setWordWrap(True)
        self._active_mode_lbl.setStyleSheet(f"color:{PRIMARY}; font-size:12px; font-weight:600;")
        meta_l.addWidget(self._active_mode_lbl)

        self._meta_lbl = QLabel("Custom Model: Not evaluated yet. Run scripts/train_gesture.py after data collection.")
        self._meta_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:13px; font-weight:600;")
        meta_l.addWidget(self._meta_lbl)
        root.addWidget(self._meta_box)

        # Validation Model Comparison Table
        table_lbl = QLabel("Validation Benchmark Comparison (Held-Out Val Split)")
        table_lbl.setStyleSheet(f"color:{DARK_TEXT}; font-size:14px; font-weight:700; margin-top:6px;")
        root.addWidget(table_lbl)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Algorithm", "Val Accuracy", "Macro F1 Score"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:6px;"
        )
        self._table.setMaximumHeight(220)
        root.addWidget(self._table)

        # Test Split Section
        test_lbl = QLabel("Final Test Split Evaluation")
        test_lbl.setStyleSheet(f"color:{DARK_TEXT}; font-size:14px; font-weight:700; margin-top:8px;")
        root.addWidget(test_lbl)

        test_row = QHBoxLayout()
        self._btn_eval_test = QPushButton("▶  Run Held-Out Test Evaluation")
        self._btn_eval_test.setStyleSheet(
            f"background:{ACCENT}; color:#FFF; border:none; border-radius:5px; padding:7px 16px; font-weight:600;"
        )
        self._btn_eval_test.clicked.connect(self._on_eval_test)
        test_row.addWidget(self._btn_eval_test)
        test_row.addStretch()
        root.addLayout(test_row)

        self._test_output = QTextEdit()
        self._test_output.setReadOnly(True)
        self._test_output.setPlaceholderText("Test evaluation not available yet. Train model and generate splits first.")
        self._test_output.setStyleSheet(
            f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:6px; font-family:'Consolas', monospace; font-size:11px;"
        )
        root.addWidget(self._test_output, stretch=1)

    @Slot()
    def refresh(self) -> None:
        settings.reload()
        active_mode = settings.models.get("gesture_mode", "pretrained")
        if active_mode == "pretrained":
            self._active_mode_lbl.setText(
                "Active Gesture Recognizer: Pretrained MediaPipe Tasks GestureRecognizer "
                "(models/gesture_recognizer.task — pretrained by Google MediaPipe, not trained by us; "
                "+ geometric thumb-index pinch)."
            )
        else:
            self._active_mode_lbl.setText(
                "Active Gesture Recognizer: Custom Scikit-Learn Model (models/gesture_model.pkl)."
            )

        if not self._model_path.exists():
            self._meta_lbl.setText("Custom Model: Not evaluated yet. Run scripts/train_gesture.py after data collection.")
            self._meta_lbl.setStyleSheet(f"color:{SEC_TEXT}; font-size:13px; font-weight:600;")
            self._table.setRowCount(0)
            return

        try:
            import joblib
            bundle = joblib.load(self._model_path)
            ver = bundle.get("version", "v1")
            trained_at = bundle.get("trained_at", "—")
            classes = ", ".join(bundle.get("classes", []))
            selected = bundle.get("model").__class__.__name__

            self._meta_lbl.setText(
                f"Model Version: {ver} | Selected: {selected} | Trained: {trained_at}\nClasses ({bundle.get('feature_dim', 63)} features): {classes}"
            )
            self._meta_lbl.setStyleSheet(f"color:{DARK_TEXT}; font-size:12px; font-weight:600;")

            val_results = bundle.get("val_results", {})
            self._table.setRowCount(len(val_results))

            for row_idx, (name, metrics) in enumerate(val_results.items()):
                item_name = QTableWidgetItem(name)
                acc = metrics.get("accuracy", 0.0)
                f1 = metrics.get("f1_macro", 0.0)
                item_acc = QTableWidgetItem(f"{acc:.4f}")
                item_f1 = QTableWidgetItem(f"{f1:.4f}")

                if name == selected:
                    for itm in (item_name, item_acc, item_f1):
                        itm.setBackground(Qt.GlobalColor.darkGreen)
                        itm.setForeground(Qt.GlobalColor.white)

                self._table.setItem(row_idx, 0, item_name)
                self._table.setItem(row_idx, 1, item_acc)
                self._table.setItem(row_idx, 2, item_f1)
        except Exception as exc:
            self._meta_lbl.setText(f"Error loading model metadata: {exc}")

    @Slot()
    def _on_eval_test(self) -> None:
        if not self._model_path.exists():
            QMessageBox.warning(self, "Evaluation", "Model bundle not found. Train model first.")
            return
        if not self._test_split_path.exists():
            QMessageBox.warning(self, "Evaluation", "Test split not found. Run split_dataset.py first.")
            return

        try:
            import joblib
            from sklearn.metrics import classification_report, accuracy_score
            from src.preprocessing import load_jsonl, records_to_arrays

            bundle = joblib.load(self._model_path)
            model = bundle["model"]
            scaler = bundle.get("scaler")
            le = bundle["label_encoder"]

            records = load_jsonl(self._test_split_path)
            if not records:
                self._test_output.setText("Test split is empty.")
                return

            X_test_raw, y_test_str = records_to_arrays(records)
            X_test = scaler.transform(X_test_raw) if scaler else X_test_raw
            y_test = le.transform(y_test_str)

            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            rep = classification_report(y_test, preds, target_names=le.classes_, zero_division=0)

            out_text = (
                f"=== HELD-OUT TEST EVALUATION REPORT ===\n"
                f"Model: {model.__class__.__name__}\n"
                f"Test Samples: {len(records)}\n"
                f"Accuracy: {acc:.4%}\n\n"
                f"Detailed Classification Report:\n{rep}\n"
            )
            self._test_output.setText(out_text)
        except Exception as exc:
            self._test_output.setText(f"Evaluation error: {exc}")

