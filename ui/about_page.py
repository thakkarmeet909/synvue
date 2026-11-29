"""About page — system overview, model provenance, privacy, and safety disclaimers."""
from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

BG_SURFACE = "#FFFFFF"
BORDER     = "#E2E2D9"
SEC_TEXT   = "#6C726B"
DARK_TEXT  = "#252923"
PRIMARY    = "#245B45"


def _make_card(title_text: str, body_text: str) -> QFrame:
    card = QFrame()
    card.setStyleSheet(
        f"background:{BG_SURFACE}; border:1px solid {BORDER}; border-radius:8px;"
    )
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(6)

    t = QLabel(title_text)
    t.setStyleSheet(f"color:{PRIMARY}; font-size:14px; font-weight:700;")
    b = QLabel(body_text)
    b.setWordWrap(True)
    b.setStyleSheet(f"color:{DARK_TEXT}; font-size:12px;")

    layout.addWidget(t)
    layout.addWidget(b)
    return card


class AboutPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        title = QLabel("About SYNVUE")
        title.setStyleSheet(f"color:{DARK_TEXT}; font-size:18px; font-weight:700;")
        root.addWidget(title)

        root.addWidget(
            _make_card(
                "Dual-Branch Real-Time Computer Vision",
                "SYNVUE runs prolonged eye-closure alerting and contactless hand-gesture recognition "
                "on completely independent inference branches over local CPU hardware. Tracking loss or "
                "occlusion in one branch never blocks, crashes, or resets the other.",
            )
        )
        root.addWidget(
            _make_card(
                "Model Attribution & Switchable Gesture Backends",
                "• Default Gesture Recognizer: Pretrained Google MediaPipe Tasks GestureRecognizer "
                "(models/gesture_recognizer.task — pretrained externally, not trained by us), mapped to "
                "fist, open_palm, pointing, thumbs_up, two_fingers, plus geometric thumb-index pinch.\n"
                "• Optional Custom Classifier: Scikit-learn tabular model trained on your own 63-D "
                "wrist-normalized landmarks via scripts/collect_gestures.py and scripts/train_gesture.py.\n"
                "• Landmark Backbones: MediaPipe FaceLandmarker (478 landmarks) and HandLandmarker (21 landmarks).",
            )
        )
        root.addWidget(
            _make_card(
                "Safety, Privacy & Limitations",
                "• All video processing runs locally; camera footage is never uploaded or saved by default.\n"
                "• Face tracking loss transitions to TRACKING_LOST and is never counted as eyes closed.\n"
                "• Experimental eye-closure thresholds (1.0s / 1.5s / 2.0s) are not a medical diagnosis of drowsiness.\n"
                "• Gesture cursor control is OFF by default, actions obey a strict allowlist + cooldowns, "
                "and Emergency Stop halts all gesture actions immediately.",
            )
        )
        root.addStretch()
