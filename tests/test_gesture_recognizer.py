"""Unit tests for PretrainedGestureRecognizer, pinch detection, and GestureEngine."""
from __future__ import annotations

import numpy as np
import pytest

from src.config import settings
from src.gesture_model import GestureEngine, GestureResult, TemporalGestureSmoother, UNKNOWN
from src.gesture_recognizer import (
    MEDIAPIPE_TO_SYNVUE,
    PretrainedGestureRecognizer,
    detect_pinch,
    map_mediapipe_label,
)
from src.hand_landmarks import HandResult

GESTURE_TASK = settings.abs_path(
    settings.models.get("gesture_recognizer", "models/gesture_recognizer.task")
)
HAND_TASK = settings.abs_path(
    settings.models.get("hand_landmarker", "models/hand_landmarker.task")
)


def _synthetic_hand(
    thumb_tip=(0.50, 0.40, 0.0),
    index_tip=(0.51, 0.41, 0.0),
    middle_tip=(0.55, 0.20, 0.0),
    ring_tip=(0.60, 0.25, 0.0),
) -> list[tuple[float, float, float]]:
    """Create 21-point hand landmarks with wrist (0) at (0.5, 0.8) and mid MCP (9) at (0.5, 0.5)."""
    pts = [(0.5, 0.65, 0.0) for _ in range(21)]
    pts[0] = (0.5, 0.8, 0.0)   # wrist
    pts[9] = (0.5, 0.5, 0.0)   # middle MCP -> palm_scale = 0.30
    pts[4] = thumb_tip
    pts[8] = index_tip
    pts[12] = middle_tip
    pts[16] = ring_tip
    return pts


class TestLabelMapping:
    def test_required_mappings(self):
        assert map_mediapipe_label("Closed_Fist") == "fist"
        assert map_mediapipe_label("Open_Palm") == "open_palm"
        assert map_mediapipe_label("Pointing_Up") == "pointing"
        assert map_mediapipe_label("Thumb_Up") == "thumbs_up"
        assert map_mediapipe_label("Victory") == "two_fingers"
        assert map_mediapipe_label("None") == UNKNOWN

    def test_unmapped_returns_unknown(self):
        assert map_mediapipe_label("ILoveYou") == UNKNOWN
        assert map_mediapipe_label("SomethingElse") == UNKNOWN
        assert set(MEDIAPIPE_TO_SYNVUE.keys()) >= {
            "Closed_Fist",
            "Open_Palm",
            "Pointing_Up",
            "Thumb_Up",
            "Victory",
        }


class TestPinchDetection:
    def test_pinch_detected_when_tips_close(self):
        lm = _synthetic_hand(thumb_tip=(0.50, 0.42, 0.0), index_tip=(0.52, 0.43, 0.0))
        is_pinch, conf = detect_pinch(lm)
        assert is_pinch is True
        assert 0.65 <= conf <= 1.0

    def test_pinch_not_detected_when_tips_far(self):
        lm = _synthetic_hand(thumb_tip=(0.30, 0.55, 0.0), index_tip=(0.55, 0.20, 0.0))
        is_pinch, conf = detect_pinch(lm)
        assert is_pinch is False
        assert conf == 0.0

    def test_closed_fist_curled_not_misclassified_as_pinch(self):
        # Even if thumb and index tips happen to lie close inside a curled fist,
        # curled middle/ring fingers under Closed_Fist must prevent pinch override.
        lm = _synthetic_hand(
            thumb_tip=(0.50, 0.62, 0.0),
            index_tip=(0.51, 0.63, 0.0),
            middle_tip=(0.52, 0.65, 0.0),
            ring_tip=(0.54, 0.66, 0.0),
        )
        is_pinch, _ = detect_pinch(lm, mp_category="Closed_Fist")
        assert is_pinch is False

    def test_degenerate_landmarks_safe(self):
        assert detect_pinch([]) == (False, 0.0)
        assert detect_pinch([(0.0, 0.0, 0.0)] * 21) == (False, 0.0)


class TestPretrainedGestureRecognizer:
    def test_missing_model_fails_gracefully(self, tmp_path):
        rec = PretrainedGestureRecognizer(tmp_path / "does_not_exist.task")
        assert rec.load() is False
        assert rec.is_loaded is False

    def test_lifecycle_on_blank_image(self):
        rec = PretrainedGestureRecognizer(GESTURE_TASK)
        assert rec.is_loaded is False
        assert rec.load() is True
        assert rec.is_loaded is True

        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        g_res, h_res = rec.recognize_with_landmarks(blank)
        assert isinstance(g_res, GestureResult)
        assert isinstance(h_res, HandResult)
        assert g_res.label == UNKNOWN
        assert h_res.detected is False
        assert g_res.latency_ms >= 0.0

        rec.close()
        assert rec.is_loaded is False


class TestTemporalSmootherAndEngine:
    def test_fake_clock_smoothing(self):
        t = [0.0]
        smoother = TemporalGestureSmoother(
            smooth_window=5, stable_duration_sec=0.4, clock=lambda: t[0]
        )
        raw = GestureResult(label="open_palm", confidence=0.9, valid=True)

        # At t=0.0 and t=0.2, not yet >= 0.4s -> UNKNOWN
        assert smoother.update(raw).label == UNKNOWN
        t[0] = 0.2
        assert smoother.update(raw).label == UNKNOWN
        t[0] = 0.45
        assert smoother.update(raw).label == "open_palm"

        smoother.reset()
        t[0] = 1.0
        assert smoother.update(raw).label == UNKNOWN

    def test_engine_pretrained_and_custom_switch(self, tmp_path):
        engine = GestureEngine(
            mode="pretrained",
            pretrained_model_path=GESTURE_TASK,
            hand_model_path=HAND_TASK,
            custom_bundle_path=tmp_path / "missing_custom.pkl",
        )
        assert engine.load() is True
        assert engine.mode == "pretrained"

        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        raw, stable, hand = engine.process_frame(blank)
        assert raw.label == UNKNOWN
        assert stable.label == UNKNOWN
        assert hand.detected is False

        # Switching to missing custom bundle fails gracefully without crashing
        assert engine.set_mode("custom") is False
        assert engine.is_loaded is False
        assert "not trained" in engine.last_error.lower()

        # Switching back to pretrained works
        assert engine.set_mode("pretrained") is True
        assert engine.is_loaded is True
        engine.close()
