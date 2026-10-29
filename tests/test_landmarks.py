"""Unit tests for hand and face landmark detectors and overlay rendering."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.hand_landmarks import HandLandmarkDetector, HandResult, draw_hand_landmarks
from src.face_landmarks import FaceLandmarkDetector, FaceResult, draw_face_landmarks
from src.config import settings

HAND_MODEL = settings.abs_path(settings.models.get("hand_landmarker", "models/hand_landmarker.task"))
FACE_MODEL = settings.abs_path(settings.models.get("face_landmarker", "models/face_landmarker.task"))


class TestLandmarkDetectors:
    def test_hand_detector_lifecycle(self):
        detector = HandLandmarkDetector(HAND_MODEL)
        assert detector.is_loaded is False
        ok = detector.load()
        assert ok is True
        assert detector.is_loaded is True

        # Inference on blank image should not crash
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        res = detector.detect(blank)
        assert isinstance(res, HandResult)
        assert res.detected is False
        assert res.latency_ms >= 0.0

        detector.close()
        assert detector.is_loaded is False

    def test_face_detector_lifecycle(self):
        detector = FaceLandmarkDetector(FACE_MODEL)
        assert detector.is_loaded is False
        ok = detector.load()
        assert ok is True
        assert detector.is_loaded is True

        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        res = detector.detect(blank)
        assert isinstance(res, FaceResult)
        assert res.detected is False

        detector.close()
        assert detector.is_loaded is False


class TestLandmarkDrawOverlays:
    def test_draw_hand_landmarks(self):
        # 21 mock landmarks at center
        mock_lm = [[(0.3, 0.4, 0.0) for _ in range(21)]]
        result = HandResult(detected=True, landmarks=mock_lm, handedness=["Right"])

        img_unmirrored = np.zeros((100, 200, 3), dtype=np.uint8)
        draw_hand_landmarks(img_unmirrored, result, mirrored=False)
        # Point at x = 0.3 * 200 = 60, y = 0.4 * 100 = 40 should have color
        assert np.any(img_unmirrored[40, 60] > 0)

        img_mirrored = np.zeros((100, 200, 3), dtype=np.uint8)
        draw_hand_landmarks(img_mirrored, result, mirrored=True)
        # Point at x = (1.0 - 0.3) * 200 = 140, y = 40 should have color
        assert np.any(img_mirrored[40, 140] > 0)

    def test_draw_face_landmarks(self):
        # 478 mock landmarks
        mock_lm = [(0.2, 0.3, 0.0) for _ in range(478)]
        result = FaceResult(detected=True, landmarks=mock_lm)

        img_unmirrored = np.zeros((100, 200, 3), dtype=np.uint8)
        draw_face_landmarks(img_unmirrored, result, mirrored=False)
        # Point at x = 0.2 * 200 = 40, y = 0.3 * 100 = 30
        assert np.any(img_unmirrored[30, 40] > 0)

        img_mirrored = np.zeros((100, 200, 3), dtype=np.uint8)
        draw_face_landmarks(img_mirrored, result, mirrored=True)
        # Mirrored point at x = (1.0 - 0.2) * 200 = 160, y = 30
        assert np.any(img_mirrored[30, 160] > 0)

    def test_draw_when_not_detected_does_not_modify_frame(self):
        res_hand = HandResult(detected=False)
        res_face = FaceResult(detected=False)
        img = np.zeros((100, 100, 3), dtype=np.uint8)

        draw_hand_landmarks(img, res_hand)
        draw_face_landmarks(img, res_face)
        assert np.all(img == 0)
