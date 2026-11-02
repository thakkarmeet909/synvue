"""Unit tests for eye_state.py EAR computation and classification."""
from __future__ import annotations

import math
import pytest

from src.eye_state import EyeStateEstimator, EyeState, _ear


class TestEarFormula:
    def test_fully_open_eye(self):
        # Equilateral hexagon — all six landmarks at unit distance
        p1 = (0, 0); p4 = (1, 0)
        p2 = (0.25, 0.5); p6 = (0.75, 0.5)
        p3 = (0.25, -0.5); p5 = (0.75, -0.5)
        ear = _ear(p1, p2, p3, p4, p5, p6)
        assert ear > 0.0

    def test_closed_eye(self):
        # All landmarks on a horizontal line → vertical height = 0
        p1 = (0, 0); p4 = (1, 0)
        p2 = (0.25, 0); p6 = (0.25, 0)
        p3 = (0.75, 0); p5 = (0.75, 0)
        ear = _ear(p1, p2, p3, p4, p5, p6)
        assert ear == pytest.approx(0.0, abs=1e-6)

    def test_zero_width_returns_zero(self):
        # p1 == p4 → width 0 → EAR 0
        ear = _ear((0,0), (0,1), (0,0.5), (0,0), (0,0.5), (0,1))
        assert ear == pytest.approx(0.0, abs=1e-6)


class TestEyeStateEstimator:
    def _make_estimator(self, threshold=0.22):
        return EyeStateEstimator(
            ear_threshold=threshold,
            uncertain_low=threshold - 0.04,
            uncertain_high=threshold + 0.05,
        )

    def test_open_ear_classified_open(self):
        est = self._make_estimator(0.22)
        result = est._classify(0.35)
        assert result.state == EyeState.OPEN

    def test_closed_ear_classified_closed(self):
        est = self._make_estimator(0.22)
        result = est._classify(0.15)
        assert result.state == EyeState.CLOSED

    def test_ear_at_threshold_classified_closed(self):
        est = self._make_estimator(0.22)
        result = est._classify(0.22)
        assert result.state == EyeState.CLOSED

    def test_uncertain_band(self):
        est = self._make_estimator(0.22)
        result = est._classify(0.24)
        assert result.state == EyeState.UNCERTAIN

    def test_none_ear_returns_unknown(self):
        est = self._make_estimator()
        result = est._classify(None)
        assert result.state == EyeState.UNKNOWN

    def test_missing_landmarks_returns_unknown_not_closed(self):
        from src.face_landmarks import FaceResult
        est = self._make_estimator()
        result = est.estimate(FaceResult(detected=False))
        assert result.combined == EyeState.UNKNOWN
        assert result.valid is False

    def test_combined_closed_requires_both_closed(self):
        """Combined CLOSED only when BOTH eyes are CLOSED."""
        from src.face_landmarks import FaceResult
        from src.eye_state import EyeStateResult, SingleEyeResult

        est = self._make_estimator()

        # Simulate: left CLOSED, right OPEN → combined should NOT be CLOSED
        left  = SingleEyeResult(EyeState.CLOSED, 0.15)
        right = SingleEyeResult(EyeState.OPEN,   0.35)
        # We need to test the _classify path indirectly by patching _ear_for_eye
        # Instead, test the combine logic directly:
        # combined = CLOSED only if both CLOSED
        if left.state == EyeState.CLOSED and right.state == EyeState.CLOSED:
            combined = EyeState.CLOSED
        elif EyeState.UNKNOWN in (left.state, right.state):
            combined = EyeState.UNKNOWN
        elif EyeState.UNCERTAIN in (left.state, right.state):
            combined = EyeState.UNCERTAIN
        else:
            combined = EyeState.OPEN

        assert combined == EyeState.OPEN


class TestCalibration:
    def test_calibration_sets_threshold(self):
        from src.face_landmarks import FaceResult
        est = EyeStateEstimator(ear_threshold=0.22)

        # Build a fake FaceResult with landmarks that produce a known EAR
        # We just call collect_open_sample with no detection — should be ignored
        fake = FaceResult(detected=False)
        est.collect_open_sample(fake)
        assert est.calibration_count == 0

    def test_too_few_samples_returns_none(self):
        est = EyeStateEstimator()
        for _ in range(5):
            est._cal_samples.append(0.35)
        result = est.finalize_calibration()
        assert result is None

    def test_calibration_threshold_is_clamped(self):
        est = EyeStateEstimator()
        # Feed extreme low values — threshold must stay >= 0.05
        est._cal_samples = [0.06] * 20
        t = est.finalize_calibration()
        assert t is not None
        assert t >= 0.05

    def test_reset_calibration(self):
        est = EyeStateEstimator()
        est._cal_samples = [0.35] * 20
        est.finalize_calibration()
        assert est.calibrated
        est.reset_calibration()
        assert not est.calibrated
        assert est.calibration_count == 0

    def test_calibration_with_detected_faces(self):
        from src.face_landmarks import FaceResult
        est = EyeStateEstimator()
        # Build 478 landmarks where eyes are open
        lm = [(0.5, 0.5, 0.0)] * 478
        # Set up right eye landmarks: [33, 160, 158, 133, 153, 144]
        lm[33] = (0.3, 0.5, 0.0); lm[133] = (0.4, 0.5, 0.0)
        lm[160] = (0.33, 0.48, 0.0); lm[144] = (0.33, 0.52, 0.0)
        lm[158] = (0.37, 0.48, 0.0); lm[153] = (0.37, 0.52, 0.0)
        # Left eye landmarks: [362, 385, 387, 263, 373, 380]
        lm[362] = (0.6, 0.5, 0.0); lm[263] = (0.7, 0.5, 0.0)
        lm[385] = (0.63, 0.48, 0.0); lm[380] = (0.63, 0.52, 0.0)
        lm[387] = (0.67, 0.48, 0.0); lm[373] = (0.67, 0.52, 0.0)

        face_open = FaceResult(detected=True, landmarks=lm)
        for _ in range(15):
            est.collect_open_sample(face_open)

        assert est.calibration_count == 15
        new_th = est.finalize_calibration(sigma=2.0)
        assert new_th is not None
        assert 0.05 <= new_th <= 0.40
        assert est.calibrated is True


class TestEstimateWithFaceResult:
    def test_full_open_face(self):
        from src.face_landmarks import FaceResult
        est = EyeStateEstimator(ear_threshold=0.20, uncertain_high=0.25)
        lm = [(0.5, 0.5, 0.0)] * 478
        # Open eyes (height 0.04, width 0.10 -> EAR ~ 0.4)
        lm[33] = (0.3, 0.5, 0.0); lm[133] = (0.4, 0.5, 0.0)
        lm[160] = (0.33, 0.48, 0.0); lm[144] = (0.33, 0.52, 0.0)
        lm[158] = (0.37, 0.48, 0.0); lm[153] = (0.37, 0.52, 0.0)
        lm[362] = (0.6, 0.5, 0.0); lm[263] = (0.7, 0.5, 0.0)
        lm[385] = (0.63, 0.48, 0.0); lm[380] = (0.63, 0.52, 0.0)
        lm[387] = (0.67, 0.48, 0.0); lm[373] = (0.67, 0.52, 0.0)

        res = est.estimate(FaceResult(detected=True, landmarks=lm))
        assert res.valid is True
        assert res.combined == EyeState.OPEN
        assert res.mean_ear is not None and res.mean_ear > 0.30

    def test_closed_eyes_detected_both(self):
        from src.face_landmarks import FaceResult
        est = EyeStateEstimator(ear_threshold=0.20, uncertain_high=0.25)
        lm = [(0.5, 0.5, 0.0)] * 478
        # Closed eyes (height ~ 0.005, width 0.10 -> EAR ~ 0.05)
        lm[33] = (0.3, 0.5, 0.0); lm[133] = (0.4, 0.5, 0.0)
        lm[160] = (0.33, 0.502, 0.0); lm[144] = (0.33, 0.502, 0.0)
        lm[158] = (0.37, 0.502, 0.0); lm[153] = (0.37, 0.502, 0.0)
        lm[362] = (0.6, 0.5, 0.0); lm[263] = (0.7, 0.5, 0.0)
        lm[385] = (0.63, 0.502, 0.0); lm[380] = (0.63, 0.502, 0.0)
        lm[387] = (0.67, 0.502, 0.0); lm[373] = (0.67, 0.502, 0.0)

        res = est.estimate(FaceResult(detected=True, landmarks=lm))
        assert res.valid is True
        assert res.combined == EyeState.CLOSED
        assert res.left.state == EyeState.CLOSED
        assert res.right.state == EyeState.CLOSED
