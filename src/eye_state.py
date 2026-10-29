"""Eye-state estimation using Eye Aspect Ratio (EAR).

EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

A lower EAR indicates a more closed eye.

States returned per eye:
  OPEN       — EAR above threshold
  CLOSED     — EAR at or below threshold
  UNCERTAIN  — EAR in the uncertain band (between low and high thresholds)
  UNKNOWN    — landmarks not available (NEVER treated as CLOSED)

Calibration:
  collect_open_sample() accumulates baseline EAR values.
  finalize_calibration() sets the threshold from the collected samples.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np

from src.face_landmarks import FaceResult, LEFT_EYE_INDICES, RIGHT_EYE_INDICES

log = logging.getLogger(__name__)


class EyeState(Enum):
    OPEN = auto()
    CLOSED = auto()
    UNCERTAIN = auto()
    UNKNOWN = auto()   # missing landmarks — NEVER count as closed


@dataclass
class SingleEyeResult:
    state: EyeState
    ear: Optional[float]         # None if landmarks missing


@dataclass
class EyeStateResult:
    left: SingleEyeResult
    right: SingleEyeResult
    combined: EyeState           # CLOSED only if BOTH eyes are CLOSED
    mean_ear: Optional[float]
    valid: bool                  # True if at least one eye has landmarks


def _ear(p1, p2, p3, p4, p5, p6) -> float:
    """Compute Eye Aspect Ratio from 6 (x,y) landmark tuples."""
    a = math.dist(p2, p6)
    b = math.dist(p3, p5)
    c = math.dist(p1, p4)
    if c < 1e-6:
        return 0.0
    return (a + b) / (2.0 * c)


def _lm_to_xy(landmark_list, index: int, w: int = 1, h: int = 1):
    """Extract (x*w, y*h) from a flat landmark list."""
    x, y, _ = landmark_list[index]
    return (x * w, y * h)


class EyeStateEstimator:
    """Computes EAR-based eye state from a FaceResult.

    Args:
        ear_threshold:    closed if EAR <= this value
        uncertain_low:    uncertain if ear_threshold < EAR <= uncertain_low
        uncertain_high:   open if EAR > uncertain_high
        (uncertain range is ear_threshold < EAR <= uncertain_high)
    """

    def __init__(
        self,
        ear_threshold: float = 0.22,
        uncertain_low: float = 0.18,
        uncertain_high: float = 0.25,
    ) -> None:
        self.ear_threshold = ear_threshold
        self.uncertain_low = uncertain_low
        self.uncertain_high = uncertain_high

        # calibration
        self._cal_samples: list[float] = []
        self._calibrated = False

    # ------------------------------------------------------------------ #
    #  Calibration                                                         #
    # ------------------------------------------------------------------ #

    def collect_open_sample(self, face_result: FaceResult) -> None:
        """Feed an open-eye frame for calibration."""
        if not face_result.detected:
            return
        ear = self._compute_mean_ear(face_result.landmarks)
        if ear is not None:
            self._cal_samples.append(ear)

    def finalize_calibration(self, sigma: float = 2.5) -> Optional[float]:
        """Set threshold to mean - sigma*std of collected samples.

        Returns the new threshold or None if insufficient data.
        """
        if len(self._cal_samples) < 10:
            log.warning("Too few calibration samples (%d); using default threshold", len(self._cal_samples))
            return None

        arr = np.array(self._cal_samples)
        mean_ear = float(arr.mean())
        std_ear = float(arr.std())
        new_threshold = mean_ear - sigma * std_ear
        new_threshold = max(0.05, min(new_threshold, 0.40))  # clamp to sane range

        self.ear_threshold = new_threshold
        self.uncertain_low = new_threshold - 0.03
        self.uncertain_high = new_threshold + 0.04
        self._calibrated = True
        log.info(
            "Calibration done: mean_EAR=%.3f  std=%.3f  threshold=%.3f",
            mean_ear, std_ear, new_threshold,
        )
        return new_threshold

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def calibration_count(self) -> int:
        return len(self._cal_samples)

    def reset_calibration(self) -> None:
        self._cal_samples.clear()
        self._calibrated = False

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    def estimate(self, face_result: FaceResult) -> EyeStateResult:
        """Return eye state from a FaceResult.  Never maps missing landmarks to CLOSED."""
        if not face_result.detected or not face_result.landmarks:
            unk = SingleEyeResult(state=EyeState.UNKNOWN, ear=None)
            return EyeStateResult(
                left=unk, right=unk,
                combined=EyeState.UNKNOWN,
                mean_ear=None,
                valid=False,
            )

        lm = face_result.landmarks
        left_ear = self._ear_for_eye(lm, LEFT_EYE_INDICES)
        right_ear = self._ear_for_eye(lm, RIGHT_EYE_INDICES)

        left_result = self._classify(left_ear)
        right_result = self._classify(right_ear)

        # Combined: CLOSED only when BOTH eyes are definitively CLOSED
        if left_result.state == EyeState.CLOSED and right_result.state == EyeState.CLOSED:
            combined = EyeState.CLOSED
        elif EyeState.UNKNOWN in (left_result.state, right_result.state):
            combined = EyeState.UNKNOWN
        elif EyeState.UNCERTAIN in (left_result.state, right_result.state):
            combined = EyeState.UNCERTAIN
        else:
            combined = EyeState.OPEN

        ears = [e for e in (left_ear, right_ear) if e is not None]
        mean_ear = float(np.mean(ears)) if ears else None

        return EyeStateResult(
            left=left_result,
            right=right_result,
            combined=combined,
            mean_ear=mean_ear,
            valid=True,
        )

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _ear_for_eye(self, lm: list, indices: list[int]) -> Optional[float]:
        """Return EAR for a 6-index eye group, or None if any landmark is missing."""
        if len(indices) != 6:
            return None
        try:
            pts = [_lm_to_xy(lm, i) for i in indices]
        except (IndexError, KeyError):
            return None
        return _ear(*pts)

    def _classify(self, ear: Optional[float]) -> SingleEyeResult:
        if ear is None:
            return SingleEyeResult(state=EyeState.UNKNOWN, ear=None)
        if ear <= self.ear_threshold:
            return SingleEyeResult(state=EyeState.CLOSED, ear=ear)
        if ear <= self.uncertain_high:
            return SingleEyeResult(state=EyeState.UNCERTAIN, ear=ear)
        return SingleEyeResult(state=EyeState.OPEN, ear=ear)

    def _compute_mean_ear(self, lm: list) -> Optional[float]:
        left = self._ear_for_eye(lm, LEFT_EYE_INDICES)
        right = self._ear_for_eye(lm, RIGHT_EYE_INDICES)
        ears = [e for e in (left, right) if e is not None]
        return float(np.mean(ears)) if ears else None
