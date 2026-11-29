"""Pretrained gesture recognition using MediaPipe Tasks GestureRecognizer.

Maps MediaPipe's pretrained hand gesture labels to SYNVUE's allowlisted
gesture classes and adds geometric pinch detection from thumb-index landmarks.

Note:
    The underlying `.task` model (`models/gesture_recognizer.task`) is a
    pretrained model provided by Google MediaPipe — it is NOT trained by us.
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np

from src.gesture_model import GestureResult, UNKNOWN
from src.hand_landmarks import HandResult

log = logging.getLogger(__name__)

# Landmark indices in MediaPipe 21-point hand topology
_WRIST = 0
_THUMB_TIP = 4
_INDEX_TIP = 8
_MIDDLE_MCP = 9
_MIDDLE_TIP = 12
_RING_TIP = 16

MEDIAPIPE_TO_SYNVUE: dict[str, str] = {
    "Closed_Fist": "fist",
    "Open_Palm": "open_palm",
    "Pointing_Up": "pointing",
    "Thumb_Up": "thumbs_up",
    "Victory": "two_fingers",
    "None": UNKNOWN,
}

# Lazy MediaPipe imports
_mp = None
_GestureRecognizer = None
_GestureRecognizerOptions = None
_BaseOptions = None


def _ensure_imports() -> None:
    global _mp, _GestureRecognizer, _GestureRecognizerOptions, _BaseOptions
    if _GestureRecognizer is not None:
        return
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    _mp = mp
    _GestureRecognizer = mp_vision.GestureRecognizer
    _GestureRecognizerOptions = mp_vision.GestureRecognizerOptions
    _BaseOptions = mp_python.BaseOptions


def map_mediapipe_label(category_name: str) -> str:
    """Map a pretrained MediaPipe gesture label to a SYNVUE class label."""
    return MEDIAPIPE_TO_SYNVUE.get(category_name, UNKNOWN)


def detect_pinch(
    landmarks: list[tuple[float, float, float]],
    ratio_threshold: float = 0.28,
    mp_category: str = "None",
) -> tuple[bool, float]:
    """Detect pinch via thumb-tip (4) to index-tip (8) distance.

    Normalizes tip distance against palm scale (wrist 0 -> middle MCP 9)
    for camera-distance invariance, and guards against tight Closed_Fist
    false positives.

    Returns:
        (is_pinch, confidence)
    """
    if len(landmarks) < 21:
        return False, 0.0

    wrist = landmarks[_WRIST]
    mid_mcp = landmarks[_MIDDLE_MCP]
    palm_scale = math.hypot(mid_mcp[0] - wrist[0], mid_mcp[1] - wrist[1])
    if palm_scale < 1e-6:
        palm_scale = max(
            math.hypot(pt[0] - wrist[0], pt[1] - wrist[1]) for pt in landmarks
        )
        if palm_scale < 1e-6:
            return False, 0.0

    # Guard: tight closed fist curls middle and ring fingertips into palm
    if mp_category == "Closed_Fist":
        mid_tip_dist = math.hypot(
            landmarks[_MIDDLE_TIP][0] - wrist[0],
            landmarks[_MIDDLE_TIP][1] - wrist[1],
        )
        ring_tip_dist = math.hypot(
            landmarks[_RING_TIP][0] - wrist[0],
            landmarks[_RING_TIP][1] - wrist[1],
        )
        if mid_tip_dist < palm_scale * 1.35 and ring_tip_dist < palm_scale * 1.35:
            return False, 0.0

    thumb = landmarks[_THUMB_TIP]
    index = landmarks[_INDEX_TIP]
    tip_dist = math.hypot(thumb[0] - index[0], thumb[1] - index[1])
    ratio = tip_dist / palm_scale

    if ratio < ratio_threshold:
        conf = min(0.98, max(0.65, 1.0 - (ratio / ratio_threshold) * 0.30))
        return True, float(conf)

    return False, 0.0


class PretrainedGestureRecognizer:
    """Wrapper around MediaPipe Tasks GestureRecognizer + geometric pinch."""

    MODEL_VERSION = "mediapipe_pretrained_v1"

    def __init__(
        self,
        model_path: str | Path,
        num_hands: int = 1,
        confidence_threshold: float = 0.55,
        pinch_ratio_threshold: float = 0.28,
    ) -> None:
        self._model_path = Path(model_path)
        self._num_hands = num_hands
        self._confidence_threshold = confidence_threshold
        self._pinch_ratio_threshold = pinch_ratio_threshold
        self._recognizer = None
        self._loaded = False
        self._last_error = ""

    def load(self) -> bool:
        """Load the pretrained MediaPipe .task model. Returns True on success."""
        _ensure_imports()
        if not self._model_path.exists():
            self._last_error = f"Model file not found: {self._model_path}"
            log.error("GestureRecognizer model not found: %s", self._model_path)
            return False
        try:
            options = _GestureRecognizerOptions(
                base_options=_BaseOptions(model_asset_path=str(self._model_path)),
                num_hands=self._num_hands,
                running_mode=_mp.tasks.vision.RunningMode.IMAGE,
            )
            self._recognizer = _GestureRecognizer.create_from_options(options)
            self._loaded = True
            self._last_error = ""
            log.info("Pretrained GestureRecognizer loaded from %s", self._model_path)
            return True
        except Exception as exc:
            self._last_error = str(exc)
            self._loaded = False
            log.exception("Failed to load GestureRecognizer: %s", exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def last_error(self) -> str:
        return self._last_error

    def recognize_with_landmarks(
        self, rgb_frame: np.ndarray
    ) -> tuple[GestureResult, HandResult]:
        """Run pretrained gesture recognition + hand landmark extraction on an RGB frame."""
        if not self._loaded or self._recognizer is None:
            return (
                GestureResult(
                    label=UNKNOWN,
                    valid=False,
                    model_version=self.MODEL_VERSION,
                ),
                HandResult(detected=False),
            )

        t0 = time.perf_counter()
        try:
            mp_image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._recognizer.recognize(mp_image)
            latency = (time.perf_counter() - t0) * 1000.0

            if not result.hand_landmarks:
                return (
                    GestureResult(
                        label=UNKNOWN,
                        confidence=0.0,
                        latency_ms=latency,
                        model_version=self.MODEL_VERSION,
                        valid=False,
                    ),
                    HandResult(detected=False, latency_ms=latency),
                )

            lm_list = [
                [(lm.x, lm.y, lm.z) for lm in hand] for hand in result.hand_landmarks
            ]
            handedness = (
                [h[0].category_name for h in result.handedness]
                if result.handedness
                else []
            )
            hand_result = HandResult(
                detected=True,
                landmarks=lm_list,
                handedness=handedness,
                latency_ms=latency,
            )

            # Extract top MediaPipe gesture prediction for primary hand
            mp_name = "None"
            mp_score = 0.0
            prob_dict: dict[str, float] = {}
            if result.gestures and result.gestures[0]:
                top = result.gestures[0][0]
                mp_name = top.category_name
                mp_score = float(top.score)
                for cat in result.gestures[0]:
                    mapped = map_mediapipe_label(cat.category_name)
                    prob_dict[mapped] = max(prob_dict.get(mapped, 0.0), float(cat.score))

            # Geometric pinch overrides when thumb and index tips touch
            is_pinch, pinch_conf = detect_pinch(
                lm_list[0],
                ratio_threshold=self._pinch_ratio_threshold,
                mp_category=mp_name,
            )
            if is_pinch:
                label = "pinch"
                confidence = pinch_conf
                prob_dict["pinch"] = pinch_conf
            else:
                label = map_mediapipe_label(mp_name)
                confidence = mp_score

            if confidence < self._confidence_threshold or label == UNKNOWN:
                label = UNKNOWN

            return (
                GestureResult(
                    label=label,
                    probabilities=prob_dict,
                    confidence=confidence,
                    latency_ms=latency,
                    model_version=self.MODEL_VERSION,
                    valid=True,
                ),
                hand_result,
            )
        except Exception as exc:
            log.exception("GestureRecognizer inference error: %s", exc)
            return (
                GestureResult(
                    label=UNKNOWN,
                    valid=False,
                    model_version=self.MODEL_VERSION,
                ),
                HandResult(detected=False),
            )

    def recognize(self, rgb_frame: np.ndarray) -> GestureResult:
        """Convenience method returning only GestureResult."""
        gesture_res, _ = self.recognize_with_landmarks(rgb_frame)
        return gesture_res

    def close(self) -> None:
        if self._recognizer is not None:
            self._recognizer.close()
            self._recognizer = None
            self._loaded = False
