"""Hand landmark detection using MediaPipe Tasks API.

Loads the HandLandmarker .task file once and processes frames on demand.
Returns raw landmark data; does NOT modify the frame.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# Lazy imports so the module can be imported without GPU libraries
_mp = None
_HandLandmarker = None
_HandLandmarkerOptions = None
_BaseOptions = None


def _ensure_imports() -> None:
    global _mp, _HandLandmarker, _HandLandmarkerOptions, _BaseOptions
    if _HandLandmarker is not None:
        return
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _mp = mp
    _HandLandmarker = mp_vision.HandLandmarker
    _HandLandmarkerOptions = mp_vision.HandLandmarkerOptions
    _BaseOptions = mp_python.BaseOptions


@dataclass
class HandResult:
    detected: bool
    landmarks: list[list[tuple[float, float, float]]] = field(default_factory=list)
    handedness: list[str] = field(default_factory=list)   # "Left" | "Right"
    latency_ms: float = 0.0


class HandLandmarkDetector:
    """Wrapper around MediaPipe HandLandmarker (Tasks API)."""

    def __init__(self, model_path: str | Path, num_hands: int = 2) -> None:
        self._model_path = Path(model_path)
        self._num_hands = num_hands
        self._landmarker = None
        self._loaded = False

    def load(self) -> bool:
        """Load the model. Returns True on success."""
        _ensure_imports()
        if not self._model_path.exists():
            log.error("HandLandmarker model not found: %s", self._model_path)
            return False
        try:
            options = _HandLandmarkerOptions(
                base_options=_BaseOptions(model_asset_path=str(self._model_path)),
                num_hands=self._num_hands,
                running_mode=_mp.tasks.vision.RunningMode.IMAGE,
            )
            self._landmarker = _HandLandmarker.create_from_options(options)
            self._loaded = True
            log.info("HandLandmarker loaded from %s", self._model_path)
            return True
        except Exception as exc:
            log.exception("Failed to load HandLandmarker: %s", exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def detect(self, rgb_frame: np.ndarray) -> HandResult:
        """Run inference on an RGB frame. Does NOT modify the frame."""
        if not self._loaded or self._landmarker is None:
            return HandResult(detected=False)
        t0 = time.perf_counter()
        try:
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect(mp_image)
            latency = (time.perf_counter() - t0) * 1000.0

            if not result.hand_landmarks:
                return HandResult(detected=False, latency_ms=latency)

            lm_list = []
            for hand in result.hand_landmarks:
                lm_list.append([(lm.x, lm.y, lm.z) for lm in hand])

            handedness = [h[0].category_name for h in result.handedness]

            return HandResult(
                detected=True,
                landmarks=lm_list,
                handedness=handedness,
                latency_ms=latency,
            )
        except Exception as exc:
            log.exception("HandLandmarker inference error: %s", exc)
            return HandResult(detected=False)

    def close(self) -> None:
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None
            self._loaded = False


def draw_hand_landmarks(
    display_rgb: np.ndarray,
    result: HandResult,
    color: tuple[int, int, int] = (0, 200, 100),
    dot_radius: int = 4,
    line_thickness: int = 2,
    mirrored: bool = False,
) -> np.ndarray:
    """Draw landmarks on a display (RGB) frame.  Returns the same array (modified in place)."""
    if not result.detected:
        return display_rgb

    import cv2

    h, w = display_rgb.shape[:2]

    # MediaPipe hand connections (21 landmarks)
    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
        (0, 5), (5, 6), (6, 7), (7, 8),           # index
        (0, 9), (9, 10), (10, 11), (11, 12),       # middle
        (0, 13), (13, 14), (14, 15), (15, 16),     # ring
        (0, 17), (17, 18), (18, 19), (19, 20),     # pinky
        (5, 9), (9, 13), (13, 17),                 # palm
    ]

    for idx, hand_lm in enumerate(result.landmarks):
        pts = [
            (int((1.0 - x if mirrored else x) * w), int(y * h))
            for x, y, _ in hand_lm
        ]
        for a, b in CONNECTIONS:
            cv2.line(display_rgb, pts[a], pts[b], color, line_thickness)
        for pt in pts:
            cv2.circle(display_rgb, pt, dot_radius, color, -1)

        # Draw handedness label near wrist
        if idx < len(result.handedness):
            label = result.handedness[idx]
            wrist_pt = pts[0]
            tx = max(8, min(wrist_pt[0] - 20, w - 80))
            ty = max(20, min(wrist_pt[1] + 25, h - 10))
            cv2.putText(
                display_rgb,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    return display_rgb
