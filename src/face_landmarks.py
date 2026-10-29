"""Face landmark detection using MediaPipe Tasks API.

Uses FaceLandmarker which provides 478 landmarks and optional blendshapes.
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

_mp = None
_FaceLandmarker = None
_FaceLandmarkerOptions = None
_BaseOptions = None


def _ensure_imports() -> None:
    global _mp, _FaceLandmarker, _FaceLandmarkerOptions, _BaseOptions
    if _FaceLandmarker is not None:
        return
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _mp = mp
    _FaceLandmarker = mp_vision.FaceLandmarker
    _FaceLandmarkerOptions = mp_vision.FaceLandmarkerOptions
    _BaseOptions = mp_python.BaseOptions


@dataclass
class FaceResult:
    detected: bool
    landmarks: list[tuple[float, float, float]] = field(default_factory=list)
    # blendshapes[name] = score  (empty if model doesn't output them)
    blendshapes: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0


class FaceLandmarkDetector:
    """Wrapper around MediaPipe FaceLandmarker (Tasks API)."""

    def __init__(self, model_path: str | Path, output_blendshapes: bool = True) -> None:
        self._model_path = Path(model_path)
        self._output_blendshapes = output_blendshapes
        self._landmarker = None
        self._loaded = False

    def load(self) -> bool:
        _ensure_imports()
        if not self._model_path.exists():
            log.error("FaceLandmarker model not found: %s", self._model_path)
            return False
        try:
            options = _FaceLandmarkerOptions(
                base_options=_BaseOptions(model_asset_path=str(self._model_path)),
                output_face_blendshapes=self._output_blendshapes,
                num_faces=1,
                running_mode=_mp.tasks.vision.RunningMode.IMAGE,
            )
            self._landmarker = _FaceLandmarker.create_from_options(options)
            self._loaded = True
            log.info("FaceLandmarker loaded from %s", self._model_path)
            return True
        except Exception as exc:
            log.exception("Failed to load FaceLandmarker: %s", exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def detect(self, rgb_frame: np.ndarray) -> FaceResult:
        if not self._loaded or self._landmarker is None:
            return FaceResult(detected=False)
        t0 = time.perf_counter()
        try:
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect(mp_image)
            latency = (time.perf_counter() - t0) * 1000.0

            if not result.face_landmarks:
                return FaceResult(detected=False, latency_ms=latency)

            lm = [(p.x, p.y, p.z) for p in result.face_landmarks[0]]

            blendshapes: dict[str, float] = {}
            if self._output_blendshapes and result.face_blendshapes:
                for cat in result.face_blendshapes[0]:
                    blendshapes[cat.category_name] = cat.score

            return FaceResult(
                detected=True,
                landmarks=lm,
                blendshapes=blendshapes,
                latency_ms=latency,
            )
        except Exception as exc:
            log.exception("FaceLandmarker inference error: %s", exc)
            return FaceResult(detected=False)

    def close(self) -> None:
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None
            self._loaded = False


# ---- Eye landmark index constants (MediaPipe 478-point face mesh) --------
# Left eye (from subject's perspective, mirrored → appears on right side of image)
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
# Right eye
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]


# Eyebrow contours
LEFT_EYEBROW_INDICES = [70, 63, 105, 66, 107]
RIGHT_EYEBROW_INDICES = [336, 296, 334, 293, 300]


def draw_face_landmarks(
    display_rgb: np.ndarray,
    result: FaceResult,
    eye_color: tuple[int, int, int] = (80, 200, 255),
    face_color: tuple[int, int, int] = (160, 180, 170),
    dot_radius: int = 2,
    mirrored: bool = False,
) -> np.ndarray:
    """Draw eye and facial landmarks on a display (RGB) frame."""
    if not result.detected:
        return display_rgb

    import cv2

    h, w = display_rgb.shape[:2]
    lm = result.landmarks

    def _pt(idx: int) -> tuple[int, int]:
        px = lm[idx][0]
        if mirrored:
            px = 1.0 - px
        return (int(px * w), int(lm[idx][1] * h))

    # Draw eyebrows subtly
    for brow in (LEFT_EYEBROW_INDICES, RIGHT_EYEBROW_INDICES):
        pts_brow = [_pt(i) for i in brow if i < len(lm)]
        for i in range(len(pts_brow) - 1):
            cv2.line(display_rgb, pts_brow[i], pts_brow[i + 1], face_color, 1)

    # Draw prominent eye contours
    for group, color in [
        (LEFT_EYE_INDICES, eye_color),
        (RIGHT_EYE_INDICES, eye_color),
    ]:
        pts_px = [_pt(idx) for idx in group if idx < len(lm)]
        for pt in pts_px:
            cv2.circle(display_rgb, pt, dot_radius, color, -1)
        if len(pts_px) == len(group):
            for i in range(len(pts_px)):
                cv2.line(display_rgb, pts_px[i], pts_px[(i + 1) % len(pts_px)], color, 1)

    return display_rgb
