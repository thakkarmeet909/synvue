"""Gesture feature extraction from MediaPipe hand landmarks.

Importable without mediapipe — only numpy is required.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FEATURE_DIM: int = 63

GESTURE_CLASSES: list[str] = [
    "open_palm",
    "thumbs_up",
    "two_fingers",
    "fist",
    "pointing",
    "pinch",
    "unknown_or_no_action",
]

NUM_CLASSES: int = len(GESTURE_CLASSES)  # 7


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(landmarks: list[tuple[float, float, float]]) -> np.ndarray:
    """Normalise 21 hand landmarks into a 63-dimensional feature vector.

    Steps:
      1. Translate all points so wrist (index 0) is at origin.
      2. Compute scale = max Euclidean distance from wrist to any landmark.
         If scale < 1e-6, use 1.0 to avoid division by zero.
      3. Divide all translated coords by scale.

    Parameters
    ----------
    landmarks:
        List of 21 ``(x, y, z)`` tuples from MediaPipe HandLandmarker
        (landmark 0 = wrist).

    Returns
    -------
    np.ndarray
        Shape ``(63,)``, dtype ``float32``.
    """
    pts = np.array(landmarks, dtype=np.float32)  # (21, 3)

    # Step 1 – translate wrist to origin
    pts = pts - pts[0]

    # Step 2 – compute scale
    dists = np.linalg.norm(pts, axis=1)  # (21,)
    scale = float(dists.max())
    if scale < 1e-6:
        scale = 1.0

    # Step 3 – normalise
    pts = pts / scale

    return pts.flatten().astype(np.float32)  # (63,)
