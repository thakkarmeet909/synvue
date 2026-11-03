"""Tests for src/gesture_features.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Allow imports from src/ when running from repo root or tests/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.gesture_features import FEATURE_DIM, extract_features


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_landmarks(seed: int = 42) -> list[tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.0, 1.0, (21, 3))
    return [tuple(row) for row in pts]  # type: ignore[return-value]


def _identical_landmarks(value: float = 0.5) -> list[tuple[float, float, float]]:
    return [(value, value, value)] * 21


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestExtractFeaturesShape:
    def test_extract_features_shape(self):
        """Output must be shape (63,) and dtype float32."""
        lms = _random_landmarks()
        feats = extract_features(lms)
        assert feats.shape == (FEATURE_DIM,), f"Expected ({FEATURE_DIM},), got {feats.shape}"
        assert feats.dtype == np.float32, f"Expected float32, got {feats.dtype}"


class TestExtractFeaturesWristAtOrigin:
    def test_extract_features_wrist_at_origin(self):
        """After normalisation wrist (indices 0-2) must be exactly [0, 0, 0]."""
        lms = _random_landmarks()
        feats = extract_features(lms)
        np.testing.assert_allclose(
            feats[0:3],
            [0.0, 0.0, 0.0],
            atol=1e-6,
            err_msg="Wrist (first 3 values) should be zero after translation.",
        )


class TestExtractFeaturesZeroScale:
    def test_extract_features_zero_scale(self):
        """All identical points (scale=0) must not raise and return shape (63,)."""
        lms = _identical_landmarks(0.5)
        feats = extract_features(lms)
        assert feats.shape == (FEATURE_DIM,), f"Expected ({FEATURE_DIM},), got {feats.shape}"
        # All landmarks are identical → after translation all become zero → feats all 0
        np.testing.assert_allclose(feats, np.zeros(FEATURE_DIM, dtype=np.float32), atol=1e-6)
