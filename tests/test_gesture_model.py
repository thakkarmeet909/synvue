"""Tests for gesture_model.py — without a real model bundle."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.gesture_model import GestureClassifier, GestureResult, UNKNOWN


class _FakeModel:
    """Fake sklearn-compatible model."""
    classes_ = ["fist", "open_palm", "unknown_or_no_action"]

    def predict_proba(self, X):
        # always predict fist with high confidence
        return np.array([[0.9, 0.05, 0.05]])

    def predict(self, X):
        return np.array([0])


class _FakeEncoder:
    classes_ = ["fist", "open_palm", "unknown_or_no_action"]

    def inverse_transform(self, indices):
        return [self.classes_[i] for i in indices]


def _make_loaded_classifier(confidence_threshold=0.55, smooth_window=5, stable_duration_sec=0.3):
    clf = GestureClassifier(
        "models/hand_landmarker.task",  # path doesn't matter — we'll inject model
        confidence_threshold=confidence_threshold,
        smooth_window=smooth_window,
        stable_duration_sec=stable_duration_sec,
    )
    clf._model = _FakeModel()
    clf._label_encoder = _FakeEncoder()
    clf._version = "test"
    clf._loaded = True
    return clf


class TestGestureClassifier:
    def test_predict_unloaded_returns_unknown(self):
        clf = GestureClassifier("nonexistent.pkl")
        feat = np.zeros(63, dtype=np.float32)
        result = clf.predict(feat)
        assert result.label == UNKNOWN
        assert result.valid is False

    def test_predict_returns_result(self):
        clf = _make_loaded_classifier()
        feat = np.zeros(63, dtype=np.float32)
        result = clf.predict(feat)
        assert isinstance(result, GestureResult)
        assert result.valid is True
        assert result.label == "fist"
        assert result.confidence > 0

    def test_low_confidence_returns_unknown(self):
        clf = _make_loaded_classifier(confidence_threshold=0.99)
        feat = np.zeros(63, dtype=np.float32)
        result = clf.predict(feat)
        # 0.9 < 0.99 → UNKNOWN
        assert result.label == UNKNOWN

    def test_predict_stable_returns_unknown_until_stable(self):
        clf = _make_loaded_classifier(stable_duration_sec=10.0)
        feat = np.zeros(63, dtype=np.float32)
        result = clf.predict_stable(feat)
        # Not yet stable (duration too long)
        assert result.label == UNKNOWN

    def test_predict_stable_returns_label_after_time(self, monkeypatch):
        clf = _make_loaded_classifier(stable_duration_sec=0.0)
        # Fill buffer
        feat = np.zeros(63, dtype=np.float32)
        # Call enough times to fill window
        for _ in range(6):
            result = clf.predict_stable(feat)
        # With stable_duration_sec=0.0, should immediately be stable
        assert result.label == "fist"

    def test_reset_clears_buffer(self):
        clf = _make_loaded_classifier(stable_duration_sec=0.0)
        feat = np.zeros(63, dtype=np.float32)
        for _ in range(6):
            clf.predict_stable(feat)
        clf.reset()
        result = clf.predict_stable(feat)
        # After reset buffer has 1 entry, stable_since just set — may or may not be stable
        # But buffer should have only 1 entry
        assert len(clf._buffer) == 1

    def test_latency_measured(self):
        clf = _make_loaded_classifier()
        feat = np.zeros(63, dtype=np.float32)
        result = clf.predict(feat)
        assert result.latency_ms >= 0.0

