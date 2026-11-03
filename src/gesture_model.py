"""Gesture classifier — load, predict, temporal smoothing.

Uses a scikit-learn model bundle saved by scripts/train_gesture.py.
At inference time only numpy and scikit-learn are required.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

UNKNOWN = "unknown_or_no_action"
_CONFIDENCE_THRESHOLD = 0.55  # reject below this → UNKNOWN


@dataclass
class GestureResult:
    label: str
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    latency_ms: float = 0.0
    model_version: str = "unloaded"
    valid: bool = False


class GestureClassifier:
    """Wraps a joblib model bundle and applies temporal smoothing."""

    def __init__(
        self,
        bundle_path: str | Path,
        confidence_threshold: float = _CONFIDENCE_THRESHOLD,
        smooth_window: int = 7,
        stable_duration_sec: float = 0.4,
    ) -> None:
        self._bundle_path = Path(bundle_path)
        self._confidence_threshold = confidence_threshold
        self._smooth_window = smooth_window
        self._stable_duration_sec = stable_duration_sec

        self._model = None
        self._label_encoder = None
        self._scaler = None
        self._version = "unloaded"
        self._loaded = False

        # Temporal smoothing buffer: (label, timestamp)
        self._buffer: deque[tuple[str, float]] = deque(maxlen=smooth_window)
        self._last_stable: Optional[str] = None
        self._stable_since: float = 0.0

    # ------------------------------------------------------------------ load
    def load(self) -> bool:
        """Load joblib bundle. Returns True on success."""
        if not self._bundle_path.exists():
            log.error("Gesture model bundle not found: %s", self._bundle_path)
            return False
        try:
            import joblib  # type: ignore
            bundle = joblib.load(self._bundle_path)
            self._model = bundle["model"]
            self._label_encoder = bundle["label_encoder"]
            self._scaler = bundle.get("scaler", None)
            self._version = bundle.get("version", "v1")
            self._loaded = True
            log.info("Gesture model loaded from %s (v%s)", self._bundle_path, self._version)
            return True
        except Exception as exc:
            log.exception("Failed to load gesture model: %s", exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # --------------------------------------------------------------- predict
    def predict(self, features: np.ndarray) -> GestureResult:
        """Raw single-frame prediction — no smoothing."""
        if not self._loaded or self._model is None:
            return GestureResult(label=UNKNOWN, valid=False, model_version=self._version)

        t0 = time.perf_counter()
        try:
            X = features.reshape(1, -1)
            if self._scaler is not None:
                X = self._scaler.transform(X)
            if hasattr(self._model, "predict_proba"):
                probs = self._model.predict_proba(X)[0]
                pred_idx = int(np.argmax(probs))
                confidence = float(probs[pred_idx])
                classes = self._label_encoder.classes_
                prob_dict = {c: float(p) for c, p in zip(classes, probs)}
            else:
                pred_idx = int(self._model.predict(X)[0])
                confidence = 1.0
                classes = self._label_encoder.classes_
                prob_dict = {}

            label = self._label_encoder.inverse_transform([pred_idx])[0]
            if confidence < self._confidence_threshold:
                label = UNKNOWN

            latency = (time.perf_counter() - t0) * 1000.0
            return GestureResult(
                label=label,
                probabilities=prob_dict,
                confidence=confidence,
                latency_ms=latency,
                model_version=self._version,
                valid=True,
            )
        except Exception as exc:
            log.exception("Gesture inference error: %s", exc)
            return GestureResult(label=UNKNOWN, valid=False, model_version=self._version)

    # ---------------------------------------------------- temporal smoothing
    def predict_stable(self, features: np.ndarray) -> GestureResult:
        """Predict with temporal smoothing; returns stable label or UNKNOWN.

        Requires the same label to dominate the window for >= stable_duration_sec.
        Uses time-based stability rather than frame count alone.
        """
        raw = self.predict(features)
        now = time.monotonic()
        self._buffer.append((raw.label, now))

        # Count labels in window
        counts: dict[str, int] = {}
        for lbl, _ in self._buffer:
            counts[lbl] = counts.get(lbl, 0) + 1
        dominant = max(counts, key=counts.__getitem__)

        # Check time-based stability
        if dominant != self._last_stable:
            self._stable_since = now
            self._last_stable = dominant

        elapsed = now - self._stable_since
        if elapsed >= self._stable_duration_sec and dominant != UNKNOWN:
            stable_label = dominant
        else:
            stable_label = UNKNOWN

        return GestureResult(
            label=stable_label,
            probabilities=raw.probabilities,
            confidence=raw.confidence,
            latency_ms=raw.latency_ms,
            model_version=raw.model_version,
            valid=raw.valid,
        )

    def reset(self) -> None:
        """Clear temporal buffer (e.g., on hand-loss)."""
        self._buffer.clear()
        self._last_stable = None
        self._stable_since = 0.0
