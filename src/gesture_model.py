"""Gesture classifier — load, predict, temporal smoothing, and dual-mode engine.

Supports two selectable recognition backends:
1. ``pretrained`` (default): MediaPipe Tasks Pretrained GestureRecognizer (.task)
   plus geometric thumb-index pinch detection.
2. ``custom``: Scikit-learn model bundle trained by scripts/train_gesture.py on
   63-D wrist-normalized hand landmarks from HandLandmarker.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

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


class TemporalGestureSmoother:
    """Time-based sliding-window temporal smoother for gesture predictions."""

    def __init__(
        self,
        smooth_window: int = 7,
        stable_duration_sec: float = 0.4,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._smooth_window = smooth_window
        self._stable_duration_sec = stable_duration_sec
        self._clock = clock or time.monotonic
        self._buffer: deque[tuple[str, float]] = deque(maxlen=smooth_window)
        self._last_stable: Optional[str] = None
        self._stable_since: float = 0.0

    def update(self, raw: GestureResult) -> GestureResult:
        """Apply sliding-window majority + elapsed-time stability check."""
        now = self._clock()
        self._buffer.append((raw.label, now))

        counts: dict[str, int] = {}
        for lbl, _ in self._buffer:
            counts[lbl] = counts.get(lbl, 0) + 1
        dominant = max(counts, key=counts.__getitem__)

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
        self._buffer.clear()
        self._last_stable = None
        self._stable_since = 0.0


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
        self._last_error = ""

        self._smoother = TemporalGestureSmoother(
            smooth_window=smooth_window,
            stable_duration_sec=stable_duration_sec,
        )
        # Alias preserved for tests/introspection
        self._buffer = self._smoother._buffer

    # ------------------------------------------------------------------ load
    def load(self) -> bool:
        """Load joblib bundle. Returns True on success."""
        if not self._bundle_path.exists():
            self._last_error = f"Custom bundle not found: {self._bundle_path}"
            log.error("Gesture model bundle not found: %s", self._bundle_path)
            self._loaded = False
            return False
        try:
            import joblib  # type: ignore
            bundle = joblib.load(self._bundle_path)
            self._model = bundle["model"]
            self._label_encoder = bundle["label_encoder"]
            self._scaler = bundle.get("scaler", None)
            self._version = bundle.get("version", "v1")
            self._loaded = True
            self._last_error = ""
            log.info("Gesture model loaded from %s (v%s)", self._bundle_path, self._version)
            return True
        except Exception as exc:
            self._last_error = str(exc)
            self._loaded = False
            log.exception("Failed to load gesture model: %s", exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def last_error(self) -> str:
        return self._last_error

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
        return self._smoother.update(raw)

    def reset(self) -> None:
        """Clear temporal buffer (e.g., on hand-loss)."""
        self._smoother.reset()


class GestureEngine:
    """Unified dual-mode gesture recognition engine with shared smoothing.

    Modes:
        ``pretrained``: MediaPipe Tasks GestureRecognizer + geometric pinch
        ``custom``:     MediaPipe HandLandmarker + trained sklearn bundle
    """

    VALID_MODES = ("pretrained", "custom")

    def __init__(
        self,
        mode: str = "pretrained",
        pretrained_model_path: str | Path = "models/gesture_recognizer.task",
        hand_model_path: str | Path = "models/hand_landmarker.task",
        custom_bundle_path: str | Path = "models/gesture_model.pkl",
        confidence_threshold: float = _CONFIDENCE_THRESHOLD,
        smooth_window: int = 7,
        stable_duration_sec: float = 0.4,
        pinch_ratio_threshold: float = 0.28,
    ) -> None:
        self._mode = mode if mode in self.VALID_MODES else "pretrained"
        self._pretrained_path = Path(pretrained_model_path)
        self._hand_path = Path(hand_model_path)
        self._custom_path = Path(custom_bundle_path)
        self._confidence_threshold = confidence_threshold
        self._pinch_ratio_threshold = pinch_ratio_threshold

        self._smoother = TemporalGestureSmoother(
            smooth_window=smooth_window,
            stable_duration_sec=stable_duration_sec,
        )

        self._pretrained = None
        self._hand_detector = None
        self._custom_clf: Optional[GestureClassifier] = None
        self._loaded = False
        self._last_error = ""

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def mode_label(self) -> str:
        if self._mode == "pretrained":
            return "Pretrained (MediaPipe GestureRecognizer)"
        return "Custom (Trained sklearn model)"

    def load(self) -> bool:
        """Load the currently selected backend."""
        self.close()
        self._smoother.reset()

        if self._mode == "pretrained":
            from src.gesture_recognizer import PretrainedGestureRecognizer

            self._pretrained = PretrainedGestureRecognizer(
                model_path=self._pretrained_path,
                num_hands=1,
                confidence_threshold=self._confidence_threshold,
                pinch_ratio_threshold=self._pinch_ratio_threshold,
            )
            ok = self._pretrained.load()
            self._loaded = ok
            self._last_error = "" if ok else self._pretrained.last_error
            return ok

        # Custom sklearn mode requires both HandLandmarker + joblib bundle
        from src.hand_landmarks import HandLandmarkDetector

        self._hand_detector = HandLandmarkDetector(
            model_path=self._hand_path,
            num_hands=1,
        )
        self._custom_clf = GestureClassifier(
            bundle_path=self._custom_path,
            confidence_threshold=self._confidence_threshold,
        )
        hand_ok = self._hand_detector.load()
        clf_ok = self._custom_clf.load()
        self._loaded = hand_ok and clf_ok
        if not hand_ok:
            self._last_error = f"HandLandmarker not loaded ({self._hand_path})"
        elif not clf_ok:
            self._last_error = (
                "Custom model not trained yet (run collect_gestures.py and train_gesture.py)"
            )
        else:
            self._last_error = ""
        return self._loaded

    def set_mode(self, mode: str) -> bool:
        """Switch recognition backend at runtime ('pretrained' or 'custom')."""
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported gesture mode: {mode!r}")
        if mode == self._mode and self._loaded:
            return True
        self._mode = mode
        return self.load()

    def process_frame(self, rgb_frame: np.ndarray):
        """Process an unmodified RGB frame.

        Returns:
            (raw_result, stable_result, hand_result)
        """
        from src.hand_landmarks import HandResult

        if not self._loaded:
            empty_g = GestureResult(label=UNKNOWN, valid=False, model_version="unloaded")
            return empty_g, empty_g, HandResult(detected=False)

        if self._mode == "pretrained" and self._pretrained is not None:
            raw_res, hand_res = self._pretrained.recognize_with_landmarks(rgb_frame)
            if not hand_res.detected:
                self._smoother.reset()
                stable_res = GestureResult(
                    label=UNKNOWN,
                    confidence=0.0,
                    latency_ms=raw_res.latency_ms,
                    model_version=raw_res.model_version,
                    valid=False,
                )
            else:
                stable_res = self._smoother.update(raw_res)
            return raw_res, stable_res, hand_res

        # Custom mode
        if self._hand_detector is None or self._custom_clf is None:
            empty_g = GestureResult(label=UNKNOWN, valid=False, model_version="unloaded")
            return empty_g, empty_g, HandResult(detected=False)

        from src.gesture_features import extract_features

        hand_res = self._hand_detector.detect(rgb_frame)
        if not hand_res.detected or not hand_res.landmarks:
            self._smoother.reset()
            empty_g = GestureResult(
                label=UNKNOWN,
                latency_ms=hand_res.latency_ms,
                model_version="custom_unloaded",
                valid=False,
            )
            return empty_g, empty_g, hand_res

        feats = extract_features(hand_res.landmarks[0])
        raw_res = self._custom_clf.predict(feats)
        raw_res.latency_ms = hand_res.latency_ms + raw_res.latency_ms
        stable_res = self._smoother.update(raw_res)
        return raw_res, stable_res, hand_res

    def reset(self) -> None:
        self._smoother.reset()

    def close(self) -> None:
        if self._pretrained is not None:
            self._pretrained.close()
            self._pretrained = None
        if self._hand_detector is not None:
            self._hand_detector.close()
            self._hand_detector = None
        self._custom_clf = None
        self._loaded = False
