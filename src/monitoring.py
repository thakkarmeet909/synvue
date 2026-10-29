"""Basic monitoring/performance helpers."""
from __future__ import annotations

import time
from collections import deque
from typing import Optional


class FPSCounter:
    def __init__(self, window: int = 30) -> None:
        self._times: deque = deque(maxlen=window)

    def tick(self) -> float:
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._times) - 1) / elapsed

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._times) - 1) / elapsed


class LatencyTracker:
    def __init__(self, window: int = 60) -> None:
        self._samples: deque = deque(maxlen=window)

    def record(self, latency_ms: float) -> None:
        self._samples.append(latency_ms)

    @property
    def median_ms(self) -> Optional[float]:
        if not self._samples:
            return None
        s = sorted(self._samples)
        n = len(s)
        if n % 2 == 0:
            return (s[n // 2 - 1] + s[n // 2]) / 2.0
        return s[n // 2]

    @property
    def p95_ms(self) -> Optional[float]:
        if not self._samples:
            return None
        s = sorted(self._samples)
        idx = int(len(s) * 0.95)
        return s[min(idx, len(s) - 1)]
