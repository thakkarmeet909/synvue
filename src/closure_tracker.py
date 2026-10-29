"""Prolonged eye-closure state machine.

States:
  INITIALIZING   — not yet tracking
  EYES_OPEN      — tracking valid, eyes currently open/uncertain
  EYES_CLOSED    — tracking valid, eyes closed; closure timer running
  ALARM_ACTIVE   — closure exceeded threshold; alarm should sound
  TRACKING_LOST  — face/eye landmarks gone; timer suspended, alarm not triggered

Key rule: UNKNOWN eye state (missing landmarks) transitions to TRACKING_LOST,
          never to EYES_CLOSED.

Uses a monotonic clock.  For unit tests, inject a fake clock via `clock_fn`.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from src.eye_state import EyeState, EyeStateResult

log = logging.getLogger(__name__)


class ClosureState(Enum):
    INITIALIZING = auto()
    EYES_OPEN = auto()
    EYES_CLOSED = auto()
    ALARM_ACTIVE = auto()
    TRACKING_LOST = auto()


@dataclass
class ClosureTrackerState:
    state: ClosureState
    closure_duration_sec: float    # 0 unless EYES_CLOSED or ALARM_ACTIVE
    threshold_sec: float
    alarm_triggered: bool
    tracking_lost: bool


class ClosureTracker:
    """Deterministic state machine tracking prolonged eye closure.

    Args:
        threshold_sec:   alarm if eyes closed continuously >= this many seconds
        clock_fn:        callable returning current time (default: time.monotonic)
        tracking_loss_timeout_sec:  seconds without valid data before TRACKING_LOST
        hysteresis_open_sec:        seconds eyes must be open to reset from CLOSED
    """

    def __init__(
        self,
        threshold_sec: float = 2.0,
        clock_fn: Callable[[], float] = time.monotonic,
        tracking_loss_timeout_sec: float = 1.5,
        hysteresis_open_sec: float = 0.10,
    ) -> None:
        self.threshold_sec = threshold_sec
        self._clock = clock_fn
        self._tracking_loss_timeout = tracking_loss_timeout_sec
        self._hysteresis_open_sec = hysteresis_open_sec

        # state
        self._state = ClosureState.INITIALIZING
        self._closure_start: Optional[float] = None    # monotonic time
        self._open_start: Optional[float] = None       # start of open streak (hysteresis)
        self._last_valid_t: Optional[float] = None     # last time we had valid tracking
        self._alarm_triggered = False

        # event log
        self.events: list[dict] = []

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    @property
    def state(self) -> ClosureState:
        return self._state

    def update(self, eye_result: EyeStateResult) -> ClosureTrackerState:
        """Feed the latest eye-state result and return the new tracker state."""
        now = self._clock()

        if not eye_result.valid or eye_result.combined == EyeState.UNKNOWN:
            return self._handle_no_tracking(now)

        # We have valid tracking
        self._last_valid_t = now
        combined = eye_result.combined

        if combined == EyeState.CLOSED:
            return self._handle_closed(now)
        else:  # OPEN or UNCERTAIN → treat as "not definitively closed"
            return self._handle_open(now, combined)

    def reset_alarm(self) -> None:
        """Acknowledge / reset the alarm (e.g., user pressed the reset button)."""
        if self._state == ClosureState.ALARM_ACTIVE:
            self._alarm_triggered = False
            self._closure_start = None
            self._set_state(ClosureState.EYES_OPEN)
            self._log("alarm_reset")

    def get_status(self) -> ClosureTrackerState:
        return ClosureTrackerState(
            state=self._state,
            closure_duration_sec=self._closure_duration(),
            threshold_sec=self.threshold_sec,
            alarm_triggered=self._alarm_triggered,
            tracking_lost=self._state == ClosureState.TRACKING_LOST,
        )

    # ------------------------------------------------------------------ #
    #  State handlers                                                      #
    # ------------------------------------------------------------------ #

    def _handle_no_tracking(self, now: float) -> ClosureTrackerState:
        if self._last_valid_t is None:
            # Never had valid tracking — stay in INITIALIZING / TRACKING_LOST
            if self._state not in (ClosureState.INITIALIZING, ClosureState.TRACKING_LOST):
                self._set_state(ClosureState.TRACKING_LOST)
                self._log("tracking_lost")
        else:
            elapsed_since_valid = now - self._last_valid_t
            if elapsed_since_valid >= self._tracking_loss_timeout:
                if self._state not in (ClosureState.TRACKING_LOST, ClosureState.ALARM_ACTIVE):
                    self._set_state(ClosureState.TRACKING_LOST)
                    self._closure_start = None
                    self._open_start = None
                    self._log("tracking_lost")
                elif self._state == ClosureState.ALARM_ACTIVE:
                    # Keep alarm alive even during brief tracking loss
                    pass
        return self._make_state()

    def _handle_closed(self, now: float) -> ClosureTrackerState:
        self._open_start = None  # cancel any open hysteresis

        if self._state in (ClosureState.INITIALIZING, ClosureState.EYES_OPEN, ClosureState.TRACKING_LOST):
            self._closure_start = now
            self._set_state(ClosureState.EYES_CLOSED)
            self._log("closure_start")

        if self._state in (ClosureState.EYES_CLOSED, ClosureState.ALARM_ACTIVE):
            if self._closure_start is None:
                self._closure_start = now
            duration = now - self._closure_start
            if duration >= self.threshold_sec and self._state != ClosureState.ALARM_ACTIVE:
                self._set_state(ClosureState.ALARM_ACTIVE)
                self._alarm_triggered = True
                self._log("alarm_triggered", duration_sec=duration)

        return self._make_state()

    def _handle_open(self, now: float, combined: EyeState) -> ClosureTrackerState:
        if self._state == ClosureState.ALARM_ACTIVE:
            # Alarm stays until explicitly reset
            return self._make_state()

        if self._state in (ClosureState.INITIALIZING, ClosureState.TRACKING_LOST):
            self._set_state(ClosureState.EYES_OPEN)
            self._closure_start = None
            return self._make_state()

        if self._state == ClosureState.EYES_CLOSED:
            # Apply hysteresis: must be open for a minimum duration before resetting
            if self._open_start is None:
                self._open_start = now
            open_duration = now - self._open_start
            if open_duration >= self._hysteresis_open_sec:
                self._set_state(ClosureState.EYES_OPEN)
                self._closure_start = None
                self._open_start = None
                self._log("closure_reset")
        else:
            # Already EYES_OPEN
            self._closure_start = None
            self._open_start = None

        return self._make_state()

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _closure_duration(self) -> float:
        if self._closure_start is None:
            return 0.0
        if self._state in (ClosureState.EYES_CLOSED, ClosureState.ALARM_ACTIVE):
            return self._clock() - self._closure_start
        return 0.0

    def _set_state(self, new_state: ClosureState) -> None:
        if new_state != self._state:
            log.debug("ClosureTracker: %s → %s", self._state.name, new_state.name)
            self._state = new_state

    def _make_state(self) -> ClosureTrackerState:
        return ClosureTrackerState(
            state=self._state,
            closure_duration_sec=self._closure_duration(),
            threshold_sec=self.threshold_sec,
            alarm_triggered=self._alarm_triggered,
            tracking_lost=self._state == ClosureState.TRACKING_LOST,
        )

    def _log(self, event: str, **kwargs) -> None:
        entry = {"event": event, "time": self._clock(), **kwargs}
        self.events.append(entry)
        log.info("ClosureTracker event: %s", entry)
