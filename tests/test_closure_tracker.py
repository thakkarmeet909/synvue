"""Unit tests for closure_tracker.py using a fake monotonic clock."""
from __future__ import annotations

import pytest

from src.closure_tracker import ClosureTracker, ClosureState
from src.eye_state import EyeStateResult, SingleEyeResult, EyeState


# ---- Helpers ----------------------------------------------------------------

def _make_eye(combined: EyeState, valid: bool = True) -> EyeStateResult:
    """Build a minimal EyeStateResult for testing."""
    def _single(s: EyeState) -> SingleEyeResult:
        ear = 0.30 if s == EyeState.OPEN else (0.15 if s == EyeState.CLOSED else None)
        return SingleEyeResult(state=s, ear=ear)

    return EyeStateResult(
        left=_single(combined),
        right=_single(combined),
        combined=combined,
        mean_ear=0.30 if combined == EyeState.OPEN else (0.15 if combined == EyeState.CLOSED else None),
        valid=valid,
    )


def _open() -> EyeStateResult:
    return _make_eye(EyeState.OPEN)


def _closed() -> EyeStateResult:
    return _make_eye(EyeState.CLOSED)


def _unknown() -> EyeStateResult:
    return EyeStateResult(
        left=SingleEyeResult(EyeState.UNKNOWN, None),
        right=SingleEyeResult(EyeState.UNKNOWN, None),
        combined=EyeState.UNKNOWN,
        mean_ear=None,
        valid=False,
    )


def _make_tracker(threshold: float = 2.0, clock=None) -> tuple[ClosureTracker, list]:
    times = [0.0]
    if clock is None:
        clock = lambda: times[0]  # noqa: E731
    tracker = ClosureTracker(threshold_sec=threshold, clock_fn=clock)
    return tracker, times


# ---- Tests ------------------------------------------------------------------

class TestInitialState:
    def test_starts_initializing(self):
        tracker, _ = _make_tracker()
        assert tracker.state == ClosureState.INITIALIZING


class TestEyesOpen:
    def test_open_transitions_to_eyes_open(self):
        tracker, times = _make_tracker()
        times[0] = 0.1
        tracker.update(_open())
        # After receiving valid open data, state should be EYES_OPEN (or still INITIALIZING on first open frame is fine)
        # Actually our impl moves to EYES_OPEN from INITIALIZING on open:
        assert tracker.state == ClosureState.EYES_OPEN

    def test_stays_open_across_multiple_frames(self):
        tracker, times = _make_tracker()
        for t in [0.1, 0.2, 0.3, 0.5, 1.0]:
            times[0] = t
            tracker.update(_open())
        assert tracker.state == ClosureState.EYES_OPEN

    def test_no_alarm_when_open(self):
        tracker, times = _make_tracker(threshold=1.0)
        for t in [0.1, 0.5, 1.5, 3.0]:
            times[0] = t
            state = tracker.update(_open())
        assert not state.alarm_triggered
        assert tracker.state == ClosureState.EYES_OPEN


class TestEyesClosed:
    def test_closed_starts_timer(self):
        tracker, times = _make_tracker(threshold=2.0)
        times[0] = 0.0
        tracker.update(_open())
        times[0] = 1.0
        state = tracker.update(_closed())
        assert tracker.state == ClosureState.EYES_CLOSED
        assert state.closure_duration_sec == pytest.approx(0.0, abs=0.01)

    def test_closure_duration_increases(self):
        tracker, times = _make_tracker(threshold=5.0)
        times[0] = 0.0
        tracker.update(_open())
        times[0] = 1.0
        tracker.update(_closed())
        times[0] = 2.5
        state = tracker.update(_closed())
        assert state.closure_duration_sec == pytest.approx(1.5, abs=0.01)

    def test_alarm_triggers_at_threshold(self):
        tracker, times = _make_tracker(threshold=2.0)
        times[0] = 0.0
        tracker.update(_open())
        times[0] = 1.0
        tracker.update(_closed())  # closure starts here
        times[0] = 2.0
        tracker.update(_closed())  # 1 sec elapsed
        times[0] = 3.1
        state = tracker.update(_closed())  # > 2 sec elapsed
        assert state.alarm_triggered
        assert tracker.state == ClosureState.ALARM_ACTIVE

    def test_short_blink_no_alarm(self):
        """A 0.3 s closure below threshold must NOT trigger alarm."""
        tracker, times = _make_tracker(threshold=2.0)
        times[0] = 0.0
        tracker.update(_open())
        times[0] = 0.5
        tracker.update(_closed())
        times[0] = 0.8  # closed for 0.3 s — below threshold
        tracker.update(_open())
        times[0] = 1.0
        state = tracker.update(_open())
        assert not state.alarm_triggered

    def test_reopen_resets_timer(self):
        tracker, times = _make_tracker(threshold=2.0)
        times[0] = 0.0
        tracker.update(_open())
        times[0] = 1.0
        tracker.update(_closed())
        times[0] = 2.5   # still < threshold (1.5 s closed)
        tracker.update(_closed())
        times[0] = 2.7
        tracker.update(_open())  # reopen — hysteresis
        times[0] = 3.0
        state = tracker.update(_open())  # now truly open
        assert state.closure_duration_sec == pytest.approx(0.0, abs=0.01)
        assert tracker.state == ClosureState.EYES_OPEN


class TestAlarmReset:
    def test_reset_clears_alarm(self):
        tracker, times = _make_tracker(threshold=1.0)
        times[0] = 0.0
        tracker.update(_open())
        times[0] = 0.5
        tracker.update(_closed())
        times[0] = 1.6
        tracker.update(_closed())
        assert tracker.state == ClosureState.ALARM_ACTIVE
        tracker.reset_alarm()
        assert tracker.state == ClosureState.EYES_OPEN
        state = tracker.get_status()
        assert not state.alarm_triggered


class TestTrackingLost:
    def test_unknown_does_not_trigger_alarm(self):
        tracker, times = _make_tracker(threshold=1.0)
        times[0] = 0.0
        tracker.update(_open())
        for t in [0.5, 1.0, 2.0, 5.0]:
            times[0] = t
            state = tracker.update(_unknown())
        # TRACKING_LOST — alarm must NOT be triggered
        assert not state.alarm_triggered
        assert tracker.state == ClosureState.TRACKING_LOST

    def test_recovery_from_tracking_lost(self):
        tracker, times = _make_tracker(threshold=2.0)
        times[0] = 0.0
        tracker.update(_open())
        times[0] = 2.0
        tracker.update(_unknown())
        times[0] = 4.0
        tracker.update(_unknown())
        assert tracker.state == ClosureState.TRACKING_LOST
        times[0] = 5.0
        state = tracker.update(_open())
        assert tracker.state == ClosureState.EYES_OPEN

    def test_tracking_loss_timeout_respected(self):
        """TRACKING_LOST should only be entered after tracking_loss_timeout_sec."""
        tracker, times = _make_tracker(threshold=2.0)
        tracker._tracking_loss_timeout = 1.0
        times[0] = 0.0
        tracker.update(_open())
        times[0] = 0.5
        state = tracker.update(_unknown())   # 0.5 s since last valid — not yet lost
        assert tracker.state != ClosureState.TRACKING_LOST
        times[0] = 1.5   # 1.5 s — past timeout
        state = tracker.update(_unknown())
        assert tracker.state == ClosureState.TRACKING_LOST
