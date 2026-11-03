"""Tests for action_engine.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.action_engine import ActionEngine, Action, UNKNOWN, ActionEvent


class TestActionEngine:
    def test_unknown_gesture_not_executed(self):
        engine = ActionEngine()
        evt = engine.process(UNKNOWN)
        assert evt.accepted is False
        assert evt.action == Action.NONE.value

    def test_known_gesture_fires(self):
        engine = ActionEngine()
        evt = engine.process("open_palm")
        assert evt.accepted is True
        assert evt.action == Action.TOGGLE_PAUSE.value

    def test_cooldown_prevents_second_fire(self):
        engine = ActionEngine(cooldowns={"toggle_pause": 99.0})
        # Need release between triggers — first call succeeds
        engine.process("open_palm")
        # Reset last_gesture so cooldown is the only block
        engine._last_gesture = UNKNOWN
        evt = engine.process("open_palm")
        assert evt.accepted is False
        assert evt.reason == "cooldown"

    def test_no_release_blocks_retrigger(self):
        engine = ActionEngine()
        engine.process("open_palm")
        # Same gesture again without any UNKNOWN in between
        evt = engine.process("open_palm")
        assert evt.accepted is False
        assert evt.reason == "no_release"

    def test_release_allows_retrigger(self):
        engine = ActionEngine(cooldowns={"toggle_pause": 0.0})
        engine.process("open_palm")
        engine.process(UNKNOWN)  # release
        evt = engine.process("open_palm")
        assert evt.accepted is True

    def test_disabled_blocks_all(self):
        engine = ActionEngine(enabled=False)
        evt = engine.process("open_palm")
        assert evt.accepted is False
        assert evt.reason == "disabled"

    def test_emergency_stop(self):
        engine = ActionEngine()
        engine.emergency_stop()
        evt = engine.process("open_palm")
        assert evt.accepted is False
        assert evt.reason == "emergency_stop"

    def test_resume_after_stop(self):
        engine = ActionEngine(cooldowns={"toggle_pause": 0.0})
        engine.emergency_stop()
        engine.resume()
        evt = engine.process("open_palm")
        assert evt.accepted is True

    def test_cursor_disabled_by_default(self):
        engine = ActionEngine()
        evt = engine.process("pointing")
        assert evt.accepted is False
        assert evt.reason == "cursor_disabled"

    def test_cursor_enabled_fires(self):
        engine = ActionEngine(cursor_enabled=True)
        evt = engine.process("pointing")
        assert evt.accepted is True

    def test_click_needs_cursor_active(self):
        engine = ActionEngine(cursor_enabled=True)
        # pointing toggles cursor on
        engine.process("pointing")
        engine.process(UNKNOWN)  # release
        evt = engine.process("pinch")
        assert evt.accepted is True
        assert evt.action == Action.CLICK.value

    def test_click_without_cursor_active_rejected(self):
        engine = ActionEngine(cursor_enabled=False)
        evt = engine.process("pinch")
        assert evt.accepted is False

    def test_callback_fires_on_accept(self):
        fired = []
        engine = ActionEngine()
        engine.register_callback(Action.TOGGLE_PAUSE.value, lambda e: fired.append(e))
        engine.process("open_palm")
        assert len(fired) == 1
        assert fired[0].action == Action.TOGGLE_PAUSE.value

    def test_log_appended(self):
        engine = ActionEngine()
        engine.process("open_palm")
        engine.process(UNKNOWN)
        assert len(engine.get_log()) >= 1

    def test_not_allowlisted_raises(self):
        engine = ActionEngine()
        with pytest.raises(ValueError):
            engine.update_mapping({"open_palm": "rm -rf /"})

    def test_update_mapping_valid(self):
        engine = ActionEngine(cooldowns={"next": 0.0})
        engine.update_mapping({"open_palm": Action.NEXT.value})
        evt = engine.process("open_palm")
        assert evt.action == Action.NEXT.value

