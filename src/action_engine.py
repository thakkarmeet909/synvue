"""Gesture action engine — maps stable gesture labels to allowlisted actions.

Design goals:
- Strict allowlist: no terminal commands, no arbitrary keyboard macros.
- Cursor control OFF by default until explicitly enabled.
- Per-action cooldowns.
- Emergency stop.
- Action log for UI display.
- Settings-driven mapping (editable at runtime).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

log = logging.getLogger(__name__)

UNKNOWN = "unknown_or_no_action"

# ─────────────────────────── Allowlisted action names ──────────────────────
class Action(str, Enum):
    NONE            = "none"
    TOGGLE_PAUSE    = "toggle_pause"        # open_palm
    CONFIRM         = "confirm"             # thumbs_up
    NEXT            = "next"                # two_fingers
    CANCEL          = "cancel"              # fist
    CURSOR_MODE     = "cursor_mode"         # pointing  (disabled by default)
    CLICK           = "click"               # pinch     (only when cursor active)
    EMERGENCY_STOP  = "emergency_stop"      # reserved

ALLOWLISTED = {a.value for a in Action}

# Default gesture → action mapping
DEFAULT_MAPPING: dict[str, str] = {
    "open_palm":  Action.TOGGLE_PAUSE.value,
    "thumbs_up":  Action.CONFIRM.value,
    "two_fingers": Action.NEXT.value,
    "fist":       Action.CANCEL.value,
    "pointing":   Action.CURSOR_MODE.value,
    "pinch":      Action.CLICK.value,
    UNKNOWN:      Action.NONE.value,
}

# Cooldown seconds per action
DEFAULT_COOLDOWNS: dict[str, float] = {
    Action.TOGGLE_PAUSE.value:  1.5,
    Action.CONFIRM.value:       2.0,
    Action.NEXT.value:          1.0,
    Action.CANCEL.value:        1.5,
    Action.CURSOR_MODE.value:   1.0,
    Action.CLICK.value:         0.5,
    Action.NONE.value:          0.0,
}


@dataclass
class ActionEvent:
    timestamp: float
    gesture: str
    action: str
    accepted: bool
    reason: str = ""


class ActionEngine:
    """Maps gesture labels → allowlisted actions with cooldowns and mode guards."""

    def __init__(
        self,
        mapping: Optional[dict[str, str]] = None,
        cooldowns: Optional[dict[str, float]] = None,
        enabled: bool = True,
        cursor_enabled: bool = False,
    ) -> None:
        self._mapping = dict(mapping or DEFAULT_MAPPING)
        self._cooldowns = dict(cooldowns or DEFAULT_COOLDOWNS)
        self._enabled = enabled
        self._cursor_enabled = cursor_enabled
        self._cursor_active = False
        self._stopped = False

        self._last_fired: dict[str, float] = {}   # action → last timestamp
        self._last_gesture: str = UNKNOWN           # for release detection
        self._pending_confirm: Optional[str] = None # action waiting for confirm

        self._log: list[ActionEvent] = []
        self._callbacks: dict[str, list[Callable]] = {}

    # ─────────────────────────── public API ──────────────────────────────
    def process(self, gesture: str) -> ActionEvent:
        """Feed a stable gesture label; returns the ActionEvent (accepted or not)."""
        now = time.monotonic()

        if self._stopped:
            evt = ActionEvent(now, gesture, Action.NONE.value, False, "emergency_stop")
            self._log.append(evt)
            return evt

        if not self._enabled:
            evt = ActionEvent(now, gesture, Action.NONE.value, False, "disabled")
            self._log.append(evt)
            return evt

        if gesture == UNKNOWN:
            self._last_gesture = UNKNOWN
            return ActionEvent(now, gesture, Action.NONE.value, False, "unknown")

        action = self._mapping.get(gesture, Action.NONE.value)

        # Allowlist check
        if action not in ALLOWLISTED:
            evt = ActionEvent(now, gesture, action, False, "not_allowlisted")
            self._log.append(evt)
            return evt

        # Cursor guard
        if action == Action.CLICK.value and not self._cursor_active:
            evt = ActionEvent(now, gesture, action, False, "cursor_not_active")
            self._log.append(evt)
            return evt

        if action == Action.CURSOR_MODE.value and not self._cursor_enabled:
            evt = ActionEvent(now, gesture, action, False, "cursor_disabled")
            self._log.append(evt)
            return evt

        # Release guard: don't retrigger without a neutral state in between
        if gesture == self._last_gesture and gesture != UNKNOWN:
            evt = ActionEvent(now, gesture, action, False, "no_release")
            self._log.append(evt)
            return evt

        # Cooldown
        last = self._last_fired.get(action, 0.0)
        cooldown = self._cooldowns.get(action, 1.0)
        if (now - last) < cooldown:
            evt = ActionEvent(now, gesture, action, False, "cooldown")
            self._log.append(evt)
            return evt

        # Execute
        self._last_fired[action] = now
        self._last_gesture = gesture

        if action == Action.CURSOR_MODE.value:
            self._cursor_active = not self._cursor_active
            log.info("Cursor mode: %s", "ON" if self._cursor_active else "OFF")

        evt = ActionEvent(now, gesture, action, True, "ok")
        self._log.append(evt)
        self._fire_callback(action, evt)
        log.info("Action: %s → %s", gesture, action)
        return evt

    def emergency_stop(self) -> None:
        """Disable all gesture actions immediately."""
        self._stopped = True
        self._cursor_active = False
        log.warning("EMERGENCY STOP activated")

    def resume(self) -> None:
        """Clear emergency stop."""
        self._stopped = False

    def set_enabled(self, val: bool) -> None:
        self._enabled = val

    def set_cursor_enabled(self, val: bool) -> None:
        """Enable/disable cursor-control mode (must be explicitly turned on)."""
        self._cursor_enabled = val
        if not val:
            self._cursor_active = False

    def update_mapping(self, mapping: dict[str, str]) -> None:
        """Update gesture→action map at runtime (Settings page)."""
        for v in mapping.values():
            if v not in ALLOWLISTED:
                raise ValueError(f"Action '{v}' not in allowlist")
        self._mapping.update(mapping)

    def register_callback(self, action: str, cb: Callable) -> None:
        """Register a callback for when an action fires (accepted=True)."""
        self._callbacks.setdefault(action, []).append(cb)

    def get_log(self, last_n: int = 50) -> list[ActionEvent]:
        return self._log[-last_n:]

    @property
    def is_stopped(self) -> bool:
        return self._stopped

    @property
    def cursor_active(self) -> bool:
        return self._cursor_active

    # ──────────────────────────── private ────────────────────────────────
    def _fire_callback(self, action: str, evt: ActionEvent) -> None:
        for cb in self._callbacks.get(action, []):
            try:
                cb(evt)
            except Exception as exc:
                log.exception("Action callback error: %s", exc)
