"""Centralised config loader for SYNVUE."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
_SETTINGS_PATH = _ROOT / "config" / "settings.json"


def _load() -> dict[str, Any]:
    with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class Config:
    """Thin wrapper around settings.json with dot-access helpers."""

    def __init__(self) -> None:
        self._data = _load()

    def get(self, *keys: str, default: Any = None) -> Any:
        node = self._data
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    def reload(self) -> None:
        self._data = _load()

    # ---- shortcuts --------------------------------------------------------
    @property
    def camera(self) -> dict:
        return self._data["camera"]

    @property
    def eye_alert(self) -> dict:
        return self._data["eye_alert"]

    @property
    def alarm(self) -> dict:
        return self._data["alarm"]

    @property
    def ui(self) -> dict:
        return self._data["ui"]

    @property
    def models(self) -> dict:
        return self._data["models"]

    @property
    def gesture(self) -> dict:
        return self._data.get("gesture", {})

    def abs_path(self, relative: str) -> Path:
        """Return absolute path relative to project root."""
        return _ROOT / relative

    @property
    def root(self) -> Path:
        return _ROOT


# Singleton used everywhere
settings = Config()
