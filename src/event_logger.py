"""Simple in-memory event logger with optional CSV export."""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Event:
    timestamp: float
    category: str   # "alarm" | "closure" | "tracking" | "gesture" | "system"
    message: str
    data: dict = field(default_factory=dict)


class EventLogger:
    def __init__(self, max_events: int = 1000) -> None:
        self._events: list[Event] = []
        self._max = max_events

    def log(self, category: str, message: str, **data) -> None:
        evt = Event(timestamp=time.monotonic(), category=category, message=message, data=data)
        self._events.append(evt)
        if len(self._events) > self._max:
            self._events.pop(0)

    def recent(self, n: int = 50) -> list[Event]:
        return self._events[-n:]

    def export_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "category", "message", "data"])
            for e in self._events:
                writer.writerow([e.timestamp, e.category, e.message, str(e.data)])

    def clear(self) -> None:
        self._events.clear()
