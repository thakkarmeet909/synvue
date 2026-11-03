"""Preprocessing utilities — load features, apply scaler."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_jsonl(path: str | Path) -> list[dict]:
    """Load records from a JSONL file."""
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def records_to_arrays(records: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Extract feature arrays and labels from records.
    Returns (X, y) where X.shape = (N, FEATURE_DIM)."""
    X = np.array([r["features"] for r in records], dtype=np.float32)
    y = [r["gesture_label"] for r in records]
    return X, y
