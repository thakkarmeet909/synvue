"""Tests for src/preprocessing.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import load_jsonl, records_to_arrays  # noqa: E402

FEATURE_DIM = 63


def _make_record(label: str = "open_palm", dim: int = FEATURE_DIM) -> dict:
    return {
        "sample_id": "test-001",
        "gesture_label": label,
        "subject_id": "s01",
        "session_id": "sess-1",
        "lighting": "normal",
        "distance": "medium",
        "angle": "frontal",
        "hand_visibility": "full",
        "landmark_extraction_status": "ok",
        "dataset_version": "v1",
        "features": [0.0] * dim,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_load_jsonl_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    result = load_jsonl(empty_file)
    assert result == []


def test_load_jsonl_single_record(tmp_path: Path) -> None:
    record = _make_record()
    jsonl_file = tmp_path / "single.jsonl"
    jsonl_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
    result = load_jsonl(jsonl_file)
    assert len(result) == 1
    assert isinstance(result[0], dict)
    assert result[0]["gesture_label"] == "open_palm"


def test_records_to_arrays_shape() -> None:
    records = [_make_record(dim=63) for _ in range(3)]
    X, y = records_to_arrays(records)
    assert X.shape == (3, 63)
    assert len(y) == 3
    assert all(label == "open_palm" for label in y)
    assert X.dtype == np.float32
