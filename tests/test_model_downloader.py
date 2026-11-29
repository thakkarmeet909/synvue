"""Unit tests for model_downloader.py — first-run check and cache verification."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.model_downloader import ensure_models, _MODELS_DIR, _URLS


def test_ensure_models_returns_existing_files():
    """Verify ensure_models returns existing model files without re-downloading."""
    paths = ensure_models()
    assert "hand_landmarker.task" in paths
    assert "face_landmarker.task" in paths
    assert "gesture_recognizer.task" in paths
    assert paths["hand_landmarker.task"].exists()
    assert paths["face_landmarker.task"].exists()
    assert paths["gesture_recognizer.task"].exists()
    assert paths["hand_landmarker.task"].stat().st_size > 1_000_000
    assert paths["face_landmarker.task"].stat().st_size > 1_000_000
    assert paths["gesture_recognizer.task"].stat().st_size > 1_000_000


def test_ensure_models_skips_download_when_present():
    """Verify that _download is not called when valid models are already in models/."""
    with patch("src.model_downloader._download") as mock_download:
        paths = ensure_models()
        mock_download.assert_not_called()
        assert paths["hand_landmarker.task"].exists()
        assert paths["face_landmarker.task"].exists()
        assert paths["gesture_recognizer.task"].exists()
