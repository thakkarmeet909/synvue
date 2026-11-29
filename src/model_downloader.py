"""MediaPipe model download helper — first-run check.

Downloads hand_landmarker.task and face_landmarker.task from the official
MediaPipe storage bucket if they are not already present in models/.
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

_URLS: dict[str, str] = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    "gesture_recognizer.task": (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/1/gesture_recognizer.task"
    ),
}


def _download(name: str, url: str, dest: Path) -> None:
    log.info("Downloading %s …", name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
        log.info("Saved %s (%d KB)", name, dest.stat().st_size // 1024)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def ensure_models(progress_cb=None) -> dict[str, Path]:
    """Ensure both .task files exist. Returns mapping name -> path.

    Args:
        progress_cb: optional callable(name, fraction) for UI progress.
    """
    results: dict[str, Path] = {}
    for idx, (name, url) in enumerate(_URLS.items()):
        dest = _MODELS_DIR / name
        if dest.exists() and dest.stat().st_size > 10_000:
            log.debug("%s already present", name)
        else:
            if progress_cb:
                progress_cb(name, idx / len(_URLS))
            _download(name, url, dest)
        results[name] = dest
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ensure_models()
