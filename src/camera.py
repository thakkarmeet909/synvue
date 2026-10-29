"""Threaded camera service for SYNVUE.

Design:
- One background thread opens the capture device and pushes (timestamp, frame)
  pairs into a bounded Queue(maxsize=2) — stale frames are discarded.
- The main thread calls read_frame() which returns the latest frame or None.
- Status states: INITIALIZING → CONNECTED → RUNNING → PAUSED / DISCONNECTED / ERROR.
- Keeps raw_frame separate from display_frame so landmark overlays
  do not corrupt inference input.
- Falls back to a test-video file when device_index < 0 or on open failure.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


class CameraStatus(Enum):
    INITIALIZING = auto()
    CONNECTED = auto()
    RUNNING = auto()
    PAUSED = auto()
    DISCONNECTED = auto()
    ERROR = auto()


@dataclass
class CameraFrame:
    """Container keeping raw and display copies separate."""
    timestamp: float          # monotonic seconds
    raw: np.ndarray           # BGR, unmodified — for inference
    display: np.ndarray       # RGB copy — safe to draw on
    frame_index: int = 0


@dataclass
class CameraService:
    """Thread-safe camera service.

    Usage::
        svc = CameraService()
        svc.start()
        frame = svc.read_frame()   # CameraFrame | None
        svc.stop()
    """
    device_index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 30
    mirror: bool = True
    queue_maxsize: int = 2
    test_video: Optional[str] = None   # path to fallback video file

    # internal
    _cap: Optional[cv2.VideoCapture] = field(default=None, init=False, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, init=False, repr=False)
    _queue: queue.Queue = field(init=False, repr=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _status: CameraStatus = field(default=CameraStatus.INITIALIZING, init=False, repr=False)
    _status_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _frame_index: int = field(default=0, init=False, repr=False)
    _last_error: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        self._queue = queue.Queue(maxsize=self.queue_maxsize)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    @property
    def status(self) -> CameraStatus:
        with self._status_lock:
            return self._status

    @property
    def last_error(self) -> str:
        return self._last_error

    def start(self) -> bool:
        """Open the camera and start the capture thread.  Returns True on success."""
        self._stop_event.clear()
        self._set_status(CameraStatus.INITIALIZING)

        opened = self._open_capture()
        if not opened:
            self._set_status(CameraStatus.ERROR)
            return False

        self._set_status(CameraStatus.CONNECTED)
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="CameraCapture")
        self._thread.start()
        return True

    def stop(self) -> None:
        """Signal the capture thread to stop and release the device."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._release()
        self._set_status(CameraStatus.DISCONNECTED)

    def pause(self) -> None:
        self._set_status(CameraStatus.PAUSED)

    def resume(self) -> None:
        if self.status == CameraStatus.PAUSED:
            self._set_status(CameraStatus.RUNNING)

    def read_frame(self) -> Optional[CameraFrame]:
        """Return the most recent frame (non-blocking).  Returns None if not available."""
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    # ------------------------------------------------------------------ #
    #  Internal                                                            #
    # ------------------------------------------------------------------ #

    def _set_status(self, s: CameraStatus) -> None:
        with self._status_lock:
            self._status = s

    def _open_capture(self) -> bool:
        # Try the real device first
        sources_to_try: list[int | str] = []
        if self.device_index >= 0:
            sources_to_try.append(self.device_index)
        if self.test_video:
            sources_to_try.append(self.test_video)

        for src in sources_to_try:
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW if isinstance(src, int) else cv2.CAP_ANY)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                self._cap = cap
                log.info("Camera opened: source=%s", src)
                return True
            cap.release()
            log.warning("Failed to open source: %s", src)

        self._last_error = "No camera or test-video source available."
        log.error(self._last_error)
        return False

    def _release(self) -> None:
        if self._cap and self._cap.isOpened():
            self._cap.release()
            self._cap = None

    def _capture_loop(self) -> None:
        self._set_status(CameraStatus.RUNNING)
        consecutive_failures = 0
        interval = 1.0 / max(self.target_fps, 1)

        while not self._stop_event.is_set():
            if self.status == CameraStatus.PAUSED:
                time.sleep(0.05)
                continue

            t_start = time.monotonic()

            if not self._cap or not self._cap.isOpened():
                self._attempt_reconnect()
                time.sleep(0.5)
                continue

            ret, bgr = self._cap.read()
            if not ret or bgr is None:
                consecutive_failures += 1
                log.warning("Frame read failed (%d)", consecutive_failures)
                if consecutive_failures >= 10:
                    self._set_status(CameraStatus.DISCONNECTED)
                    self._attempt_reconnect()
                time.sleep(0.1)
                continue

            consecutive_failures = 0
            self._frame_index += 1

            if self.mirror:
                bgr = cv2.flip(bgr, 1)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame = CameraFrame(
                timestamp=time.monotonic(),
                raw=bgr.copy(),
                display=rgb,
                frame_index=self._frame_index,
            )

            # Discard stale frame if consumer is slow
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put_nowait(frame)

            # Pace the loop
            elapsed = time.monotonic() - t_start
            sleep_for = interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

        log.info("Capture loop exited")

    def _attempt_reconnect(self) -> None:
        log.info("Attempting camera reconnect …")
        self._release()
        time.sleep(1.0)
        if self._open_capture():
            self._set_status(CameraStatus.RUNNING)
        else:
            self._set_status(CameraStatus.ERROR)
