"""Unit and integration tests for CameraService."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from src.camera import CameraService, CameraStatus, CameraFrame, generate_test_video


@pytest.fixture(scope="session")
def test_video_path(tmp_path_factory) -> Path:
    fn = tmp_path_factory.mktemp("media") / "test_feed.mp4"
    return generate_test_video(fn, duration_sec=1.0, fps=20)


class TestCameraStatus:
    def test_status_states_exist(self):
        assert CameraStatus.INITIALIZING
        assert CameraStatus.CONNECTED
        assert CameraStatus.RUNNING
        assert CameraStatus.PAUSED
        assert CameraStatus.DISCONNECTED
        assert CameraStatus.ERROR


class TestCameraVideoFallback:
    def test_start_read_stop_with_test_video(self, test_video_path):
        svc = CameraService(
            device_index=-1,
            test_video=str(test_video_path),
            mirror=True,
            queue_maxsize=2,
            target_fps=30,
        )
        assert svc.status == CameraStatus.INITIALIZING

        ok = svc.start()
        assert ok is True
        assert svc.status in (CameraStatus.CONNECTED, CameraStatus.RUNNING)

        # Wait for at least one frame
        frame = None
        for _ in range(30):
            frame = svc.read_frame()
            if frame is not None:
                break
            time.sleep(0.05)

        assert frame is not None
        assert isinstance(frame, CameraFrame)
        assert frame.timestamp > 0.0
        assert frame.raw.shape == (480, 640, 3)
        assert frame.display.shape == (480, 640, 3)
        assert frame.is_mirrored is True
        # Raw is BGR, display is RGB (and mirrored) — they should not be identical
        assert not np.array_equal(frame.raw, frame.display)

        # Stop camera
        svc.stop()
        assert svc.status == CameraStatus.DISCONNECTED

    def test_unmirrored_camera(self, test_video_path):
        svc = CameraService(
            device_index=-1,
            test_video=str(test_video_path),
            mirror=False,
            queue_maxsize=2,
        )
        svc.start()
        frame = None
        for _ in range(20):
            frame = svc.read_frame()
            if frame is not None:
                break
            time.sleep(0.05)

        assert frame is not None
        assert frame.is_mirrored is False
        svc.stop()


class TestBoundedQueue:
    def test_stale_frames_discarded(self, test_video_path):
        svc = CameraService(
            device_index=-1,
            test_video=str(test_video_path),
            queue_maxsize=2,
            target_fps=60,
        )
        svc.start()
        # Sleep to let producer generate multiple frames without reading
        time.sleep(0.3)
        # Bounded queue should never exceed maxsize=2
        assert svc._queue.qsize() <= 2
        svc.stop()


class TestPauseResume:
    def test_pause_and_resume(self, test_video_path):
        svc = CameraService(
            device_index=-1,
            test_video=str(test_video_path),
            queue_maxsize=2,
        )
        svc.start()
        time.sleep(0.1)
        assert svc.status == CameraStatus.RUNNING

        svc.pause()
        assert svc.status == CameraStatus.PAUSED

        svc.resume()
        assert svc.status == CameraStatus.RUNNING
        svc.stop()


class TestErrorHandling:
    def test_invalid_source_reports_error(self, tmp_path):
        non_existent = tmp_path / "does_not_exist.mp4"
        svc = CameraService(device_index=-1, test_video=str(non_existent))
        ok = svc.start()
        assert ok is False
        assert svc.status == CameraStatus.ERROR
        assert len(svc.last_error) > 0
