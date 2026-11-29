"""Error metrics experiment — Unit II:
Measures genuine MAE and RMSE on this machine for:
1. End-to-end processing latency across frames from assets/test_video.mp4
   (running real FaceLandmarkDetector + PretrainedGestureRecognizer inference).
2. Deterministic ClosureTracker alarm onset overshoot when replaying simulated
   30 Hz eye-closure frame arrival times.

Outputs:
  reports/error_metrics.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.closure_tracker import ClosureTracker
from src.config import settings
from src.eye_state import EyeState, EyeStateResult, SingleEyeResult
from src.face_landmarks import FaceLandmarkDetector
from src.gesture_recognizer import PretrainedGestureRecognizer

REPORTS = ROOT / "reports"


def measure_real_video_latency() -> dict[str, float]:
    """Run real MediaPipe inference over assets/test_video.mp4 and compute latency MAE/RMSE."""
    video_path = ROOT / "assets" / "test_video.mp4"
    face_path = settings.abs_path(settings.models.get("face_landmarker", "models/face_landmarker.task"))
    gest_path = settings.abs_path(settings.models.get("gesture_recognizer", "models/gesture_recognizer.task"))

    face_det = FaceLandmarkDetector(face_path)
    gest_rec = PretrainedGestureRecognizer(gest_path)
    if not face_det.load() or not gest_rec.load():
        raise RuntimeError("MediaPipe .task models must exist in models/ to measure real latency.")

    latencies_ms: list[float] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            f_res = face_det.detect(rgb)
            g_res = gest_rec.recognize(rgb)
            latencies_ms.append(f_res.latency_ms + g_res.latency_ms)
    finally:
        cap.release()
        face_det.close()
        gest_rec.close()

    arr = np.array(latencies_ms, dtype=np.float64)
    target_budget_ms = 33.33  # 30 FPS real-time budget
    errs = arr - target_budget_ms
    return {
        "n_frames": float(len(arr)),
        "target_ms": target_budget_ms,
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mae_vs_budget_ms": float(np.mean(np.abs(errs))),
        "rmse_vs_budget_ms": float(np.sqrt(np.mean(errs ** 2))),
    }


def measure_closure_tracker_overshoot(threshold_sec: float = 2.0, fps: float = 30.0) -> dict[str, float]:
    """Replay ClosureTracker with deterministic frame intervals around threshold_sec."""
    closed_res = EyeStateResult(
        left=SingleEyeResult(state=EyeState.CLOSED, ear=0.14),
        right=SingleEyeResult(state=EyeState.CLOSED, ear=0.14),
        combined=EyeState.CLOSED,
        mean_ear=0.14,
        valid=True,
    )
    open_res = EyeStateResult(
        left=SingleEyeResult(state=EyeState.OPEN, ear=0.30),
        right=SingleEyeResult(state=EyeState.OPEN, ear=0.30),
        combined=EyeState.OPEN,
        mean_ear=0.30,
        valid=True,
    )

    dt = 1.0 / fps
    overshoots: list[float] = []
    # Sweep initial sub-frame phase offsets across 1 frame period
    for phase_idx in range(30):
        t = [0.0]
        tracker = ClosureTracker(threshold_sec=threshold_sec, clock_fn=lambda: t[0])
        tracker.update(open_res)
        t[0] += (phase_idx / 30.0) * dt
        closure_start = t[0]
        while True:
            state = tracker.update(closed_res)
            if state.alarm_triggered:
                overshoots.append((t[0] - closure_start) - threshold_sec)
                break
            t[0] += dt

    arr = np.array(overshoots, dtype=np.float64)
    return {
        "n_trials": float(len(arr)),
        "target_sec": threshold_sec,
        "mean_delay_sec": float(threshold_sec + np.mean(arr)),
        "mae_overshoot_sec": float(np.mean(np.abs(arr))),
        "rmse_overshoot_sec": float(np.sqrt(np.mean(arr ** 2))),
    }


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    lat = measure_real_video_latency()
    alm = measure_closure_tracker_overshoot(threshold_sec=2.0, fps=30.0)

    out_csv = REPORTS / "error_metrics.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric_domain", "target_value", "mean_observed", "mae", "rmse", "unit", "source"])
        w.writerow([
            "alarm_delay_overshoot",
            f"{alm['target_sec']:.3f}",
            f"{alm['mean_delay_sec']:.4f}",
            f"{alm['mae_overshoot_sec']:.4f}",
            f"{alm['rmse_overshoot_sec']:.4f}",
            "seconds",
            f"deterministic_closure_tracker_replay_30fps_n{int(alm['n_trials'])}",
        ])
        w.writerow([
            "combined_inference_latency",
            f"{lat['target_ms']:.2f}",
            f"{lat['mean_ms']:.2f}",
            f"{lat['mae_vs_budget_ms']:.2f}",
            f"{lat['rmse_vs_budget_ms']:.2f}",
            "milliseconds",
            f"real_video_replay_n{int(lat['n_frames'])}_median_{lat['median_ms']:.2f}ms_p95_{lat['p95_ms']:.2f}ms",
        ])

    print("=== Error Metrics: MAE & RMSE Evaluation ===")
    print(
        f"Alarm Delay Replay (n={int(alm['n_trials'])}): "
        f"MAE = {alm['mae_overshoot_sec']*1000:.2f} ms | RMSE = {alm['rmse_overshoot_sec']*1000:.2f} ms"
    )
    print(
        f"Combined Inference Latency (n={int(lat['n_frames'])} frames from test_video.mp4): "
        f"Mean = {lat['mean_ms']:.2f} ms | Median = {lat['median_ms']:.2f} ms | "
        f"P95 = {lat['p95_ms']:.2f} ms | MAE vs 33.33ms = {lat['mae_vs_budget_ms']:.2f} ms | "
        f"RMSE = {lat['rmse_vs_budget_ms']:.2f} ms"
    )
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
