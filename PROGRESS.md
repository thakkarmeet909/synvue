# Progress

Done:
- Tier 1: Batch 1 complete (MediaPipe Tasks models, threaded CameraService, PySide6 ivory/forest-green UI, overlays, EAR + calibration + uncertain + tracking-loss invariant, ClosureTracker, QtMultimedia AlarmManager, EyeAlertPage).
- Tier 2 (Pretrained + Custom Pipeline):
  - Pretrained MediaPipe Tasks GestureRecognizer (`src/gesture_recognizer.py`) with `gesture_recognizer.task` auto-check/download, class mapping (`Closed_Fist`->`fist`, `Open_Palm`->`open_palm`, `Pointing_Up`->`pointing`, `Thumb_Up`->`thumbs_up`, `Victory`->`two_fingers`), and palm-scaled geometric `pinch` detection.
  - Custom sklearn training path (`scripts/collect_gestures.py`, `validate_dataset.py`, `split_dataset.py`, `train_gesture.py`) preserved and selectable in Settings (`src/gesture_model.py` `GestureEngine`).
  - Shared `TemporalGestureSmoother`, confidence rejection, `ActionEngine` allowlist, cooldowns, cursor-off-by-default, emergency stop.
- Tier 3: All UI pages integrated cleanly (`OverviewPage`, `EyeAlertPage`, `GesturePage`, `CombinedPage` independent branches, `EvaluationPage`, `HistoryPage` with live `EventLogger` + auto-refresh, `SettingsPage` with model selector, `AboutPage`).
- Tier 4: Syllabus experiment scripts (`scripts/ml_experiments/`) and honest `docs/syllabus_mapping.md` (separating pretrained MediaPipe recognizer, real `test_video.mp4` latency replay, and synthetic/not-yet-run custom dataset experiments).
- Tier 5: Complete docs (`README.md`, `docs/architecture.md`, `docs/model_card.md`, `docs/demo_plan.md`, `docs/viva_guide.md`).
- Test suite: 102 passing tests (`pytest tests/`).

In progress:
- GitHub remote upload (awaiting GitHub repo remote URL or push target).

Next:
- Create/configure GitHub remote and push repository.
- Optional: collect custom webcam gesture samples across 3 sessions (`scripts/collect_gestures.py`) if custom sklearn model training is desired later.

Known issues: none (note: live webcam and real speaker checks require user hardware).
