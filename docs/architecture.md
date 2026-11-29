# SYNVUE System Architecture

## 1. Overview & Core Philosophy
SYNVUE is an educational, multi-branch, real-time computer vision system that simultaneously runs:
1. **Drowsiness / Prolonged Eye Closure Detection** (safety-critical alerting).
2. **Contactless Hand Gesture Recognition & Safe Action Mapping** (human-computer interaction).

The architecture is strictly divided into decoupled, asynchronous processing pipelines to ensure failure in one modality (e.g., hand occlusion or lost tracking) never impacts the other.

```mermaid
flowchart TD
    Cam[Webcam / Test Video Thread] -->|Thread-Safe Bounded Queue| Preproc[Frame Preprocessing & Timestamping]
    Preproc --> FaceBranch[Face Landmark Landmarker Tasks API]
    Preproc --> HandBranch[Hand Landmark Landmarker Tasks API]
    
    subgraph Eye Branch
        FaceBranch --> EAR[Eye Aspect Ratio Calculation]
        EAR --> Calib[EAR Calibration & Uncertainty Logic]
        Calib --> FSM[Monotonic Closure Tracker FSM]
        FSM --> Alarm[QtMultimedia QSoundEffect + Visual Alert]
    end

    subgraph Gesture Branch
        Preproc -->|Mode: Pretrained default| MPGR[MediaPipe Pretrained GestureRecognizer + Geometric Pinch]
        Preproc -->|Mode: Custom| HandBranch[HandLandmarker -> Wrist Normalization 63-D -> Sklearn Model]
        MPGR --> TempSmooth[Temporal Smoothing & Confidence Filter]
        HandBranch --> TempSmooth
        TempSmooth --> ActionEng[Safe Allowlisted Action Engine]
    end

    Alarm --> UI[PySide6 Desktop Application Shell]
    ActionEng --> UI
```

---

## 2. Component Breakdown

### A. Camera Ingestion Layer (`src/camera.py`)
- **Threaded Capture**: Dedicated worker thread captures frames via OpenCV `VideoCapture`.
- **Bounded Dropping Queue**: Maximum queue size of 2 frames prevents latency buildup and frame starvation.
- **Monotonic Clocks**: Frames are tagged with high-resolution monotonic timestamps (`time.monotonic()`) rather than system wall clock.
- **Graceful Fallback**: Automatically switches to an offline synthetic test video when no physical webcam is connected.

### B. Eye Closure & Safety Pipeline (`src/eye_state.py`, `src/closure_tracker.py`, `src/alarm_manager.py`)
- **Landmark Extraction**: MediaPipe Tasks `face_landmarker.task` identifies 478 3D landmarks.
- **Eye Aspect Ratio (EAR)**: Computes 6-point Euclidean distance ratio for left and right eyes.
- **Uncertainty Region**: EAR between `[0.18, 0.25]` is categorized as `UNCERTAIN` to prevent false alarm flapping.
- **Tracking-Loss Invariant**: If face tracking is lost, state transitions to `TRACKING_LOST` and never counts as eyes closed.
- **Alarm Reset & Fallback**: Driven by non-blocking PySide6 `QSoundEffect`. If audio hardware fails, an in-app visual flashing fallback banner triggers.

### C. Gesture Recognition & Action Engine (`src/gesture_recognizer.py`, `src/gesture_features.py`, `src/gesture_model.py`, `src/action_engine.py`)
- **Dual Selectable Backends** (configured in Settings -> `models.gesture_mode`):
  - **Pretrained Default (`src/gesture_recognizer.py`)**: Uses official Google MediaPipe Tasks `gesture_recognizer.task` (pretrained externally, not trained by us) mapping `Closed_Fist`, `Open_Palm`, `Pointing_Up`, `Thumb_Up`, and `Victory` to SYNVUE classes, plus palm-normalized thumb-index landmark distance (`detect_pinch`) for `pinch`.
  - **Custom Classifier (`src/gesture_features.py` + `src/gesture_model.py`)**: Translates all 21 hand landmarks relative to landmark 0 (wrist), normalizes by maximum distance for scale invariance, and feeds a Scikit-Learn pipeline (`StandardScaler` + classifier + `LabelEncoder`) saved via `joblib`.
- **Confidence Filtering**: Predictions with confidence $< 0.55$ are rejected to `unknown_or_no_action`.
- **Temporal Smoothing**: Requires a dominant gesture to persist for $\ge 0.4$ seconds before firing.
- **Action Allowlist**: Supports only explicit allowed actions (`toggle_pause`, `confirm`, `next`, `cancel`, `cursor_mode`, `click`). Disables arbitrary shell commands.
- **Emergency Stop**: Global software cutoff immediately stops all cursor or action hooks.

### D. User Interface Shell (`ui/`)
- Built in PySide6 with a clean, low-fatigue design identity: Ivory `#F7F5EF`, Forest Green `#245B45`, Charcoal `#252923`.
- Pages:
  - **Overview**: Live feed and system status summary.
  - **Eye Alert**: Live EAR plot, calibration bar, alarm test & reset.
  - **Gesture Control**: Live gesture classification, confidence, action log, emergency stop.
  - **Combined Mode**: Independent dual-branch monitoring with unified status banner.
  - **Model & Evaluation**: Live benchmark metrics and test set evaluation.
  - **Event History**: Auditable tabular log of system, closure, alarm, and gesture events.
  - **Settings**: Dynamic threshold configuration and gesture-to-action remapping.

