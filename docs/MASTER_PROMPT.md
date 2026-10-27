# MASTER PROJECT PROMPT — SYNVUE
## Real-Time Hand Gesture Control + Eye-Closure Alert System

### WORKING MODE (READ FIRST)

Work from PROGRESS.md. Work in two batches:
- **Batch 1:** Milestones 1, 2, 3, 6 (foundation, landmarks, eye alert, audio alarm).
- **Batch 2:** Milestones 4, 5, 7, 8, 9 (gestures, combined mode, dashboard, evaluation, docs, syllabus experiments in Section 22).

Commit after each milestone, update PROGRESS.md, then continue. Stop and ask if a phase fails its tests twice or if the user must supply something (camera test, dataset, audio check).

### ROLE AND EXPECTATIONS

Act as a senior computer-vision engineer, machine-learning engineer, Python desktop application developer, and product UI/UX designer.

Build a complete, working, locally executable application named **SYNVUE**.

This is a third-semester BTech CSE Artificial Intelligence and Machine Learning project. It must be technically credible, demonstrable in a classroom, easy to explain during a viva, and organized so that the ML models, data pipeline, evaluation scripts, and UI can be developed and tested independently.

Do not build a frontend-only prototype. Do not fabricate predictions, model accuracy, datasets, confidence scores, or evaluation results.

Implement the project incrementally. Test each phase before moving to the next. Preserve working functionality when making changes.

---

# SECTION 1 — PROJECT OBJECTIVE

SYNVUE is a real-time computer-vision application that combines two independent capabilities:

**Module A: Hand Gesture Intelligence**
- Detect hands using a webcam.
- Extract hand landmarks.
- Recognize a defined set of hand gestures using a trainable machine-learning classifier.
- Map recognized gestures to configurable computer actions.
- Prevent accidental or repeated actions through confidence checks, temporal smoothing, and cooldowns.

**Module B: Eye-State and Prolonged-Closure Alert**
- Detect a face and estimate whether the eyes are open, closed, or uncertain.
- Measure the duration of sustained eye closure using real elapsed time.
- Trigger an audible alarm when the configured experimental threshold is reached.
- Avoid alarming on ordinary short blinks.
- Handle face-tracking loss without falsely treating missing data as closed eyes or as proof that the user is alert.

Both modules must operate independently and be available through one application.

The app must support:
1. Gesture Control mode.
2. Eye Alert mode.
3. Combined mode.
4. A dashboard for live status, diagnostics, and event history.

Important: This is an educational computer-vision prototype, not a medical diagnostic system or certified driver-safety device. Eye closure alone does not prove drowsiness.

---

# SECTION 2 — DEVELOPMENT PRINCIPLES

1. Build real functionality before polishing the interface.
2. Use actual webcam frames and actual model outputs.
3. Use real, locally stored datasets and reproducible training scripts.
4. Never hardcode successful predictions or invented evaluation metrics.
5. Never display a model as trained if its model file is missing.
6. If the camera, model, audio device, or required dependency fails, show a useful error and recovery instructions.
7. Use a configuration file for thresholds, camera settings, gesture mappings, and performance options.
8. Separate camera capture, inference, business logic, audio playback, and UI rendering.
9. Keep the interface responsive while inference runs.
10. Use safe, allowlisted computer actions rather than arbitrary shell commands.
11. Keep personal camera recordings private by default.
12. Make the application usable offline after dependencies and required model assets have been installed.

Do not implement every feature in one enormous source file.

---

# SECTION 3 — REQUIRED TECHNOLOGY STACK

Use Python as the primary language.

Core dependencies:
- Python 3.11 (3.12 acceptable after verifying package support). Windows target.
- OpenCV for camera access and image processing.
- MediaPipe for hand and face landmarks, using the **MediaPipe Tasks API** (HandLandmarker, FaceLandmarker). These need separate `.task` model files downloaded once into `models/` with a first-run check. Verify the exact installed API before implementation; do not use removed legacy APIs unless verified to work.
- NumPy for numerical processing.
- scikit-learn for gesture classification and evaluation.
- pandas for dataset metadata and evaluation reports.
- joblib for saving compatible scikit-learn models.
- PySide6 for the desktop UI.
- **Audio: PySide6 QtMultimedia (QSoundEffect or QMediaPlayer).** Do not use simpleaudio (poorly maintained, install failures on newer Python).
- pytest for unit and integration tests.
- Matplotlib for confusion matrices and evaluation charts.

Use MediaPipe Face Landmarker (optionally with blendshapes) for eye landmarks.

For hand detection, use the MediaPipe Hand Landmarker and its 21 hand landmarks.

Use a small multilayer perceptron as an optional comparison against the baseline Random Forest.

Do not introduce TensorFlow, PyTorch, a cloud API, or a large deep-learning model unless a clearly defined feature requires it. (XGBoost is allowed for the model comparison in Section 22.)

Pin compatible dependency versions in requirements.txt after verifying that the environment works.

---

# SECTION 4 — VISUAL DESIGN AND UI/UX DIRECTION

## 4.1 Design identity

Create a distinctive professional interface that looks like a real desktop engineering product, not a generic AI-generated dashboard.

- Warm ivory or off-white primary background.
- Forest green for active states and primary controls.
- Graphite or charcoal for headings and technical labels.
- Muted orange or rust for warnings.
- Pale sage for secondary panels.
- Thin borders, subtle separators, and restrained shadows.
- Generous spacing and clear visual hierarchy.
- Strong typography with readable sizes.
- Simple line icons with consistent stroke weight.
- Real charts and status indicators based on application state.

Suggested palette:
- Main background: #F7F5EF
- Surface: #FFFFFF
- Primary green: #245B45
- Dark text: #252923
- Secondary text: #6C726B
- Border: #E2E2D9
- Warning orange: #C66A36
- Soft green surface: #E8EFE8

These are starting values; maintain accessible contrast.

## 4.2 Explicitly prohibited design choices

Do not use:
- Dark-purple or blue-purple AI themes.
- Glowing neon gradients.
- Glassmorphism everywhere.
- Giant gradient headings.
- Generic AI robot illustrations.
- Decorative neural-network backgrounds.
- Excessive rounded cards.
- Excessive emojis.
- Fake live charts or animated statistics.
- Decorative controls that do nothing.
- A layout that resembles a generic AI SaaS landing page.

Do not use image generation to create the application interface. Build the UI from real components and data.

The design should feel closer to a well-designed desktop productivity application, laboratory instrument, or modern editorial dashboard.

## 4.3 Application layout

Create a desktop application with:

**Left sidebar**
- Overview
- Gesture Control
- Eye Alert
- Combined Mode
- Model & Evaluation
- Event History
- Settings
- About

**Top header**
- SYNVUE wordmark.
- Camera connection status.
- Current operating mode.
- Settings shortcut.
- Clear application status.

**Main workspace**
- A large live camera preview.
- Hand landmark overlays when appropriate.
- Face and eye landmark overlays when appropriate.
- Recognized gesture and confidence.
- Eye state and closure duration.
- Alarm state.
- FPS and processing latency.
- Clear Start, Pause, Stop Camera, and Reset controls.

**Right-side diagnostic panel or lower status section**
- Current gesture.
- Current eye state.
- Current threshold.
- Model status.
- Recent events.
- Tracking warnings.

Keep the layout functional at common laptop resolutions. Do not allow the live camera preview to crowd out important status information.

## 4.4 Interaction quality

- Every button must perform a real action.
- Provide visible hover, pressed, active, disabled, and error states.
- Use short, clear labels.
- Ask for confirmation before enabling potentially disruptive system actions.
- Provide keyboard-accessible controls where practical.
- Never hide critical warnings behind decorative icons.
- Ensure the application remains usable if the camera is disconnected.

---

# SECTION 5 — PHASE 1: PROJECT FOUNDATION

Create the project directory with this initial structure:

```
synvue/
    app.py
    requirements.txt
    README.md
    .gitignore
    AGENTS.md
    PROGRESS.md
    config/
        settings.json
    assets/
        alarm.wav
    data/
        raw/
        processed/
        annotations/
        splits/
    models/
        gesture/
        eye/
    src/
        camera.py
        preprocessing.py
        hand_landmarks.py
        face_landmarks.py
        gesture_features.py
        gesture_model.py
        eye_state.py
        closure_tracker.py
        alarm_manager.py
        action_engine.py
        event_logger.py
        monitoring.py
        config.py
    ui/
        main_window.py
        camera_view.py
        dashboard.py
        gesture_page.py
        eye_alert_page.py
        evaluation_page.py
        settings_page.py
    scripts/
        collect_gestures.py
        annotate_eye_data.py
        train_gesture_model.py
        train_eye_model.py
        evaluate.py
        replay_video.py
        ml_experiments/
    tests/
        test_gesture_features.py
        test_eye_state.py
        test_closure_tracker.py
        test_alarm_manager.py
        test_action_engine.py
        test_integration.py
    docs/
        MASTER_PROMPT.md
        architecture.md
        data_collection.md
        evaluation.md
        syllabus_mapping.md
    reports/
```

Adjust this structure when necessary, but keep modules logically separated.

First:
1. Create the Python environment.
2. Install compatible dependencies.
3. Verify imports.
4. Verify camera access.
5. Verify MediaPipe model asset availability (download `.task` files if missing).
6. Display live camera frames.
7. Implement clean application shutdown and camera release.

Do not begin model training until the camera and dependency pipeline works.

Deliver a working Phase 1 application before proceeding.

---

# SECTION 6 — PHASE 2: CAMERA PIPELINE

Implement a dedicated camera service.

Requirements:
- Enumerate or configure the webcam device.
- Open the selected camera.
- Capture frames without blocking UI updates.
- Maintain timestamps for frames.
- Optionally resize frames for inference.
- Convert BGR/RGB formats correctly.
- Support preview mirroring without corrupting landmark coordinate conventions.
- Handle camera disconnection.
- Release resources on application exit.
- Prevent multiple modules from opening conflicting camera streams.

Use a single shared camera service where possible.

Separate the captured frame from the display image so overlays and preview mirroring do not accidentally modify the original inference input.

Provide camera status: Initializing, Connected, Running, Paused, Disconnected, Error.

If no camera is available, show an explicit error and a documented test-video mode rather than crashing.

Use a thread-safe frame queue or an equivalent architecture. Avoid building an unlimited queue of stale frames.

---

# SECTION 7 — PHASE 3: HAND GESTURE DATA FOUNDATION

Implement a reproducible dataset collection tool.

Initial supported classes:
1. open_palm
2. thumbs_up
3. two_fingers
4. fist
5. pointing
6. pinch
7. unknown_or_no_action

Do not assume that a pretrained hand landmark detector already classifies these gestures. It provides landmarks; the gesture classifier must be trained or otherwise explicitly implemented.

## Data collection

Primary source: custom webcam samples collected with the collection tool. Optionally supplement with a **small subset** of a public dataset such as HaGRID for compatible classes, after checking the label mapping and license. Do not download the full HaGRID dataset (very large).

For each example, store:
- Sample ID.
- Gesture label.
- Participant ID or pseudonymous subject ID.
- Recording session ID.
- Lighting condition.
- Camera distance.
- Approximate camera angle.
- Hand visibility status.
- Landmark extraction status.
- Dataset version.

Avoid collecting unnecessary identifying information. Store landmarks, not raw images, by default.

Initial collection target:
- Approximately 300–500 diverse examples per class.
- Include unsupported gestures and no-hand frames.
- Collect across multiple sessions and conditions.

This is an initial target, not a guarantee of generalization.

## Data validation

Implement:
- Missing-landmark checks.
- Invalid-value checks.
- Label validation.
- Duplicate and near-duplicate detection where feasible.
- Class-distribution reports.
- Dataset summaries.
- Clear train, validation, and test manifests.

Split by participant or recording session. Do not randomly distribute adjacent video frames into different splits.

Keep the test split untouched during tuning.

---

# SECTION 8 — PHASE 4: HAND LANDMARKS AND FEATURE ENGINEERING

Use MediaPipe Hand Landmarker.

For each detected hand:
1. Extract the 21 hand landmarks.
2. Obtain the required coordinate representation.
3. Normalize the coordinates relative to the wrist and hand scale.
4. Handle zero or invalid scale values.
5. Optionally compute finger joint angles and selected inter-landmark distances.
6. Include a consistent handedness representation if useful.
7. Validate the feature dimensions.
8. Handle missing hands explicitly.

A basic 3D landmark vector contains 63 coordinate values for one hand.

Do not blindly concatenate unnormalized coordinates from different camera positions.

Compare:
- Normalized landmark coordinates.
- Coordinates plus selected geometric features.

Document the chosen feature representation and keep the preprocessing identical between training and inference.

---

# SECTION 9 — PHASE 5: TRAIN THE GESTURE CLASSIFIER

Build a real supervised ML training pipeline.

## Baseline model

Train a scikit-learn RandomForestClassifier. Evaluate an optional small MLP classifier as a comparison (the wider model comparison is in Section 22).

Training script requirements:
- Load the versioned dataset.
- Validate labels and feature dimensions.
- Use training data for fitting.
- Use validation data for model and threshold selection.
- Preserve the held-out test set.
- Save the selected model.
- Save the label encoder or class mapping.
- Save preprocessing configuration.
- Save a training metadata file.

The saved model bundle must contain enough information to reproduce inference.

## Gesture prediction output

Return a structured result containing:
- Predicted label.
- Class probabilities where supported.
- Confidence or calibrated confidence estimate.
- Inference latency.
- Model version.
- Detection validity.

Do not call an uncalibrated class probability a reliable probability of correctness.

If confidence is insufficient, return unknown_or_no_action.

## Temporal stability

Implement a prediction buffer or equivalent temporal smoothing mechanism.

Requirements:
- Require a stable gesture across multiple observations.
- Use elapsed time as well as frame count where appropriate.
- Prevent a gesture from executing repeatedly on every frame.
- Provide a cooldown per action.
- Require a release or neutral state before retriggering one-shot actions.
- Make thresholds configurable.

Do not use a single fixed frame count as a universal stability guarantee across different FPS values.

---

# SECTION 10 — PHASE 6: GESTURE ACTION ENGINE

Create a separate action engine.

Suggested default mapping:
- open_palm: activate or pause interaction mode.
- thumbs_up: confirm an explicitly pending action.
- two_fingers: next slide or next media item.
- fist: pause media or cancel a pending action.
- pointing: enter cursor-control mode.
- pinch: click or select when cursor-control mode is active.

These mappings must be editable in Settings.

Use an allowlist of supported actions. Do not execute arbitrary terminal commands or unrestricted keyboard macros.

Implement:
- Mode enable/disable.
- Gesture-to-action configuration.
- Action cooldowns.
- Pending-action confirmation where needed.
- Action logs.
- Emergency stop.
- Clear visual feedback when an action is accepted or rejected.

Cursor control and clicking must be disabled by default until explicitly enabled.

Make sure gesture recognition remains separate from action execution so a prediction bug cannot directly trigger arbitrary system behavior.

---

# SECTION 11 — PHASE 7: EYE-STATE DETECTION

Implement a separate eye-processing module.

Use MediaPipe Face Landmarker or a verified compatible face-landmark solution.

Requirements:
- Detect a face.
- Obtain eye-region landmarks.
- Estimate left-eye and right-eye states.
- Handle glasses and difficult lighting where possible.
- Handle partial face visibility.
- Handle multiple-face detections according to a documented policy.
- Return an explicit uncertain state when reliable classification is impossible.

## Baseline eye-state method

Implement Eye Aspect Ratio (EAR) using correctly mapped eye contour landmarks.

EAR generally decreases as an eye closes.

Do not hardcode an assumed universal EAR threshold.

Provide a calibration option using several normal open-eye observations. Validate the threshold on separate recordings.

Consider a second method using MediaPipe eye-blink blendshape scores if the selected model supports them.

Compare the methods on the same held-out test data.

## Optional custom eye classifier

If time and data permit, implement a custom eye-state classifier using annotated eye crops or derived features.

Compare:
- EAR thresholding.
- Blendshape-based estimation.
- Optional custom open/closed-eye classification.

Do not train a deep eye model simply for appearance. Keep it only if it improves measured performance enough to justify the extra complexity.

Return a structured eye-state result:
- Left-eye state.
- Right-eye state.
- Combined eye state.
- EAR or relevant model score.
- Detection validity.
- Inference latency.
- Confidence where meaningfully available.

Never treat missing landmarks as evidence that the eyes are closed.

---

# SECTION 12 — PHASE 8: PROLONGED EYE-CLOSURE TRACKER

Implement a deterministic state machine independent of the UI.

States:
1. INITIALIZING
2. EYES_OPEN
3. EYES_CLOSED
4. ALARM_ACTIVE
5. TRACKING_LOST

Use timestamps from a monotonic clock to measure elapsed time.

Do not assume a fixed frame rate.

## Required behavior

- A normal short blink should not trigger the prolonged-closure alarm.
- When a valid closed-eye state begins, record the closure start time.
- When the eyes reopen, reset the current closure timer.
- When continuous closure exceeds the configured threshold, activate the alarm.
- Use hysteresis or equivalent temporal logic to reduce state flicker.
- If tracking becomes unreliable, enter TRACKING_LOST.
- Do not classify a tracking failure as an eye closure.
- Show a warning when tracking is lost.
- Resume reliable monitoring when valid face and eye observations return.
- Record threshold crossings, resets, tracking loss and alarm events.

Provide an experimental closure threshold setting.

Initial values to test: 1.0 seconds, 1.5 seconds, 2.0 seconds.

These are experimental settings, not medically validated safety thresholds.

Make the alarm delay measurable from the recorded closure onset.

Document that prolonged eye closure is not a definitive diagnosis of drowsiness.

---

# SECTION 13 — PHASE 9: AUDIO ALARM SYSTEM

Implement a real local audio alarm using PySide6 QtMultimedia.

Requirements:
- Include a short, locally stored alarm sound with appropriate usage rights (generate a simple tone locally if needed).
- Use non-blocking audio playback.
- Prevent a new audio player from being created on every frame.
- Support alarm acknowledgement and reset.
- Prevent uncontrolled repeated playback.
- Keep the camera and UI responsive during playback.
- Log the alarm trigger timestamp and reason.
- Handle missing or unsupported audio devices.
- Provide a settings control for volume where supported.
- Provide an audio test button.

The alarm must not depend on a network connection.

If audio playback fails, display an explicit warning and provide a visible visual alert as a fallback.

---

# SECTION 14 — PHASE 10: COMBINED MODE

Combine the gesture and eye-state modules without coupling their internal decision logic.

Both modules may consume the same captured frame, but each must retain independent validity checks and timing.

Requirements:
- Gesture actions must not reset the eye-closure timer.
- Eye alerts must not freeze gesture processing.
- Audio playback must not block inference.
- Tracking loss in one branch must not crash the other.
- Each branch must report its own latency and status.
- The UI must clearly distinguish an inactive module from a module that has failed.

If CPU usage becomes excessive, introduce a configurable inference schedule or frame sampling strategy. Measure the impact on alert delay and gesture responsiveness before enabling it.

Do not silently drop important timing information when frames are skipped.

---

# SECTION 15 — PHASE 11: EVALUATION AND VALIDATION

Build evaluation scripts that can be run repeatedly against fixed datasets and saved video recordings.

## Gesture evaluation
Accuracy; macro precision, recall, F1; per-class precision and recall; confusion matrix; false activations per minute; gesture-to-action latency; FPS; median and 95th-percentile processing latency.

## Eye-state evaluation
Accuracy; macro F1; per-class precision and recall; confusion matrix; performance across lighting and participant groups; performance with glasses where represented.

## Prolonged-closure event evaluation
Event sensitivity or recall; false alarms per hour of valid test footage; missed prolonged-closure events; alarm delay from closure onset; tracking-loss frequency; recovery time after tracking loss.

Define the ground-truth annotation rules before computing these metrics.

## Performance evaluation
Camera-to-prediction latency; prediction-to-action latency; closure-threshold-to-audio-onset delay; median and 95th-percentile latency; sustained FPS; CPU and RAM usage; GPU usage where applicable.

Do not invent results.

Suggested initial acceptance targets (goals, not guarantees):
- Gesture macro F1 of at least 0.90.
- Eye-state macro F1 of at least 0.90.
- At least 20 FPS on the target laptop, if feasible.
- False gesture activations no greater than one per ten minutes in a defined no-gesture test.
- Alarm activation within 300 ms after the configured closure threshold under valid tracking.

Report actual results and limitations even when the targets are missed.

Create an evaluation report in CSV or JSON and generate charts from real results.

---

# SECTION 16 — PHASE 12: MONITORING DASHBOARD

The UI must display actual runtime values: camera status, current mode, face detection status, left/right eye states, closure duration, configured threshold, alarm status, recognized gesture and confidence, FPS, median inference latency, recent action history, recent alarm events, tracking warnings, model loading errors.

Add a Model & Evaluation page containing: loaded model version, training metadata, dataset version, evaluation metrics, confusion matrices, historical test runs.

Never display placeholder metrics in a production/demo state. If no evaluation has been run, explicitly display "Not evaluated yet."

---

# SECTION 17 — PHASE 13: TESTING AND FAULT HANDLING

Create unit tests for: landmark normalization; feature dimension validation; gesture label mapping; confidence rejection; temporal gesture smoothing; action cooldowns; eye-state uncertainty; closure timer resets; threshold crossing; tracking-loss behavior; alarm activation and reset; missing model files; camera disconnection.

Create integration tests using short recorded videos for: normal blinking; prolonged eye closure; face leaving the frame; face returning after tracking loss; hand gesture recognition; unknown gesture rejection; rapidly changing gestures; camera disconnection; audio playback failure; combined mode under load.

Use a fake clock for timer tests wherever possible so tests are deterministic and fast.

The application must not crash when an input is missing or invalid.

---

# SECTION 18 — PHASE 14: INFRASTRUCTURE AND COMPUTE

Target environment: Windows laptop, 16 GB RAM, NVIDIA RTX 5050-class GPU, integrated or dedicated webcam.

Keep the initial architecture lightweight. Use CPU inference for the landmark-based gesture classifier unless profiling shows a reason to use GPU acceleration. Do not assume MediaPipe operations will automatically use the NVIDIA GPU.

Provide: requirements.txt; virtual-environment setup guide; camera and audio troubleshooting; first-run model-asset check; local asset paths; repeatable launch command; documented offline use after setup.

Avoid requiring paid cloud services.

Do not store camera footage by default. When recording is explicitly enabled for dataset collection, explain where recordings are saved and how to remove them.

---

# SECTION 19 — PHASE 15: FINAL USER EXPERIENCE

First launch: welcome/setup screen; explain camera permissions and local processing; select camera; test camera; test alarm sound; show model and asset readiness; enter main dashboard.

Normal operation: choose Gesture Control, Eye Alert, or Combined Mode; press Start; camera feed begins; live results and diagnostics appear; pause or stop monitoring; events appear in a readable history panel.

Failure operation: display a specific error; preserve the rest of the application where possible; offer an actionable recovery option; never claim the system is monitoring when the relevant module has failed.

Add a clearly visible emergency stop for computer-control actions.

---

# SECTION 20 — PHASE 16: FINAL DELIVERABLES

1. Complete Python source code.
2. Working desktop UI.
3. Real webcam inference.
4. Trained gesture classifier and reproducible training script.
5. Eye-state detection and prolonged-closure tracker.
6. Audible alarm and reset controls.
7. Combined mode.
8. Configuration and model metadata.
9. Data collection scripts.
10. Evaluation scripts.
11. Test suite.
12. Actual evaluation results.
13. Architecture diagram.
14. Dataset documentation.
15. Model card describing intended use and limitations.
16. README with setup and troubleshooting instructions.
17. A two-to-three-minute classroom demonstration plan.
18. A short viva guide explaining the algorithms and metrics.
19. docs/syllabus_mapping.md (Section 22).

Do not claim that the model is complete merely because the UI launches.

---

# SECTION 21 — IMPLEMENTATION ORDER AND WORKING RULES

Milestone 1: Environment, camera, and basic desktop UI.
Milestone 2: Face and hand landmark overlays.
Milestone 3: Eye-state estimation and closure-timer unit tests.
Milestone 4: Gesture data collection and baseline model training.
Milestone 5: Gesture recognition and safe action mapping.
Milestone 6: Audio alarm and reset behavior.
Milestone 7: Combined mode and monitoring dashboard.
Milestone 8: Evaluation scripts, robustness tests, and report.
Milestone 9: UI polish, error handling, documentation, and demo rehearsal.

At each milestone:
- Implement only the required features.
- Run the application.
- Run relevant tests.
- Fix errors before proceeding.
- Report which files were created or changed.
- State which tests passed and which remain incomplete.
- Never claim to have executed a test unless it was actually executed.
- Preserve working code and avoid unnecessary rewrites.

If a dependency or API is incompatible, verify its documentation and use a supported alternative. Do not invent library functions.

Do not paste whole files in chat; edit files directly and keep reports short.

---

# SECTION 22 — SYLLABUS COVERAGE EXPERIMENTS (BATCH 2 ONLY)

Purpose: demonstrate course topics (ML lifecycle, regression, classification, clustering, RL) through real, measured experiments inside this project. The product uses whichever model scores best on VALIDATION data; the other algorithms appear as measured comparisons. The test split stays untouched until final reporting.

Implement scripts in `scripts/ml_experiments/`, each saving real outputs (CSV + charts) to `reports/`:

1. **EDA (Unit I):** class distribution, EAR distributions (open vs closed), feature plots, missing-value and duplicate checks. Structure the final report around the 7-step ML lifecycle.
2. **Gesture model comparison (Unit III):** on the SAME train/val/test split: Logistic Regression, KNN, Decision Tree, Gaussian Naive Bayes, SVM, Random Forest, AdaBoost, Gradient Boosting, XGBoost (optional), MLP. Report accuracy, macro precision/recall/F1, confusion matrices, and train-vs-validation gap (overfitting check, Unit II).
3. **Regularization (Unit II):** L2 (Ridge-style) vs L1 (Lasso-style) logistic regression; show which landmark features L1 drops.
4. **Eye-state logistic regression (Unit III):** classify open/closed from EAR features; compare against the plain EAR threshold; plot the sigmoid decision boundary.
5. **Clustering (Unit IV):** K-Means with elbow plot on gesture features; K-Means (k=2) for automatic EAR calibration; DBSCAN to flag noisy or mislabeled samples; hierarchical clustering dendrogram of gesture class means with single/complete/average linkage comparison. SOM optional, lowest priority.
6. **Error metrics (Unit II):** MAE and RMSE of alarm delay vs configured threshold, and of latency, from replay runs. Optional: simple linear/polynomial regression of latency vs frame resolution, labeled as a side experiment.
7. **Optional, last (Unit V):** a small simulated-environment Q-learning demo (agent, state, action, reward, policy) learning a confidence-threshold and cooldown tradeoff between false triggers and missed gestures. Label it clearly as a SEPARATE SIMULATION, not a product feature, and do not claim it improves SYNVUE.

Also write `docs/syllabus_mapping.md`: one row per syllabus topic -> the file that demonstrates it -> the real result. Mark any topic not yet run as "not run yet". Never fabricate numbers.

---

Begin with **Milestone 1**. First read PROGRESS.md, inspect the project directory, create the environment and folder structure, install and verify dependencies, and deliver a working camera preview with the SYNVUE desktop UI. Then continue through the Batch 1 milestones in order.

The final result must be a genuinely working, testable, and presentable computer-vision system, not just a design mockup.