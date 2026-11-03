# SYNVUE Model Card

## Model Overview
- **Model Name**: SYNVUE Hand Gesture Classifier
- **Model Version**: v1.0.0
- **Model Type**: Supervised multi-class tabular classification on normalized 3D hand landmarks
- **Framework**: Scikit-Learn (`StandardScaler` + `RandomForestClassifier` / `MLPClassifier` / `SVC`)
- **Trained By**: `scripts/train_gesture.py` on session-stratified splits

---

## Intended Use
- **Primary Use**: Non-contact human-computer interaction for presentation control, media playback, and optional assistive cursor interaction.
- **Intended Environment**: Indoor desktop or laptop workstation with frontal webcam perspective and standard ambient lighting.
- **Target Users**: Students, presenters, operators seeking hands-free control.

---

## Out-of-Scope & Limitations
- **Not for High-Risk Automation**: Never use for medical control, vehicle operation, or industrial machinery.
- **Extreme Lighting**: Heavy backlight or total darkness degrades MediaPipe landmark confidence.
- **Occlusion**: Partially occluded hands or hands exceeding 1.5 meters from the camera will trigger rejection to `unknown_or_no_action`.
- **Two-Hand Interference**: Designed primarily for single primary hand interaction.

---

## Features & Preprocessing
- **Input**: 21 3D hand coordinates $(x, y, z)$ from MediaPipe Tasks `HandLandmarker`.
- **Normalization**:
  1. Translation: $(x_i, y_i, z_i) \leftarrow (x_i - x_0, y_i - y_0, z_i - z_0)$ where index 0 is the wrist.
  2. Scale Invariance: Scale $S = \max_i \|\mathbf{p}_i\|_2$ (clamped at $10^{-6}$). Each coordinate is divided by $S$.
  3. Feature Vector: 63 continuous floats.
  4. Standardized using `StandardScaler` fitted on the training split only.

---

## Supported Classes (7 Total)
1. `open_palm` — Interaction mode activation / toggle pause
2. `thumbs_up` — Confirmation of pending action
3. `two_fingers` — Next slide / item
4. `fist` — Cancel / media pause
5. `pointing` — Toggle cursor tracking mode
6. `pinch` — Click / select item
7. `unknown_or_no_action` — Neutral hand, non-gesture posture, or low-confidence detection

---

## Safety & Governance Filters
- **Confidence Threshold**: $\ge 0.55$ required to accept any defined class.
- **Temporal Filter**: 0.4s stable hold window prevents spurious transient triggers.
- **Allowlist Enforcement**: Actions execute strictly from predefined Python functions; no shell execution.
- **Emergency Stop**: Instantly accessible from UI to disengage all actions.

