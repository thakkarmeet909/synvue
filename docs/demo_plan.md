# SYNVUE 2–3 Minute Demonstration Plan

This plan is optimized for classroom presentations, viva examinations, and live technical demos.

---

## Pre-Demo Checklist (30 Seconds Before)
1. Launch terminal and activate virtual environment:
   ```powershell
   .venv\Scripts\activate
   ```
2. Verify models and audio sound file:
   ```powershell
   python app.py
   ```
3. Ensure webcam is plugged in and well-lit.

---

## Demo Script & Timing

### Minute 0:00 – 0:45: Introduction & Eye Alert Demonstration
- **Action**: Open the app. The UI appears with the Ivory `#F7F5EF` and Forest Green theme. Navigate to **Eye Alert**.
- **Talking Points**:
  - *"SYNVUE uses MediaPipe Tasks API running entirely on local CPU with zero cloud dependencies."*
  - *"Notice the live Eye Aspect Ratio (EAR) curve updating at 30 FPS. Normal blinking causes transient drops that are ignored by the state machine."*
- **Live Demo**:
  - Close eyes for 2 full seconds.
  - The monotonic closure timer crosses 2.0s, the state transitions to `ALARM`, and the alert sound plays with visual flashing.
  - Open eyes and press **Reset Alarm** (or show automatic reset).
  - Turn head away completely: show that `TRACKING_LOST` state is triggered and **never** falsely registered as eyes closed.

---

### Minute 0:45 – 1:30: Gesture Control & Safety Pipeline
- **Action**: Navigate to **Gesture Control** page.
- **Talking Points**:
  - *"By default, the gesture branch uses Google MediaPipe's pretrained `GestureRecognizer` (mapped to our classes plus geometric thumb-index pinch detection), and Settings also supports switching to our custom Scikit-Learn classifier once trained."*
  - *"To prevent accidental clicks or erratic behavior, all predictions pass through confidence thresholding (0.55), a 0.4s temporal smoothing buffer, and strict allowlisted actions."*
- **Live Demo**:
  - Show `open_palm` $\rightarrow$ Action `toggle_pause` registered.
  - Show `two_fingers` $\rightarrow$ Action `next` registered.
  - Show a random unstructured hand gesture $\rightarrow$ System smoothly classifies it as `unknown_or_no_action` with zero false triggers.
  - Hit **🛑 Emergency Stop** button: demonstrate that any incoming gesture is instantly locked out with visual feedback.

---

### Minute 1:30 – 2:15: Combined Mode & Independence
- **Action**: Switch to **Combined Mode**.
- **Talking Points**:
  - *"In Combined Mode, both branches execute simultaneously on separate pipelines."*
  - *"Eye alerts continue monitoring driver/operator vigilance while hand gestures trigger control actions. Neither branch blocks or starves the other."*
- **Live Demo**: Perform a `thumbs_up` gesture while blinking; observe both cards updating in real time with high FPS and low latency.

---

### Minute 2:15 – 3:00: Model & Evaluation, Viva Wrap-up
- **Action**: Navigate to **Model & Evaluation** and **Event History**.
- **Talking Points**:
  - *"Under Model & Evaluation, we display real benchmark results. All 9 supervised models were compared on the exact same session-stratified validation split."*
  - *"Event History preserves an auditable CSV-exportable log of every alarm, closure, and gesture event."*
  - Conclude: *"SYNVUE delivers a robust, fail-safe, non-contact CV interaction and alertness system."*

