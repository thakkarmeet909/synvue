# SYNVUE — Real-Time Hand Gesture Control + Eye-Closure Alert System

**SYNVUE** is an educational, multi-branch computer vision system developed with Python 3.12, OpenCV, MediaPipe Tasks API, scikit-learn, and PySide6.

It concurrently performs:
1. **Prolonged Eye-Closure Drowsiness Alerting** (safety-critical state machine with audio and visual failsafes).
2. **Contactless Hand Gesture Recognition** — supports two switchable modes in **Settings**:
   - **Pretrained Default**: Google MediaPipe Tasks `GestureRecognizer` (`gesture_recognizer.task`, pretrained model not trained by us) mapped to SYNVUE classes (`fist`, `open_palm`, `pointing`, `thumbs_up`, `two_fingers`) plus geometric thumb-index `pinch` detection.
   - **Custom Classifier (Optional)**: Scikit-learn model trained on 63-D wrist-normalized landmarks via `scripts/collect_gestures.py` and `scripts/train_gesture.py`.
   - Both backends feed identical temporal smoothing, confidence thresholding, cooldowns, cursor-control-off-by-default, and allowlisted actions.

---

## Key Features

- **Decoupled Architecture**: Eye Alert and Gesture Control run on independent pipelines. Tracking loss in one never impedes the other.
- **Ivory & Forest Green Desktop UI**: PySide6 shell styled in Ivory (`#F7F5EF`), Forest Green (`#245B45`), and Charcoal (`#252923`).
- **MediaPipe Tasks Models**: Local CPU execution using official `.task` models with automatic first-run download verification.
- **Eye Closure State Machine**: Uses Eye Aspect Ratio (EAR) with calibration, uncertainty handling ($0.18 \le \text{EAR} \le 0.25$), and monotonic clock tracking. Tracking loss is never counted as eyes closed.
- **Audio Alarm**: Non-blocking QtMultimedia `QSoundEffect` with looping, manual reset, and in-app visual flashing fallback.
- **Gesture Action Engine**: Strict allowlist of safe actions, per-action cooldowns, release detection, cursor mode disabled by default, and global Emergency Stop.
- **Evaluation & Syllabus Suite**: Dedicated ML experiment scripts in `scripts/ml_experiments/` covering EDA, L1 vs L2 regularization, eye logistic regression, K-Means elbow, EAR calibration, DBSCAN noise detection, dendrograms, and MAE/RMSE error metrics.

---

## Quick Start

### 1. Environment Setup
```powershell
# Create and activate virtual environment
py -3.12 -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Application
```powershell
python app.py
```
*On first run, `models/hand_landmarker.task`, `models/face_landmarker.task`, and `models/gesture_recognizer.task` are downloaded automatically if not already cached.*

### 3. Run Test Suite
```powershell
.venv\Scripts\python -m pytest tests/ -v
```

---

## Gesture Data Collection & Training

### 1. Collect Landmark Dataset
Run the collection script across at least 3 distinct sessions (varying distance, lighting, and angle):
```powershell
python scripts/collect_gestures.py --session session_001 --target 150 --lighting normal --distance medium
python scripts/collect_gestures.py --session session_002 --target 150 --lighting bright --distance near
python scripts/collect_gestures.py --session session_003 --target 150 --lighting dim --distance far
```
*Controls*: `SPACE` cycles classes; `r` toggles recording; `q` saves and exits.

### 2. Validate and Split
```powershell
python scripts/validate_dataset.py
python scripts/split_dataset.py
```

### 3. Train Benchmark Classifiers
```powershell
python scripts/train_gesture.py
```
Trains Logistic Regression, KNN, Decision Tree, Naive Bayes, SVM, Random Forest, AdaBoost, Gradient Boosting, and MLP on the identical training split, selects the highest validation scorer, and preserves the held-out test split for final evaluation.

---

## Project Structure

```
synvue/
├── app.py                     # Application entry point
├── config/settings.json       # Centralized thresholds & configuration
├── data/                      # Raw JSONL recordings, processed reports, and split manifests
├── docs/                      # Technical documentation
│   ├── architecture.md        # Architectural flow and invariants
│   ├── model_card.md          # Model metadata, scope, and safety limits
│   ├── demo_plan.md           # 2-3 minute presentation walkthrough
│   ├── viva_guide.md          # Technical viva voce Q&A reference
│   └── syllabus_mapping.md    # Unit-by-unit syllabus experiment mapping
├── models/                    # MediaPipe .task models & trained gesture bundle
├── reports/                   # Generated evaluation CSV reports and figures
├── scripts/                   # Collection, validation, splitting, and training scripts
│   └── ml_experiments/        # Syllabus-aligned ML experiment scripts
├── src/                       # Core modules (vision, eye state, gestures, action engine)
├── tests/                     # Unit and integration test suite
└── ui/                        # PySide6 pages (Overview, Eye Alert, Gesture, Combined, etc.)
```
