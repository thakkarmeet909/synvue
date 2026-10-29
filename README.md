# SYNVUE

Real-time hand gesture control and eye-closure alert system.  
BTech CSE AIML project — Python 3.12, OpenCV, MediaPipe, PySide6.

## Quick Start

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

First run downloads MediaPipe `.task` model files (~10 MB each) into `models/`.

## Run Tests

```powershell
.venv\Scripts\pytest tests/ -v
```

## Project Structure

| Path | Purpose |
|---|---|
| `app.py` | Entry point |
| `src/` | Camera, vision, eye-state, alarm business logic |
| `ui/` | PySide6 pages and widgets |
| `config/settings.json` | All tunable thresholds |
| `models/` | MediaPipe `.task` files (downloaded on first run) |
| `assets/alarm.wav` | Generated alarm sound |
| `tests/` | pytest unit and integration tests |
| `docs/` | Architecture, data docs, syllabus mapping |

## Modules (Batch 1)

- **Camera Service** — threaded, bounded queue, disconnect handling, test-video fallback  
- **Hand Landmark Detector** — MediaPipe Tasks API, 21-point skeleton overlay  
- **Face Landmark Detector** — MediaPipe Tasks API, 478-point mesh, eye contours  
- **Eye State Estimator** — EAR with calibration, UNCERTAIN state, UNKNOWN ≠ CLOSED  
- **Closure Tracker** — 5-state FSM (INITIALIZING/OPEN/CLOSED/ALARM/TRACKING_LOST)  
- **Alarm Manager** — PySide6 QSoundEffect, non-blocking, visual fallback  

## Disclaimer

SYNVUE is an educational computer-vision prototype.  
Eye closure detection does not constitute a medical diagnosis or certified safety system.
