"""Gesture data collection script for SYNVUE.

Captures hand-landmark features via webcam and saves them as JSONL.

Usage
-----
python scripts/collect_gestures.py --session session_001 [options]

Controls
--------
SPACE  : cycle to next gesture class
r      : toggle recording on/off
q      : quit and save
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

# Allow `from src.*` imports when run as a script
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import cv2

from src.gesture_features import GESTURE_CLASSES, extract_features
from src.hand_landmarks import HandLandmarkDetector


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SYNVUE gesture data collection")
    p.add_argument("--session", required=True, help="Session ID, e.g. session_001")
    p.add_argument("--subject", default="user01", help="Pseudonymous subject ID")
    p.add_argument(
        "--lighting",
        choices=["normal", "bright", "dim", "backlit"],
        default="normal",
    )
    p.add_argument(
        "--distance",
        choices=["near", "medium", "far"],
        default="medium",
    )
    p.add_argument(
        "--angle",
        choices=["front", "slight_left", "slight_right"],
        default="front",
    )
    p.add_argument("--target", type=int, default=150, help="Samples per class")
    p.add_argument("--model", default="models/hand_landmarker.task")
    p.add_argument("--out", default="data/raw", help="Output directory")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Overlay helpers
# ---------------------------------------------------------------------------

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _put(frame, text, pos, scale=0.6, color=(255, 255, 255), thickness=1):
    cv2.putText(frame, text, pos, _FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, _FONT, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(
    frame,
    gesture_idx: int,
    counts: dict[str, int],
    recording: bool,
    target: int,
) -> None:
    h, w = frame.shape[:2]
    gesture = GESTURE_CLASSES[gesture_idx]
    count = counts.get(gesture, 0)

    # Status banner
    if recording:
        status_text = "COLLECTING"
        status_color = (0, 220, 0)
    else:
        status_text = "PAUSED"
        status_color = (0, 0, 220)

    cv2.rectangle(frame, (0, 0), (w, 38), (0, 0, 0), -1)
    _put(frame, status_text, (10, 26), scale=0.8, color=status_color, thickness=2)

    # Current class + count
    _put(frame, f"Class: {gesture}  [{count}/{target}]", (10, 65))

    # Instructions
    instructions = [
        "SPACE: next class",
        "r: toggle record",
        "q: quit & save",
    ]
    for i, line in enumerate(instructions):
        _put(frame, line, (10, h - 70 + i * 22), scale=0.5, color=(200, 200, 200))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    model_path = ROOT / args.model

    # ---- camera ----
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera (index 0). Exiting.", file=sys.stderr)
        sys.exit(1)

    # ---- detector ----
    detector = HandLandmarkDetector(model_path=model_path, num_hands=1)
    if not detector.load():
        print(
            f"[ERROR] Failed to load HandLandmarker from {model_path}. Exiting.",
            file=sys.stderr,
        )
        cap.release()
        sys.exit(1)

    # ---- state ----
    records: list[dict] = []
    counts: dict[str, int] = {g: 0 for g in GESTURE_CLASSES}
    gesture_idx = 0
    recording = False

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.session}.jsonl"

    print(f"Session : {args.session}")
    print(f"Subject : {args.subject}")
    print(f"Target  : {args.target} samples / class")
    print(f"Output  : {out_path}")
    print("Press SPACE to cycle class, r to toggle record, q to quit.")

    try:
        while True:
            ret, bgr = cap.read()
            if not ret:
                print("[WARN] Failed to read frame; retrying...")
                continue

            # MediaPipe expects RGB
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            try:
                result = detector.detect(rgb)
            except Exception as exc:
                print(f"[WARN] Detection error: {exc}")
                result = None

            gesture_label = GESTURE_CLASSES[gesture_idx]

            # ---- record if conditions met ----
            if (
                recording
                and result is not None
                and result.detected
                and result.landmarks
            ):
                try:
                    feats = extract_features(result.landmarks[0])
                    record = {
                        "sample_id": str(uuid.uuid4()),
                        "gesture_label": gesture_label,
                        "subject_id": args.subject,
                        "session_id": args.session,
                        "lighting": args.lighting,
                        "distance": args.distance,
                        "angle": args.angle,
                        "hand_visibility": "detected",
                        "landmark_extraction_status": "ok",
                        "dataset_version": "v1",
                        "features": feats.tolist(),
                    }
                    records.append(record)
                    counts[gesture_label] = counts.get(gesture_label, 0) + 1

                    # Auto-advance when target reached
                    if counts[gesture_label] >= args.target:
                        print(
                            f"  Target reached for '{gesture_label}' "
                            f"({counts[gesture_label]} samples). Auto-advancing class."
                        )
                        recording = False
                        gesture_idx = (gesture_idx + 1) % len(GESTURE_CLASSES)
                        # Check if all classes done
                        if all(counts[g] >= args.target for g in GESTURE_CLASSES):
                            print("[INFO] All classes collected. Exiting.")
                            break
                except Exception as exc:
                    print(f"[WARN] Feature extraction error: {exc}")

            # ---- overlay ----
            display = bgr.copy()
            draw_overlay(display, gesture_idx, counts, recording, args.target)
            cv2.imshow("SYNVUE Data Collection", display)

            # ---- key handling ----
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                gesture_idx = (gesture_idx + 1) % len(GESTURE_CLASSES)
                recording = False  # pause on class change for safety
            elif key == ord("r"):
                recording = not recording
                state = "RECORDING" if recording else "PAUSED"
                print(f"  [{GESTURE_CLASSES[gesture_idx]}] {state}")

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

        # ---- save ----
        if records:
            with open(out_path, "w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")

            # Summary
            print("\n--- Summary ---")
            for gesture in GESTURE_CLASSES:
                print(f"  {gesture}: {counts.get(gesture, 0)}")
            print(f"Saved {len(records)} records to {out_path}")
        else:
            print("No records collected.")


if __name__ == "__main__":
    main()
