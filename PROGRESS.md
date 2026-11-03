# Progress
Done:
- Item 1: MediaPipe hand & face .task models downloaded to models/ with first-run check
- Item 2: Camera service (threaded, bounded queue, timestamps, status states, disconnect handling, test-video fallback)
- Item 3: PySide6 UI shell: sidebar, header, live preview, status panel (ivory #F7F5EF, forest green #245B45, no purple/neon/fake stats)
- Item 4: Real hand and face landmark overlays
- Item 5: Eye module: EAR with calibration, uncertain state, tracking loss never counted as closed
- Item 6: Closure state machine with fake-clock unit tests
- Item 7: Audio alarm system with QtMultimedia QSoundEffect, loop fix, and visual fallback
- Item 8: Eye alert & audio alarm UI integration and reset workflow
- Item 9: Gesture feature extraction (src/gesture_features.py): 63-dim normalised landmarks, GESTURE_CLASSES, NUM_CLASSES
- Item 10: Gesture data collection script (scripts/collect_gestures.py): SPACE/r/q controls, JSONL output, metadata fields
- Item 11: tests/test_gesture_features.py — 3/3 passing
In progress:
- Batch 2 (Milestones 4, 5, 7, 8, 9): gesture dataset collection, model training, UI integration
Next: Milestone 4 model training (MLP classifier on collected JSONL data)
Known issues: none