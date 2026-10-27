Spec: docs/MASTER_PROMPT.md. Read it once, then work from PROGRESS.md.
- Keep PROGRESS.md updated: done, in progress, next, known issues (max 40 lines).
- At the start of each session read only PROGRESS.md, not the whole spec again.
- Work phase by phase inside the batch. After each phase: run tests,
  git commit, update PROGRESS.md, then continue automatically.
- STOP and ask me if a phase fails its tests twice, or if I must provide
  something (camera test, dataset, audio check).
- Never fabricate metrics or claim a test passed unless you ran it.
- Keep replies short: files changed, tests run, what is incomplete.
- Do not paste whole files in chat. Edit files directly.
- Use PySide6 QtMultimedia for audio, not simpleaudio.
- Use MediaPipe Tasks API (.task files in models/).
- Python 3.11, Windows, CPU inference.