# Privacy and responsible use

This project estimates eye state from a webcam. Treat it accordingly.

## Built-in constraints

- Frames are processed in memory on the local machine and are discarded after
  analysis. No photographs, face crops or recordings are written.
- The SQLite database stores only: session start/end times, frame counts, FPS,
  temporary track IDs, states, EAR values, closure durations and scores.
- No identity recognition is performed. Track IDs are counters that reset with
  each session and expire about 1.5 s after a face leaves the frame.
- Mirage receives sampled frames locally through the Cactus runtime; nothing is
  sent to a hosted service by this app.
- No automatic penalties, grades or disciplinary actions are produced.

## Required before use

1. Obtain institutional authorisation for classroom monitoring.
2. Inform students that monitoring is active, what it measures and why.
3. Obtain consent where required by your institution or local law.
4. Post a visible notice while a session is running.

## Limits of the signal

- A webcam cannot see the retina. Only visible eyelid geometry (EAR) and
  blinking are measured; medical or neurological conclusions are out of scope.
- Glasses, low light, head turns, occlusion and distance cause UNCERTAIN.
- Drowsiness estimates are probabilistic and can be wrong. They are a prompt
  for a human check, never evidence on their own.
- Do not use the output to make decisions about an individual's performance or
  conduct without human review.

## Data handling

- `outputs/classroom.db` is the only store. Delete rows from the Dashboard or
  remove the file to erase history.
- CSV exports contain no imagery.
- Keep the database on the monitoring machine and follow your retention policy.
