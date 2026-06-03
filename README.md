# Echo

Offline movement analysis prototype built around MediaPipe pose tracking and a first-pass LMA effort feature extractor.

## What is here

- `modules/pose/run_pose.py`: runs pose detection on a local video or live camera feed, draws a skeleton overlay, optionally writes an output video, and exports timestamped movement features to JSON.
- `modules/features/extractor.py`: computes normalized `weight`, `time`, `space`, and `flow` signals from pose landmarks.
- `modules/features/tests/test_extractor.py`: regression tests for the feature extractor.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run pose overlay on a local video and export timestamped features:

```bash
python3 -m modules.pose.run_pose --video path/to/video.mov
```

Use a live camera and keep the graph updating in real time:

```bash
python3 -m modules.pose.run_pose --camera 0 --graph
```

The camera preview includes a CI overlay and an emotion readout. Echo now has a single browser audiovisual mode: the built-in `--screen` live screen.

To launch a single built-in browser screen for emotion, motion, and sound:

```bash
python3 -m modules.pose.run_pose --camera 0 --graph --screen
```

To run the live camera preview and browser screen without auto-recording a `camera_pose*.mp4` bundle:

```bash
python3 -m modules.pose.run_pose --camera 0 --graph --screen --no-record
```

That starts a small local server, opens `http://127.0.0.1:8765/echo-screen`, and drives one fullscreen page with the exact WebGL visual preset renderer plus the live soundscape. The only on-screen prompt is a one-time tap-to-unlock audio hint because browser autoplay is blocked by default.

To keep sound on the main laptop while using another laptop as a remote gradient display, launch the local browser in audio-companion mode:

```bash
python3 -m modules.pose.run_pose --camera 0 --graph --screen --screen-audio-companion
```

That auto-opens `http://127.0.0.1:8765/echo-screen?visual=off` on the main laptop so it can own the sound without mirroring the gradient. Then open the remote display with audio disabled:

```text
Main laptop audio:  http://127.0.0.1:8765/echo-screen?visual=off
Remote display: https://<ngrok-url>/echo-screen?audio=off
```

If you prefer to keep the full local gradient page, `--screen` by itself still opens the original combined visual-and-audio screen.

The CI overlay uses a gray reference box from the session's largest observed pose and a color live box for the current pose. Orange means the body is more contracted than the reference area, green means it is within the expected range, and cyan means it has expanded beyond that reference.

At the start of a session, give the detector a clear full-body pose so it can establish a stable reference box and baseline.

For video files, processed output is written under `data/processed/`:

- `<video>_pose.mp4`: overlay video
- `<video>_features.json`: per-frame timestamped effort features

The exported features JSON now also includes:

- `soundscape_presets`: the bundled soundscape catalogue aligned with the current Atmospheric Soundscapes app defaults
- `frames[*].soundscape`: the active soundscape payload for that frame, including defaults, parts, and point controls

To override the JSON path:

```bash
python3 -m modules.pose.run_pose --video path/to/video.mov --features-json path/to/features.json
```

Camera sessions now record by default and automatically use the next available `data/processed/camera_pose*.mp4` filename, along with matching feature JSON and session CSV files. To override the video path:

```bash
python3 -m modules.pose.run_pose --camera 0 --graph --output-video data/processed/camera_pose.mp4
```

Use `--no-record` to disable that automatic live-camera recording bundle entirely.

To watch the video with a synchronized live graph and save that graph view into the output video:

```bash
python3 -m modules.pose.run_pose --video path/to/video.mov --graph
```

Press `q` or `Esc` in the playback window to stop cleanly. `Ctrl-C` is also handled and will save partial outputs.

The lightweight MediaPipe pose model is kept in the repo and the script can also download it automatically if it is missing.

## Tests

```bash
python3 -m pytest modules/pose/tests
```

## Notes

- Large local videos are intentionally not tracked.
- The checked-in development virtual environment is intentionally excluded from version control.
