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

The camera preview includes a CI overlay, an emotion readout, and a live visual panel that switches between bundled emotion presets in real time. Those presets are taken from the first preset in each emotion tab of the supplied `tabs-content.json`, with `joy` normalized to `happiness`.

To drive the exact browser-based preset renderer from `The noise lab` in a separate tab, start that app first:

```bash
cd "/Users/test/Documents/CODING/The noise lab"
npm run dev
```

Then run Echo with:

```bash
./.venv311/bin/python -m modules.pose.run_pose --camera 0 --graph --visual-tab
```

That opens `http://127.0.0.1:5174/echo-live` in a new browser tab and streams live classifier output to it. When `--visual-tab` is enabled, the in-window approximation is suppressed so the browser tab is the authoritative visual.

The CI overlay uses a gray reference box from calibration and a color live box for the current pose. Orange means the body is more contracted than the reference area, green means it is within the expected range, and cyan means it has expanded beyond the calibration reference.

At the start of a session, stand still briefly so M2 can detect stillness and collect its baseline before effort values go live.

For video files, processed output is written under `data/processed/`:

- `<video>_pose.mp4`: overlay video
- `<video>_features.json`: per-frame timestamped effort features

The exported features JSON now also includes:

- `visualization_presets`: the bundled preset catalogue used by the live renderer
- `frames[*].visualization`: the active preset selected for that frame, when an emotion is available

To override the JSON path:

```bash
python3 -m modules.pose.run_pose --video path/to/video.mov --features-json path/to/features.json
```

Camera sessions display live by default and do not save files unless you ask for them. To record a live session:

```bash
python3 -m modules.pose.run_pose --camera 0 --graph --output-video data/processed/camera_pose.mp4
```

To watch the video with a synchronized live graph and save that graph view into the output video:

```bash
python3 -m modules.pose.run_pose --video path/to/video.mov --graph
```

Press `q` or `Esc` in the playback window to stop cleanly. `Ctrl-C` is also handled and will save partial outputs.

The lightweight MediaPipe pose model is kept in the repo and the script can also download it automatically if it is missing.

## Tests

```bash
python3 -m pytest modules/features/tests
```

## Notes

- Large local videos are intentionally not tracked.
- The checked-in development virtual environment is intentionally excluded from version control.
