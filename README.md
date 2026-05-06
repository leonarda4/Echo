# Echo

Offline movement analysis prototype built around MediaPipe pose tracking and a first-pass LMA effort feature extractor.

## What is here

- `modules/pose/run_pose.py`: runs pose detection on a local video, draws a skeleton overlay, and writes an output video.
- `modules/features/extractor.py`: computes normalized `weight`, `time`, `space`, and `flow` signals from pose landmarks.
- `modules/features/tests/test_extractor.py`: regression tests for the feature extractor.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run pose overlay on a local video:

```bash
python3 -m modules.pose.run_pose --video path/to/video.mov
```

Processed output is written under `data/processed/`.

The lightweight MediaPipe pose model is kept in the repo and the script can also download it automatically if it is missing.

## Tests

```bash
python3 -m pytest modules/features/tests
```

## Notes

- Large local videos are intentionally not tracked.
- The checked-in development virtual environment is intentionally excluded from version control.
