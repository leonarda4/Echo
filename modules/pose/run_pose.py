#!/usr/bin/env python3
"""
Module 1: Offline video -> MediaPipe Pose -> overlay -> display.

Pipeline:
read frame -> extract landmarks -> [feature extraction goes here] -> draw overlay -> display
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import mediapipe as mp


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float
    visibility: float


def _has_legacy_solutions() -> bool:
    return hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")


def extract_landmarks_legacy(results) -> list[Landmark]:
    if results is None or results.pose_landmarks is None:
        return []
    return [
        Landmark(lm.x, lm.y, lm.z, lm.visibility)
        for lm in results.pose_landmarks.landmark
    ]


def extract_landmarks_tasks(results) -> list[Landmark]:
    if results is None or not results.pose_landmarks:
        return []
    first = results.pose_landmarks[0]
    return [Landmark(lm.x, lm.y, lm.z, lm.visibility) for lm in first]


def extract_features(_landmarks: Iterable[Landmark]) -> None:
    """Placeholder for Module 2: return feature vector or dict."""
    return None


def draw_overlay_legacy(frame_bgr, results, draw_landmarks: bool = True):
    if not draw_landmarks or results is None:
        return frame_bgr

    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    annotated = frame_bgr.copy()
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            annotated,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 128, 255), thickness=2, circle_radius=2),
        )
    return annotated


def draw_overlay_tasks(frame_bgr, results, draw_landmarks: bool = True):
    if not draw_landmarks or results is None:
        return frame_bgr

    from mediapipe.tasks.python.vision import drawing_utils
    from mediapipe.tasks.python.vision import drawing_styles
    from mediapipe.tasks.python import vision

    annotated = frame_bgr.copy()
    if not results.pose_landmarks:
        return annotated

    pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
    pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

    for pose_landmarks in results.pose_landmarks:
        drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style,
        )

    return annotated


def _ensure_pose_model(model_path: Path) -> Path:
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request

    url = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )
    print(f"Downloading pose model to {model_path} ...")
    urllib.request.urlretrieve(url, model_path)
    return model_path


def _default_output_path(video_path: Path) -> Path:
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{video_path.stem}_pose.mp4"


def run(
    video_path: Path,
    draw_landmarks: bool = True,
    output_path: Optional[Path] = None,
    display: bool = True,
) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    wait_ms = int(1000 / fps) if fps and fps > 0 else 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = output_path or _default_output_path(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps if fps and fps > 0 else 30.0, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video writer: {out_path}")

    if _has_legacy_solutions():
        mp_pose = mp.solutions.pose

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                results = pose.process(frame_rgb)

                landmarks = extract_landmarks_legacy(results)
                _ = extract_features(landmarks)

                annotated = draw_overlay_legacy(frame_bgr, results, draw_landmarks=draw_landmarks)
                writer.write(annotated)
                if display:
                    cv2.imshow("MediaPipe Pose - Module 1", annotated)

                if display:
                    key = cv2.waitKey(wait_ms) & 0xFF
                    if key in (27, ord("q")):
                        break
    else:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = _ensure_pose_model(Path("modules/pose/models/pose_landmarker_lite.task"))
        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )

        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            frame_idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                timestamp_ms = int((frame_idx / fps) * 1000) if fps and fps > 0 else frame_idx
                results = landmarker.detect_for_video(mp_image, timestamp_ms)

                landmarks = extract_landmarks_tasks(results)
                _ = extract_features(landmarks)

                annotated = draw_overlay_tasks(frame_bgr, results, draw_landmarks=draw_landmarks)
                writer.write(annotated)
                if display:
                    cv2.imshow("MediaPipe Pose - Module 1", annotated)

                if display:
                    key = cv2.waitKey(wait_ms) & 0xFF
                    if key in (27, ord("q")):
                        break

                frame_idx += 1

    cap.release()
    writer.release()
    if display:
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 1: Pose overlay on video")
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/joy3.mov"),
        help="Path to input video file (default: data/sadness.mov)",
    )
    parser.add_argument(
        "--no-draw",
        action="store_true",
        help="Disable skeleton overlay drawing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.video, draw_landmarks=not args.no_draw)


if __name__ == "__main__":
    main()
