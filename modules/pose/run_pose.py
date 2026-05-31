#!/usr/bin/env python3
"""
Module 1: Video file or live camera -> MediaPipe Pose -> overlay -> display.

Pipeline:
read frame -> extract landmarks -> effort extraction -> draw overlay -> display
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
import webbrowser
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional

import cv2
import mediapipe as mp
import numpy as np

from modules.features import (
    EMOTION_PROTOTYPES,
    RAW_SIGNAL_KEYS,
    EmotionClassifier,
    LMAExtractor,
    classify_emotion_soft,
)
from modules.pose.live_screen import (
    LIVE_SCREEN_DEFAULT_HOST,
    LIVE_SCREEN_DEFAULT_PORT,
    LiveScreenServer,
)
from modules.pose.soundscapes import EmotionSoundscapes

GRAPH_KEYS = ("weight", "ci", "time", "flow")
GRAPH_LABELS = {
    "weight": "Weight",
    "ci": "CI",
    "time": "Time",
    "flow": "Flow",
}
GRAPH_COLORS = {
    "weight": (90, 100, 255),
    "ci": (190, 120, 255),
    "time": (0, 210, 255),
    "flow": (120, 220, 110),
}
GRAPH_BG = (18, 18, 22)
GRAPH_GRID = (55, 55, 60)
GRAPH_TEXT = (235, 235, 235)
GRAPH_SUBTEXT = (160, 160, 165)
GRAPH_WINDOW_MS = 8000
GRAPH_COLUMNS = 2
DEFAULT_VIDEO_PATH = Path("data/joy3.mov")
CAMERA_WARMUP_SECONDS = 2.5
CAMERA_WARMUP_INTERVAL_SECONDS = 0.05
LIVE_VISUAL_TAB_URL = "http://127.0.0.1:5174/echo-live"
LIVE_VISUAL_STATE_URL = "http://127.0.0.1:5174/api/echo-live-state"
LIVE_VISUAL_PUBLISH_INTERVAL_MS = 100
LIVE_VISUAL_REQUEST_TIMEOUT_SECONDS = 0.15
EMOTION_BOX_BG = (18, 18, 22)
EMOTION_BOX_BORDER = (70, 70, 80)
EMOTION_TEXT = (235, 235, 235)
EMOTION_SUBTEXT = (185, 185, 190)
EMOTION_BAR_BG = (55, 55, 60)
CI_REFERENCE_BOX = (130, 130, 140)
CI_SMALLER_BOX = (0, 165, 255)
CI_EXPECTED_BOX = (110, 220, 150)
CI_BIGGER_BOX = (255, 210, 90)
CI_AREA_TOLERANCE = 0.10
EMOTION_COLORS = {
    "anger": (80, 90, 255),
    "determination": (90, 190, 235),
    "fear": (130, 180, 255),
    "happiness": (90, 220, 255),
    "sadness": (220, 140, 90),
    "serenity": (110, 220, 150),
}
CLASSIFICATION_POINT_KEYS = ("weight", "ci", "time", "flow")
SESSION_EMOTION_NAMES = tuple(EMOTION_PROTOTYPES.keys())
SESSION_CSV_COLUMNS = (
    "frame_index",
    "timestamp_ms",
    "status",
    "calibrated",
    "landmarks_detected",
    *[f"effort_{key}" for key in RAW_SIGNAL_KEYS],
    "classification_emotion",
    "classification_confidence",
    "classification_candidate_emotion",
    "classification_candidate_confidence",
    *[f"classification_score_{emotion}" for emotion in SESSION_EMOTION_NAMES],
    *[f"classification_point_{key}" for key in CLASSIFICATION_POINT_KEYS],
    "soundscape_emotion",
    "soundscape_id",
    "soundscape_name",
)


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float
    visibility: float


@dataclass(frozen=True)
class InputSource:
    capture_target: int | str
    label: str
    file_path: Optional[Path]
    is_live: bool


@dataclass
class _LiveVisualPublisher:
    state_url: str
    tab_url: Optional[str] = None
    open_tab: bool = False
    publish_interval_ms: int = LIVE_VISUAL_PUBLISH_INTERVAL_MS
    _browser_opened: bool = False
    _warned: bool = False
    _last_publish_ms: int = -1
    _last_emotion: Optional[str] = None
    _last_status: Optional[str] = None
    _last_calibrated: Optional[bool] = None

    def maybe_open_tab(self) -> None:
        if self._browser_opened or not self.open_tab or not self.tab_url:
            return
        self._browser_opened = True
        try:
            webbrowser.open_new_tab(self.tab_url)
        except Exception as exc:
            if not self._warned:
                self._warned = True
                print(f"Warning: failed to open visual tab {self.tab_url}: {exc}")

    def _post_payload(self, payload: dict[str, object]) -> None:
        request = urllib.request.Request(
            self.state_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(
            request,
            timeout=LIVE_VISUAL_REQUEST_TIMEOUT_SECONDS,
        ) as response:
            response.read(1)

    def publish(
        self,
        timestamp_ms: int,
        emotion: Optional[Mapping[str, object]],
        effort: Optional[Mapping[str, float]],
        extractor: LMAExtractor,
        soundscape: Optional[Mapping[str, object]] = None,
    ) -> None:
        emotion_label = None
        if emotion is not None and emotion.get("emotion") is not None:
            emotion_label = str(emotion["emotion"])
        status = extractor.get_status()
        calibrated = extractor.is_calibrated()

        if (
            self._last_publish_ms >= 0
            and timestamp_ms - self._last_publish_ms < self.publish_interval_ms
            and emotion_label == self._last_emotion
            and status == self._last_status
            and calibrated == self._last_calibrated
        ):
            return

        payload: dict[str, object] = {
            "updatedAt": datetime.now().astimezone().isoformat(),
            "status": status,
            "calibrated": calibrated,
            "classification": dict(emotion) if emotion is not None else None,
        }
        if effort is not None:
            payload["effort"] = dict(effort)
        if soundscape is not None:
            payload["soundscape"] = dict(soundscape)

        try:
            self._post_payload(payload)
            self._last_publish_ms = timestamp_ms
            self._last_emotion = emotion_label
            self._last_status = status
            self._last_calibrated = calibrated
        except Exception as exc:
            if not self._warned:
                self._warned = True
                print(
                    "Warning: failed to publish live visual state to "
                    f"{self.state_url}: {exc}"
                )

    def close(self) -> None:
        try:
            self._post_payload(
                {
                    "updatedAt": datetime.now().astimezone().isoformat(),
                    "status": "stopped",
                    "calibrated": False,
                    "classification": None,
                }
            )
        except Exception:
            pass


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


def _default_features_path(video_path: Path) -> Path:
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{video_path.stem}_features.json"


def _default_session_csv_path(video_path: Path) -> Path:
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{video_path.stem}_session.csv"


def _resolve_input_source(video_path: Optional[Path], camera_index: Optional[int]) -> InputSource:
    if camera_index is not None:
        return InputSource(
            capture_target=camera_index,
            label=f"camera:{camera_index}",
            file_path=None,
            is_live=True,
        )

    resolved_video_path = video_path or DEFAULT_VIDEO_PATH
    return InputSource(
        capture_target=str(resolved_video_path),
        label=str(resolved_video_path),
        file_path=resolved_video_path,
        is_live=False,
    )


def _resolve_output_paths(
    source: InputSource,
    output_path: Optional[Path],
    features_output_path: Optional[Path],
    session_csv_output_path: Optional[Path],
) -> tuple[Optional[Path], Optional[Path], Optional[Path]]:
    if source.is_live:
        if output_path is not None and features_output_path is None:
            features_output_path = output_path.with_name(f"{output_path.stem}_features.json")
        if output_path is not None and session_csv_output_path is None:
            session_csv_output_path = output_path.with_name(f"{output_path.stem}_session.csv")
        return output_path, features_output_path, session_csv_output_path

    video_path = source.file_path
    if video_path is None:
        raise ValueError("Video source is missing its file path.")

    return (
        output_path or _default_output_path(video_path),
        features_output_path or _default_features_path(video_path),
        session_csv_output_path or _default_session_csv_path(video_path),
    )


def _camera_backend_candidates() -> list[tuple[str, Optional[int]]]:
    backends: list[tuple[str, Optional[int]]] = [("default", None)]
    avfoundation = getattr(cv2, "CAP_AVFOUNDATION", None)
    if avfoundation is not None:
        backends.append(("avfoundation", avfoundation))
    return backends


def _read_first_frame_with_retry(
    cap: cv2.VideoCapture,
    timeout_seconds: float,
) -> tuple[bool, Optional[np.ndarray]]:
    deadline = time.perf_counter() + timeout_seconds
    while True:
        ok, frame_bgr = cap.read()
        if ok and frame_bgr is not None and frame_bgr.size > 0:
            return True, frame_bgr
        if time.perf_counter() >= deadline:
            return False, None
        time.sleep(CAMERA_WARMUP_INTERVAL_SECONDS)


def _open_capture(source: InputSource) -> tuple[cv2.VideoCapture, np.ndarray]:
    if not source.is_live:
        cap = cv2.VideoCapture(source.capture_target)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {source.label}")
        ok, first_frame_bgr = cap.read()
        if not ok or first_frame_bgr is None or first_frame_bgr.size == 0:
            cap.release()
            raise RuntimeError(f"Failed to read first frame from {source.label}")
        return cap, first_frame_bgr

    attempted_backends: list[str] = []
    for backend_name, backend_id in _camera_backend_candidates():
        attempted_backends.append(backend_name)
        cap = (
            cv2.VideoCapture(source.capture_target)
            if backend_id is None
            else cv2.VideoCapture(source.capture_target, backend_id)
        )
        if not cap.isOpened():
            cap.release()
            continue

        ok, first_frame_bgr = _read_first_frame_with_retry(cap, CAMERA_WARMUP_SECONDS)
        if ok and first_frame_bgr is not None:
            return cap, first_frame_bgr
        cap.release()

    backends_text = ", ".join(attempted_backends)
    raise RuntimeError(
        "Failed to read frames from "
        f"{source.label}. Tried backends: {backends_text}. "
        "On macOS, make sure camera access is allowed for Terminal/Python and try --camera 1 if another app is using device 0."
    )


def _timestamp_ms(frame_idx: int, fps: float) -> int:
    return int((frame_idx / fps) * 1000) if fps and fps > 0 else frame_idx


def _next_timestamp_ms(
    frame_idx: int,
    fps: float,
    source: InputSource,
    started_at: float,
    last_timestamp_ms: int,
) -> int:
    if source.is_live:
        candidate = int((time.perf_counter() - started_at) * 1000)
    else:
        candidate = _timestamp_ms(frame_idx, fps)
    return max(last_timestamp_ms + 1, candidate)


def _graph_panel_width(video_width: int) -> int:
    return max(760, min(1080, int(video_width * 1.1)))


def _format_graph_value(value: Optional[float]) -> str:
    if value is None:
        return "--"
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:.0f}"
    if magnitude >= 100:
        return f"{value:.1f}"
    if magnitude >= 10:
        return f"{value:.2f}"
    if magnitude >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def _series_bounds(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    low = min(values)
    high = max(values)
    if abs(high - low) < 1e-9:
        padding = max(0.1, abs(high) * 0.1, 1e-3)
        return low - padding, high + padding
    padding = max((high - low) * 0.08, 1e-3)
    return low - padding, high + padding


def _classify_emotion(
    effort: Optional[Mapping[str, float]],
    classifier: Optional[EmotionClassifier] = None,
) -> Optional[dict[str, object]]:
    if effort is None:
        return None
    if "weight" not in effort or "ci" not in effort:
        return None
    if classifier is not None:
        return classifier.update(effort)
    return classify_emotion_soft(
        weight=float(effort["weight"]),
        ci=float(effort["ci"]),
        all_four=effort,
    )


def _ranked_emotion_scores(
    emotion_result: Optional[Mapping[str, object]],
) -> list[tuple[str, float]]:
    if emotion_result is None:
        return []
    raw_scores = emotion_result.get("scores")
    if not isinstance(raw_scores, Mapping):
        return []
    return sorted(
        (
            (str(emotion), float(score))
            for emotion, score in raw_scores.items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )


def _clip_pixel(value: float, upper: int) -> int:
    return int(np.clip(round(float(value)), 0, max(0, upper)))


def _ci_status_text_and_color(
    ci_state: Mapping[str, object],
) -> tuple[str, tuple[int, int, int]]:
    if not bool(ci_state.get("calibrated", False)):
        return f"Status: {ci_state.get('status', 'waiting for pose')}", EMOTION_SUBTEXT

    area_ratio = float(ci_state.get("area_ratio", 1.0))
    if area_ratio < 1.0 - CI_AREA_TOLERANCE:
        return "Status: smaller than reference", CI_SMALLER_BOX
    if area_ratio > 1.0 + CI_AREA_TOLERANCE:
        return "Status: bigger than reference", CI_BIGGER_BOX
    return "Status: within expected area", CI_EXPECTED_BOX


def _draw_ci_bbox_overlay(
    frame_bgr: np.ndarray,
    effort: Optional[Mapping[str, float]],
    extractor: LMAExtractor,
) -> np.ndarray:
    get_ci_state = getattr(extractor, "get_ci_overlay_state", None)
    if not callable(get_ci_state):
        return frame_bgr

    ci_state = get_ci_state()
    if not isinstance(ci_state, Mapping):
        return frame_bgr

    frame_height, frame_width = frame_bgr.shape[:2]
    center_x = float(ci_state.get("center_x", 0.0))
    center_y = float(ci_state.get("center_y", 0.0))
    reference_width = float(ci_state.get("reference_width", 0.0))
    reference_height = float(ci_state.get("reference_height", 0.0))

    if reference_width > 0.0 and reference_height > 0.0:
        ref_left = _clip_pixel(center_x - reference_width * 0.5, frame_width - 1)
        ref_top = _clip_pixel(center_y - reference_height * 0.5, frame_height - 1)
        ref_right = _clip_pixel(center_x + reference_width * 0.5, frame_width - 1)
        ref_bottom = _clip_pixel(center_y + reference_height * 0.5, frame_height - 1)
        cv2.rectangle(
            frame_bgr,
            (ref_left, ref_top),
            (ref_right, ref_bottom),
            CI_REFERENCE_BOX,
            1,
            cv2.LINE_AA,
        )

    live_color = _ci_status_text_and_color(ci_state)[1]
    left = _clip_pixel(float(ci_state.get("left", 0.0)), frame_width - 1)
    top = _clip_pixel(float(ci_state.get("top", 0.0)), frame_height - 1)
    right = _clip_pixel(float(ci_state.get("right", 0.0)), frame_width - 1)
    bottom = _clip_pixel(float(ci_state.get("bottom", 0.0)), frame_height - 1)
    cv2.rectangle(frame_bgr, (left, top), (right, bottom), live_color, 2, cv2.LINE_AA)

    panel_width = min(320, max(260, frame_width // 2))
    panel_height = 112
    panel_left = 16
    panel_top = 16
    panel_right = min(frame_width - 16, panel_left + panel_width)
    panel_bottom = min(frame_height - 16, panel_top + panel_height)

    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (panel_left, panel_top), (panel_right, panel_bottom), EMOTION_BOX_BG, -1)
    cv2.addWeighted(overlay, 0.78, frame_bgr, 0.22, 0.0, frame_bgr)
    cv2.rectangle(frame_bgr, (panel_left, panel_top), (panel_right, panel_bottom), EMOTION_BOX_BORDER, 1)

    status_text, status_color = _ci_status_text_and_color(ci_state)
    area_ratio = float(ci_state.get("area_ratio", 1.0))
    ci_value = (
        float(effort["ci"])
        if effort is not None and "ci" in effort
        else max(0.0, 1.0 - min(area_ratio, 1.0))
    )
    metrics_text = (
        f"CI {ci_value:.3f}  area {area_ratio:.2f}x ref"
        if bool(ci_state.get("calibrated", False))
        else f"Area {area_ratio:.2f}x of live ref"
    )

    cv2.putText(
        frame_bgr,
        "CI Bounding Box",
        (panel_left + 12, panel_top + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        EMOTION_TEXT,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        "Gray = reference box",
        (panel_left + 12, panel_top + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        EMOTION_SUBTEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        "Color = live body box",
        (panel_left + 12, panel_top + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        EMOTION_SUBTEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        status_text,
        (panel_left + 12, panel_top + 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        status_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        metrics_text,
        (panel_left + 12, panel_top + 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        EMOTION_TEXT,
        1,
        cv2.LINE_AA,
    )
    return frame_bgr


def _draw_emotion_overlay(
    frame_bgr: np.ndarray,
    emotion_result: Optional[Mapping[str, object]],
    extractor: LMAExtractor,
) -> np.ndarray:
    box_width = min(360, max(280, frame_bgr.shape[1] - 32))
    ranked = _ranked_emotion_scores(emotion_result)
    box_height = 92 if not ranked else 88 + len(ranked) * 24
    box_left = max(16, frame_bgr.shape[1] - box_width - 16)
    box_top = 16
    box_right = box_left + box_width
    box_bottom = min(frame_bgr.shape[0] - 16, box_top + box_height)

    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (box_left, box_top), (box_right, box_bottom), EMOTION_BOX_BG, -1)
    cv2.addWeighted(overlay, 0.78, frame_bgr, 0.22, 0.0, frame_bgr)
    cv2.rectangle(frame_bgr, (box_left, box_top), (box_right, box_bottom), EMOTION_BOX_BORDER, 1)

    cv2.putText(
        frame_bgr,
        "Emotion Readout",
        (box_left + 12, box_top + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        EMOTION_TEXT,
        2,
        cv2.LINE_AA,
    )

    if not ranked:
        status_text = "Waiting for pose..." if not extractor.is_calibrated() else "Emotion unavailable"
        cv2.putText(
            frame_bgr,
            status_text,
            (box_left + 12, box_top + 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            EMOTION_SUBTEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            extractor.get_status(),
            (box_left + 12, box_top + 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            EMOTION_SUBTEXT,
            1,
            cv2.LINE_AA,
        )
        return frame_bgr

    top_emotion, top_score = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    confidence = float(emotion_result.get("confidence", top_score))
    lead = top_score - runner_up[1] if runner_up is not None else top_score

    cv2.putText(
        frame_bgr,
        f"{top_emotion.title()}  conf {confidence:.3f}",
        (box_left + 12, box_top + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        EMOTION_COLORS.get(top_emotion, EMOTION_TEXT),
        2,
        cv2.LINE_AA,
    )
    runner_up_text = (
        f"Lead +{lead:.3f} over {runner_up[0].title()}"
        if runner_up is not None
        else f"Lead +{lead:.3f}"
    )
    cv2.putText(
        frame_bgr,
        runner_up_text,
        (box_left + 12, box_top + 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        EMOTION_SUBTEXT,
        1,
        cv2.LINE_AA,
    )

    bar_left = box_left + 110
    bar_right = box_right - 14
    bar_width = max(40, bar_right - bar_left)
    for idx, (emotion, score) in enumerate(ranked):
        baseline_y = box_top + 102 + idx * 24
        bar_top = baseline_y - 9
        bar_bottom = baseline_y + 1
        fill_width = int(bar_width * np.clip(score, 0.0, 1.0))
        cv2.putText(
            frame_bgr,
            emotion.title(),
            (box_left + 12, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            EMOTION_SUBTEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(frame_bgr, (bar_left, bar_top), (bar_right, bar_bottom), EMOTION_BAR_BG, -1)
        cv2.rectangle(
            frame_bgr,
            (bar_left, bar_top),
            (bar_left + fill_width, bar_bottom),
            EMOTION_COLORS.get(emotion, EMOTION_TEXT),
            -1,
        )
        cv2.putText(
            frame_bgr,
            f"{score:.3f}",
            (bar_right - 48, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            EMOTION_TEXT,
            1,
            cv2.LINE_AA,
        )
    return frame_bgr


def _build_feature_record(
    frame_index: int,
    timestamp_ms: int,
    landmarks: list[Landmark],
    effort: Optional[dict[str, float]],
    emotion: Optional[dict[str, object]],
    extractor: LMAExtractor,
    soundscape: Optional[dict[str, object]] = None,
) -> dict[str, object]:
    return {
        "frame_index": frame_index,
        "timestamp_ms": timestamp_ms,
        "landmarks_detected": len(landmarks),
        "calibrated": extractor.is_calibrated(),
        "effort": effort,
        "emotion": emotion,
        "soundscape": soundscape,
    }


def _build_session_csv_row(
    frame_index: int,
    timestamp_ms: int,
    landmarks: list[Landmark],
    effort: Optional[Mapping[str, float]],
    emotion: Optional[Mapping[str, object]],
    extractor: LMAExtractor,
    soundscape: Optional[Mapping[str, object]] = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "frame_index": frame_index,
        "timestamp_ms": timestamp_ms,
        "status": extractor.get_status(),
        "calibrated": extractor.is_calibrated(),
        "landmarks_detected": len(landmarks),
    }

    for key in RAW_SIGNAL_KEYS:
        value = None if effort is None else effort.get(key)
        row[f"effort_{key}"] = None if value is None else float(value)

    if emotion is not None:
        label = emotion.get("emotion")
        if label is not None:
            row["classification_emotion"] = str(label)

        confidence = emotion.get("confidence")
        if confidence is not None:
            row["classification_confidence"] = float(confidence)

        candidate_label = emotion.get("candidate_emotion")
        if candidate_label is not None:
            row["classification_candidate_emotion"] = str(candidate_label)

        candidate_confidence = emotion.get("candidate_confidence")
        if candidate_confidence is not None:
            row["classification_candidate_confidence"] = float(candidate_confidence)

        scores = emotion.get("scores")
        if isinstance(scores, Mapping):
            for emotion_name in SESSION_EMOTION_NAMES:
                score = scores.get(emotion_name)
                row[f"classification_score_{emotion_name}"] = (
                    None if score is None else float(score)
                )

        point = emotion.get("point")
        if isinstance(point, Mapping):
            for key in CLASSIFICATION_POINT_KEYS:
                value = point.get(key)
                row[f"classification_point_{key}"] = (
                    None if value is None else float(value)
                )

    if isinstance(soundscape, Mapping):
        soundscape_emotion = soundscape.get("emotion")
        if soundscape_emotion is not None:
            row["soundscape_emotion"] = str(soundscape_emotion)

        soundscape_info = soundscape.get("soundscape")
        if isinstance(soundscape_info, Mapping):
            soundscape_id = soundscape_info.get("id")
            soundscape_name = soundscape_info.get("name")
            if soundscape_id is not None:
                row["soundscape_id"] = str(soundscape_id)
            if soundscape_name is not None:
                row["soundscape_name"] = str(soundscape_name)

    return row


def _write_features_json(
    features_path: Path,
    source: InputSource,
    output_path: Optional[Path],
    fps: Optional[float],
    width: int,
    height: int,
    calibration_frames: int,
    soundscape_presets: Mapping[str, object],
    frames: list[dict[str, object]],
) -> None:
    features_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_source": source.label,
        "input_type": "camera" if source.is_live else "video",
        "video_path": str(source.file_path) if source.file_path is not None else None,
        "output_video_path": str(output_path) if output_path is not None else None,
        "fps": fps if fps and fps > 0 else None,
        "frame_size": {
            "width": width,
            "height": height,
        },
        "calibration_frames": calibration_frames,
        "soundscape_presets": dict(soundscape_presets),
        "frames": frames,
    }
    with features_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _append_graph_history(
    graph_history: dict[str, deque[tuple[int, Optional[float]]]],
    timestamp_ms: int,
    effort: Optional[dict[str, float]],
) -> None:
    for key in GRAPH_KEYS:
        value = None if effort is None else float(effort[key])
        graph_history[key].append((timestamp_ms, value))

    cutoff_ms = max(0, timestamp_ms - GRAPH_WINDOW_MS - 1000)
    for key in GRAPH_KEYS:
        while graph_history[key] and graph_history[key][0][0] < cutoff_ms:
            graph_history[key].popleft()


def _draw_graph_panel(
    height: int,
    width: int,
    timestamp_ms: int,
    frame_index: int,
    current_effort: Optional[dict[str, float]],
    graph_history: dict[str, deque[tuple[int, Optional[float]]]],
    extractor: LMAExtractor,
) -> np.ndarray:
    panel = np.full((height, width, 3), GRAPH_BG, dtype=np.uint8)
    window_start = max(0, timestamp_ms - GRAPH_WINDOW_MS)

    cv2.putText(panel, "Effort + CI", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GRAPH_TEXT, 2, cv2.LINE_AA)
    status = extractor.get_status()
    cv2.putText(
        panel,
        f"{timestamp_ms / 1000:.2f}s  Frame {frame_index}  {status}",
        (20, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        GRAPH_SUBTEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Window: last {GRAPH_WINDOW_MS / 1000:.0f}s",
        (20, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        GRAPH_SUBTEXT,
        1,
        cv2.LINE_AA,
    )

    top = 108
    left = 16
    right = width - 16
    bottom = height - 16
    gap_x = 12
    gap_y = 12
    rows = (len(GRAPH_KEYS) + GRAPH_COLUMNS - 1) // GRAPH_COLUMNS
    tile_width = max(180, (right - left - gap_x * (GRAPH_COLUMNS - 1)) // GRAPH_COLUMNS)
    tile_height = max(82, (bottom - top - gap_y * (rows - 1)) // rows)

    for idx, key in enumerate(GRAPH_KEYS):
        row = idx // GRAPH_COLUMNS
        col = idx % GRAPH_COLUMNS
        tile_left = left + col * (tile_width + gap_x)
        tile_top = top + row * (tile_height + gap_y)
        tile_right = min(right, tile_left + tile_width)
        tile_bottom = min(bottom, tile_top + tile_height)
        chart_left = tile_left + 8
        chart_right = tile_right - 8
        chart_top = tile_top + 28
        chart_bottom = tile_bottom - 18
        chart_width = max(1, chart_right - chart_left)
        chart_height = max(1, chart_bottom - chart_top)
        current_value = None if current_effort is None else float(current_effort[key])

        values = [
            float(value)
            for ts, value in graph_history[key]
            if value is not None and ts >= window_start
        ]
        low, high = _series_bounds(values)
        span = max(high - low, 1e-9)

        cv2.rectangle(panel, (tile_left, tile_top), (tile_right, tile_bottom), GRAPH_GRID, 1)
        cv2.line(
            panel,
            (chart_left, chart_top + chart_height // 2),
            (chart_right, chart_top + chart_height // 2),
            GRAPH_GRID,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            GRAPH_LABELS[key],
            (tile_left + 8, tile_top + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            GRAPH_TEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            _format_graph_value(current_value),
            (tile_right - 78, tile_top + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            GRAPH_SUBTEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            _format_graph_value(high),
            (tile_left + 8, tile_top + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            GRAPH_SUBTEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            _format_graph_value(low),
            (tile_left + 8, tile_bottom - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            GRAPH_SUBTEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"-{GRAPH_WINDOW_MS / 1000:.0f}s",
            (tile_left + 48, tile_bottom - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            GRAPH_SUBTEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            "now",
            (tile_right - 28, tile_bottom - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            GRAPH_SUBTEXT,
            1,
            cv2.LINE_AA,
        )

        points = []
        for ts, value in graph_history[key]:
            if value is None or ts < window_start:
                continue
            x = chart_left + int(((ts - window_start) / max(1, GRAPH_WINDOW_MS)) * chart_width)
            normalized = (float(value) - low) / span
            y = chart_bottom - int(np.clip(normalized, 0.0, 1.0) * chart_height)
            points.append((x, y))

        if len(points) >= 2:
            polyline = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(panel, [polyline], False, GRAPH_COLORS[key], 2, cv2.LINE_AA)
        if points:
            cv2.circle(panel, points[-1], 3, GRAPH_COLORS[key], -1, cv2.LINE_AA)
    return panel


def _compose_output_frame(
    annotated_frame: np.ndarray,
    show_graph: bool,
    graph_width: int,
    timestamp_ms: int,
    frame_index: int,
    effort: Optional[dict[str, float]],
    emotion: Optional[dict[str, object]],
    graph_history: dict[str, deque[tuple[int, Optional[float]]]],
    extractor: LMAExtractor,
) -> np.ndarray:
    annotated_frame = _draw_ci_bbox_overlay(annotated_frame, effort, extractor)
    annotated_frame = _draw_emotion_overlay(annotated_frame, emotion, extractor)
    if not show_graph:
        return annotated_frame

    graph_panel = _draw_graph_panel(
        annotated_frame.shape[0],
        graph_width,
        timestamp_ms,
        frame_index,
        effort,
        graph_history,
        extractor,
    )
    return cv2.hconcat([annotated_frame, graph_panel])


def _publish_live_screen_state(
    live_screen_server: Optional[LiveScreenServer],
    timestamp_ms: int,
    emotion: Optional[Mapping[str, object]],
    effort: Optional[dict[str, float]],
    soundscape: Optional[dict[str, object]],
    extractor: LMAExtractor,
) -> None:
    if live_screen_server is None or not live_screen_server.should_publish(timestamp_ms):
        return

    live_screen_server.publish_state(
        timestamp_ms,
        emotion,
        effort,
        soundscape,
        status=extractor.get_status(),
        calibrated=extractor.is_calibrated(),
    )


def run(
    video_path: Optional[Path] = None,
    camera_index: Optional[int] = None,
    draw_landmarks: bool = True,
    output_path: Optional[Path] = None,
    features_output_path: Optional[Path] = None,
    session_csv_output_path: Optional[Path] = None,
    show_graph: bool = False,
    display: bool = True,
    live_visual_tab_url: Optional[str] = None,
    live_visual_state_url: Optional[str] = None,
    open_live_visual_tab: bool = False,
    open_live_screen: bool = False,
    live_screen_host: str = LIVE_SCREEN_DEFAULT_HOST,
    live_screen_port: int = LIVE_SCREEN_DEFAULT_PORT,
) -> None:
    source = _resolve_input_source(video_path, camera_index)
    if source.file_path is not None and not source.file_path.exists():
        raise FileNotFoundError(f"Video not found: {source.file_path}")

    cap, first_frame_bgr = _open_capture(source)

    fps = cap.get(cv2.CAP_PROP_FPS)
    effective_fps = fps if fps and fps > 0 else 30.0
    wait_ms = 1 if source.is_live else int(1000 / effective_fps)
    height, width = first_frame_bgr.shape[:2]
    graph_width = _graph_panel_width(width) if show_graph else 0

    out_path, features_path, session_csv_path = _resolve_output_paths(
        source,
        output_path,
        features_output_path,
        session_csv_output_path,
    )
    writer = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(out_path),
            fourcc,
            effective_fps,
            (width + graph_width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video writer: {out_path}")

    session_csv_file = None
    session_csv_writer = None
    if session_csv_path is not None:
        session_csv_path.parent.mkdir(parents=True, exist_ok=True)
        session_csv_file = session_csv_path.open("w", newline="", encoding="utf-8")
        session_csv_writer = csv.DictWriter(
            session_csv_file,
            fieldnames=SESSION_CSV_COLUMNS,
        )
        session_csv_writer.writeheader()

    extractor = LMAExtractor(frame_width=width, frame_height=height)
    emotion_classifier = EmotionClassifier()
    soundscapes = EmotionSoundscapes()
    live_visual_publisher = (
        _LiveVisualPublisher(
            state_url=live_visual_state_url,
            tab_url=live_visual_tab_url,
            open_tab=open_live_visual_tab,
        )
        if live_visual_state_url is not None
        else None
    )
    live_screen_server = (
        LiveScreenServer(
            host=live_screen_host,
            port=live_screen_port,
            open_browser=open_live_screen,
        )
        if open_live_screen
        else None
    )
    feature_frames: Optional[list[dict[str, object]]] = [] if features_path is not None else None
    graph_history = {key: deque() for key in GRAPH_KEYS}
    interrupted = False
    started_at = time.perf_counter()
    last_timestamp_ms = -1

    try:
        if live_visual_publisher is not None:
            live_visual_publisher.maybe_open_tab()
        if live_screen_server is not None:
            live_screen_server.start()
            print(f"Live screen: {live_screen_server.page_url}")
        if _has_legacy_solutions():
            mp_pose = mp.solutions.pose
            frame_idx = 0
            frame_bgr = first_frame_bgr

            with mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) as pose:
                while True:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    results = pose.process(frame_rgb)
                    timestamp_ms = _next_timestamp_ms(
                        frame_idx,
                        effective_fps,
                        source,
                        started_at,
                        last_timestamp_ms,
                    )
                    last_timestamp_ms = timestamp_ms

                    landmarks = extract_landmarks_legacy(results)
                    effort = extractor.update(landmarks, frame_idx)
                    emotion = _classify_emotion(effort, classifier=emotion_classifier)
                    soundscape = soundscapes.resolve_active_preset(emotion)
                    if session_csv_writer is not None:
                        session_csv_writer.writerow(
                            _build_session_csv_row(
                                frame_idx,
                                timestamp_ms,
                                landmarks,
                                effort,
                                emotion,
                                extractor,
                                soundscape=soundscape,
                            )
                        )
                    if live_visual_publisher is not None:
                        live_visual_publisher.publish(
                            timestamp_ms,
                            emotion,
                            effort,
                            extractor,
                            soundscape=soundscape,
                        )
                    _publish_live_screen_state(
                        live_screen_server,
                        timestamp_ms,
                        emotion,
                        effort,
                        soundscape,
                        extractor,
                    )
                    if feature_frames is not None:
                        feature_frames.append(
                            _build_feature_record(
                                frame_idx,
                                timestamp_ms,
                                landmarks,
                                effort,
                                emotion,
                                extractor,
                                soundscape=soundscape,
                            )
                        )
                    _append_graph_history(graph_history, timestamp_ms, effort)

                    annotated = draw_overlay_legacy(frame_bgr, results, draw_landmarks=draw_landmarks)
                    output_frame = _compose_output_frame(
                        annotated,
                        show_graph,
                        graph_width,
                        timestamp_ms,
                        frame_idx,
                        effort,
                        emotion,
                        graph_history,
                        extractor,
                    )
                    if writer is not None:
                        writer.write(output_frame)
                    if display:
                        cv2.imshow("MediaPipe Pose - Module 1", output_frame)
                        key = cv2.waitKey(wait_ms) & 0xFF
                        if key in (27, ord("q")):
                            break

                    frame_idx += 1
                    ok, frame_bgr = cap.read()
                    if not ok:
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
                frame_bgr = first_frame_bgr
                while True:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    timestamp_ms = _next_timestamp_ms(
                        frame_idx,
                        effective_fps,
                        source,
                        started_at,
                        last_timestamp_ms,
                    )
                    last_timestamp_ms = timestamp_ms
                    results = landmarker.detect_for_video(mp_image, timestamp_ms)

                    landmarks = extract_landmarks_tasks(results)
                    effort = extractor.update(landmarks, frame_idx)
                    emotion = _classify_emotion(effort, classifier=emotion_classifier)
                    soundscape = soundscapes.resolve_active_preset(emotion)
                    if session_csv_writer is not None:
                        session_csv_writer.writerow(
                            _build_session_csv_row(
                                frame_idx,
                                timestamp_ms,
                                landmarks,
                                effort,
                                emotion,
                                extractor,
                                soundscape=soundscape,
                            )
                        )
                    if live_visual_publisher is not None:
                        live_visual_publisher.publish(
                            timestamp_ms,
                            emotion,
                            effort,
                            extractor,
                            soundscape=soundscape,
                        )
                    _publish_live_screen_state(
                        live_screen_server,
                        timestamp_ms,
                        emotion,
                        effort,
                        soundscape,
                        extractor,
                    )
                    if feature_frames is not None:
                        feature_frames.append(
                            _build_feature_record(
                                frame_idx,
                                timestamp_ms,
                                landmarks,
                                effort,
                                emotion,
                                extractor,
                                soundscape=soundscape,
                            )
                        )
                    _append_graph_history(graph_history, timestamp_ms, effort)

                    annotated = draw_overlay_tasks(frame_bgr, results, draw_landmarks=draw_landmarks)
                    output_frame = _compose_output_frame(
                        annotated,
                        show_graph,
                        graph_width,
                        timestamp_ms,
                        frame_idx,
                        effort,
                        emotion,
                        graph_history,
                        extractor,
                    )
                    if writer is not None:
                        writer.write(output_frame)
                    if display:
                        cv2.imshow("MediaPipe Pose - Module 1", output_frame)
                        key = cv2.waitKey(wait_ms) & 0xFF
                        if key in (27, ord("q")):
                            break

                    frame_idx += 1
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if session_csv_file is not None:
            session_csv_file.close()
        if live_visual_publisher is not None:
            live_visual_publisher.close()
        if live_screen_server is not None:
            live_screen_server.close()
        if features_path is not None and feature_frames is not None:
            _write_features_json(
                features_path,
                source,
                out_path,
                fps if fps and fps > 0 else None,
                width,
                height,
                extractor.calibration_frames,
                soundscapes.available_presets(),
                feature_frames,
            )
        if display:
            cv2.destroyAllWindows()

    if interrupted:
        saved_outputs = [
            str(path)
            for path in (out_path, features_path, session_csv_path)
            if path is not None
        ]
        if saved_outputs:
            print(f"Interrupted. Partial outputs saved to {', '.join(saved_outputs)}.")
        else:
            print("Interrupted.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 1: Pose overlay on video or camera input")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--video",
        type=Path,
        default=None,
        help=f"Path to input video file (default: {DEFAULT_VIDEO_PATH})",
    )
    source_group.add_argument(
        "--camera",
        type=int,
        nargs="?",
        const=0,
        default=None,
        help="Use a live camera device index instead of a video file (default: 0)",
    )
    parser.add_argument(
        "--no-draw",
        action="store_true",
        help="Disable skeleton overlay drawing",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Optional output video path. Video files save by default; camera input only records when this is set.",
    )
    parser.add_argument(
        "--features-json",
        type=Path,
        default=None,
        help="Optional path for timestamped feature export JSON",
    )
    parser.add_argument(
        "--session-csv",
        type=Path,
        default=None,
        help=(
            "Optional path for per-frame session trail CSV export. "
            "Includes effort metrics, classification scores, and pose status."
        ),
    )
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Show a live graph panel for effort values and include it in the output video",
    )
    parser.add_argument(
        "--visual-tab",
        action="store_true",
        help=(
            "Open the exact noise-lab fullscreen visualizer in a new browser tab "
            f"and stream classifier output to it via {LIVE_VISUAL_STATE_URL}."
        ),
    )
    parser.add_argument(
        "--visual-tab-url",
        type=str,
        default=None,
        help=(
            "Override the browser URL used by --visual-tab. "
            f"Default: {LIVE_VISUAL_TAB_URL}"
        ),
    )
    parser.add_argument(
        "--visual-state-url",
        type=str,
        default=None,
        help=(
            "Override the POST endpoint that receives live classifier state. "
            f"Default when visual tab streaming is enabled: {LIVE_VISUAL_STATE_URL}"
        ),
    )
    parser.add_argument(
        "--screen",
        action="store_true",
        help=(
            "Launch Echo's built-in browser screen for emotion, motion, and sound, "
            "and open it automatically."
        ),
    )
    parser.add_argument(
        "--screen-host",
        type=str,
        default=LIVE_SCREEN_DEFAULT_HOST,
        help=(
            "Host interface for the built-in live screen server. "
            f"Default: {LIVE_SCREEN_DEFAULT_HOST}"
        ),
    )
    parser.add_argument(
        "--screen-port",
        type=int,
        default=LIVE_SCREEN_DEFAULT_PORT,
        help=(
            "Port for the built-in live screen server. Use 0 to auto-pick a free port. "
            f"Default: {LIVE_SCREEN_DEFAULT_PORT}"
        ),
    )
    args = parser.parse_args()
    if args.screen and (
        args.visual_tab
        or args.visual_tab_url is not None
        or args.visual_state_url is not None
    ):
        parser.error("--screen cannot be combined with --visual-tab or visual tab URL overrides.")
    return args


def main() -> None:
    args = parse_args()
    open_live_visual_tab = args.visual_tab or args.visual_tab_url is not None
    live_visual_tab_url = (
        args.visual_tab_url
        or (LIVE_VISUAL_TAB_URL if open_live_visual_tab else None)
    )
    live_visual_state_url = (
        args.visual_state_url
        or (LIVE_VISUAL_STATE_URL if open_live_visual_tab else None)
    )
    run(
        video_path=args.video or (None if args.camera is not None else DEFAULT_VIDEO_PATH),
        camera_index=args.camera,
        draw_landmarks=not args.no_draw,
        output_path=args.output_video,
        features_output_path=args.features_json,
        session_csv_output_path=args.session_csv,
        show_graph=args.graph,
        live_visual_tab_url=live_visual_tab_url,
        live_visual_state_url=live_visual_state_url,
        open_live_visual_tab=open_live_visual_tab,
        open_live_screen=args.screen,
        live_screen_host=args.screen_host,
        live_screen_port=args.screen_port,
    )


if __name__ == "__main__":
    main()
