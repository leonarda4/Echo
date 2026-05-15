"""
LMA Feature Extraction (Module 2)

Landmark list in -> raw movement signal dict out.
"""

from __future__ import annotations

import csv
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

CALIBRATION_FRAMES = 0
ROLLING_WINDOW_FRAMES = 300
RAW_SIGNAL_KEYS = (
    "weight",
    "time",
    "space",
    "flow",
    "qom",
    "qom_low",
    "qom_rolling_high",
    "fluency",
    "impulsiveness",
    "vel_var",
    "directness",
    "ci",
)

# Used for QoM, CI, Fluency — all major body joints, excluding face/fingers
BODY_JOINTS = [
    0,            # nose
    11, 12,       # shoulders
    13, 14,       # elbows
    15, 16,       # wrists
    23, 24,       # hips
    25, 26,       # knees
    27, 28,       # ankles
    29, 30,       # heels
    31, 32,       # foot index
]

# Used for Impulsiveness and Directness — distal joints most expressive of path quality
DISTAL_JOINTS = [
    15, 16,       # wrists
    27, 28,       # ankles
    13, 14,       # elbows
    25, 26,       # knees
]


@dataclass(frozen=True)
class _Point:
    x: float
    y: float
    z: float
    visibility: float


def _to_points(landmarks: Iterable) -> List[_Point]:
    points: List[_Point] = []
    for lm in landmarks:
        if hasattr(lm, "x"):
            points.append(_Point(float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0)), float(getattr(lm, "visibility", 1.0))))
        else:
            # Expect tuple/list: (x, y, z, visibility)
            x, y, z, v = lm
            points.append(_Point(float(x), float(y), float(z), float(v)))
    return points


def _compute_qom(curr_xy: np.ndarray, prev_xy: np.ndarray, vis_mask: np.ndarray) -> float:
    if prev_xy is None:
        return 0.0
    diffs = curr_xy - prev_xy
    dists = np.linalg.norm(diffs, axis=1)
    body_vis_mask = vis_mask[BODY_JOINTS]
    if not np.any(body_vis_mask):
        return 0.0
    return float(np.sum(dists[BODY_JOINTS][body_vis_mask]))


def _compute_ci(curr_xy: np.ndarray, vis_mask: np.ndarray, frame_area: float) -> float:
    """
    Raw contraction proxy: 1.0 = more contracted/smaller on screen, 0.0 = more expanded/larger on screen.
    Uses full frame area as the reference so it does not depend on a calibration phase.
    """
    if frame_area <= 0:
        return 0.0
    body_vis_mask = vis_mask[BODY_JOINTS]
    if not np.any(body_vis_mask):
        return 0.0
    pts = curr_xy[BODY_JOINTS][body_vis_mask]
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    area = float((max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1]))
    area = max(area, 0.0)
    expansion = float(np.clip(area / frame_area, 0.0, 1.0))
    return 1.0 - expansion


def _compute_fluency(jerk_window: Deque[float]) -> float:
    if len(jerk_window) == 0:
        return 1.0
    mean_jerk = float(np.mean(jerk_window))
    return 1.0 / (1.0 + mean_jerk)


def _compute_impulsiveness(vel_mag_window: Deque[float]) -> float:
    """
    Impulsiveness: variance of mean velocity magnitude over a rolling window.
    High = sudden bursts (quick effort). Low = sustained, even pace.
    """
    if len(vel_mag_window) < 2:
        return 0.0
    return float(np.var(vel_mag_window))


def _compute_velocity_variance(vel_mag: np.ndarray, vis_mask: np.ndarray) -> float:
    if not np.any(vis_mask):
        return 0.0
    return float(np.var(vel_mag[vis_mask]))


def _compute_directness(trails: Dict[int, Deque[Tuple[float, float]]]) -> float:
    # Directness for distal joints over a window
    ratios = []
    for idx in DISTAL_JOINTS:
        trail = trails.get(idx)
        if trail is None or len(trail) < 2:
            continue
        pts = np.array(trail, dtype=np.float32)
        start = pts[0]
        end = pts[-1]
        straight = float(np.linalg.norm(end - start))
        path = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        if path <= 1e-6:
            ratios.append(1.0)
        else:
            ratios.append(float(straight / path))
    if not ratios:
        return 0.0
    return float(np.mean(ratios))


class LMAExtractor:
    def __init__(self, frame_width: int, frame_height: int, calibration_frames: int = 0, debug: bool = False):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.calibration_frames = max(0, int(calibration_frames))
        self.debug = debug
        self._csv_path: Optional[str] = None
        self._csv_writer = None
        self._csv_file = None

        self._frame_count = 0
        self._prev_xy: Optional[np.ndarray] = None
        self._prev_vel: Optional[np.ndarray] = None
        self._prev_acc: Optional[np.ndarray] = None

        self._jerk_window: Deque[float] = deque(maxlen=15)
        self._vel_mag_window: Deque[float] = deque(maxlen=20)
        self._qom_rolling: Deque[float] = deque(maxlen=ROLLING_WINDOW_FRAMES)
        self._trail_window: Dict[int, Deque[Tuple[float, float]]] = {i: deque(maxlen=10) for i in range(33)}
        self._frame_area = float(max(1, frame_width * frame_height))

    def is_calibrated(self) -> bool:
        return True

    def get_calibration_stats(self) -> Dict[str, Tuple[float, float]]:
        return {}

    def get_status(self) -> str:
        return "live (raw)"

    def open_csv_log(self, path: str) -> None:
        self._csv_path = os.fspath(path)
        self._csv_file = open(self._csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["frame", "timestamp_ms", *RAW_SIGNAL_KEYS])

    def close_csv_log(self) -> None:
        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
            self._csv_path = None

    def update(self, landmarks: List, frame_index: int) -> Optional[Dict[str, float]]:
        points = _to_points(landmarks)
        if len(points) != 33:
            return None

        vis_mask = np.array([p.visibility > 0.5 for p in points], dtype=bool)

        curr_xy = np.zeros((33, 2), dtype=np.float32)
        for i, p in enumerate(points):
            curr_xy[i, 0] = p.x * self.frame_width
            curr_xy[i, 1] = p.y * self.frame_height

        # Trails for directness
        for i in range(33):
            if vis_mask[i]:
                self._trail_window[i].append((float(curr_xy[i, 0]), float(curr_xy[i, 1])))

        # QoM
        qom = _compute_qom(curr_xy, self._prev_xy, vis_mask)

        # Velocity / acceleration / jerk
        if self._prev_xy is None:
            vel = np.zeros_like(curr_xy)
        else:
            vel = curr_xy - self._prev_xy

        if self._prev_vel is None:
            acc = np.zeros_like(curr_xy)
        else:
            acc = vel - self._prev_vel

        if self._prev_acc is None:
            jerk = np.zeros_like(curr_xy)
        else:
            jerk = acc - self._prev_acc

        vel_mag = np.linalg.norm(vel, axis=1)
        jerk_mag = np.linalg.norm(jerk, axis=1)

        body_vis_mask = vis_mask[BODY_JOINTS]
        if np.any(body_vis_mask):
            self._jerk_window.append(float(np.mean(jerk_mag[BODY_JOINTS][body_vis_mask])))
        fluency = _compute_fluency(self._jerk_window)

        distal_vis_mask = vis_mask[DISTAL_JOINTS]
        if np.any(distal_vis_mask):
            mean_vel = float(np.mean(vel_mag[DISTAL_JOINTS][distal_vis_mask]))
            self._vel_mag_window.append(mean_vel)
        impulsiveness = _compute_impulsiveness(self._vel_mag_window)

        vel_var = _compute_velocity_variance(vel_mag, vis_mask)

        # Current body bounding box area
        if np.any(body_vis_mask):
            pts = curr_xy[BODY_JOINTS][body_vis_mask]
            min_xy = pts.min(axis=0)
            max_xy = pts.max(axis=0)
            area = float(max((max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1]), 1e-6))
        else:
            area = 1e-6

        ci = _compute_ci(curr_xy, vis_mask, self._frame_area)

        directness = _compute_directness(self._trail_window)

        # Update history
        self._prev_xy = curr_xy
        self._prev_vel = vel
        self._prev_acc = acc

        self._qom_rolling.append(qom)
        qom_window = np.array(self._qom_rolling, dtype=np.float32)
        qom_low = float(np.percentile(qom_window, 5)) if len(qom_window) > 0 else 0.0
        qom_high = float(np.percentile(qom_window, 95)) if len(qom_window) > 0 else 0.0

        weight = qom
        time = 0.7 * impulsiveness + 0.3 * vel_var
        space = 0.6 * directness + 0.4 * (1.0 - ci)
        flow = fluency

        output = {
            "weight": weight,
            "time": time,
            "space": space,
            "flow": flow,
            "qom": qom,
            "qom_low": qom_low,
            "qom_rolling_high": qom_high,
            "fluency": fluency,
            "impulsiveness": impulsiveness,
            "vel_var": vel_var,
            "directness": directness,
            "ci": ci,
        }

        if self._csv_writer is not None:
            timestamp_ms = (frame_index / 30.0) * 1000.0
            self._csv_writer.writerow([
                frame_index,
                round(timestamp_ms, 2),
                *[round(float(output[key]), 6) for key in RAW_SIGNAL_KEYS],
            ])

        self._frame_count += 1

        if self.debug:
            output["debug"] = {
                "qom_low": qom_low,
                "qom_rolling_high": qom_high,
                "body_area": area,
                "status": self.get_status(),
            }

        return output
