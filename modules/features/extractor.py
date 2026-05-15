"""
LMA Feature Extraction (Module 2)

Landmark list in -> effort dict out.
"""

from __future__ import annotations

import csv
import os
from collections import deque
from dataclasses import dataclass
from math import exp, sqrt
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

CALIBRATION_FRAMES = 30
ROLLING_WINDOW_FRAMES = 300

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


def _kalman_filter_scalar(prev_x: float, prev_p: float, measurement: float, q: float, r: float) -> Tuple[float, float]:
    # Predict
    p = prev_p + q
    # Update
    k = p / (p + r)
    x = prev_x + k * (measurement - prev_x)
    p = (1 - k) * p
    return x, p


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + exp(-z))


def _compute_qom(curr_xy: np.ndarray, prev_xy: np.ndarray, vis_mask: np.ndarray) -> float:
    if prev_xy is None:
        return 0.0
    diffs = curr_xy - prev_xy
    dists = np.linalg.norm(diffs, axis=1)
    body_vis_mask = vis_mask[BODY_JOINTS]
    if not np.any(body_vis_mask):
        return 0.0
    return float(np.sum(dists[BODY_JOINTS][body_vis_mask]))


def _compute_ci(curr_xy: np.ndarray, vis_mask: np.ndarray, max_area: Optional[float]) -> float:
    """
    Contraction Index: 1.0 = fully contracted, 0.0 = fully expanded.
    max_area is the maximum bounding box area seen during calibration.
    """
    if max_area is None or max_area <= 0:
        return 0.5
    body_vis_mask = vis_mask[BODY_JOINTS]
    if not np.any(body_vis_mask):
        return 0.5
    pts = curr_xy[BODY_JOINTS][body_vis_mask]
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    area = float((max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1]))
    area = max(area, 0.0)
    expansion = float(np.clip(area / max_area, 0.0, 1.0))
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
    def __init__(self, frame_width: int, frame_height: int, calibration_frames: int = 30, debug: bool = False):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.calibration_frames = max(1, int(calibration_frames))
        self.debug = debug
        self._csv_path: Optional[str] = None
        self._csv_writer = None
        self._csv_file = None

        self._frame_count = 0
        self._calib_collecting = True
        self._calib_frames_collected = 0
        self._max_area: Optional[float] = None
        self._baseline_area_accum: List[float] = []

        self._prev_xy: Optional[np.ndarray] = None
        self._prev_vel: Optional[np.ndarray] = None
        self._prev_acc: Optional[np.ndarray] = None

        # Kalman state per landmark per axis
        self._kalman_x = np.zeros(33, dtype=np.float32)
        self._kalman_y = np.zeros(33, dtype=np.float32)
        self._kalman_px = np.ones(33, dtype=np.float32)
        self._kalman_py = np.ones(33, dtype=np.float32)

        self._jerk_window: Deque[float] = deque(maxlen=15)
        self._vel_mag_window: Deque[float] = deque(maxlen=20)
        self._qom_rolling: Deque[float] = deque(maxlen=ROLLING_WINDOW_FRAMES)
        self._fluency_rolling: Deque[float] = deque(maxlen=ROLLING_WINDOW_FRAMES)
        self._trail_window: Dict[int, Deque[Tuple[float, float]]] = {i: deque(maxlen=10) for i in range(33)}

        self._calib_raw: Dict[str, List[float]] = {
            "qom": [],
            "impulsiveness": [],
            "vel_var": [],
            "directness": [],
            "ci": [],
            "fluency": [],
        }
        self._calib_stats: Optional[Dict[str, Tuple[float, float]]] = None

    def is_calibrated(self) -> bool:
        return self._calib_stats is not None and not self._calib_collecting

    def get_calibration_stats(self) -> Dict[str, Tuple[float, float]]:
        return self._calib_stats or {}

    def get_status(self) -> str:
        if self._calib_collecting:
            return f"calibrating ({self._calib_frames_collected}/{self.calibration_frames})"
        return "live"

    def open_csv_log(self, path: str) -> None:
        self._csv_path = os.fspath(path)
        self._csv_file = open(self._csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["frame", "timestamp_ms", "weight", "time", "space", "flow"])

    def close_csv_log(self) -> None:
        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
            self._csv_path = None

    def _normalize(self, key: str, value: float) -> float:
        if self._calib_stats is None or key not in self._calib_stats:
            return 0.0
        mean, std = self._calib_stats[key]
        if std < 1e-6:
            if key in ("fluency", "ci"):
                return 1.0
            return 0.0
        z = (value - mean) / std
        return float(_sigmoid(z))

    def _normalize_rolling(self, value: float, window: Deque[float]) -> float:
        """
        Normalise value against the rolling min/max of recent frames.
        Returns 0–1 where 0 = minimum seen recently, 1 = maximum seen recently.
        Uses 5th and 95th percentile to avoid outlier locking.
        """
        if len(window) < 10:
            return 0.5
        arr = np.array(window, dtype=np.float32)
        low = float(np.percentile(arr, 5))
        high = float(np.percentile(arr, 95))
        if high - low < 1e-6:
            return 0.5
        normalised = (value - low) / (high - low)
        return float(np.clip(normalised, 0.0, 1.0))

    def update(self, landmarks: List, frame_index: int) -> Optional[Dict[str, float]]:
        points = _to_points(landmarks)
        if len(points) != 33:
            return None

        vis_mask = np.array([p.visibility > 0.5 for p in points], dtype=bool)

        # Kalman smoothing
        curr_xy = np.zeros((33, 2), dtype=np.float32)
        for i, p in enumerate(points):
            x_px = p.x * self.frame_width
            y_px = p.y * self.frame_height
            self._kalman_x[i], self._kalman_px[i] = _kalman_filter_scalar(
                self._kalman_x[i], self._kalman_px[i], x_px, q=0.001, r=0.1
            )
            self._kalman_y[i], self._kalman_py[i] = _kalman_filter_scalar(
                self._kalman_y[i], self._kalman_py[i], y_px, q=0.001, r=0.1
            )
            curr_xy[i, 0] = self._kalman_x[i]
            curr_xy[i, 1] = self._kalman_y[i]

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
        acc_mag = np.linalg.norm(acc, axis=1)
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

        # Contraction Index calibration max area
        if np.any(body_vis_mask):
            pts = curr_xy[BODY_JOINTS][body_vis_mask]
            min_xy = pts.min(axis=0)
            max_xy = pts.max(axis=0)
            area = float(max((max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1]), 1e-6))
        else:
            area = 1e-6

        ci = _compute_ci(curr_xy, vis_mask, self._max_area)

        directness = _compute_directness(self._trail_window)

        # Update history
        self._prev_xy = curr_xy
        self._prev_vel = vel
        self._prev_acc = acc

        self._qom_rolling.append(qom)
        self._fluency_rolling.append(fluency)

        # --- Calibration collection phase ---
        if self._calib_collecting:
            self._baseline_area_accum.append(area)
            self._max_area = max(self._max_area or 0.0, area)
            ci = _compute_ci(curr_xy, vis_mask, self._max_area)
            self._calib_raw["qom"].append(qom)
            self._calib_raw["impulsiveness"].append(impulsiveness)
            self._calib_raw["vel_var"].append(vel_var)
            self._calib_raw["directness"].append(directness)
            self._calib_raw["ci"].append(ci)
            self._calib_raw["fluency"].append(fluency)
            self._calib_frames_collected += 1

            if self._calib_frames_collected >= self.calibration_frames:
                self._calib_collecting = False
                self._max_area = float(np.max(self._baseline_area_accum)) if self._baseline_area_accum else None
                self._calib_stats = {}
                for k, vals in self._calib_raw.items():
                    arr = np.array(vals, dtype=np.float32)
                    self._calib_stats[k] = (float(np.mean(arr)), float(np.std(arr)))
                if self.debug:
                    print(f"[Echo M2] Calibration complete. Stats: {self._calib_stats}")
            self._frame_count += 1
            return None

        # Normalize
        imp_n = self._normalize("impulsiveness", impulsiveness)
        velvar_n = self._normalize("vel_var", vel_var)
        direct_n = self._normalize("directness", directness)
        ci_n = self._normalize("ci", ci)

        weight = self._normalize_rolling(qom, self._qom_rolling)
        flow = self._normalize_rolling(fluency, self._fluency_rolling)
        time = float(np.clip(0.7 * imp_n + 0.3 * velvar_n, 0.0, 1.0))
        space = float(np.clip(0.6 * direct_n + 0.4 * (1.0 - ci_n), 0.0, 1.0))

        output = {
            "weight": weight,
            "time": time,
            "space": space,
            "flow": flow,
        }

        if self._csv_writer is not None:
            timestamp_ms = (frame_index / 30.0) * 1000.0
            self._csv_writer.writerow([
                frame_index,
                round(timestamp_ms, 2),
                round(output["weight"], 4),
                round(output["time"], 4),
                round(output["space"], 4),
                round(output["flow"], 4),
            ])

        self._frame_count += 1

        if self.debug:
            qom_low = float(np.percentile(self._qom_rolling, 5)) if len(self._qom_rolling) >= 10 else None
            qom_high = float(np.percentile(self._qom_rolling, 95)) if len(self._qom_rolling) >= 10 else None
            output["debug"] = {
                "qom": qom,
                "qom_rolling_low": qom_low,
                "qom_rolling_high": qom_high,
                "fluency": fluency,
                "impulsiveness": impulsiveness,
                "vel_var": vel_var,
                "directness": directness,
                "ci": ci,
                "status": self.get_status(),
            }

        return output
