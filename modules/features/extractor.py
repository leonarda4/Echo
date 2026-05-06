"""
LMA Feature Extraction (Module 2)

Landmark list in -> effort dict out.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import exp, sqrt
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np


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
    return float(np.sum(dists[vis_mask]))


def _compute_ci(curr_xy: np.ndarray, vis_mask: np.ndarray, baseline_area: Optional[float]) -> float:
    if baseline_area is None or baseline_area <= 0:
        return 1.0
    if not np.any(vis_mask):
        return 1.0
    pts = curr_xy[vis_mask]
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    area = float(max((max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1]), 1e-6))
    return float(area / baseline_area)


def _compute_fluency(jerk_window: Deque[float]) -> float:
    if len(jerk_window) == 0:
        return 0.0
    mean_jerk = float(np.mean(jerk_window))
    return 1.0 / (mean_jerk + 1e-6)


def _compute_impulsiveness(acc_mag: np.ndarray, vis_mask: np.ndarray, rolling_max: float) -> float:
    if not np.any(vis_mask):
        return 0.0
    peak = float(np.max(acc_mag[vis_mask]))
    denom = max(rolling_max, 1e-6)
    return float(peak / denom)


def _compute_velocity_variance(vel_mag: np.ndarray, vis_mask: np.ndarray) -> float:
    if not np.any(vis_mask):
        return 0.0
    return float(np.var(vel_mag[vis_mask]))


def _compute_directness(trails: Dict[int, Deque[Tuple[float, float]]]) -> float:
    # Directness for distal joints over a window
    limb_indices = [
        13,  # left elbow (upper arm)
        15,  # left wrist (forearm)
        14,  # right elbow (upper arm)
        16,  # right wrist (forearm)
        25,  # left knee (thigh)
        27,  # left ankle (shin)
        26,  # right knee (thigh)
        28,  # right ankle (shin)
    ]
    ratios = []
    for idx in limb_indices:
        trail = trails.get(idx)
        if trail is None or len(trail) < 2:
            continue
        pts = np.array(trail, dtype=np.float32)
        start = pts[0]
        end = pts[-1]
        straight = float(np.linalg.norm(end - start))
        path = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        if path <= 1e-6:
            ratios.append(0.0)
        else:
            ratios.append(float(straight / path))
    if not ratios:
        return 0.0
    return float(np.mean(ratios))


class LMAExtractor:
    def __init__(self, frame_width: int, frame_height: int, calibration_frames: int = 30, debug: bool = False):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.calibration_frames = calibration_frames
        self.debug = debug

        self._frame_count = 0
        self._baseline_area: Optional[float] = None
        self._baseline_area_accum: List[float] = []

        self._prev_xy: Optional[np.ndarray] = None
        self._prev_vel: Optional[np.ndarray] = None
        self._prev_acc: Optional[np.ndarray] = None

        # Kalman state per landmark per axis
        self._kalman_x = np.zeros(33, dtype=np.float32)
        self._kalman_y = np.zeros(33, dtype=np.float32)
        self._kalman_px = np.ones(33, dtype=np.float32)
        self._kalman_py = np.ones(33, dtype=np.float32)

        self._jerk_window: Deque[float] = deque(maxlen=5)
        self._impulse_window: Deque[float] = deque(maxlen=60)
        self._trail_window: Dict[int, Deque[Tuple[float, float]]] = {i: deque(maxlen=10) for i in range(33)}

        self._calib_raw: Dict[str, List[float]] = {
            "qom": [],
            "impulsiveness": [],
            "vel_var": [],
            "directness": [],
            "ci_inv_dev": [],
            "fluency": [],
        }
        self._calib_stats: Optional[Dict[str, Tuple[float, float]]] = None

    def is_calibrated(self) -> bool:
        return self._calib_stats is not None

    def get_calibration_stats(self) -> Dict[str, Tuple[float, float]]:
        return self._calib_stats or {}

    def _normalize(self, key: str, value: float) -> float:
        if self._calib_stats is None or key not in self._calib_stats:
            return 0.0
        mean, std = self._calib_stats[key]
        if std < 1e-6:
            if key in ("fluency", "ci_inv_dev"):
                return 1.0
            return 0.0
        z = (value - mean) / std
        return float(_sigmoid(z))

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

        if np.any(vis_mask):
            self._jerk_window.append(float(np.mean(jerk_mag[vis_mask])))
        fluency = _compute_fluency(self._jerk_window)

        if np.any(vis_mask):
            self._impulse_window.append(float(np.max(acc_mag[vis_mask])))
        rolling_max = max(self._impulse_window) if self._impulse_window else 1e-6
        impulsiveness = _compute_impulsiveness(acc_mag, vis_mask, rolling_max)

        vel_var = _compute_velocity_variance(vel_mag, vis_mask)

        # Contraction Index baseline
        if np.any(vis_mask):
            pts = curr_xy[vis_mask]
            min_xy = pts.min(axis=0)
            max_xy = pts.max(axis=0)
            area = float(max((max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1]), 1e-6))
        else:
            area = 1e-6

        if self._frame_count < self.calibration_frames:
            self._baseline_area_accum.append(area)
            if self._frame_count == self.calibration_frames - 1:
                self._baseline_area = float(np.mean(self._baseline_area_accum))
        ci = _compute_ci(curr_xy, vis_mask, self._baseline_area)
        ci_inv_dev = 1.0 / (1.0 + abs(ci - 1.0))

        directness = _compute_directness(self._trail_window)

        # Update history
        self._prev_xy = curr_xy
        self._prev_vel = vel
        self._prev_acc = acc
        self._frame_count += 1

        # Calibration phase
        if not self.is_calibrated():
            self._calib_raw["qom"].append(qom)
            self._calib_raw["impulsiveness"].append(impulsiveness)
            self._calib_raw["vel_var"].append(vel_var)
            self._calib_raw["directness"].append(directness)
            self._calib_raw["ci_inv_dev"].append(ci_inv_dev)
            self._calib_raw["fluency"].append(fluency)

            if self._frame_count >= self.calibration_frames:
                self._calib_stats = {}
                for k, vals in self._calib_raw.items():
                    arr = np.array(vals, dtype=np.float32)
                    self._calib_stats[k] = (float(np.mean(arr)), float(np.std(arr)))
            return None

        # Normalize
        qom_n = self._normalize("qom", qom)
        imp_n = self._normalize("impulsiveness", impulsiveness)
        velvar_n = self._normalize("vel_var", vel_var)
        direct_n = self._normalize("directness", directness)
        ciinv_n = self._normalize("ci_inv_dev", ci_inv_dev)
        flu_n = self._normalize("fluency", fluency)

        # Re-center QoM so baseline maps to ~0 (stationary should be light)
        weight = float(np.clip((qom_n - 0.5) * 2.0, 0.0, 1.0))
        time = float(np.clip(0.7 * imp_n + 0.3 * velvar_n, 0.0, 1.0))
        space = float(np.clip(0.6 * direct_n + 0.4 * ciinv_n, 0.0, 1.0))
        # Re-center fluency so baseline maps to ~1 (stationary should be free)
        flow = float(np.clip((flu_n - 0.5) * 2.0 + 1.0, 0.0, 1.0))

        output = {
            "weight": weight,
            "time": time,
            "space": space,
            "flow": flow,
        }

        if self.debug:
            output["debug"] = {
                "qom": qom,
                "impulsiveness": impulsiveness,
                "vel_var": vel_var,
                "directness": directness,
                "ci_inv_dev": ci_inv_dev,
                "fluency": fluency,
            }

        return output
