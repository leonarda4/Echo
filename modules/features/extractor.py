"""
LMA Feature Extraction (Module 2)

Landmark list in -> effort dict out.

Alignment with literature:
Camurri et al. 2000  - EyesWeb: system architecture, person-relative
                        Laban effort dimensions, kinesphere / personal space.
Camurri et al. 2004  - EyesWeb Expressive Gesture Processing Library:
                        QoM (Silhouette Motion Image proxy), Contraction Index
                        (bounding-box method), Directness Index formula.
Castellano et al. 2007 - QoM + CI as the two primary expressive motion features;
                          emotion-movement mapping validated with users.
Guo et al. 2022      - AI-driven Laban annotation; hip-to-knee normalisation;
                        cross-frame (temporal) features improve Space dimension.

Laban Effort dimensions produced:
weight  : strong (1) ↔ light (0)
          Proxy: QoM (active force) blended with static tension (held force).
          Static tension captures heavy stillness that QoM misses.
          Normalised via running person-relative sigmoid — stable against
          the person's own history, not their recent activity peak.

time    : sudden (1) ↔ sustained (0)
          Proxy: impulsiveness (variance of distal-joint speed over 20 frames)
          blended with velocity variance (within-frame spread).

space   : direct (1) ↔ indirect (0)
          Proxy: Directness Index of distal joints over 10-frame trails.
          CI removed from this dimension (it belongs to Shape, not Effort Space).

flow    : free (1) ↔ bound (0)
          Proxy: fluency (inverse jerk, captures free/continuous quality)
          blended with an inverted bound-flow ratio (fraction of frames where
          acceleration opposes velocity = active braking = bound flow).
          Normalised via running person-relative sigmoid — same rationale as weight.

Normalisation note
------------------
All four Laban dimensions use person-relative sigmoid normalisation backed by
running session statistics. Rolling percentile normalisation was previously
used for weight and flow but caused a systematic bias: after sustained
high-energy activity, the rolling window recalibrated upward so that even
moderately calm movement read as sadness-like (low weight, low flow). The
running baseline used here avoids locking onto an arbitrary startup window
while still keeping the scores relative to the current mover rather than to a
global threshold.

Additional:
qom, fluency, impulsiveness, vel_var, directness, ci,
static_tension, bound_ratio
"""

from __future__ import annotations

import csv
import os
from collections import deque
from dataclasses import dataclass
from math import exp
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

# Kept for API compatibility. Startup calibration is no longer performed.
CALIBRATION_FRAMES = 0
MIN_REFERENCE_VISIBLE_BODY_JOINTS = 8
MIN_REFERENCE_AREA_RATIO = 0.0015
RAW_SIGNAL_KEYS = (
    "weight",
    "time",
    "space",
    "flow",
    "qom",
    "static_tension",
    "fluency",
    "bound_ratio",
    "impulsiveness",
    "vel_var",
    "directness",
    "ci",
)

# Hip-to-knee distance is used as a body-size normalisation factor.
# (Guo et al. 2022: minimum std dev across subjects, reliable anatomical length.)
LEFT_HIP   = 23
RIGHT_HIP  = 24
LEFT_KNEE  = 25
RIGHT_KNEE = 26

# Used for QoM, CI, static tension, fluency - all major body joints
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

# Used for impulsiveness, directness, bound-flow - distal joints most
# expressive of path quality and effort quality (Camurri et al. 2004)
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


@dataclass(frozen=True)
class _BodyBox:
    left: float
    top: float
    right: float
    bottom: float
    width: float
    height: float
    area: float
    center_x: float
    center_y: float


@dataclass
class _RunningStats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def as_tuple(self) -> Tuple[float, float]:
        if self.count <= 0:
            return 0.0, 0.0
        variance = self.m2 / self.count
        return float(self.mean), float(np.sqrt(max(variance, 0.0)))


def _to_points(landmarks: Iterable) -> List[_Point]:
    points: List[_Point] = []
    for lm in landmarks:
        if hasattr(lm, "x"):
            points.append(_Point(
                float(lm.x),
                float(lm.y),
                float(getattr(lm, "z", 0.0)),
                float(getattr(lm, "visibility", 1.0)),
            ))
        else:
            x, y, z, v = lm
            points.append(_Point(float(x), float(y), float(z), float(v)))
    return points


def _kalman_filter_scalar(
    prev_x: float, prev_p: float, measurement: float, q: float, r: float
) -> Tuple[float, float]:
    """1-D Kalman filter. Returns (updated_state, updated_covariance)."""
    p = prev_p + q          # predict covariance
    k = p / (p + r)         # Kalman gain
    x = prev_x + k * (measurement - prev_x)  # update state
    p = (1.0 - k) * p      # update covariance
    return x, p


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + exp(-z))


def _compute_body_box(
    curr_xy: np.ndarray,
    vis_mask: np.ndarray,
) -> Optional[_BodyBox]:
    body_vis_mask = vis_mask[BODY_JOINTS]
    if not np.any(body_vis_mask):
        return None

    pts = curr_xy[BODY_JOINTS][body_vis_mask]
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    width = float(max(max_xy[0] - min_xy[0], 1e-6))
    height = float(max(max_xy[1] - min_xy[1], 1e-6))
    center_x = float((min_xy[0] + max_xy[0]) * 0.5)
    center_y = float((min_xy[1] + max_xy[1]) * 0.5)
    return _BodyBox(
        left=float(min_xy[0]),
        top=float(min_xy[1]),
        right=float(max_xy[0]),
        bottom=float(max_xy[1]),
        width=width,
        height=height,
        area=float(width * height),
        center_x=center_x,
        center_y=center_y,
    )


def _hip_to_knee_px(curr_xy: np.ndarray, vis_mask: np.ndarray) -> float:
    """
    Mean hip-to-knee distance in pixels, used as body-size normalisation.
    Falls back to 1.0 if joints are not visible.
    (Guo et al. 2022)
    """
    dists = []
    for h, k in ((LEFT_HIP, LEFT_KNEE), (RIGHT_HIP, RIGHT_KNEE)):
        if vis_mask[h] and vis_mask[k]:
            d = float(np.linalg.norm(curr_xy[h] - curr_xy[k]))
            if d > 1.0:
                dists.append(d)
    return float(np.mean(dists)) if dists else 1.0


def _compute_qom(
    curr_xy: np.ndarray,
    prev_xy: Optional[np.ndarray],
    vis_mask: np.ndarray,
    norm_factor: float,
) -> float:
    """
    Quantity of Motion: sum of per-body-joint frame-to-frame displacements,
    normalised by hip-to-knee distance so it is person-size invariant.
    (Camurri et al. 2004; Castellano et al. 2007)
    """
    if prev_xy is None:
        return 0.0
    diffs = curr_xy - prev_xy
    dists = np.linalg.norm(diffs, axis=1)
    body_vis_mask = vis_mask[BODY_JOINTS]
    if not np.any(body_vis_mask):
        return 0.0
    raw = float(np.sum(dists[BODY_JOINTS][body_vis_mask]))
    return raw / max(norm_factor, 1.0)


def _compute_static_tension(
    curr_xy: np.ndarray,
    prev_xy: Optional[np.ndarray],
    vis_mask: np.ndarray,
    norm_factor: float,
) -> float:
    """
    Static tension: captures Weight (strong/light) when the body is still.
    High when joints are spatially spread AND not moving much.

    Laban's Weight effort is about the *application of force*, which includes
    held muscular tension even in stillness - something QoM alone misses.
    (Camurri et al. 2000: Weight is not purely about displacement.)

    Formula: spatial spread of body joints * (1 / (1 + mean displacement))
    """
    body_vis_mask = vis_mask[BODY_JOINTS]
    if not np.any(body_vis_mask):
        return 0.0
    pts = curr_xy[BODY_JOINTS][body_vis_mask]
    spread = float(np.std(pts, axis=0).mean()) / max(norm_factor, 1.0)

    if prev_xy is None:
        return spread
    dists = np.linalg.norm(curr_xy - prev_xy, axis=1)
    mean_disp = float(np.mean(dists[BODY_JOINTS][body_vis_mask])) / max(norm_factor, 1.0)
    stillness = 1.0 / (1.0 + mean_disp)
    return float(spread * stillness)


def _compute_ci(
    body_box: Optional[_BodyBox],
    max_area: Optional[float],
) -> float:
    """
    Contraction Index: how contracted the body is relative to its own
    maximum expansion seen so far in the session.
    1.0 = fully contracted, 0.0 = fully expanded.
    (Camurri et al. 2004: bounding-box method, personal-space concept)
    """
    if max_area is None or max_area <= 0 or body_box is None:
        return 0.5
    expansion = float(np.clip(body_box.area / max_area, 0.0, 1.0))
    return 1.0 - expansion


def _compute_fluency(jerk_window: Deque[float]) -> float:
    """
    Fluency: inverse of mean jerk. High = smooth, continuous movement.
    Related to Laban's Flow (free end of the spectrum).
    (Camurri et al. 2004)
    """
    if len(jerk_window) == 0:
        return 1.0
    mean_jerk = float(np.mean(jerk_window))
    return 1.0 / (1.0 + mean_jerk)


def _compute_bound_ratio(
    vel: np.ndarray,
    acc: np.ndarray,
    vis_mask: np.ndarray,
) -> float:
    """
    Bound-flow ratio: fraction of distal joints where acceleration opposes
    velocity (i.e., the body is actively braking / restraining itself).

    Laban's Flow is free ↔ bound. Bound flow is movement that is actively
    controlled and could be stopped at any moment - captured here by detecting
    deceleration (dot product of velocity and acceleration < 0).
    Free flow is movement that cannot easily be stopped - captured by the
    absence of such braking.

    Returns 0.0 = all joints accelerating (free), 1.0 = all braking (bound).
    """
    opposing = 0
    total = 0
    for i in DISTAL_JOINTS:
        if not vis_mask[i]:
            continue
        v = vel[i]
        a = acc[i]
        speed = float(np.linalg.norm(v))
        if speed < 0.5:        # ignore near-still joints - noise dominated
            continue
        dot = float(np.dot(v, a))
        total += 1
        if dot < 0.0:
            opposing += 1
    if total == 0:
        return 0.5             # unknown - return neutral
    return float(opposing / total)


def _compute_impulsiveness(vel_mag_window: Deque[float]) -> float:
    """
    Impulsiveness: variance of distal-joint speed over a rolling window.
    High = sudden bursts of speed (sudden/quick Effort).
    Low = smooth, even pace (sustained Effort).
    (Camurri et al. 2004; Guo et al. 2022: velocity variance as Time proxy)
    """
    if len(vel_mag_window) < 2:
        return 0.0
    return float(np.var(vel_mag_window))


def _compute_velocity_variance(vel_mag: np.ndarray, vis_mask: np.ndarray) -> float:
    """
    Within-frame velocity variance: how much joints differ in speed right now.
    Secondary contributor to Time effort.
    """
    if not np.any(vis_mask):
        return 0.0
    return float(np.var(vel_mag[vis_mask]))


def _compute_directness(trails: Dict[int, Deque[Tuple[float, float]]]) -> float:
    """
    Directness Index: ratio of straight-line to actual path length for
    distal joints over a short window.
    Near 1.0 = direct, focused path. Near 0.0 = indirect, winding path.
    Relates to Laban's Space effort (direct ↔ indirect).
    (Camurri et al. 2004: exact formula; Guo et al. 2022: Space dimension)
    """
    ratios = []
    for idx in DISTAL_JOINTS:
        trail = trails.get(idx)
        if trail is None or len(trail) < 2:
            continue
        pts = np.array(trail, dtype=np.float32)
        straight = float(np.linalg.norm(pts[-1] - pts[0]))
        path = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        if path <= 1e-6:
            ratios.append(1.0)
        else:
            ratios.append(float(np.clip(straight / path, 0.0, 1.0)))
    return float(np.mean(ratios)) if ratios else 0.0


def _normalize_calib(key: str, value: float, calib_stats: Dict[str, Tuple[float, float]]) -> float:
    """
    Z-score against the running person-relative baseline, pushed through
    sigmoid → [0, 1]. Values near the baseline mean return ~0.5.
    Values significantly above return values approaching 1.
    Person-relative, time-stable.
    (Camurri et al. 2000: normalisation to individual's parameters)
    """
    if key not in calib_stats:
        return 0.5
    mean, std = calib_stats[key]
    if std < 1e-6:
        return 0.5
    z = (value - mean) / std
    return float(_sigmoid(z))


class LMAExtractor:
    """
    Extracts Laban Movement Analysis Effort dimensions from a stream of
    MediaPipe pose landmarks.

    Outputs (all normalised to [0, 1] via person-relative sigmoid):
        weight  - strong (1) ↔ light (0)
        time    - sudden (1) ↔ sustained (0)
        space   - direct (1) ↔ indirect (0)
        flow    - free (1) ↔ bound (0)

    Plus raw intermediate signals for display / debugging.
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        calibration_frames: int = CALIBRATION_FRAMES,
        debug: bool = False,
    ):
        self.frame_width  = frame_width
        self.frame_height = frame_height
        self.calibration_frames = max(0, int(calibration_frames))
        self.debug = debug

        self._csv_path: Optional[str] = None
        self._csv_writer = None
        self._csv_file   = None

        self._frame_count = 0
        self._baseline_samples = 0
        self._max_area: Optional[float] = None
        self._body_box: Optional[_BodyBox] = None
        self._reference_body_box: Optional[_BodyBox] = None

        # Kalman state: one filter per landmark per axis (x and y)
        self._kalman_x  = np.zeros(33, dtype=np.float32)
        self._kalman_y  = np.zeros(33, dtype=np.float32)
        self._kalman_px = np.ones(33,  dtype=np.float32)
        self._kalman_py = np.ones(33,  dtype=np.float32)

        # Frame-to-frame history
        self._prev_xy:  Optional[np.ndarray] = None
        self._prev_vel: Optional[np.ndarray] = None
        self._prev_acc: Optional[np.ndarray] = None

        # Rolling windows
        self._jerk_window:    Deque[float] = deque(maxlen=15)
        self._vel_mag_window: Deque[float] = deque(maxlen=20)

        # Trails for Directness Index
        self._trail_window: Dict[int, Deque[Tuple[float, float]]] = {
            i: deque(maxlen=10) for i in range(33)
        }

        # Running person-relative baseline stats.
        self._calib_raw: Dict[str, _RunningStats] = {
            "qom":            _RunningStats(),
            "static_tension": _RunningStats(),
            "impulsiveness":  _RunningStats(),
            "vel_var":        _RunningStats(),
            "directness":     _RunningStats(),
            "ci":             _RunningStats(),
            "fluency":        _RunningStats(),
            "bound_ratio":    _RunningStats(),
        }
        self._calib_stats: Optional[Dict[str, Tuple[float, float]]] = None

    def is_calibrated(self) -> bool:
        return self._reference_body_box is not None

    def get_calibration_stats(self) -> Dict[str, Tuple[float, float]]:
        return self._calib_stats or {}

    def get_status(self) -> str:
        if not self.is_calibrated():
            return "waiting for pose"
        return "live"

    def get_ci_overlay_state(self) -> Optional[Dict[str, float | bool | str]]:
        if self._body_box is None:
            return None

        reference_box = self._reference_body_box or self._body_box
        reference_area = float(self._max_area or reference_box.area or self._body_box.area)
        area_ratio = self._body_box.area / reference_area if reference_area > 0.0 else 1.0

        return {
            "left": self._body_box.left,
            "top": self._body_box.top,
            "right": self._body_box.right,
            "bottom": self._body_box.bottom,
            "center_x": self._body_box.center_x,
            "center_y": self._body_box.center_y,
            "width": self._body_box.width,
            "height": self._body_box.height,
            "area": self._body_box.area,
            "reference_width": reference_box.width,
            "reference_height": reference_box.height,
            "reference_area": reference_area,
            "area_ratio": float(area_ratio),
            "calibrated": self.is_calibrated(),
            "status": self.get_status(),
        }

    def open_csv_log(self, path: str) -> None:
        self._csv_path   = os.fspath(path)
        self._csv_file   = open(self._csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["frame", "timestamp_ms", *RAW_SIGNAL_KEYS])

    def close_csv_log(self) -> None:
        if self._csv_file:
            self._csv_file.close()
            self._csv_file   = None
            self._csv_writer = None
            self._csv_path   = None

    def _has_reference_pose(
        self,
        vis_mask: np.ndarray,
        body_box: Optional[_BodyBox],
        norm_factor: float,
    ) -> bool:
        if body_box is None or norm_factor <= 1.0:
            return False
        visible_body_joints = int(np.count_nonzero(vis_mask[BODY_JOINTS]))
        if visible_body_joints < MIN_REFERENCE_VISIBLE_BODY_JOINTS:
            return False
        min_area = float(self.frame_width * self.frame_height) * MIN_REFERENCE_AREA_RATIO
        return body_box.area >= min_area

    def _refresh_calibration_stats(self) -> None:
        self._calib_stats = {
            key: stats.as_tuple()
            for key, stats in self._calib_raw.items()
        }

    def _update_running_baseline(self, raw_signals: Dict[str, float]) -> None:
        for key, value in raw_signals.items():
            self._calib_raw[key].update(float(value))
        self._baseline_samples += 1
        self._refresh_calibration_stats()


    def update(self, landmarks: List, frame_index: int) -> Optional[Dict[str, float]]:
        points = _to_points(landmarks)
        if len(points) != 33:
            self._body_box = None
            return None

        vis_mask = np.array([p.visibility > 0.5 for p in points], dtype=bool)

        # 1. Kalman-smoothed pixel positions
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

        body_box = _compute_body_box(curr_xy, vis_mask)
        self._body_box = body_box

        # 2. Body-size normalisation factor (Guo et al. 2022)
        norm_factor = _hip_to_knee_px(curr_xy, vis_mask)
        has_reference_pose = self._has_reference_pose(vis_mask, body_box, norm_factor)

        if not self.is_calibrated() and not has_reference_pose:
            self._frame_count += 1
            return None

        if has_reference_pose and body_box is not None and body_box.area >= (self._max_area or 0.0):
            self._max_area = body_box.area
            self._reference_body_box = body_box

        # 3. Trails for Directness Index
        for i in range(33):
            if vis_mask[i]:
                self._trail_window[i].append((float(curr_xy[i, 0]), float(curr_xy[i, 1])))

        # 4. QoM - normalised by body size
        qom = _compute_qom(curr_xy, self._prev_xy, vis_mask, norm_factor)

        # 5. Velocity / acceleration / jerk (finite differences)
        vel  = curr_xy - self._prev_xy  if self._prev_xy  is not None else np.zeros_like(curr_xy)
        acc  = vel  - self._prev_vel    if self._prev_vel  is not None else np.zeros_like(curr_xy)
        jerk = acc  - self._prev_acc    if self._prev_acc  is not None else np.zeros_like(curr_xy)

        vel_mag  = np.linalg.norm(vel,  axis=1)
        jerk_mag = np.linalg.norm(jerk, axis=1)

        # 6. Fluency - inverse mean jerk over body joints (→ Flow)
        body_vis_mask = vis_mask[BODY_JOINTS]
        if np.any(body_vis_mask):
            self._jerk_window.append(float(np.mean(jerk_mag[BODY_JOINTS][body_vis_mask])))
        fluency = _compute_fluency(self._jerk_window)

        # 7. Bound-flow ratio - braking fraction of distal joints (→ Flow)
        bound_ratio = _compute_bound_ratio(vel, acc, vis_mask)

        # 8. Impulsiveness - speed variance over time (→ Time)
        distal_vis_mask = vis_mask[DISTAL_JOINTS]
        if np.any(distal_vis_mask):
            mean_vel = float(np.mean(vel_mag[DISTAL_JOINTS][distal_vis_mask]))
            self._vel_mag_window.append(mean_vel / max(norm_factor, 1.0))
        impulsiveness = _compute_impulsiveness(self._vel_mag_window)

        # 9. Velocity variance - within-frame spread (→ Time)
        vel_var = _compute_velocity_variance(vel_mag / max(norm_factor, 1.0), vis_mask)

        # 10. Contraction Index (→ Shape; used internally, not blended into Space)
        ci = _compute_ci(body_box, self._max_area)

        # 11. Static tension (→ Weight)
        static_tension = _compute_static_tension(curr_xy, self._prev_xy, vis_mask, norm_factor)

        # 12. Directness Index (→ Space)
        directness = _compute_directness(self._trail_window)

        # 13. Update frame history
        self._prev_xy  = curr_xy
        self._prev_vel = vel
        self._prev_acc = acc

        # 14. Body bounding-box area for CI tracking
        area = body_box.area if body_box is not None else 1e-6

        # 15. Normalise - person-relative sigmoid for all four dimensions.
        #
        # Rolling percentile normalisation has been removed from weight and
        # flow. It caused systematic sadness bias: after sustained activity
        # the rolling window recalibrated upward, making rest between bursts
        # read as low-weight/low-flow. The running person-relative baseline
        # avoids that drift without hard-locking onto the first frames.

        cs = self._calib_stats or {}

        qom_n     = _normalize_calib("qom",            qom,            cs)
        tension_n = _normalize_calib("static_tension", static_tension, cs)
        weight = float(np.clip(0.6 * qom_n + 0.4 * tension_n, 0.0, 1.0))

        # Time: impulsiveness (dominant) + velocity variance (secondary)
        # Both relate to suddenness vs. sustainedness.
        imp_n    = _normalize_calib("impulsiveness", impulsiveness, cs)
        velvar_n = _normalize_calib("vel_var",       vel_var,       cs)
        time = float(np.clip(0.7 * imp_n + 0.3 * velvar_n, 0.0, 1.0))

        # Space: Directness Index only.
        # CI is intentionally excluded - it belongs to Laban's Shape dimension
        # (kinesphere / personal space), NOT to Effort Space.
        # (Camurri et al. 2004; Laban 1963)
        direct_n = _normalize_calib("directness", directness, cs)
        space = float(np.clip(direct_n, 0.0, 1.0))

        # Flow: fluency (free end) blended with inverted bound ratio (bound end).
        # fluency captures smooth continuity; bound_ratio captures active restraint.
        # Together they cover both poles of Laban's free ↔ bound spectrum.
        fluency_n = _normalize_calib("fluency",     fluency,     cs)
        bound_n   = _normalize_calib("bound_ratio", bound_ratio, cs)
        flow = float(np.clip(0.6 * fluency_n + 0.4 * (1.0 - bound_n), 0.0, 1.0))

        if has_reference_pose:
            self._update_running_baseline(
                {
                    "qom": qom,
                    "static_tension": static_tension,
                    "impulsiveness": impulsiveness,
                    "vel_var": vel_var,
                    "directness": directness,
                    "ci": ci,
                    "fluency": fluency,
                    "bound_ratio": bound_ratio,
                }
            )

        # 16. Assemble output
        output: Dict[str, float] = {
            # Four Laban Effort dimensions.
            "weight": weight,
            "time":   time,
            "space":  space,
            "flow":   flow,
            # Raw intermediate signals for display.
            "qom":            qom,
            "static_tension": static_tension,
            "fluency":        fluency,
            "bound_ratio":    bound_ratio,
            "impulsiveness":  impulsiveness,
            "vel_var":        vel_var,
            "directness":     directness,
            "ci":             ci,
        }

        # 17. Optional CSV logging
        if self._csv_writer is not None:
            timestamp_ms = (frame_index / 30.0) * 1000.0
            self._csv_writer.writerow([
                frame_index,
                round(timestamp_ms, 2),
                *[round(output[key], 4) for key in RAW_SIGNAL_KEYS],
            ])

        if self.debug:
            print(
                f"w={output['weight']:.2f} ci={output['ci']:.2f} "
                f"t={output['time']:.2f} fl={output['flow']:.2f}"
            )

        # 18. Optional debug payload
        if self.debug:
            output["debug"] = {
                "norm_factor_px": norm_factor,
                "body_area_px2":  area,
                "max_area_px2":   self._max_area,
                "baseline_samples": self._baseline_samples,
                "calib_stats":    self._calib_stats,
                "status":         self.get_status(),
            }

        self._frame_count += 1
        return output
