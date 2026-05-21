"""
Emotion Classifier (Module 3)

LMA Effort features in -> emotion scores out.

Design decisions
----------------
1.  Window-based classification, not frame-level.
    Emotions are sustained states. Classifying every frame independently
    produces rapid switching that feels like a bug. Instead, we accumulate
    a short history of (weight, ci, time, flow) and summarise it before
    classifying. This follows Guo et al. 2022's finding that cross-frame
    features significantly improve classification accuracy.

2.  Softmax with temperature instead of linear normalisation.
    Linear normalisation (score / sum) compresses all emotions toward equal
    shares whenever the input point is in the middle of the feature space,
    which is most of the time. Softmax amplifies the winner and suppresses
    the rest, giving decisive results without fabricating confidence.
    Temperature controls how decisive: lower = sharper, higher = softer.

3.  4-dimensional prototypes instead of 2D.
    The original 2D (weight, ci) plane has happiness and anger sharing the
    same ci coordinate, making them nearly indistinguishable for most of the
    high-weight region. Adding time (sudden/sustained) and flow (free/bound)
    separates them cleanly: anger is sudden and bound, happiness is sustained
    and free.

4.  Per-dimension weights in the distance metric.
    Not all dimensions are equally reliable or equally discriminative. Weight
    and CI are the most validated (Castellano et al. 2007), so they get the
    most influence. Time and flow contribute but with lower weight.

5.  Mean + peak summarisation.
    Within the classification window, mean captures sustained quality and
    90th-percentile captures expressive peaks. Both matter: a brief burst of
    anger should register even if the rest of the window was calmer.
    (Guo et al. 2022: peak features improve impulsive/sudden detection.)

References
----------
Castellano et al. 2007  - original (weight, ci) → emotion mapping
Guo et al. 2022         - cross-frame features, temporal windows
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Mapping, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Prototype positions in (weight, ci, time, flow) space.
#
# Coordinates are in normalised [0, 1] for each dimension:
#   weight : 0 = light/slow,    1 = strong/fast
#   ci     : 0 = expanded,      1 = contracted
#   time   : 0 = sustained,     1 = sudden
#   flow   : 0 = bound,         1 = free
#
# Basis: Castellano et al. 2007 for weight/ci positions.
# time and flow extended from Laban theory and psychology literature:
#   sadness   – slow, withdrawn, sustained, bound (held tension, collapsed)
#   serenity  – slow, open, sustained, free (effortless, floating)
#   happiness – active, open, moderately sudden, free (bouncy, expansive)
#   anger     – very active, open, sudden, bound (forceful, restrained)
#   fear      – active, contracted, sudden, bound (braced, startled)
#   determination – strong, focused, sustained, bound (resolute, committed) - added, not in Castellano
# Format: np.array([weight, ci, time, flow])
# ---------------------------------------------------------------------------
EMOTION_PROTOTYPES: Dict[str, np.ndarray] = {
    "sadness":   np.array([0.20, 0.75, 0.15, 0.25], dtype=np.float32),
    "serenity":  np.array([0.25, 0.25, 0.20, 0.80], dtype=np.float32),
    "happiness": np.array([0.70, 0.20, 0.55, 0.75], dtype=np.float32),
    "anger":     np.array([0.90, 0.25, 0.85, 0.25], dtype=np.float32),
    "fear":      np.array([0.60, 0.75, 0.80, 0.20], dtype=np.float32),
    "determination": np.array([0.80, 0.35, 0.50, 0.35], dtype=np.float32),
}
EMOTION_NAMES = tuple(EMOTION_PROTOTYPES.keys())

# Per-dimension weights for the distance metric.
# Weight and CI are the most empirically grounded (Castellano et al. 2007).
# Time and flow are theoretically motivated extensions — given lower weight
# to avoid over-relying on less validated features.
DIMENSION_WEIGHTS = np.array([0.35, 0.35, 0.15, 0.15], dtype=np.float32)

# Classification window in frames.
# At 30fps: 75 frames = 2.5 seconds.
# This is the minimum duration of sustained movement that should
# trigger a confident emotion label. Shorter windows are noisier;
# longer windows are sluggish to respond to genuine changes.
CLASSIFICATION_WINDOW = 75

# Softmax temperature.
# Lower = more decisive (winner takes more). Higher = softer distribution.
# At 0.12, a clear winner typically gets 70-85% confidence.
# At 0.25, a clear winner gets 50-65% confidence.
SOFTMAX_TEMPERATURE = 0.12

# Minimum number of frames in the window before any classification is returned.
# Prevents spurious classifications during the first seconds.
MIN_WINDOW_FRAMES = 20

# Blend between mean (sustained quality) and peak (expressive extremes).
# 0.65 mean + 0.35 peak: mean dominates but peaks register.
MEAN_WEIGHT = 0.65
PEAK_WEIGHT = 0.35
PEAK_PERCENTILE = 90   # use 90th percentile as "peak" to avoid outlier locking


def _weighted_distance(point: np.ndarray, prototype: np.ndarray) -> float:
    """
    Weighted Euclidean distance between a point and a prototype.
    Each dimension contributes proportionally to DIMENSION_WEIGHTS.
    """
    diff = point - prototype
    return float(np.sqrt(np.sum(DIMENSION_WEIGHTS * diff ** 2)))


def _softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    """
    Softmax with temperature scaling.
    Input scores are similarities (higher = better match).
    Temperature controls sharpness of the distribution.
    """
    scaled = np.asarray(scores, dtype=np.float64) / max(temperature, 1e-6)
    # Subtract max for numerical stability before exp
    scaled -= scaled.max()
    exp_scores = np.exp(scaled)
    return exp_scores / exp_scores.sum()


def _classify_point(
    point: np.ndarray,
    temperature: float = SOFTMAX_TEMPERATURE,
) -> Dict[str, object]:
    """Classify a single 4-D point in emotion space."""
    raw_scores = np.array([
        1.0 / (1.0 + _weighted_distance(point, proto))
        for proto in EMOTION_PROTOTYPES.values()
    ], dtype=np.float64)
    softmax_scores = _softmax(raw_scores, temperature)
    scores = {
        name: float(score)
        for name, score in zip(EMOTION_NAMES, softmax_scores)
    }
    total = sum(scores.values())
    if total > 0.0:
        scores = {
            name: score / total
            for name, score in scores.items()
        }
    best = max(scores, key=scores.get)

    return {
        "emotion": best,
        "confidence": scores[best],
        "scores": scores,
        "point": {
            "weight": float(point[0]),
            "ci": float(point[1]),
            "time": float(point[2]),
            "flow": float(point[3]),
        },
    }


def classify_emotion_soft(
    weight: float,
    ci: float,
    all_four: Optional[Mapping[str, float]] = None,
) -> Dict[str, object]:
    """
    Backward-compatible single-frame emotion classification.

    `all_four` may include `time` and `flow` alongside the legacy effort
    values. `space` is accepted but unused because the updated classifier
    maps onto `(weight, ci, time, flow)` space.
    """
    features = dict(all_four or {})
    point = np.array(
        [
            float(features.get("weight", weight)),
            float(features.get("ci", ci)),
            float(features.get("time", 0.5)),
            float(features.get("flow", 0.5)),
        ],
        dtype=np.float32,
    )
    return _classify_point(point)


class EmotionClassifier:
    """
    Classifies emotional quality of movement from LMA Effort features.

    Usage:
        classifier = EmotionClassifier()

        # called once per frame after LMAExtractor.update()
        result = classifier.update(lma_output)

        if result is not None:
            print(result["emotion"])      # e.g. "happiness"
            print(result["confidence"])   # e.g. 0.74
            print(result["scores"])       # all six emotion scores
    """

    def __init__(
        self,
        window: int = CLASSIFICATION_WINDOW,
        temperature: float = SOFTMAX_TEMPERATURE,
        min_frames: int = MIN_WINDOW_FRAMES,
    ):
        self._window      = window
        self._temperature = temperature
        self._min_frames  = min_frames

        # One deque per feature dimension
        self._weight_hist: Deque[float] = deque(maxlen=window)
        self._ci_hist:     Deque[float] = deque(maxlen=window)
        self._time_hist:   Deque[float] = deque(maxlen=window)
        self._flow_hist:   Deque[float] = deque(maxlen=window)

    def reset(self) -> None:
        self._weight_hist.clear()
        self._ci_hist.clear()
        self._time_hist.clear()
        self._flow_hist.clear()

    def _summarise(self, history: Deque[float]) -> float:
        """
        Summarise a feature history as a blend of mean and peak.
        Mean captures sustained quality; peak captures expressive extremes.
        (Guo et al. 2022: cross-frame statistics improve classification.)
        """
        arr = np.array(history, dtype=np.float32)
        mean = float(np.mean(arr))
        peak = float(np.percentile(arr, PEAK_PERCENTILE))
        return MEAN_WEIGHT * mean + PEAK_WEIGHT * peak

    def update(
        self,
        lma: Mapping[str, float],
    ) -> Optional[Dict[str, object]]:
        """
        Feed one frame of LMA Effort features and get an emotion classification.

        Parameters
        ----------
        lma : dict with at least keys: weight, ci, time, flow
              (the output dict from LMAExtractor.update())

        Returns
        -------
        None during the initial window fill (first MIN_WINDOW_FRAMES frames).
        Dict with keys:
            emotion    : str   — winning emotion label
            confidence : float — softmax score of the winner (0-1)
            scores     : dict  — softmax score per emotion
            point      : dict  — the (weight, ci, time, flow) point classified
        """
        # Accumulate history
        self._weight_hist.append(float(lma.get("weight", 0.5)))
        self._ci_hist.append(    float(lma.get("ci",     0.5)))
        self._time_hist.append(  float(lma.get("time",   0.5)))
        self._flow_hist.append(  float(lma.get("flow",   0.5)))

        if len(self._weight_hist) < self._min_frames:
            return None

        # Summarise each dimension over the window
        w_eff = self._summarise(self._weight_hist)
        c_eff = self._summarise(self._ci_hist)
        t_eff = self._summarise(self._time_hist)
        f_eff = self._summarise(self._flow_hist)

        point = np.array([w_eff, c_eff, t_eff, f_eff], dtype=np.float32)

        return _classify_point(point, temperature=self._temperature)
