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

5.  Emotion-aware temporal summarisation.
    High-energy emotions are defined by short bursts more than sustained
    averages, while low-energy emotions need a steadier signal. The classifier
    therefore uses per-emotion windows and per-emotion mean/peak blends.
    Peak extraction uses a consistent 90th-percentile statistic so every
    emotion is scored against the same notion of "expressive peak."

6.  Hysteresis on output labels.
    Once an emotion wins, brief ambiguous windows should not flip the label
    immediately. A challenger either needs materially higher confidence or
    several consecutive winning frames before the classifier switches.

References
----------
Castellano et al. 2007  - original (weight, ci) → emotion mapping
Guo et al. 2022         - cross-frame features, temporal windows
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Mapping, Optional, Tuple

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
    "anger":     np.array([0.78, 0.25, 0.85, 0.25], dtype=np.float32),
    "fear":      np.array([0.55, 0.75, 0.78, 0.20], dtype=np.float32),
    "determination": np.array([0.80, 0.35, 0.50, 0.35], dtype=np.float32),
}
EMOTION_NAMES = tuple(EMOTION_PROTOTYPES.keys())

# Per-dimension weights for the distance metric.
# Weight and CI are the most empirically grounded (Castellano et al. 2007).
# Time and flow are theoretically motivated extensions — given lower weight
# to avoid over-relying on less validated features.
DIMENSION_WEIGHTS = np.array([0.35, 0.35, 0.15, 0.15], dtype=np.float32)

# Classification window in frames.
# Histories are stored at the maximum per-emotion window, then each emotion is
# classified against its own recent slice of that history.
WINDOW_BY_EMOTION: Dict[str, int] = {
    "sadness": 90,
    "serenity": 90,
    "happiness": 75,
    "anger": 45,
    "fear": 45,
    "determination": 60,
}
CLASSIFICATION_WINDOW = max(WINDOW_BY_EMOTION.values())

# Softmax temperature.
# Lower = more decisive (winner takes more). Higher = softer distribution.
# At 0.12, a clear winner typically gets 70-85% confidence.
# At 0.25, a clear winner gets 50-65% confidence.
SOFTMAX_TEMPERATURE = 0.12

# Minimum number of frames in the window before any classification is returned.
# Prevents spurious classifications during the first seconds.
MIN_WINDOW_FRAMES = 20

# Blend between mean (sustained quality) and tail peak (expressive extremes).
# High-energy emotions bias harder toward the tail statistics.
SUMMARISATION_WEIGHTS: Dict[str, Tuple[float, float]] = {
    "sadness": (0.80, 0.20),
    "serenity": (0.80, 0.20),
    "happiness": (0.65, 0.35),
    "anger": (0.35, 0.65),
    "fear": (0.40, 0.60),
    "determination": (0.60, 0.40),
}
PEAK_PERCENTILE = 90

# Output hysteresis.
HYSTERESIS_FRAMES = 20
IMMEDIATE_SWITCH_MULTIPLIER = 1.4
HYSTERESIS_CONFIDENCE_DECAY = 0.95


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


def _normalize_scores(scores: Mapping[str, float]) -> Dict[str, float]:
    normalized = {
        name: float(scores[name])
        for name in EMOTION_NAMES
    }
    total = sum(normalized.values())
    if total <= 0.0:
        uniform = 1.0 / max(len(normalized), 1)
        return {
            name: uniform
            for name in normalized
        }
    return {
        name: score / total
        for name, score in normalized.items()
    }


def _score_emotions(
    points_by_emotion: Mapping[str, np.ndarray],
    temperature: float,
) -> Tuple[Dict[str, float], str]:
    raw_scores = np.array([
        1.0 / (1.0 + _weighted_distance(points_by_emotion[name], EMOTION_PROTOTYPES[name]))
        for name in EMOTION_NAMES
    ], dtype=np.float64)
    softmax_scores = _softmax(raw_scores, temperature)
    scores = _normalize_scores({
        name: float(score)
        for name, score in zip(EMOTION_NAMES, softmax_scores)
    })
    best = max(scores, key=scores.get)
    return scores, best


def _point_payload(point: np.ndarray) -> Dict[str, float]:
    return {
        "weight": float(point[0]),
        "ci": float(point[1]),
        "time": float(point[2]),
        "flow": float(point[3]),
    }


def _copy_result(result: Mapping[str, object]) -> Dict[str, object]:
    copied = dict(result)
    scores = result.get("scores")
    if isinstance(scores, Mapping):
        copied["scores"] = {
            str(emotion): float(score)
            for emotion, score in scores.items()
        }
    point = result.get("point")
    if isinstance(point, Mapping):
        copied["point"] = {
            str(key): float(value)
            for key, value in point.items()
        }
    points_by_emotion = result.get("points_by_emotion")
    if isinstance(points_by_emotion, Mapping):
        copied["points_by_emotion"] = {
            str(emotion): {
                str(key): float(value)
                for key, value in point.items()
            }
            for emotion, point in points_by_emotion.items()
            if isinstance(point, Mapping)
        }
    return copied


def _decay_winner_scores(
    scores: Mapping[str, float],
    winner: str,
    decay: float,
) -> Dict[str, float]:
    decayed = {
        name: float(scores.get(name, 0.0))
        for name in EMOTION_NAMES
    }
    if winner not in decayed:
        return _normalize_scores(decayed)

    runner_up = max(
        (score for name, score in decayed.items() if name != winner),
        default=0.0,
    )
    decayed[winner] = max(decayed[winner] * decay, runner_up + 1e-6)
    return _normalize_scores(decayed)


def _classify_point(
    point: np.ndarray,
    temperature: float = SOFTMAX_TEMPERATURE,
) -> Dict[str, object]:
    """Classify a single 4-D point in emotion space."""
    scores, best = _score_emotions(
        {name: point for name in EMOTION_NAMES},
        temperature=temperature,
    )

    return {
        "emotion": best,
        "confidence": scores[best],
        "scores": scores,
        "point": _point_payload(point),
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
        window_by_emotion: Optional[Mapping[str, int]] = None,
        summarisation_weights: Optional[Mapping[str, Tuple[float, float]]] = None,
        hysteresis_frames: int = HYSTERESIS_FRAMES,
        immediate_switch_multiplier: float = IMMEDIATE_SWITCH_MULTIPLIER,
        confidence_decay: float = HYSTERESIS_CONFIDENCE_DECAY,
    ):
        self._window      = max(1, int(window))
        self._temperature = temperature
        self._min_frames  = max(1, int(min_frames))
        self._hysteresis_frames = max(0, int(hysteresis_frames))
        self._immediate_switch_multiplier = max(1.0, float(immediate_switch_multiplier))
        self._confidence_decay = float(np.clip(confidence_decay, 0.0, 1.0))

        base_windows = dict(WINDOW_BY_EMOTION)
        if window_by_emotion is not None:
            base_windows.update({
                emotion: int(size)
                for emotion, size in window_by_emotion.items()
                if emotion in EMOTION_NAMES
            })
        self._window_by_emotion = {
            emotion: max(1, min(self._window, int(base_windows.get(emotion, self._window))))
            for emotion in EMOTION_NAMES
        }

        base_weights = dict(SUMMARISATION_WEIGHTS)
        if summarisation_weights is not None:
            base_weights.update({
                emotion: weights
                for emotion, weights in summarisation_weights.items()
                if emotion in EMOTION_NAMES
            })
        self._summarisation_weights = {
            emotion: self._normalize_summary_weights(base_weights[emotion])
            for emotion in EMOTION_NAMES
        }

        # One deque per feature dimension
        self._weight_hist: Deque[float] = deque(maxlen=self._window)
        self._ci_hist:     Deque[float] = deque(maxlen=self._window)
        self._time_hist:   Deque[float] = deque(maxlen=self._window)
        self._flow_hist:   Deque[float] = deque(maxlen=self._window)

        self._current_emotion: Optional[str] = None
        self._current_result: Optional[Dict[str, object]] = None
        self._challenger_emotion: Optional[str] = None
        self._challenger_frames = 0

    def reset(self) -> None:
        self._weight_hist.clear()
        self._ci_hist.clear()
        self._time_hist.clear()
        self._flow_hist.clear()
        self._current_emotion = None
        self._current_result = None
        self._challenger_emotion = None
        self._challenger_frames = 0

    @staticmethod
    def _normalize_summary_weights(weights: Tuple[float, float]) -> Tuple[float, float]:
        mean_weight = max(0.0, float(weights[0]))
        peak_weight = max(0.0, float(weights[1]))
        total = mean_weight + peak_weight
        if total <= 0.0:
            return 0.5, 0.5
        return mean_weight / total, peak_weight / total

    @staticmethod
    def _history_array(history: Deque[float]) -> np.ndarray:
        return np.fromiter(history, dtype=np.float32)

    @staticmethod
    def _summarise_array(
        arr: np.ndarray,
        *,
        mean_weight: float,
        peak_weight: float,
        percentile: int,
    ) -> float:
        mean = float(np.mean(arr))
        peak = float(np.percentile(arr, percentile))
        return mean_weight * mean + peak_weight * peak

    def _effective_point(
        self,
        emotion: str,
        histories: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        window_size = self._window_by_emotion[emotion]
        mean_weight, peak_weight = self._summarisation_weights[emotion]
        point = []
        for key in ("weight", "ci", "time", "flow"):
            arr = histories[key][-window_size:]
            point.append(self._summarise_array(
                arr,
                mean_weight=mean_weight,
                peak_weight=peak_weight,
                percentile=PEAK_PERCENTILE,
            ))
        return np.array(point, dtype=np.float32)

    def _accept_result(self, result: Mapping[str, object]) -> Dict[str, object]:
        accepted = _copy_result(result)
        self._current_result = accepted
        self._current_emotion = str(accepted["emotion"])
        self._challenger_emotion = None
        self._challenger_frames = 0
        return _copy_result(accepted)

    def _hold_current_result(self, candidate: Mapping[str, object]) -> Dict[str, object]:
        if self._current_result is None or self._current_emotion is None:
            return self._accept_result(candidate)

        held = _copy_result(self._current_result)
        scores = held.get("scores")
        if isinstance(scores, Mapping):
            decayed_scores = _decay_winner_scores(
                scores,
                winner=self._current_emotion,
                decay=self._confidence_decay,
            )
            held["scores"] = decayed_scores
            held["confidence"] = decayed_scores[self._current_emotion]

        held["emotion"] = self._current_emotion
        held["candidate_emotion"] = str(candidate.get("emotion"))
        held["candidate_confidence"] = float(candidate.get("confidence", 0.0))
        self._current_result = _copy_result(held)
        return held

    def _apply_hysteresis(self, result: Mapping[str, object]) -> Dict[str, object]:
        if self._current_result is None or self._current_emotion is None:
            return self._accept_result(result)

        emotion = str(result["emotion"])
        confidence = float(result.get("confidence", 0.0))
        current_confidence = float(self._current_result.get("confidence", 0.0))

        if emotion == self._current_emotion:
            return self._accept_result(result)

        if confidence >= current_confidence * self._immediate_switch_multiplier:
            return self._accept_result(result)

        if self._hysteresis_frames == 0:
            return self._accept_result(result)

        if emotion == self._challenger_emotion:
            self._challenger_frames += 1
        else:
            self._challenger_emotion = emotion
            self._challenger_frames = 1

        if self._challenger_frames >= self._hysteresis_frames:
            return self._accept_result(result)

        return self._hold_current_result(result)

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
            point      : dict  — the winning emotion's effective
                                 (weight, ci, time, flow) point
            points_by_emotion : dict — effective point used for each emotion
            candidate_emotion / candidate_confidence :
                                 present when hysteresis is holding the
                                 previous label against a challenger
        """
        # Accumulate history
        self._weight_hist.append(float(lma.get("weight", 0.5)))
        self._ci_hist.append(    float(lma.get("ci",     0.5)))
        self._time_hist.append(  float(lma.get("time",   0.5)))
        self._flow_hist.append(  float(lma.get("flow",   0.5)))

        if len(self._weight_hist) < self._min_frames:
            return None

        histories = {
            "weight": self._history_array(self._weight_hist),
            "ci": self._history_array(self._ci_hist),
            "time": self._history_array(self._time_hist),
            "flow": self._history_array(self._flow_hist),
        }
        points_by_emotion = {
            emotion: self._effective_point(emotion, histories)
            for emotion in EMOTION_NAMES
        }
        scores, best = _score_emotions(points_by_emotion, temperature=self._temperature)
        point_payloads = {
            emotion: _point_payload(point)
            for emotion, point in points_by_emotion.items()
        }
        result = {
            "emotion": best,
            "confidence": scores[best],
            "scores": scores,
            "point": dict(point_payloads[best]),
            "points_by_emotion": point_payloads,
        }

        return self._apply_hysteresis(result)
