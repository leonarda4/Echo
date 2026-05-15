"""
Soft distance-based emotion mapping.

Maps the current `(weight, ci)` point onto a small set of emotion prototypes in
2-D space. The nearest prototype becomes the winning label, while the
normalised inverse-distance scores provide a probability-like confidence
distribution that can drive smooth UI transitions.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np

# Prototype positions in (weight, ci) space.
# These coordinates follow the qualitative movement descriptions used in the
# research notes and are intentionally kept in normalised [0, 1] space.
EMOTION_PROTOTYPES = {
    "sadness": np.array([0.20, 0.75], dtype=np.float32),
    "serenity": np.array([0.25, 0.25], dtype=np.float32),
    "happiness": np.array([0.70, 0.20], dtype=np.float32),
    "anger": np.array([0.95, 0.20], dtype=np.float32),
    "fear": np.array([0.65, 0.75], dtype=np.float32),
}


def classify_emotion_soft(
    weight: float,
    ci: float,
    all_four: Optional[Mapping[str, float]] = None,
) -> Dict[str, object]:
    """
    Classify emotion by distance to fixed prototypes in `(weight, ci)` space.

    `all_four` is accepted for forward compatibility with a future
    multi-dimension variant. The current classifier uses the `(weight, ci)`
    plane only because those are the prototype coordinates defined here.
    """
    _ = all_four

    point = np.array([float(weight), float(ci)], dtype=np.float32)

    scores: Dict[str, float] = {}
    for emotion, prototype in EMOTION_PROTOTYPES.items():
        dist = float(np.linalg.norm(point - prototype))
        scores[emotion] = 1.0 / (1.0 + dist * 4.0)

    total = sum(scores.values())
    if total <= 0.0:
        normalized_scores = {emotion: 0.0 for emotion in scores}
    else:
        normalized_scores = {
            emotion: score / total for emotion, score in scores.items()
        }

    best_emotion = max(normalized_scores, key=normalized_scores.get)
    return {
        "emotion": best_emotion,
        "confidence": normalized_scores[best_emotion],
        "scores": normalized_scores,
    }
