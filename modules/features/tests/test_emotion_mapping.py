import math

from modules.features import EMOTION_PROTOTYPES, EmotionClassifier


def _classify_frame(point):
    classifier = EmotionClassifier(
        window=1,
        min_frames=1,
        hysteresis_frames=0,
        window_by_emotion={emotion: 1 for emotion in EMOTION_PROTOTYPES},
    )
    result = classifier.update(point)
    assert result is not None
    return result


def test_exact_prototype_point_selects_matching_emotion():
    prototype = EMOTION_PROTOTYPES["happiness"]

    result = _classify_frame(
        {
            "weight": float(prototype[0]),
            "ci": float(prototype[1]),
            "time": float(prototype[2]),
            "flow": float(prototype[3]),
        }
    )

    assert result["emotion"] == "happiness"
    assert result["confidence"] == result["scores"]["happiness"]
    assert result["scores"]["happiness"] == max(result["scores"].values())


def test_scores_are_normalized():
    result = _classify_frame(
        {
            "weight": 0.7,
            "ci": 0.2,
            "time": 0.5,
            "flow": 0.5,
        }
    )

    assert math.isclose(sum(result["scores"].values()), 1.0, rel_tol=1e-9)
    assert 0.0 <= result["confidence"] <= 1.0


def test_single_frame_classification_ignores_extra_effort_fields():
    result = _classify_frame(
        {
            "weight": 0.62,
            "ci": 0.7,
            "time": 0.48,
            "space": 0.57,
            "flow": 0.34,
        }
    )

    assert result["emotion"] in EMOTION_PROTOTYPES
    assert set(result["scores"]) == set(EMOTION_PROTOTYPES)


def test_windowed_classifier_returns_determination_for_matching_history():
    prototype = EMOTION_PROTOTYPES["determination"]
    classifier = EmotionClassifier(window=5, min_frames=3)

    frame = {
        "weight": float(prototype[0]),
        "ci": float(prototype[1]),
        "time": float(prototype[2]),
        "flow": float(prototype[3]),
    }

    assert classifier.update(frame) is None
    assert classifier.update(frame) is None

    result = classifier.update(frame)

    assert result is not None
    assert result["emotion"] == "determination"
    assert math.isclose(sum(result["scores"].values()), 1.0, rel_tol=1e-9)


def test_windowed_classifier_preserves_anger_over_brief_rest_frames():
    anger = EMOTION_PROTOTYPES["anger"]
    classifier = EmotionClassifier(
        window=10,
        min_frames=5,
        hysteresis_frames=0,
        window_by_emotion={emotion: 5 for emotion in EMOTION_PROTOTYPES},
    )

    frames = [
        {
            "weight": float(anger[0]),
            "ci": float(anger[1]),
            "time": float(anger[2]),
            "flow": float(anger[3]),
        },
        {
            "weight": float(anger[0]),
            "ci": float(anger[1]),
            "time": float(anger[2]),
            "flow": float(anger[3]),
        },
        {"weight": 0.18, "ci": 0.28, "time": 0.20, "flow": 0.48},
        {"weight": 0.18, "ci": 0.28, "time": 0.20, "flow": 0.48},
        {"weight": 0.18, "ci": 0.28, "time": 0.20, "flow": 0.48},
    ]

    result = None
    for frame in frames:
        result = classifier.update(frame)

    assert result is not None
    assert result["emotion"] == "anger"
    assert result["points_by_emotion"]["anger"]["weight"] > result["points_by_emotion"]["happiness"]["weight"]
    assert result["scores"]["anger"] > result["scores"]["happiness"]


def test_hysteresis_requires_a_persistent_challenger_before_switching():
    windows = {
        emotion: 1
        for emotion in EMOTION_PROTOTYPES
    }
    anger = EMOTION_PROTOTYPES["anger"]
    happiness = EMOTION_PROTOTYPES["happiness"]
    classifier = EmotionClassifier(
        window=1,
        min_frames=1,
        hysteresis_frames=3,
        immediate_switch_multiplier=10.0,
        window_by_emotion=windows,
    )

    anger_frame = {
        "weight": float(anger[0]),
        "ci": float(anger[1]),
        "time": float(anger[2]),
        "flow": float(anger[3]),
    }
    happiness_frame = {
        "weight": float(happiness[0]),
        "ci": float(happiness[1]),
        "time": float(happiness[2]),
        "flow": float(happiness[3]),
    }

    seed = classifier.update(anger_frame)
    first = classifier.update(happiness_frame)
    second = classifier.update(happiness_frame)
    third = classifier.update(happiness_frame)

    assert seed is not None
    assert seed["emotion"] == "anger"
    assert first is not None
    assert second is not None
    assert third is not None
    assert first["emotion"] == "anger"
    assert second["emotion"] == "anger"
    assert first["candidate_emotion"] == "happiness"
    assert second["candidate_emotion"] == "happiness"
    assert third["emotion"] == "happiness"


def test_windowed_classifier_uses_emotion_specific_window_lengths():
    classifier = EmotionClassifier(
        window=6,
        min_frames=6,
        hysteresis_frames=0,
        window_by_emotion={
            "anger": 3,
            "happiness": 6,
        },
    )

    frames = [
        {"weight": 0.20, "ci": 0.25, "time": 0.85, "flow": 0.25},
        {"weight": 0.20, "ci": 0.25, "time": 0.85, "flow": 0.25},
        {"weight": 0.20, "ci": 0.25, "time": 0.85, "flow": 0.25},
        {"weight": 0.78, "ci": 0.25, "time": 0.85, "flow": 0.25},
        {"weight": 0.78, "ci": 0.25, "time": 0.85, "flow": 0.25},
        {"weight": 0.78, "ci": 0.25, "time": 0.85, "flow": 0.25},
    ]

    result = None
    for frame in frames:
        result = classifier.update(frame)

    assert result is not None
    assert result["emotion"] == "anger"
    assert result["points_by_emotion"]["anger"]["weight"] > result["points_by_emotion"]["happiness"]["weight"]


def test_windowed_classifier_uses_consistent_peak_percentile_across_emotions():
    shared_weights = {
        emotion: (0.5, 0.5)
        for emotion in EMOTION_PROTOTYPES
    }
    shared_windows = {
        emotion: 4
        for emotion in EMOTION_PROTOTYPES
    }
    classifier = EmotionClassifier(
        window=4,
        min_frames=4,
        hysteresis_frames=0,
        window_by_emotion=shared_windows,
        summarisation_weights=shared_weights,
    )

    frames = [
        {"weight": 0.78, "ci": 0.25, "time": 0.85, "flow": 0.25},
        {"weight": 0.78, "ci": 0.25, "time": 0.85, "flow": 0.75},
        {"weight": 0.78, "ci": 0.25, "time": 0.85, "flow": 0.75},
        {"weight": 0.78, "ci": 0.25, "time": 0.85, "flow": 0.75},
    ]

    result = None
    for frame in frames:
        result = classifier.update(frame)

    assert result is not None
    assert math.isclose(result["points_by_emotion"]["anger"]["flow"], 0.6875, rel_tol=1e-9)
    assert math.isclose(
        result["points_by_emotion"]["anger"]["flow"],
        result["points_by_emotion"]["happiness"]["flow"],
        rel_tol=1e-9,
    )


def test_windowed_classifier_applies_hysteresis_before_switching():
    anger = {
        "weight": float(EMOTION_PROTOTYPES["anger"][0]),
        "ci": float(EMOTION_PROTOTYPES["anger"][1]),
        "time": float(EMOTION_PROTOTYPES["anger"][2]),
        "flow": float(EMOTION_PROTOTYPES["anger"][3]),
    }
    happiness = {
        "weight": float(EMOTION_PROTOTYPES["happiness"][0]),
        "ci": float(EMOTION_PROTOTYPES["happiness"][1]),
        "time": float(EMOTION_PROTOTYPES["happiness"][2]),
        "flow": float(EMOTION_PROTOTYPES["happiness"][3]),
    }
    classifier = EmotionClassifier(
        window=1,
        min_frames=1,
        hysteresis_frames=2,
        immediate_switch_multiplier=10.0,
    )

    first = classifier.update(anger)
    second = classifier.update(happiness)
    third = classifier.update(happiness)

    assert first is not None
    assert second is not None
    assert third is not None
    assert first["emotion"] == "anger"
    assert second["emotion"] == "anger"
    assert second["candidate_emotion"] == "happiness"
    assert third["emotion"] == "happiness"
