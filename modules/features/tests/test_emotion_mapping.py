import math

from modules.features import EMOTION_PROTOTYPES, EmotionClassifier, classify_emotion_soft


def test_exact_prototype_point_selects_matching_emotion():
    prototype = EMOTION_PROTOTYPES["happiness"]

    result = classify_emotion_soft(
        weight=float(prototype[0]),
        ci=float(prototype[1]),
        all_four={
            "weight": float(prototype[0]),
            "ci": float(prototype[1]),
            "time": float(prototype[2]),
            "flow": float(prototype[3]),
        },
    )

    assert result["emotion"] == "happiness"
    assert result["confidence"] == result["scores"]["happiness"]
    assert result["scores"]["happiness"] == max(result["scores"].values())


def test_scores_are_normalized():
    result = classify_emotion_soft(weight=0.7, ci=0.2)

    assert math.isclose(sum(result["scores"].values()), 1.0, rel_tol=1e-9)
    assert 0.0 <= result["confidence"] <= 1.0


def test_all_four_argument_is_accepted():
    result = classify_emotion_soft(
        weight=0.62,
        ci=0.7,
        all_four={
            "weight": 0.62,
            "time": 0.48,
            "space": 0.57,
            "flow": 0.34,
        },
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
