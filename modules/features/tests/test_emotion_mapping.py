import math

from modules.features import EMOTION_PROTOTYPES, classify_emotion_soft


def test_exact_prototype_point_selects_matching_emotion():
    weight, ci = EMOTION_PROTOTYPES["happiness"]

    result = classify_emotion_soft(weight=float(weight), ci=float(ci))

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
