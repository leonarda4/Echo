from modules.pose.soundscapes import (
    OPTIONAL_INPUT_CONTROLS,
    EmotionSoundscapes,
    getEmotionClassificationPreset,
    getEmotionSoundscapePreset,
    load_soundscape_presets,
)


def test_load_soundscape_presets_contains_all_six_emotions():
    presets = load_soundscape_presets()

    assert set(presets) == {
        "anger",
        "determination",
        "fear",
        "happiness",
        "sadness",
        "serenity",
    }
    assert presets["happiness"]["soundscape"]["id"] == "joyful"
    assert presets["fear"]["soundscape"]["name"] == "Fearful"


def test_get_emotion_classification_preset_matches_requested_shape():
    preset = getEmotionClassificationPreset("determination")

    assert preset is not None
    assert set(preset) == {"emotion", "confidence", "scores", "point"}
    assert preset["emotion"] == "determination"
    assert preset["confidence"] == 1.0
    assert preset["scores"]["determination"] == 1.0
    assert preset["point"] == {
        "weight": 0.78,
        "ci": 0.52,
        "time": 0.68,
        "flow": 0.34,
    }


def test_get_emotion_soundscape_preset_includes_defaults_and_point_controls():
    preset = getEmotionSoundscapePreset("determination")

    assert preset is not None
    assert preset["soundscape"]["id"] == "determined"
    assert preset["soundscape"]["defaults"]["enabledParts"] == {
        "bass": True,
        "lead": True,
        "percussion": True,
    }
    assert preset["soundscape"]["defaults"]["controls"]["percussion"]["hatTone"] == 220
    assert preset["pointControls"]["availableSources"] == ["preset", "manual", "motion"]
    assert preset["pointControls"]["optionalControls"] == OPTIONAL_INPUT_CONTROLS


def test_resolve_active_preset_merges_live_classifier_payload():
    soundscapes = EmotionSoundscapes()

    resolved = soundscapes.resolve_active_preset(
        {
            "emotion": "anger",
            "confidence": 0.67,
            "scores": {"anger": 0.67, "fear": 0.18},
            "point": {
                "weight": 0.91,
                "ci": 0.83,
                "time": 0.88,
                "flow": 0.21,
            },
            "candidate_emotion": "fear",
        }
    )

    assert resolved is not None
    assert resolved["confidence"] == 0.67
    assert resolved["scores"] == {"anger": 0.67, "fear": 0.18}
    assert resolved["soundscape"]["id"] == "angry"
    assert resolved["candidate_emotion"] == "fear"
    control_values = {
        control["id"]: control["value"]
        for control in resolved["pointControls"]["controls"]
    }
    assert control_values == {
        "weight": 0.91,
        "ci": 0.83,
        "time": 0.88,
        "flow": 0.21,
    }
