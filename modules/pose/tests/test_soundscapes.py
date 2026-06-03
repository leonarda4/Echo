import json
import re
from pathlib import Path

from modules.pose.soundscapes import (
    OPTIONAL_INPUT_CONTROLS,
    EmotionSoundscapes,
    getEmotionClassificationPreset,
    getEmotionSoundscapePreset,
    load_soundscape_presets,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
NOISE_LAB_TABS_PATH = REPO_ROOT.parent / "The noise lab" / "data" / "tabs-content.json"
LIVE_SCREEN_CLIENT_PATH = REPO_ROOT / "modules" / "pose" / "live_screen_client.tsx"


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
    assert presets["happiness"]["soundscape"]["id"] == "happiness"
    assert presets["fear"]["soundscape"]["name"] == "Fear"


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
    assert preset["soundscape"]["id"] == "determination"
    assert preset["soundscape"]["defaults"]["enabledParts"] == {
        "bass": True,
        "lead": True,
        "percussion": True,
    }
    assert preset["soundscape"]["defaults"]["controls"]["bass"]["punch"] == 4.2
    assert preset["soundscape"]["defaults"]["controls"]["lead"]["sustain"] == 0.32
    assert preset["soundscape"]["defaults"]["controls"]["percussion"]["hatTone"] == 220
    assert preset["pointControls"]["availableSources"] == ["preset", "manual", "motion"]
    assert preset["pointControls"]["optionalControls"] == OPTIONAL_INPUT_CONTROLS


def test_serenity_preset_defaults_stay_audible():
    preset = getEmotionSoundscapePreset("serenity")

    assert preset is not None
    controls = preset["soundscape"]["defaults"]["controls"]
    assert controls["drone"]["attack"] == 1.55
    assert controls["drone"]["depth"] == -22.0
    assert controls["motion"]["attack"] == 0.39


def test_noise_lab_tabs_all_map_to_known_soundscape_emotions():
    presets = load_soundscape_presets()
    tabs_payload = json.loads(NOISE_LAB_TABS_PATH.read_text(encoding="utf-8"))

    tab_names = {
        str(tab["name"]).strip().lower()
        for tab in tabs_payload["tabs"]
    }

    assert tab_names == set(presets)
    assert all(tab["presets"] for tab in tabs_payload["tabs"])


def test_live_screen_sound_builders_cover_every_soundscape_emotion():
    source = LIVE_SCREEN_CLIENT_PATH.read_text(encoding="utf-8")
    match = re.search(
        r"const SOUND_BUILDERS: Record<string, \(destination: Tone\.ToneAudioNode\) => SessionHandle> = \{(?P<body>.*?)\n\};",
        source,
        re.DOTALL,
    )

    assert match is not None
    builder_keys = set(
        re.findall(r"^\s*([a-z]+)\s*:", match.group("body"), re.MULTILINE)
    )

    assert builder_keys == set(load_soundscape_presets())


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
    assert resolved["soundscape"]["id"] == "anger"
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


def test_resolve_active_preset_recomputes_mapped_controls_from_live_point():
    soundscapes = EmotionSoundscapes()

    resolved = soundscapes.resolve_active_preset(
        {
            "emotion": "fear",
            "confidence": 0.59,
            "point": {
                "weight": 0.6,
                "ci": 0.25,
                "time": 0.81,
                "flow": 0.19,
            },
        }
    )

    assert resolved is not None
    defaults = resolved["soundscape"]["defaults"]["controls"]
    assert defaults["cluster"]["tremolo"] == 0.7
    assert defaults["stabs"]["chance"] == 0.63
    assert defaults["cluster"]["attack"] == 0.5
    assert defaults["sub"]["attack"] == 0.125
    assert defaults["stabs"]["attack"] == 0.048
