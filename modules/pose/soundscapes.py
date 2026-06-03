from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

EMOTION_ORDER = [
    "sadness",
    "serenity",
    "happiness",
    "anger",
    "fear",
    "determination",
]

SOUNDSCAPE_DEFINITIONS = [
    {
        "id": "happiness",
        "name": "Happiness",
        "emoji": "☀️",
        "description": "Bright major arpeggios with shimmering chorus and warm reverb",
        "bar": "linear-gradient(90deg, #fac775, #ef9f27)",
        "dot": "#ba7517",
        "parts": [
            {
                "id": "lead",
                "label": "Lead",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.01, "max": 0.18, "step": 0.005, "default": 0.03, "unit": "seconds"},
                    {"id": "release", "label": "Release", "min": 0.4, "max": 2.4, "step": 0.05, "default": 1.2, "unit": "seconds"},
                    {"id": "shimmer", "label": "Shimmer", "min": 0.08, "max": 0.6, "step": 0.01, "default": 0.32, "unit": "percent"},
                ],
            },
            {
                "id": "pad",
                "label": "Pad",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.2, "max": 2.8, "step": 0.05, "default": 0.9, "unit": "seconds"},
                    {"id": "release", "label": "Release", "min": 1.4, "max": 5.5, "step": 0.1, "default": 3.5, "unit": "seconds"},
                    {"id": "level", "label": "Level", "min": -28, "max": -8, "step": 1, "default": -17, "unit": "db"},
                ],
            },
        ],
    },
    {
        "id": "serenity",
        "name": "Serenity",
        "emoji": "🌊",
        "description": "Slow-breathing pads with long reverb tails and gentle detuning",
        "bar": "linear-gradient(90deg, #9fe1cb, #1d9e75)",
        "dot": "#0f6e56",
        "parts": [
            {
                "id": "drone",
                "label": "Drone",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.25, "max": 1.8, "step": 0.05, "default": 0.9, "unit": "seconds"},
                    {"id": "release", "label": "Release", "min": 2, "max": 6.5, "step": 0.1, "default": 4.2, "unit": "seconds"},
                    {"id": "depth", "label": "Depth", "min": -24, "max": -10, "step": 1, "default": -16, "unit": "db"},
                ],
            },
            {
                "id": "motion",
                "label": "Motion",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.05, "max": 0.45, "step": 0.01, "default": 0.18, "unit": "seconds"},
                    {"id": "echo", "label": "Echo", "min": 0.05, "max": 0.6, "step": 0.01, "default": 0.28, "unit": "percent"},
                    {"id": "trail", "label": "Trail", "min": 0.05, "max": 0.6, "step": 0.01, "default": 0.25, "unit": "percent"},
                ],
            },
        ],
    },
    {
        "id": "sadness",
        "name": "Sadness",
        "emoji": "🌧️",
        "description": "Minor key descending lines, warm tape delay, and slow vibrato",
        "bar": "linear-gradient(90deg, #b5d4f4, #378add)",
        "dot": "#185fa5",
        "parts": [
            {
                "id": "melody",
                "label": "Melody",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.02, "max": 0.4, "step": 0.01, "default": 0.12, "unit": "seconds"},
                    {"id": "wobble", "label": "Wobble", "min": 0, "max": 0.5, "step": 0.01, "default": 0.15, "unit": "percent"},
                    {"id": "echo", "label": "Echo", "min": 0.05, "max": 0.6, "step": 0.01, "default": 0.34, "unit": "percent"},
                ],
            },
            {
                "id": "pad",
                "label": "Pad",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.3, "max": 2.2, "step": 0.05, "default": 1.2, "unit": "seconds"},
                    {"id": "release", "label": "Release", "min": 1.5, "max": 6, "step": 0.1, "default": 4, "unit": "seconds"},
                    {"id": "warmth", "label": "Warmth", "min": -28, "max": -10, "step": 1, "default": -18, "unit": "db"},
                ],
            },
        ],
    },
    {
        "id": "determination",
        "name": "Determination",
        "emoji": "⚡",
        "description": "Driving ostinato, stacked fifths, and percussive pulse",
        "bar": "linear-gradient(90deg, #c0dd97, #639922)",
        "dot": "#3b6d11",
        "parts": [
            {
                "id": "bass",
                "label": "Bass",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.001, "max": 0.08, "step": 0.001, "default": 0.01, "unit": "seconds"},
                    {"id": "punch", "label": "Punch", "min": 1.5, "max": 5, "step": 0.1, "default": 3, "unit": "octaves"},
                    {"id": "release", "label": "Release", "min": 0.15, "max": 0.9, "step": 0.01, "default": 0.45, "unit": "seconds"},
                ],
            },
            {
                "id": "lead",
                "label": "Lead",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.005, "max": 0.12, "step": 0.005, "default": 0.02, "unit": "seconds"},
                    {"id": "sustain", "label": "Sustain", "min": 0.1, "max": 0.55, "step": 0.01, "default": 0.35, "unit": "percent"},
                    {"id": "release", "label": "Release", "min": 0.2, "max": 1.5, "step": 0.05, "default": 0.7, "unit": "seconds"},
                ],
            },
            {
                "id": "percussion",
                "label": "Perc",
                "controls": [
                    {"id": "kickDecay", "label": "Kick decay", "min": 0.12, "max": 0.6, "step": 0.01, "default": 0.3, "unit": "seconds"},
                    {"id": "snareDecay", "label": "Snare decay", "min": 0.05, "max": 0.28, "step": 0.01, "default": 0.12, "unit": "seconds"},
                    {"id": "hatTone", "label": "Hat tone", "min": 140, "max": 420, "step": 1, "default": 220, "unit": "hz"},
                ],
            },
        ],
    },
    {
        "id": "anger",
        "name": "Anger",
        "emoji": "🔥",
        "description": "Distorted tritones, aggressive attack, and industrial noise",
        "bar": "linear-gradient(90deg, #f7c1c1, #e24b4a)",
        "dot": "#a32d2d",
        "parts": [
            {
                "id": "riff",
                "label": "Riff",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.001, "max": 0.05, "step": 0.001, "default": 0.01, "unit": "seconds"},
                    {"id": "bite", "label": "Bite", "min": 2, "max": 6, "step": 0.1, "default": 4.5, "unit": "octaves"},
                    {"id": "release", "label": "Release", "min": 0.08, "max": 0.5, "step": 0.01, "default": 0.25, "unit": "seconds"},
                ],
            },
            {
                "id": "noise",
                "label": "Noise",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.001, "max": 0.08, "step": 0.001, "default": 0.001, "unit": "seconds"},
                    {"id": "decay", "label": "Decay", "min": 0.05, "max": 0.45, "step": 0.01, "default": 0.18, "unit": "seconds"},
                    {"id": "level", "label": "Level", "min": -32, "max": -10, "step": 1, "default": -22, "unit": "db"},
                ],
            },
        ],
    },
    {
        "id": "fear",
        "name": "Fear",
        "emoji": "🌑",
        "description": "Dissonant clusters, unpredictable tremolo, and deep sub bass",
        "bar": "linear-gradient(90deg, #cecbf6, #534ab7)",
        "dot": "#3c3489",
        "parts": [
            {
                "id": "cluster",
                "label": "Cluster",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.05, "max": 0.8, "step": 0.01, "default": 0.3, "unit": "seconds"},
                    {"id": "release", "label": "Release", "min": 1.4, "max": 5.5, "step": 0.1, "default": 3.4, "unit": "seconds"},
                    {"id": "tremolo", "label": "Tremolo", "min": 0.1, "max": 0.9, "step": 0.01, "default": 0.5, "unit": "percent"},
                ],
            },
            {
                "id": "sub",
                "label": "Sub",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.01, "max": 0.2, "step": 0.005, "default": 0.05, "unit": "seconds"},
                    {"id": "sweep", "label": "Sweep", "min": 0.5, "max": 3, "step": 0.1, "default": 1.5, "unit": "octaves"},
                    {"id": "release", "label": "Release", "min": 0.5, "max": 2.5, "step": 0.05, "default": 1.6, "unit": "seconds"},
                ],
            },
            {
                "id": "stabs",
                "label": "Stabs",
                "controls": [
                    {"id": "attack", "label": "Attack", "min": 0.001, "max": 0.08, "step": 0.001, "default": 0.01, "unit": "seconds"},
                    {"id": "release", "label": "Release", "min": 0.4, "max": 1.8, "step": 0.05, "default": 1.1, "unit": "seconds"},
                    {"id": "chance", "label": "Chance", "min": 0.15, "max": 0.95, "step": 0.01, "default": 0.65, "unit": "percent"},
                ],
            },
        ],
    },
]

DEFAULT_POINT_BY_EMOTION = {
    "sadness": {"weight": 0.18, "ci": 0.78, "time": 0.18, "flow": 0.22},
    "serenity": {"weight": 0.12, "ci": 0.16, "time": 0.08, "flow": 0.84},
    "happiness": {"weight": 0.46, "ci": 0.22, "time": 0.7, "flow": 0.88},
    "anger": {"weight": 0.94, "ci": 0.9, "time": 0.96, "flow": 0.12},
    "fear": {"weight": 0.66, "ci": 0.86, "time": 0.84, "flow": 0.18},
    "determination": {"weight": 0.78, "ci": 0.52, "time": 0.68, "flow": 0.34},
}

POINT_CONTROL_SCHEMA = [
    {
        "id": "weight",
        "label": "Weight",
        "min": 0,
        "max": 1,
        "step": 0.01,
        "default": 0.5,
        "description": "strong(1) <-> light(0)",
        "motionReady": True,
    },
    {
        "id": "ci",
        "label": "CI",
        "min": 0,
        "max": 1,
        "step": 0.01,
        "default": 0.5,
        "description": "contracted(1) <-> expanded(0)",
        "motionReady": True,
    },
    {
        "id": "time",
        "label": "Time",
        "min": 0,
        "max": 1,
        "step": 0.01,
        "default": 0.5,
        "description": "sudden(1) <-> sustained(0)",
        "motionReady": True,
    },
    {
        "id": "flow",
        "label": "Flow",
        "min": 0,
        "max": 1,
        "step": 0.01,
        "default": 0.5,
        "description": "free(1) <-> bound(0)",
        "motionReady": True,
    },
]

OPTIONAL_INPUT_CONTROLS = [
    {
        "id": "space",
        "label": "Space",
        "min": 0,
        "max": 1,
        "step": 0.01,
        "default": 0.5,
        "enabled": False,
        "description": "reserved if you later add a fifth motion-derived axis",
        "motionReady": True,
    },
]

POINT_CONTROL_MAPPINGS = {
    "happiness": (
        ("pad", "level", "weight"),
        ("lead", "shimmer", "inverse_ci"),
    ),
    "serenity": (
        ("drone", "depth", "weight"),
        ("*", "attack", "inverse_ci"),
    ),
    "sadness": (
        ("melody", "wobble", "ci"),
        ("pad", "attack", "weight"),
    ),
    "determination": (
        ("bass", "punch", "weight"),
        ("lead", "sustain", "inverse_ci"),
    ),
    "anger": (
        ("noise", "decay", "weight"),
        ("noise", "level", "weight"),
        ("riff", "bite", "inverse_ci"),
    ),
    "fear": (
        ("cluster", "tremolo", "inverse_ci"),
        ("stabs", "chance", "weight"),
        ("*", "attack", "weight"),
    ),
}


def _clone_value(value):
    if isinstance(value, list):
        return [_clone_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_value(item) for item in value)
    if isinstance(value, Mapping):
        return {
            str(key): _clone_value(nested_value)
            for key, nested_value in value.items()
        }
    return value


def _create_winner_scores(winner: str) -> dict[str, float]:
    return {
        emotion: 1.0 if emotion == winner else 0.0
        for emotion in EMOTION_ORDER
    }


def _clamp_unit(value: object, default: float = 0.5) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, numeric))


def _step_precision(step: float) -> int:
    text = f"{step:.10f}".rstrip("0").rstrip(".")
    if "." not in text:
        return 0
    return len(text.split(".", maxsplit=1)[1])


def _scale_control_value(control: Mapping[str, object], amount: float) -> float:
    default = float(control.get("default", 0.0))
    minimum = float(control.get("min", default))
    maximum = float(control.get("max", default))
    low = min(minimum, maximum)
    high = max(minimum, maximum)
    value = minimum + (maximum - minimum) * _clamp_unit(amount)

    step = control.get("step")
    if isinstance(step, (int, float)) and float(step) > 0.0:
        step = float(step)
        value = minimum + round((value - minimum) / step) * step
        value = round(value, _step_precision(step))

    return max(low, min(high, value))


def _point_axis_value(point: Mapping[str, object], axis: str) -> float:
    if axis == "weight":
        return _clamp_unit(point.get("weight", 0.5))
    if axis == "ci":
        return _clamp_unit(point.get("ci", 0.5))
    if axis == "inverse_ci":
        return 1.0 - _clamp_unit(point.get("ci", 0.5))
    raise ValueError(f"Unsupported point axis: {axis}")


def _apply_point_control_mappings(
    soundscape: Mapping[str, object],
    *,
    emotion: Optional[str],
    point: Optional[Mapping[str, object]],
    controls: dict[str, dict[str, object]],
) -> None:
    if emotion is None or point is None:
        return

    rules = POINT_CONTROL_MAPPINGS.get(str(emotion), ())
    if not rules:
        return

    parts = soundscape.get("parts", ())
    if not isinstance(parts, list):
        return

    for rule_part_id, rule_control_id, axis in rules:
        for part in parts:
            if not isinstance(part, Mapping):
                continue
            part_id = str(part.get("id", ""))
            if not part_id or rule_part_id not in ("*", part_id):
                continue
            part_controls = part.get("controls", ())
            if not isinstance(part_controls, list):
                continue
            for control in part_controls:
                if not isinstance(control, Mapping):
                    continue
                control_id = str(control.get("id", ""))
                if control_id != rule_control_id:
                    continue
                controls.setdefault(part_id, {})[control_id] = _scale_control_value(
                    control,
                    _point_axis_value(point, axis),
                )


def _create_soundscape_defaults(
    soundscape: Mapping[str, object],
    *,
    emotion: Optional[str] = None,
    point: Optional[Mapping[str, object]] = None,
) -> dict[str, object]:
    parts = soundscape.get("parts", ())
    if not isinstance(parts, list):
        return {"enabledParts": {}, "controls": {}}

    enabled_parts = {}
    controls = {}
    for part in parts:
        if not isinstance(part, Mapping):
            continue
        part_id = str(part.get("id", ""))
        if not part_id:
            continue
        enabled_parts[part_id] = True
        part_controls = part.get("controls", ())
        if isinstance(part_controls, list):
            controls[part_id] = {
                str(control.get("id", "")): control.get("default")
                for control in part_controls
                if isinstance(control, Mapping) and control.get("id")
            }
        else:
            controls[part_id] = {}

    _apply_point_control_mappings(
        soundscape,
        emotion=emotion,
        point=point,
        controls=controls,
    )

    return {
        "enabledParts": enabled_parts,
        "controls": controls,
    }


def build_point_control_state(point: Optional[Mapping[str, float]] = None) -> dict[str, object]:
    point = point or {}
    return {
        "source": "preset",
        "availableSources": ["preset", "manual", "motion"],
        "controls": [
            {
                **control,
                "value": point.get(str(control["id"]), control["default"]),
            }
            for control in POINT_CONTROL_SCHEMA
        ],
        "optionalControls": _clone_value(OPTIONAL_INPUT_CONTROLS),
    }


EMOTION_CLASSIFICATION_PRESETS = {
    emotion: {
        "emotion": emotion,
        "confidence": 1.0,
        "scores": _create_winner_scores(emotion),
        "point": _clone_value(DEFAULT_POINT_BY_EMOTION[emotion]),
    }
    for emotion in EMOTION_ORDER
}

EMOTION_SOUNDSCAPE_PRESETS = {}
for soundscape in SOUNDSCAPE_DEFINITIONS:
    emotion = str(soundscape["id"])
    classification_preset = EMOTION_CLASSIFICATION_PRESETS[emotion]
    point = classification_preset["point"]
    EMOTION_SOUNDSCAPE_PRESETS[emotion] = {
        **_clone_value(classification_preset),
        "soundscape": {
            "id": soundscape["id"],
            "name": soundscape["name"],
            "emoji": soundscape["emoji"],
            "description": soundscape["description"],
            "theme": {
                "bar": soundscape["bar"],
                "dot": soundscape["dot"],
            },
            "parts": _clone_value(soundscape["parts"]),
            "defaults": _create_soundscape_defaults(
                soundscape,
                emotion=emotion,
                point=point,
            ),
        },
        "pointControls": build_point_control_state(point),
    }

EMOTION_SOUNDSCAPE_PRESET_LIST = [
    EMOTION_SOUNDSCAPE_PRESETS[emotion]
    for emotion in EMOTION_ORDER
]


def load_soundscape_presets() -> dict[str, dict[str, object]]:
    return _clone_value(EMOTION_SOUNDSCAPE_PRESETS)


def get_emotion_classification_preset(emotion: str) -> Optional[dict[str, object]]:
    preset = EMOTION_CLASSIFICATION_PRESETS.get(str(emotion))
    return _clone_value(preset) if preset is not None else None


def get_emotion_soundscape_preset(emotion: str) -> Optional[dict[str, object]]:
    preset = EMOTION_SOUNDSCAPE_PRESETS.get(str(emotion))
    return _clone_value(preset) if preset is not None else None


def getEmotionClassificationPreset(emotion: str) -> Optional[dict[str, object]]:
    return get_emotion_classification_preset(emotion)


def getEmotionSoundscapePreset(emotion: str) -> Optional[dict[str, object]]:
    return get_emotion_soundscape_preset(emotion)


class EmotionSoundscapes:
    def __init__(self):
        self._presets = EMOTION_SOUNDSCAPE_PRESETS

    def available_presets(self) -> dict[str, dict[str, object]]:
        return load_soundscape_presets()

    def active_emotion(self, emotion_result: Optional[Mapping[str, object]]) -> Optional[str]:
        if emotion_result is None:
            return None
        raw_emotion = emotion_result.get("emotion")
        if raw_emotion is None:
            return None
        emotion = str(raw_emotion).strip().lower()
        return emotion if emotion in self._presets else None

    def active_preset(
        self,
        emotion_result: Optional[Mapping[str, object]],
    ) -> Optional[dict[str, object]]:
        emotion = self.active_emotion(emotion_result)
        if emotion is None:
            return None
        return get_emotion_soundscape_preset(emotion)

    def resolve_active_preset(
        self,
        emotion_result: Optional[Mapping[str, object]],
    ) -> Optional[dict[str, object]]:
        emotion = self.active_emotion(emotion_result)
        if emotion is None:
            return None

        resolved = get_emotion_soundscape_preset(emotion)
        if resolved is None:
            return None

        if emotion_result is not None:
            for key, value in emotion_result.items():
                if str(key) == "soundscape":
                    continue
                resolved[str(key)] = _clone_value(value)

        point = resolved.get("point")
        if not isinstance(point, Mapping):
            point = {}
            resolved["point"] = {}
        soundscape = resolved.get("soundscape")
        if isinstance(soundscape, Mapping):
            soundscape["defaults"] = _create_soundscape_defaults(
                soundscape,
                emotion=emotion,
                point=point,
            )
        resolved["pointControls"] = build_point_control_state(point)
        return resolved

    def describe_active_preset(
        self,
        emotion_result: Optional[Mapping[str, object]],
    ) -> Optional[dict[str, object]]:
        return self.resolve_active_preset(emotion_result)
