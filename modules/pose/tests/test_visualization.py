import numpy as np

from modules.pose.visualization import EmotionVisualizer, load_visualization_presets


def test_load_visualization_presets_uses_first_tab_preset_per_emotion():
    presets = load_visualization_presets()

    assert set(presets) == {"anger", "determination", "fear", "happiness", "sadness", "serenity"}
    assert "joy" not in presets
    assert presets["happiness"].name == "fBm / Fractal + Conic 14:42"
    assert presets["fear"].gradient_type == "mesh"


def test_describe_active_preset_maps_happiness_from_emotion_result():
    visualizer = EmotionVisualizer()

    description = visualizer.describe_active_preset(
        {
            "emotion": "happiness",
            "confidence": 0.42,
            "scores": {"happiness": 0.42, "anger": 0.19},
        }
    )

    assert description is not None
    assert description["emotion"] == "happiness"
    assert description["preset_name"] == "fBm / Fractal + Conic 14:42"
    assert description["confidence"] == 0.42


def test_render_returns_bgr_preview_for_active_emotion():
    visualizer = EmotionVisualizer(render_size=128)

    preview = visualizer.render(
        {
            "emotion": "anger",
            "confidence": 0.81,
            "scores": {"anger": 0.81, "fear": 0.09},
        },
        timestamp_ms=850,
        width=144,
        height=112,
    )

    assert preview.shape == (112, 144, 3)
    assert preview.dtype == np.uint8
    assert preview.mean() > 0.0
