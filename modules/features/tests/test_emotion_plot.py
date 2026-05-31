from modules.features.emotion_plot import (
    build_emotion_prototypes_star_svg,
    write_emotion_prototypes_star_svg,
)


def test_build_emotion_prototypes_star_svg_contains_expected_labels():
    svg = build_emotion_prototypes_star_svg()

    assert "<svg" in svg
    assert "EMOTION_PROTOTYPES" in svg
    assert "Weight" in svg
    assert "Sadness" in svg
    assert "Determination" in svg


def test_write_emotion_prototypes_star_svg_creates_file(tmp_path):
    output = tmp_path / "emotion_prototypes_star_graph.svg"

    written = write_emotion_prototypes_star_svg(output)

    assert written == output
    assert output.exists()
    assert "Happiness" in output.read_text(encoding="utf-8")
