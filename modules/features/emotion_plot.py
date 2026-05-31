"""
Render EMOTION_PROTOTYPES as a star graph (radar chart) in SVG format.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence
from xml.sax.saxutils import escape

import numpy as np

from .emotion_mapping import EMOTION_PROTOTYPES

AXIS_LABELS: Sequence[str] = ("Weight", "CI", "Time", "Flow")
DEFAULT_COLORS: Sequence[str] = (
    "#D1495B",
    "#2A9D8F",
    "#F4A261",
    "#264653",
    "#E76F51",
    "#6C5CE7",
)


def _polar_to_cartesian(
    center_x: float,
    center_y: float,
    radius: float,
    angle_radians: float,
) -> tuple[float, float]:
    return (
        center_x + radius * math.cos(angle_radians),
        center_y + radius * math.sin(angle_radians),
    )


def _polygon_points(points: Iterable[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _emotion_label(emotion: str) -> str:
    return emotion.replace("_", " ").title()


def build_emotion_prototypes_star_svg(
    prototypes: Mapping[str, np.ndarray] = EMOTION_PROTOTYPES,
    size: int = 920,
) -> str:
    """Return an SVG radar chart for the supplied 4-D emotion prototypes."""
    if not prototypes:
        raise ValueError("prototypes must not be empty")

    axis_count = len(AXIS_LABELS)
    if axis_count != 4:
        raise ValueError("this chart expects exactly four axes")

    chart_width = size
    chart_height = int(size * 0.78)
    center_x = size * 0.37
    center_y = chart_height * 0.52
    radius = min(size, chart_height) * 0.28

    angles = [
        (-math.pi / 2.0) + (2.0 * math.pi * index / axis_count)
        for index in range(axis_count)
    ]

    grid_levels = 5
    grid_polygons = []
    for level in range(1, grid_levels + 1):
        level_radius = radius * (level / grid_levels)
        polygon = [
            _polar_to_cartesian(center_x, center_y, level_radius, angle)
            for angle in angles
        ]
        grid_polygons.append(
            f'<polygon points="{_polygon_points(polygon)}" class="grid" />'
        )

    axis_lines = []
    axis_labels = []
    for label, angle in zip(AXIS_LABELS, angles):
        x2, y2 = _polar_to_cartesian(center_x, center_y, radius, angle)
        label_x, label_y = _polar_to_cartesian(center_x, center_y, radius + 34.0, angle)
        anchor = "middle"
        if abs(math.cos(angle)) > 0.35:
            anchor = "start" if math.cos(angle) > 0 else "end"
        axis_lines.append(
            f'<line x1="{center_x:.2f}" y1="{center_y:.2f}" '
            f'x2="{x2:.2f}" y2="{y2:.2f}" class="axis" />'
        )
        axis_labels.append(
            f'<text x="{label_x:.2f}" y="{label_y:.2f}" text-anchor="{anchor}" '
            f'class="axis-label">{escape(label)}</text>'
        )

    tick_labels = []
    for level in range(1, grid_levels + 1):
        tick_value = level / grid_levels
        label_x, label_y = _polar_to_cartesian(
            center_x,
            center_y,
            radius * tick_value,
            -math.pi / 2.0,
        )
        tick_labels.append(
            f'<text x="{label_x + 10:.2f}" y="{label_y - 4:.2f}" class="tick-label">'
            f"{tick_value:.1f}</text>"
        )

    series_polygons = []
    legend_items = []
    legend_x = size * 0.68
    legend_y = chart_height * 0.18
    legend_row = 40
    marker_radius = 4.5

    for index, (emotion, values) in enumerate(prototypes.items()):
        if len(values) != axis_count:
            raise ValueError(
                f"prototype '{emotion}' has {len(values)} values, expected {axis_count}"
            )
        color = DEFAULT_COLORS[index % len(DEFAULT_COLORS)]
        polygon_points = []
        markers = []
        for value, angle in zip(values, angles):
            x, y = _polar_to_cartesian(center_x, center_y, radius * float(value), angle)
            polygon_points.append((x, y))
            markers.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{marker_radius:.2f}" '
                f'fill="{color}" />'
            )

        label = _emotion_label(emotion)
        series_polygons.append(
            f'<polygon points="{_polygon_points(polygon_points)}" fill="{color}" '
            f'fill-opacity="0.16" stroke="{color}" stroke-width="3" />'
        )
        series_polygons.extend(markers)
        legend_items.append(
            f'<g transform="translate({legend_x:.2f}, {(legend_y + index * legend_row):.2f})">'
            f'<rect x="0" y="-12" width="22" height="22" rx="4" fill="{color}" />'
            f'<text x="32" y="4" class="legend-label">{escape(label)}</text>'
            f"</g>"
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{chart_width}" height="{chart_height}" viewBox="0 0 {chart_width} {chart_height}" role="img" aria-labelledby="title desc">
  <title id="title">Emotion Prototypes Star Graph</title>
  <desc id="desc">Radar chart showing the normalized weight, CI, time, and flow coordinates for each emotion prototype.</desc>
  <style>
    .bg {{ fill: #fcfaf5; }}
    .panel {{ fill: #fffdf8; stroke: #e7dfd1; stroke-width: 1.5; }}
    .grid {{ fill: none; stroke: #d9d3c7; stroke-width: 1.2; }}
    .axis {{ stroke: #8a8170; stroke-width: 1.4; }}
    .axis-label {{ fill: #3d352d; font: 600 20px "Avenir Next", "Segoe UI", sans-serif; letter-spacing: 0.04em; }}
    .tick-label {{ fill: #786f61; font: 14px "Avenir Next", "Segoe UI", sans-serif; }}
    .title {{ fill: #201a14; font: 700 30px "Avenir Next", "Segoe UI", sans-serif; }}
    .subtitle {{ fill: #5d5448; font: 16px "Avenir Next", "Segoe UI", sans-serif; }}
    .legend-title {{ fill: #201a14; font: 700 22px "Avenir Next", "Segoe UI", sans-serif; }}
    .legend-label {{ fill: #342d26; font: 17px "Avenir Next", "Segoe UI", sans-serif; }}
    .note {{ fill: #6b6257; font: 14px "Avenir Next", "Segoe UI", sans-serif; }}
  </style>
  <rect class="bg" x="0" y="0" width="{chart_width}" height="{chart_height}" />
  <rect class="panel" x="18" y="18" width="{chart_width - 36}" height="{chart_height - 36}" rx="20" />
  <text x="40" y="56" class="title">EMOTION_PROTOTYPES</text>
  <text x="40" y="84" class="subtitle">Normalized positions in weight, CI, time, and flow space</text>
  {''.join(grid_polygons)}
  {''.join(axis_lines)}
  {''.join(axis_labels)}
  {''.join(tick_labels)}
  {''.join(series_polygons)}
  <text x="{legend_x:.2f}" y="{legend_y - 34:.2f}" class="legend-title">Emotions</text>
  {''.join(legend_items)}
  <text x="40" y="{chart_height - 34}" class="note">Scale: 0.0 at center, 1.0 at the outer ring.</text>
</svg>
"""


def write_emotion_prototypes_star_svg(
    output_path: str | Path,
    prototypes: Mapping[str, np.ndarray] = EMOTION_PROTOTYPES,
) -> Path:
    """Write the star graph SVG to disk and return the output path."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        build_emotion_prototypes_star_svg(prototypes=prototypes),
        encoding="utf-8",
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render EMOTION_PROTOTYPES as an SVG star graph."
    )
    parser.add_argument(
        "--output",
        default="data/processed/emotion_prototypes_star_graph.svg",
        help="Output SVG path.",
    )
    args = parser.parse_args()
    destination = write_emotion_prototypes_star_svg(args.output)
    print(destination)


if __name__ == "__main__":
    main()
