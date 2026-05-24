from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional

import cv2
import numpy as np

EMOTION_ALIASES = {
    "joy": "happiness",
}


@dataclass(frozen=True)
class VisualizationPreset:
    emotion: str
    name: str
    noise_type: str
    noise_params: Mapping[str, object]
    gradient_type: str
    gradient_movement: str
    gradient_params: Mapping[str, object]
    colors: tuple[str, ...]
    blend_mode: str
    color_params: Mapping[str, object]
    glitch_type: str
    glitch_params: Mapping[str, object]

    @classmethod
    def from_dict(cls, emotion: str, payload: Mapping[str, object]) -> "VisualizationPreset":
        noise = payload.get("noise", {})
        gradient = payload.get("gradient", {})
        color = payload.get("color", {})
        glitch = payload.get("glitch", {})
        edited_stops = tuple(color.get("editedStops", ()) or ())
        custom_stops = tuple(color.get("customStops", ()) or ())
        colors = edited_stops or custom_stops
        return cls(
            emotion=emotion,
            name=str(payload.get("name", emotion.title())),
            noise_type=str(noise.get("type", "fbm")),
            noise_params=dict(noise.get("params", {})),
            gradient_type=str(gradient.get("type", "noiseMapped")),
            gradient_movement=str(gradient.get("movement", "static")),
            gradient_params=dict(gradient.get("params", {})),
            colors=tuple(str(stop) for stop in colors),
            blend_mode=str(color.get("blendMode", "multiply")),
            color_params=dict(color.get("params", {})),
            glitch_type=str(glitch.get("type", "stepped")),
            glitch_params=dict(glitch.get("params", {})),
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "emotion": self.emotion,
            "name": self.name,
            "noise": {
                "type": self.noise_type,
                "params": dict(self.noise_params),
            },
            "gradient": {
                "type": self.gradient_type,
                "movement": self.gradient_movement,
                "params": dict(self.gradient_params),
            },
            "color": {
                "stops": list(self.colors),
                "blendMode": self.blend_mode,
                "params": dict(self.color_params),
            },
            "glitch": {
                "type": self.glitch_type,
                "params": dict(self.glitch_params),
            },
        }


@lru_cache(maxsize=1)
def load_visualization_presets() -> dict[str, VisualizationPreset]:
    presets_path = Path(__file__).with_name("visualization_presets.json")
    with presets_path.open(encoding="utf-8") as handle:
        raw_presets = json.load(handle)
    return {
        emotion: VisualizationPreset.from_dict(emotion, payload)
        for emotion, payload in raw_presets.items()
    }


def _as_float(mapping: Mapping[str, object], key: str, default: float) -> float:
    value = mapping.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fract(values: np.ndarray) -> np.ndarray:
    return values - np.floor(values)


def _smoothstep(values: np.ndarray) -> np.ndarray:
    return values * values * (3.0 - 2.0 * values)


def _hash_noise(x: np.ndarray, y: np.ndarray, seed: float) -> np.ndarray:
    return _fract(np.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453123)


def _value_noise(x: np.ndarray, y: np.ndarray, seed: float) -> np.ndarray:
    x0 = np.floor(x)
    y0 = np.floor(y)
    xf = x - x0
    yf = y - y0
    u = _smoothstep(xf)
    v = _smoothstep(yf)
    n00 = _hash_noise(x0, y0, seed)
    n10 = _hash_noise(x0 + 1.0, y0, seed)
    n01 = _hash_noise(x0, y0 + 1.0, seed)
    n11 = _hash_noise(x0 + 1.0, y0 + 1.0, seed)
    nx0 = n00 * (1.0 - u) + n10 * u
    nx1 = n01 * (1.0 - u) + n11 * u
    return nx0 * (1.0 - v) + nx1 * v


def _fbm(
    x: np.ndarray,
    y: np.ndarray,
    *,
    seed: float,
    octaves: int,
    lacunarity: float,
    gain: float,
) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float32)
    amplitude = 1.0
    frequency = 1.0
    amplitude_sum = 0.0
    for octave in range(max(1, octaves)):
        total += amplitude * _value_noise(x * frequency, y * frequency, seed + octave * 11.0)
        amplitude_sum += amplitude
        frequency *= max(lacunarity, 1.01)
        amplitude *= np.clip(gain, 0.1, 0.95)
    if amplitude_sum <= 0.0:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip(total / amplitude_sum, 0.0, 1.0)


def _worley(x: np.ndarray, y: np.ndarray, *, seed: float, jitter: float) -> np.ndarray:
    cell_x = np.floor(x)
    cell_y = np.floor(y)
    min_dist = np.full_like(x, np.inf, dtype=np.float32)
    for offset_x in (-1.0, 0.0, 1.0):
        for offset_y in (-1.0, 0.0, 1.0):
            grid_x = cell_x + offset_x
            grid_y = cell_y + offset_y
            point_x = grid_x + (_hash_noise(grid_x, grid_y, seed) - 0.5) * jitter + 0.5
            point_y = grid_y + (_hash_noise(grid_x, grid_y, seed + 29.0) - 0.5) * jitter + 0.5
            distance = np.sqrt((x - point_x) ** 2 + (y - point_y) ** 2)
            min_dist = np.minimum(min_dist, distance)
    return np.clip(1.0 - min_dist / np.sqrt(2.0), 0.0, 1.0)


def _blob(x: np.ndarray, y: np.ndarray, *, seed: float, phase: float) -> np.ndarray:
    center_x = 0.5 + 0.08 * np.sin(phase * 0.27 + seed * 0.1)
    center_y = 0.5 + 0.08 * np.cos(phase * 0.31 + seed * 0.1)
    dx = x - center_x
    dy = y - center_y
    angle = np.arctan2(dy, dx)
    radius = np.sqrt(dx * dx + dy * dy)
    wobble = 1.0 + 0.22 * np.sin(angle * 3.0 + phase * 0.65 + seed)
    blob = np.exp(-((radius * wobble) ** 2) * 8.0)
    return np.clip(blob + (_value_noise(x * 3.5, y * 3.5, seed + 7.0) - 0.5) * 0.25, 0.0, 1.0)


def _sadness_field(x: np.ndarray, y: np.ndarray, *, seed: float, phase: float) -> np.ndarray:
    sway = (_value_noise(x * 1.8, y * 1.2, seed + 4.0) - 0.5) * 2.0
    bands = 0.5 + 0.5 * np.sin((y * 12.0) + sway * 1.7 - phase * 0.45)
    droop = np.clip(1.1 - y * 1.05, 0.15, 1.0)
    mist = _fbm(x * 1.2 + 9.0, y * 1.4 + phase * 0.08, seed=seed + 11.0, octaves=3, lacunarity=2.0, gain=0.55)
    return np.clip(bands * droop * 0.7 + mist * 0.3, 0.0, 1.0)


def _hex_to_rgb01(hex_color: str) -> np.ndarray:
    color = hex_color.strip().lstrip("#")
    if len(color) != 6:
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)
    return np.array(
        [int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)],
        dtype=np.float32,
    ) / 255.0


def _apply_palette(field: np.ndarray, colors: tuple[str, ...]) -> np.ndarray:
    if not colors:
        grayscale = np.clip(field, 0.0, 1.0)
        return np.repeat(grayscale[..., None], 3, axis=2)
    palette = np.stack([_hex_to_rgb01(color) for color in colors], axis=0)
    stops = np.linspace(0.0, 1.0, len(palette), dtype=np.float32)
    flat_field = np.clip(field.astype(np.float32, copy=False), 0.0, 1.0).ravel()
    flat_rgb = np.empty((flat_field.size, 3), dtype=np.float32)
    for channel in range(3):
        flat_rgb[:, channel] = np.interp(flat_field, stops, palette[:, channel])
    return flat_rgb.reshape(field.shape + (3,))


def _apply_saturation_and_brightness(
    image: np.ndarray,
    *,
    saturation: float,
    brightness: float,
    contrast: float,
) -> np.ndarray:
    gray = np.mean(image, axis=2, keepdims=True)
    adjusted = gray + (image - gray) * max(saturation, 0.0)
    adjusted = (adjusted - 0.5) * max(contrast, 0.05) + 0.5
    adjusted *= max(brightness, 0.0)
    return np.clip(adjusted, 0.0, 1.0)


def _blend_layers(
    gradient_rgb: np.ndarray,
    noise_rgb: np.ndarray,
    noise_field: np.ndarray,
    *,
    blend_mode: str,
    blend_strength: float,
) -> np.ndarray:
    blend = np.clip(blend_strength, 0.0, 1.0)
    if blend <= 0.0:
        return gradient_rgb
    mask = np.clip(noise_field[..., None], 0.0, 1.0)
    if blend_mode == "screen":
        screened = 1.0 - (1.0 - gradient_rgb) * (1.0 - noise_rgb)
        return gradient_rgb * (1.0 - blend) + screened * blend
    if blend_mode == "overlay":
        overlay = np.where(
            gradient_rgb <= 0.5,
            2.0 * gradient_rgb * noise_rgb,
            1.0 - 2.0 * (1.0 - gradient_rgb) * (1.0 - noise_rgb),
        )
        return gradient_rgb * (1.0 - blend) + overlay * blend
    if blend_mode == "mask":
        masked = gradient_rgb * (1.0 - mask * blend) + noise_rgb * mask * blend
        return np.clip(masked, 0.0, 1.0)
    multiplied = gradient_rgb * np.clip(0.35 + noise_rgb * 0.9, 0.0, 1.2)
    return gradient_rgb * (1.0 - blend) + multiplied * blend


class EmotionVisualizer:
    def __init__(self, render_size: int = 192):
        self._presets = load_visualization_presets()
        self._grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._render_size = max(96, int(render_size))

    def available_presets(self) -> dict[str, dict[str, object]]:
        return {
            emotion: preset.to_payload()
            for emotion, preset in self._presets.items()
        }

    def active_preset(self, emotion_result: Optional[Mapping[str, object]]) -> Optional[VisualizationPreset]:
        if emotion_result is None:
            return None
        raw_emotion = emotion_result.get("emotion")
        if raw_emotion is None:
            return None
        emotion = EMOTION_ALIASES.get(str(raw_emotion), str(raw_emotion))
        return self._presets.get(emotion)

    def describe_active_preset(
        self,
        emotion_result: Optional[Mapping[str, object]],
    ) -> Optional[dict[str, object]]:
        preset = self.active_preset(emotion_result)
        if preset is None:
            return None
        confidence = 0.0
        if emotion_result is not None:
            try:
                confidence = float(emotion_result.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
        return {
            "emotion": preset.emotion,
            "preset_name": preset.name,
            "noise_type": preset.noise_type,
            "gradient_type": preset.gradient_type,
            "glitch_type": preset.glitch_type,
            "confidence": confidence,
        }

    def render(
        self,
        emotion_result: Optional[Mapping[str, object]],
        timestamp_ms: int,
        width: int,
        height: int,
    ) -> np.ndarray:
        preset = self.active_preset(emotion_result)
        confidence = 0.0
        if emotion_result is not None:
            try:
                confidence = float(emotion_result.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
        render_width = max(48, min(int(width), self._render_size))
        render_height = max(48, min(int(height), self._render_size))
        if preset is None:
            image = self._render_placeholder(timestamp_ms, render_width, render_height)
        else:
            image = self._render_preset(preset, timestamp_ms, render_width, render_height, confidence)
        if image.shape[1] != width or image.shape[0] != height:
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
        return image

    def _grid(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        key = (width, height)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        x = np.linspace(0.0, 1.0, width, dtype=np.float32)
        y = np.linspace(0.0, 1.0, height, dtype=np.float32)
        grid = np.meshgrid(x, y)
        self._grid_cache[key] = grid
        return grid

    def _render_placeholder(self, timestamp_ms: int, width: int, height: int) -> np.ndarray:
        xx, yy = self._grid(width, height)
        phase = timestamp_ms / 1000.0
        field = np.clip(
            0.35
            + 0.28 * np.sin((xx * 3.5 + phase * 0.18) * np.pi)
            + 0.22 * np.cos((yy * 2.2 - phase * 0.12) * np.pi),
            0.0,
            1.0,
        )
        image = _apply_palette(field, ("#0e1018", "#1b2534", "#374f6b", "#90b6d4"))
        return np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)[..., ::-1]

    def _render_preset(
        self,
        preset: VisualizationPreset,
        timestamp_ms: int,
        width: int,
        height: int,
        confidence: float,
    ) -> np.ndarray:
        xx, yy = self._grid(width, height)
        phase = timestamp_ms / 1000.0
        noise_field = self._noise_field(preset, xx, yy, phase)
        gradient_field = self._gradient_field(preset, xx, yy, phase, noise_field)
        gradient_rgb = _apply_palette(gradient_field, preset.colors)
        noise_rgb = _apply_palette(np.clip(1.0 - noise_field * 0.75, 0.0, 1.0), tuple(reversed(preset.colors)) or preset.colors)

        base_blend = _as_float(preset.color_params, "blendStrength", 0.4) / 1.5
        opacity = _as_float(preset.noise_params, "opacity", 0.25)
        confidence_gain = 0.55 + np.clip(confidence, 0.0, 1.0) * 0.65
        blended = _blend_layers(
            gradient_rgb,
            noise_rgb,
            noise_field,
            blend_mode=preset.blend_mode,
            blend_strength=base_blend * max(opacity, 0.2) * confidence_gain,
        )

        image = _apply_saturation_and_brightness(
            blended,
            saturation=_as_float(preset.color_params, "saturation", 1.0),
            brightness=_as_float(preset.color_params, "brightness", 1.0),
            contrast=_as_float(preset.noise_params, "contrast", 1.0),
        )
        image = self._apply_texture_controls(image, preset, noise_field, phase)
        image = self._apply_glitch(image, preset, phase)
        return np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)[..., ::-1]

    def _noise_field(
        self,
        preset: VisualizationPreset,
        xx: np.ndarray,
        yy: np.ndarray,
        phase: float,
    ) -> np.ndarray:
        params = preset.noise_params
        seed = _as_float(params, "seed", 0.0)
        scale = max(_as_float(params, "scale", 1.0), 0.05)
        speed = _as_float(params, "speed", 1.0)
        time_influence = _as_float(params, "timeInfluence", 1.0)
        direction_x = _as_float(params, "directionX", 0.0)
        direction_y = _as_float(params, "directionY", 0.0)
        turbulence = _as_float(params, "turbulenceStrength", 0.0)
        flow = _as_float(params, "flowStrength", 0.0)
        warp_strength = _as_float(params, "warpStrength", 0.0)
        warp_scale = max(_as_float(params, "warpScale", 1.0), 0.05)
        octaves = int(round(_as_float(params, "octaves", 4.0)))
        lacunarity = _as_float(params, "lacunarity", 2.0)
        gain = _as_float(params, "gain", 0.5)

        time_phase = phase * speed * max(time_influence, 0.05)
        base_x = (xx + time_phase * direction_x * 0.035) * scale * 4.0
        base_y = (yy + time_phase * direction_y * 0.035) * scale * 4.0
        if warp_strength > 0.0:
            warp = _fbm(
                base_x * warp_scale + 13.0,
                base_y * warp_scale - 7.0,
                seed=seed + 19.0,
                octaves=2,
                lacunarity=2.1,
                gain=0.55,
            )
            base_x = base_x + (warp - 0.5) * warp_strength * 0.9
            base_y = base_y + (warp - 0.5) * warp_strength * 0.9

        if preset.noise_type == "worley":
            field = _worley(base_x * 2.2, base_y * 2.2, seed=seed, jitter=max(_as_float(params, "cellDensity", 0.8), 0.1))
        elif preset.noise_type == "blob":
            field = _blob(base_x * 0.25, base_y * 0.25, seed=seed, phase=time_phase)
        elif preset.noise_type == "sadness":
            field = _sadness_field(base_x * 0.22, base_y * 0.22, seed=seed, phase=time_phase)
        else:
            field = _fbm(
                base_x,
                base_y,
                seed=seed,
                octaves=octaves,
                lacunarity=lacunarity,
                gain=gain,
            )

        if turbulence > 0.0:
            field = np.clip(field + (np.abs(field - 0.5) * 2.0 - 0.5) * turbulence * 0.3, 0.0, 1.0)
        if flow > 0.0:
            field = np.clip(field + np.sin((xx + yy + time_phase * 0.07) * np.pi * 4.0) * flow * 0.05, 0.0, 1.0)
        if _as_float(params, "invert", 0.0) >= 0.5:
            field = 1.0 - field

        threshold = _as_float(params, "threshold", 0.0)
        edge_softness = max(_as_float(params, "edgeSoftness", 0.25), 0.01)
        if threshold > 0.0:
            softened = np.clip((field - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
            field = field * edge_softness + softened * (1.0 - edge_softness)
        return np.clip(field, 0.0, 1.0)

    def _gradient_field(
        self,
        preset: VisualizationPreset,
        xx: np.ndarray,
        yy: np.ndarray,
        phase: float,
        noise_field: np.ndarray,
    ) -> np.ndarray:
        params = preset.gradient_params
        center_x = _as_float(params, "centerX", 0.5)
        center_y = _as_float(params, "centerY", 0.5)
        movement_speed = _as_float(params, "movementSpeed", 1.0)
        movement_phase = phase * movement_speed
        if preset.gradient_movement == "drift":
            center_x += 0.08 * np.sin(movement_phase * 0.35)
            center_y += 0.08 * np.cos(movement_phase * 0.29)
        pulse_scale = 1.0
        if preset.gradient_movement == "pulse":
            pulse_scale = 1.0 + 0.16 * np.sin(movement_phase * 0.7)

        rotation = _as_float(params, "rotation", 0.0)
        scale = max(_as_float(params, "gradientScale", 1.0), 0.05)
        band_count = max(1, int(round(_as_float(params, "bandCount", 5.0))))
        mesh_warp = _as_float(params, "meshWarp", 0.0)
        fragment = _as_float(params, "fragmentAmount", 0.0)
        displacement = _as_float(params, "displacementStrength", 0.0)

        dx = xx - center_x
        dy = yy - center_y
        cos_theta = float(np.cos(rotation))
        sin_theta = float(np.sin(rotation))
        x_rot = dx * cos_theta - dy * sin_theta
        y_rot = dx * sin_theta + dy * cos_theta

        if displacement > 0.0:
            x_rot = x_rot + (noise_field - 0.5) * displacement * 0.14
            y_rot = y_rot + (noise_field - 0.5) * displacement * 0.14
        if mesh_warp > 0.0:
            warp = np.sin((x_rot * 8.0 + phase * 0.4) * (1.0 + mesh_warp))
            y_rot = y_rot + warp * mesh_warp * 0.035

        if preset.gradient_type == "radial":
            radius = np.sqrt(x_rot * x_rot + y_rot * y_rot) * scale / max(pulse_scale, 0.1)
            field = np.clip(1.0 - radius, 0.0, 1.0)
        elif preset.gradient_type == "conic":
            angle = (np.arctan2(y_rot, x_rot) + np.pi) / (2.0 * np.pi)
            field = np.mod(angle * scale + movement_phase * 0.05, 1.0)
        elif preset.gradient_type == "band":
            field = 0.5 + 0.5 * np.sin(y_rot * scale * band_count * np.pi * 2.0 + movement_phase * 0.12)
        elif preset.gradient_type == "mesh":
            field = 0.5 + 0.25 * np.sin((x_rot * scale * 7.0) + movement_phase * 0.45)
            field += 0.25 * np.cos((y_rot * scale * 9.0) - movement_phase * 0.42)
            field = np.clip(field, 0.0, 1.0)
        else:
            radial = np.clip(1.0 - np.sqrt(x_rot * x_rot + y_rot * y_rot) * scale, 0.0, 1.0)
            field = np.clip(radial * 0.45 + noise_field * 0.55, 0.0, 1.0)

        if fragment > 0.0:
            bands = 3.0 + fragment * 9.0
            field = np.floor(field * bands) / bands * fragment + field * (1.0 - fragment)
        return np.clip(field, 0.0, 1.0)

    def _apply_texture_controls(
        self,
        image: np.ndarray,
        preset: VisualizationPreset,
        noise_field: np.ndarray,
        phase: float,
    ) -> np.ndarray:
        params = preset.noise_params
        intensity = _as_float(params, "intensity", 1.0)
        opacity = _as_float(params, "opacity", 0.2)
        grain_density = _as_float(params, "grainDensity", 0.0)
        dither_strength = _as_float(params, "ditherStrength", 0.0)
        flicker_amount = _as_float(params, "flickerAmount", 0.0)
        blur_strength = _as_float(params, "blur", 0.0)

        image = np.clip(image + (noise_field[..., None] - 0.5) * intensity * opacity * 0.28, 0.0, 1.0)
        if grain_density > 0.0:
            grain = _value_noise(noise_field * 27.0 + phase * 0.2, noise_field * 19.0 - phase * 0.17, 101.0)
            image = np.clip(image + (grain[..., None] - 0.5) * grain_density * 0.12, 0.0, 1.0)
        if dither_strength > 0.0:
            dither = (_hash_noise(noise_field * 79.0, noise_field * 63.0, 57.0) - 0.5) * dither_strength * 0.04
            image = np.clip(image + dither[..., None], 0.0, 1.0)
        if flicker_amount > 0.0:
            image = np.clip(image * (1.0 + max(0.0, np.sin(phase * 4.0)) * flicker_amount * 0.08), 0.0, 1.0)
        if blur_strength > 0.0:
            sigma = max(0.25, blur_strength * 1.8)
            image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.clip(image, 0.0, 1.0)

    def _apply_glitch(
        self,
        image: np.ndarray,
        preset: VisualizationPreset,
        phase: float,
    ) -> np.ndarray:
        params = preset.glitch_params
        if _as_float(params, "enabled", 0.0) <= 0.0:
            return image

        amount = _as_float(params, "amount", 0.3)
        stripe_density = max(_as_float(params, "stripeDensity", 0.4), 0.1)
        slice_jitter = _as_float(params, "sliceJitter", 0.2)
        channel_split = _as_float(params, "channelSplit", 0.2)
        flash = _as_float(params, "flash", 0.1)
        speed = _as_float(params, "speed", 0.7)

        output = image.copy()
        height, width = output.shape[:2]
        row_values = np.linspace(0.0, 1.0, height, dtype=np.float32)
        stripe_wave = np.sin(row_values * stripe_density * np.pi * 18.0 + phase * speed * 5.0)
        active_rows = np.where(stripe_wave > 0.55 - amount * 0.3)[0]
        row_offsets = (
            np.sin(row_values * np.pi * 23.0 + phase * speed * 9.0)
            * slice_jitter
            * amount
            * width
            * 0.08
        )

        for channel, channel_bias in enumerate((-1.0, 0.0, 1.0)):
            plane = output[:, :, channel]
            for row in active_rows:
                shift = int(round(row_offsets[row] + channel_bias * channel_split * amount * width * 0.04))
                plane[row] = np.roll(plane[row], shift)
            output[:, :, channel] = plane

        if flash > 0.0:
            output = np.clip(output * (1.0 + max(0.0, np.sin(phase * speed * 7.0)) * flash * 0.18), 0.0, 1.0)
        return output
