from __future__ import annotations

from typing import Iterable, Sequence


ColorPoint = tuple[float, tuple[float, float, float]]
RGBAColor = tuple[float, float, float, float]


ROI_BIPOLAR_POINTS: tuple[ColorPoint, ...] = (
    (0.00, (0.16, 0.34, 0.84)),
    (0.25, (0.27, 0.62, 0.96)),
    (0.50, (0.88, 0.90, 0.94)),
    (0.75, (0.98, 0.66, 0.30)),
    (1.00, (0.90, 0.16, 0.16)),
)

CONSTELLATION_BIPOLAR_POINTS: tuple[ColorPoint, ...] = (
    (0.00, (0.10, 0.30, 0.92)),
    (0.22, (0.18, 0.72, 0.96)),
    (0.50, (0.92, 0.93, 0.96)),
    (0.78, (0.99, 0.76, 0.27)),
    (1.00, (0.92, 0.22, 0.18)),
)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def interpolate_color_points(color_points: Sequence[ColorPoint], t_value: float) -> tuple[float, float, float]:
    t_value = clamp01(t_value)
    for (left_t, left_color), (right_t, right_color) in zip(color_points[:-1], color_points[1:]):
        if t_value <= right_t:
            span = max(right_t - left_t, 1e-6)
            alpha = (t_value - left_t) / span
            return tuple(float(left_color[i] + alpha * (right_color[i] - left_color[i])) for i in range(3))
    return tuple(float(v) for v in color_points[-1][1])


def scale_rgb(rgb: Iterable[float], factor: float) -> tuple[float, float, float]:
    return tuple(clamp01(float(channel) * float(factor)) for channel in rgb)


def signed_unit(score_signed: float, max_abs: float) -> float:
    max_abs = max(float(max_abs), 1e-8)
    return clamp01(0.5 + 0.5 * float(score_signed) / max_abs)


def _sample_bipolar_rgba(normalized_signed: float, brightness: float, color_points: Sequence[ColorPoint], *, alpha_floor: float, alpha_scale: float, intensity_floor: float) -> RGBAColor:
    normalized_signed = clamp01(normalized_signed)
    magnitude = abs(2.0 * normalized_signed - 1.0)
    base_color = interpolate_color_points(color_points, normalized_signed)
    intensity = intensity_floor + (1.0 - intensity_floor) * magnitude
    brightness_gain = max(0.25, float(brightness))
    rgb = scale_rgb(base_color, min(1.35, 0.78 + 0.22 * brightness_gain) * intensity)
    alpha = min(0.98, alpha_floor + alpha_scale * magnitude * min(2.5, 0.60 + 0.35 * brightness_gain))
    return float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)


def sample_roi_rgba(normalized_signed: float, brightness: float) -> RGBAColor:
    return _sample_bipolar_rgba(normalized_signed, brightness, ROI_BIPOLAR_POINTS, alpha_floor=0.08, alpha_scale=0.46, intensity_floor=0.35)


def sample_constellation_rgba(normalized_signed: float, brightness: float) -> RGBAColor:
    return _sample_bipolar_rgba(normalized_signed, brightness, CONSTELLATION_BIPOLAR_POINTS, alpha_floor=0.30, alpha_scale=0.56, intensity_floor=0.48)


def sample_roi_rgba_signed(score_signed: float, max_abs: float, brightness: float) -> RGBAColor:
    return sample_roi_rgba(signed_unit(score_signed, max_abs), brightness)


def sample_constellation_rgba_signed(score_signed: float, max_abs: float, brightness: float) -> RGBAColor:
    return sample_constellation_rgba(signed_unit(score_signed, max_abs), brightness)


def emphasize_signed_midrange(score_signed: float, max_abs: float, gamma: float = 0.65) -> float:
    max_abs = max(float(max_abs), 1e-8)
    signed_value = max(-1.0, min(1.0, float(score_signed) / max_abs))
    magnitude = abs(signed_value)
    adjusted = magnitude ** max(1e-3, float(gamma))
    return float((1.0 if signed_value >= 0.0 else -1.0) * adjusted)


def sample_constellation_risk_rgba_signed(score_signed: float, max_abs: float, brightness: float, gamma: float = 0.65) -> RGBAColor:
    emphasized_signed = emphasize_signed_midrange(score_signed, max_abs, gamma=gamma)
    return sample_constellation_rgba_signed(emphasized_signed, 1.0, brightness)
