"""Utilities for styled multi-line text shared by Qt and VTK views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class StyledTextLine:
    """Represent one line of text together with a display color."""

    text: str
    color_hex: str = '#ffffff'


@dataclass(frozen=True)
class StyledTextBlock:
    """Represent a multi-line text block with per-line colors."""

    lines: tuple[StyledTextLine, ...]

    def plain_text(self) -> str:
        """Return a newline-delimited representation suitable for plain-text renderers."""
        return '\n'.join(line.text for line in self.lines if line.text)


DEFAULT_TIP_COLOR = '#ec4e4e'


def coerce_styled_text_lines(value: str | StyledTextBlock | Sequence[StyledTextLine] | None, *, default_color: str = DEFAULT_TIP_COLOR) -> tuple[StyledTextLine, ...]:
    """Normalize several caller-facing text formats into styled lines."""
    if value is None:
        return ()
    if isinstance(value, StyledTextBlock):
        return tuple(value.lines)
    if isinstance(value, str):
        return tuple(
            StyledTextLine(text=line, color_hex=default_color)
            for line in value.splitlines()
            if line.strip()
        )
    normalized: list[StyledTextLine] = []
    for item in value:
        if isinstance(item, StyledTextLine):
            normalized.append(item)
        elif item is not None:
            normalized.append(StyledTextLine(text=str(item), color_hex=default_color))
    return tuple(normalized)


def hex_to_rgb255(color_hex: str) -> tuple[int, int, int]:
    """Convert a hex color string into an integer RGB tuple."""
    value = str(color_hex or '#ffffff').strip().lstrip('#')
    if len(value) == 3:
        value = ''.join(ch * 2 for ch in value)
    if len(value) != 6:
        return 255, 255, 255
    try:
        return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))
    except Exception:
        return 255, 255, 255


def hex_to_rgb_float(color_hex: str) -> tuple[float, float, float]:
    """Convert a hex color string into VTK-friendly normalized RGB values."""
    red, green, blue = hex_to_rgb255(color_hex)
    return red / 255.0, green / 255.0, blue / 255.0
