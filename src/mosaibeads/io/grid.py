"""Rebuild a pattern from its editable grid of bead codes."""

from collections.abc import Sequence

import numpy as np

from ..core.pipeline import BeadPattern, ConvertConfig, _build_pattern
from ..palettes import BeadColor, BeadPalette, load_palette


MAX_PATTERN_SIDE = 512


def pattern_from_codes(
    grid: Sequence[Sequence[str | None]], palette: str | BeadPalette
) -> BeadPattern:
    """Use the current codes for both appearance and counts."""
    height = len(grid)
    width = len(grid[0]) if height else 0
    if not 1 <= height <= MAX_PATTERN_SIDE or not 1 <= width <= MAX_PATTERN_SIDE:
        raise ValueError(f"图纸每边须为 1–{MAX_PATTERN_SIDE} 格。")
    if any(len(row) != width for row in grid):
        raise ValueError("图纸每一行的列数必须相同。")
    if isinstance(palette, str):
        palette = load_palette(palette)
    indices = np.full((height, width), -1, dtype=np.intp)
    for row, cells in enumerate(grid, start=1):
        for col, code in enumerate(cells, start=1):
            if code is None:
                continue
            if code not in palette.code_to_idx:
                raise ValueError(f"第 {row} 行、第 {col} 列的色号 {code!r} 不在 {palette.brand} 色板中。")
            indices[row - 1, col - 1] = palette.code_to_idx[code]
    config = ConvertConfig(palette_id=palette.id, target_width=width, target_height=height)
    return _build_pattern(indices, indices >= 0, palette, config, {})


def bead_inventory(pattern: BeadPattern) -> list[tuple[BeadColor, int]]:
    """Largest quantities first, with palette order for equal quantities."""
    indices = pattern.palette.code_to_idx
    counts = sorted(pattern.counts.items(), key=lambda item: (-item[1], indices[item[0]]))
    return [(pattern.palette.colors[indices[code]], quantity) for code, quantity in counts]


def contrast_ink(rgb: tuple[int, int, int]) -> str:
    """Choose the higher contrast of black and white for an RGB swatch."""
    channels = [value / 255 for value in rgb]
    red, green, blue = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels]
    return "#000000" if 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.179 else "#FFFFFF"
