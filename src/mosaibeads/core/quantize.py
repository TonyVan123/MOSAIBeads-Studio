"""Match foreground cells to bead colors with optional dithering."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..palettes import BeadPalette, ciede2000, srgb_to_lab

Dithering = Literal["none", "bayer", "floyd_steinberg"]

_BAYER_4X4 = (np.array([
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
]) + 0.5) / 16 - 0.5
_DIFFUSION = ((0, 1, 7 / 16), (1, -1, 3 / 16), (1, 0, 5 / 16), (1, 1, 1 / 16))


def _prune_palette(
    palette: BeadPalette,
    matched: NDArray[np.intp],
    saliency: NDArray,
    max_colors: int,
) -> BeadPalette:
    used, assignment = np.unique(matched, return_inverse=True)
    if len(used) <= max_colors:
        return palette

    weights = np.bincount(assignment, weights=1.0 + 4.0 * saliency.astype(np.float64))
    distances = ciede2000(palette.lab_array[used], palette.lab_array[used])
    np.fill_diagonal(distances, np.inf)
    kept = np.arange(len(used), dtype=np.intp)
    while len(kept) > max_colors:
        nearest = distances[kept].argmin(axis=1)
        costs = weights[kept] * distances[kept, nearest]
        drop_position = costs.argmin()
        drop = kept[drop_position]
        # Adding the weight transfers all original cells represented by this color.
        weights[nearest[drop_position]] += weights[drop]
        distances[:, drop] = np.inf
        kept = np.delete(kept, drop_position)

    codes = [palette.colors[index].code for index in used[kept]]
    return palette.subset(include_codes=codes)


def select_limited_palette(
    lab_grid: NDArray,
    mask: NDArray[np.bool_],
    saliency: NDArray,
    palette: BeadPalette,
    max_colors: int | None,
) -> BeadPalette:
    """Greedily merge matched colors by total saliency-weighted CIEDE2000 cost."""
    if max_colors is None:
        return palette
    if not isinstance(max_colors, (int, np.integer)) or max_colors < 1:
        raise ValueError("max_colors must be a positive integer or None")
    if mask.ndim != 2 or lab_grid.shape != (*mask.shape, 3) or saliency.shape != mask.shape:
        raise ValueError("Lab grid, mask, and saliency must share the same grid dimensions")
    if not mask.any():
        return palette
    matched, _ = palette.match_lab(lab_grid[mask])
    return _prune_palette(palette, matched, saliency[mask], max_colors)


def _match_grid(
    rgb_grid: NDArray,
    mask: NDArray[np.bool_],
    palette: BeadPalette,
    dithering: Dithering,
    strength: float,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    indices = np.full(mask.shape, -1, dtype=np.intp)
    delta_e = np.zeros(mask.shape, dtype=np.float64)
    if not mask.any():
        return indices, delta_e

    if dithering == "floyd_steinberg" and strength:
        working = rgb_grid.astype(np.float64)
        height, width = mask.shape
        for row, col in np.argwhere(mask):
            rgb = working[row, col].clip(0, 255)
            match, distance = palette.match_rgb(rgb)
            indices[row, col], delta_e[row, col] = match.item(), distance.item()
            error = np.clip((rgb - palette.rgb_array[match.item()]) * strength, -48, 48)
            for dy, dx, weight in _DIFFUSION:
                y, x = row + dy, col + dx
                if y < height and 0 <= x < width and mask[y, x]:
                    working[y, x] += error * weight
    else:
        rgb = rgb_grid[mask]
        if dithering == "bayer" and strength:
            rows, cols = np.nonzero(mask)
            offset = _BAYER_4X4[rows % 4, cols % 4] * (strength * 32.0)
            rgb = np.clip(rgb + offset[:, None], 0, 255)
        indices[mask], delta_e[mask] = palette.match_lab(srgb_to_lab(rgb))
    return indices, delta_e


def quantize_to_palette(
    rgb_grid: NDArray,
    mask: NDArray[np.bool_],
    saliency: NDArray,
    palette: BeadPalette,
    *,
    max_colors: int | None = None,
    dithering: Dithering = "none",
    dither_strength: float = 0.0,
) -> tuple[NDArray[np.intp], NDArray[np.float64], BeadPalette]:
    """Return active palette indices and the Delta E of each foreground match."""
    if dithering not in ("none", "bayer", "floyd_steinberg"):
        raise ValueError(f"Unknown dithering mode: {dithering!r}")
    if not 0 <= dither_strength <= 1:
        raise ValueError("Dither strength must be between 0 and 1")
    if mask.ndim != 2 or rgb_grid.shape != (*mask.shape, 3) or saliency.shape != mask.shape:
        raise ValueError("RGB grid, mask, and saliency must share the same grid dimensions")

    active = palette
    if max_colors is not None:
        active = select_limited_palette(srgb_to_lab(rgb_grid), mask, saliency, palette, max_colors)

    indices, delta_e = _match_grid(rgb_grid, mask, active, dithering, dither_strength)
    if max_colors is not None and len(active.colors) > max_colors and dithering != "none" and dither_strength:
        # Dithering can introduce colors that did not appear in the undithered match.
        limited = _prune_palette(active, indices[mask], saliency[mask], max_colors)
        if limited is not active:
            active = limited
            indices, delta_e = _match_grid(rgb_grid, mask, active, dithering, dither_strength)
    return indices, delta_e, active
