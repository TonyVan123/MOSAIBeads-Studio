"""Remove isolated bead colors while preserving salient details and edges."""

from collections import Counter

import numpy as np
from numpy.typing import NDArray

from ..palettes import BeadPalette, ciede2000

_ORTHOGONAL = ((-1, 0), (0, -1), (0, 1), (1, 0))
_DIAGONAL = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def cleanup_orphan_beads(
    indices: NDArray[np.intp],
    mask: NDArray[np.bool_],
    saliency: NDArray,
    edge_map: NDArray,
    palette: BeadPalette,
    *,
    strength: float = 0.5,
    protect_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.intp]:
    """Apply one pass of component cleanup using votes from the original grid."""
    if not 0 <= strength <= 1:
        raise ValueError("Cleanup strength must be between 0 and 1")
    cleaned = indices.astype(np.intp, copy=True)
    if strength == 0:
        return cleaned
    if mask.ndim != 2 or any(grid.shape != mask.shape for grid in (indices, saliency, edge_map)):
        raise ValueError("Indices, mask, saliency, and edges must share the same grid dimensions")
    if protect_mask is not None and protect_mask.shape != mask.shape:
        raise ValueError("Protection mask must match the bead grid dimensions")

    height, width = mask.shape
    visited = ~mask
    max_size = 2 if strength >= 0.7 else 1
    saliency_threshold = 0.72 - 0.25 * strength
    edge_threshold = 0.68 - 0.25 * strength
    for row, col in np.ndindex(mask.shape):
        if visited[row, col]:
            continue
        color = indices[row, col]
        component = [(row, col)]
        adjacent = set()
        visited[row, col] = True
        # Appending here grows the component while each discovered cell is visited once.
        for y, x in component:
            for dy, dx in _ORTHOGONAL:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx]:
                    if indices[ny, nx] != color:
                        adjacent.add((ny, nx))
                    elif not visited[ny, nx]:
                        component.append((ny, nx))
                        visited[ny, nx] = True

        if len(component) > max_size:
            continue
        cells = tuple(zip(*component))
        if protect_mask is not None and protect_mask[cells].any():
            continue
        saliency_values = saliency[cells]
        if saliency_values.max() >= saliency_threshold or edge_map[cells].max() >= edge_threshold:
            continue
        if not adjacent:
            for y, x in component:
                for dy, dx in _DIAGONAL:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and indices[ny, nx] != color:
                        adjacent.add((ny, nx))
        if not adjacent:
            continue

        votes = Counter(indices[cell] for cell in adjacent)
        colors = np.array(sorted(votes), dtype=np.intp)
        frequencies = np.array([votes[candidate] for candidate in colors])
        distances = ciede2000(palette.lab_array[color], palette.lab_array[colors])
        if saliency_values.mean() >= 0.35 and distances.min() >= 28.0:
            continue
        most_frequent = frequencies == frequencies.max()
        closest = np.argmin(np.where(most_frequent, distances, np.inf))
        cleaned[cells] = colors[closest]
    return cleaned
