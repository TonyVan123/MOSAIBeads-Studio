"""Baseline and detail-preserving downscaling for bead grids."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

@dataclass
class DownscaleResult:
    rgb: NDArray[np.uint8]
    mask: NDArray[np.bool_]
    saliency: NDArray[np.float32]
    edge_map: NDArray[np.float32]


def compute_target_size(
    src_h: int, src_w: int, target_width: int, target_height: int | None = None
) -> tuple[int, int]:
    """Return (height, width), deriving the height from the source when omitted."""
    if min(src_h, src_w) <= 0:
        raise ValueError("Source dimensions must be positive")
    width = max(4, target_width)
    height = round(src_h * width / src_w) if target_height is None else target_height
    return max(4, height), width


def downscale_box_average(
    rgb: NDArray[np.uint8], target_h: int, target_w: int
) -> NDArray[np.uint8]:
    return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)


def downscale_bilinear(
    rgb: NDArray[np.uint8], target_h: int, target_w: int
) -> NDArray[np.uint8]:
    return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def downscale_nearest(
    rgb: NDArray[np.uint8], target_h: int, target_w: int
) -> NDArray[np.uint8]:
    return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_NEAREST)


def _to_lab(rgb: NDArray) -> NDArray[np.float32]:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _normalized(values: NDArray[np.float32], minimum_peak: float) -> NDArray[np.float32]:
    return values / max(float(values.max()), minimum_peak)


def compute_saliency_map(
    rgb: NDArray[np.uint8], *, center_bias: float = 0.25
) -> NDArray[np.float32]:
    """Blend spectral residual saliency with global Lab color contrast."""
    if not 0 <= center_bias <= 1:
        raise ValueError("Center bias must be between 0 and 1")
    src_h, src_w = rgb.shape[:2]
    scale = min(1.0, 96 / max(src_h, src_w))
    height, width = max(1, round(src_h * scale)), max(1, round(src_w * scale))
    lab = _to_lab(downscale_box_average(rgb, height, width))
    lightness = lab[..., 0]

    spectral = np.zeros((height, width), dtype=np.float32)
    if np.ptp(lightness) > 0:
        spectrum = cv2.dft(lightness / 100, flags=cv2.DFT_COMPLEX_OUTPUT)
        magnitude = cv2.magnitude(*cv2.split(spectrum))
        magnitude = np.maximum(magnitude, magnitude.max() * 1e-6)
        log_magnitude = np.log(magnitude)
        residual = log_magnitude - cv2.blur(log_magnitude, (3, 3), borderType=cv2.BORDER_REFLECT)
        # Replace the amplitude with the spectral residual while retaining phase.
        spectrum *= (np.exp(residual) / magnitude)[..., None]
        response = cv2.idft(spectrum, flags=cv2.DFT_SCALE | cv2.DFT_COMPLEX_OUTPUT)
        energy = np.einsum("ijk,ijk->ij", response, response)
        spectral = cv2.GaussianBlur(energy, (5, 5), 0)

    smoothed_lab = cv2.GaussianBlur(lab, (5, 5), 0)
    delta = smoothed_lab - lab.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    contrast = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
    saliency = 0.6 * _normalized(spectral, 1e-8) + 0.4 * _normalized(contrast, 8.0)
    if center_bias:
        y = (np.arange(height, dtype=np.float32) + 0.5) / height - 0.5
        x = (np.arange(width, dtype=np.float32) + 0.5) / width - 0.5
        prior = np.exp(-(y[:, None] ** 2 + x**2) / (2 * 0.35**2))
        saliency *= 1 - center_bias * (1 - prior)
    saliency = cv2.resize(saliency, (src_w, src_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(saliency, 0, 1)


def compute_edge_line_map(
    rgb: NDArray[np.uint8],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Find luminance edges and thin dark lines using Sobel and black-hat filters."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = cv2.magnitude(dx, dy)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    lines = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    return _normalized(edges, 255.0), _normalized(lines, 64.0)


def pre_abstract_slic(
    rgb: NDArray[np.uint8], target_h: int, target_w: int, *, strength: float = 0.0
) -> NDArray[np.uint8]:
    """Blend the image with the mean RGB color of each SLIC superpixel."""
    if not 0 <= strength <= 1:
        raise ValueError("SLIC strength must be between 0 and 1")
    if strength == 0 or rgb.size == 3:
        return rgb

    from skimage.segmentation import slic

    height, width = rgb.shape[:2]
    source = rgb
    if min(height / target_h, width / target_w) >= 2:
        source = cv2.bilateralFilter(rgb, 5, 25, 2)
    count = min(height * width, max(1, round(1.8 * target_h * target_w)))
    labels = slic(source, n_segments=count, compactness=15, start_label=0).ravel()
    counts = np.bincount(labels)
    pixel_colors = rgb.reshape(-1, 3)
    means = np.stack(
        [np.bincount(labels, weights=channel) for channel in pixel_colors.T], axis=-1
    )
    means /= np.maximum(counts[:, None], 1)
    abstracted = means[labels].reshape(rgb.shape)
    return np.rint((1 - strength) * rgb + strength * abstracted).astype(np.uint8)


def _axis_overlaps(
    source_size: int, target_size: int
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    # Integer endpoints in units of 1/target_size source pixels avoid boundary drift.
    start = np.arange(target_size, dtype=np.intp) * source_size
    end = start + source_size
    first = start // target_size
    stop = (end + target_size - 1) // target_size
    indices = first[:, None] + np.arange((stop - first).max(), dtype=np.intp)
    left = np.maximum(indices * target_size, start[:, None])
    right = np.minimum((indices + 1) * target_size, end[:, None])
    overlap = np.maximum(right - left, 0).astype(np.float32)
    return np.minimum(indices, source_size - 1), overlap


def downscale_content_aware(
    rgb: NDArray[np.uint8],
    mask: NDArray[np.bool_],
    target_h: int,
    target_w: int,
    *,
    lambda_dpid: float = 1.0,
    alpha_sal: float = 0.75,
    alpha_edge: float = 1.0,
    alpha_line: float = 2.0,
    center_bias: float = 0.25,
    slic_strength: float = 0.0,
) -> DownscaleResult:
    """Pool each cell with Weber DPID Lab-distance weights and feature boosts."""
    src_h, src_w = rgb.shape[:2]
    if min(src_h, src_w, target_h, target_w) <= 0:
        raise ValueError("Source and target dimensions must be positive")
    if mask.shape != (src_h, src_w):
        raise ValueError("Foreground mask dimensions must match the RGB image")
    parameters = (lambda_dpid, alpha_sal, alpha_edge, alpha_line)
    if not np.isfinite(parameters).all() or min(parameters) < 0:
        raise ValueError("DPID exponent and feature weights must be finite and nonnegative")

    saliency = compute_saliency_map(rgb, center_bias=center_bias)
    edges, dark_lines = compute_edge_line_map(rgb)
    colors = pre_abstract_slic(rgb, target_h, target_w, strength=slic_strength)

    row_indices, row_overlap = _axis_overlaps(src_h, target_h)
    col_indices, col_overlap = _axis_overlaps(src_w, target_w)
    patch = (row_indices[:, None, :, None], col_indices[None, :, None, :])
    area = row_overlap[:, None, :, None] * col_overlap[None, :, None, :]
    touches_cell = area > 0
    foreground_area = area * mask.astype(np.bool_, copy=False)[patch]
    coverage = foreground_area.sum(axis=(-2, -1))

    pixels = colors[patch]
    pool = "ijxy,ijxyc->ijc"
    guidance = np.einsum(pool, foreground_area, pixels, dtype=np.float32)
    np.divide(guidance, coverage[..., None], out=guidance, where=coverage[..., None] > 0)
    empty = coverage == 0
    if empty.any():
        guidance[empty] = np.einsum(
            "kxy,kxyc->kc", area[empty], pixels[empty], dtype=np.float32
        ) / (src_h * src_w)

    saliency_patches, edge_patches = saliency[patch], edges[patch]
    pooled_saliency = saliency_patches.max(axis=(-2, -1), where=touches_cell, initial=0)
    pooled_edges = edge_patches.max(axis=(-2, -1), where=touches_cell, initial=0)
    output = guidance
    if any(parameters):
        features = 1 + alpha_sal * saliency_patches + alpha_edge * edge_patches
        if alpha_line:
            features += alpha_line * dark_lines[patch]
        weights = foreground_area * features
        if lambda_dpid:
            delta = _to_lab(colors)[patch] - _to_lab(guidance)[:, :, None, None, :]
            distance = np.sqrt(np.einsum("ijxyc,ijxyc->ijxy", delta, delta))
            # Scaling every weight in a cell equally keeps the power well conditioned.
            distance += 1e-3
            distance /= np.maximum(
                distance.max(axis=(-2, -1), where=foreground_area > 0, initial=0, keepdims=True),
                1e-3,
            )
            distance[foreground_area == 0] = 0
            weights *= distance**lambda_dpid
        total_weight = weights.sum(axis=(-2, -1))[..., None]
        weighted_rgb = np.einsum(pool, weights, pixels, dtype=np.float32)
        output = np.divide(weighted_rgb, total_weight, out=guidance, where=total_weight > 0)

    return DownscaleResult(
        rgb=np.rint(output).clip(0, 255).astype(np.uint8),
        mask=coverage >= 0.4 * src_h * src_w,
        saliency=pooled_saliency,
        edge_map=pooled_edges,
    )
