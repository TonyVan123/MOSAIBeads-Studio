"""Baseline and detail-preserving downscaling for bead grids."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

_BINOMIAL_3X3 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0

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
    # Directional closings look for bright flanks across a stroke without
    # filling in the corners of broad dark shapes.
    radius = min(4, max(2, round(max(gray.shape) / 256)))
    kernel = np.ones((1, 2 * radius + 1), dtype=np.uint8)
    horizontal = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    vertical = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel.T)
    lines = cv2.max(horizontal, vertical).astype(np.float32)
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


def pool_mask_any(mask: NDArray[np.bool_], target_h: int, target_w: int) -> NDArray[np.bool_]:
    """Mark every target cell that shares positive area with a true source pixel."""
    rows, row_overlap = _axis_overlaps(mask.shape[0], target_h)
    cols, col_overlap = _axis_overlaps(mask.shape[1], target_w)
    horizontal = (mask[:, cols] & (col_overlap > 0)).any(axis=-1)
    return (horizontal[rows] & (row_overlap > 0)[..., None]).any(axis=1)


def _blend_dominant_color(
    output: NDArray[np.float32],
    pixels: NDArray[np.uint8],
    lab: NDArray[np.float32],
    weights: NDArray[np.float32],
    total_weight: NDArray[np.float32],
    strength: float | NDArray[np.float32],
) -> None:
    # Measure spread around the weighted Lab centroid to find mixed cells.
    safe_weight = np.maximum(total_weight, np.finfo(np.float32).tiny)
    centroid = np.einsum("ijxy,ijxyc->ijc", weights, lab) / safe_weight
    offsets = lab - centroid[:, :, None, None, :]
    variance = np.einsum("ijxy,ijxyc,ijxyc->ijc", weights, offsets, offsets) / safe_weight
    spread = np.sqrt(variance.sum(axis=-1))
    blend = strength * np.clip((spread - 10.0) / 20.0, 0, 1)
    mixed = blend > 0
    if not mixed.any():
        return

    samples = lab[mixed].reshape(mixed.sum(), -1, 3)
    cell_weights = weights[mixed].reshape(samples.shape[:2])
    row = np.arange(len(samples))
    # The median on the axis with the most separation seeds a real pixel
    # from the weighted majority, including narrow lines with strong weights.
    axis = variance[mixed].argmax(axis=1)
    order = np.argsort(samples[row, :, axis], axis=1)
    sorted_weights = np.take_along_axis(cell_weights, order, axis=1)
    cumulative = sorted_weights.cumsum(axis=1)
    middle = (cumulative >= 0.5 * total_weight[mixed]).argmax(axis=1)
    seed = samples[row, order[row, middle]]
    offsets = samples - seed[:, None, :]
    distance_sq = np.einsum("kxc,kxc->kx", offsets, offsets)
    mode_weights = cell_weights * np.exp(distance_sq * (-0.5 / 18.0**2))
    rgb = pixels[mixed].reshape(samples.shape)
    crisp = np.einsum("kx,kxc->kc", mode_weights, rgb) / mode_weights.sum(axis=1, keepdims=True)
    output[mixed] += blend[mixed, None] * (crisp - output[mixed])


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
    edge_crispness: float = 0.0,
    extra_saliency: NDArray[np.float32] | None = None,
    landmark_boost: NDArray[np.float32] | None = None,
) -> DownscaleResult:
    """Pool each cell with neighborhood DPID weights and optional edge sharpening."""
    src_h, src_w = rgb.shape[:2]
    if min(src_h, src_w, target_h, target_w) <= 0:
        raise ValueError("Source and target dimensions must be positive")
    if mask.shape != (src_h, src_w):
        raise ValueError("Foreground mask dimensions must match the RGB image")
    parameters = (lambda_dpid, alpha_sal, alpha_edge, alpha_line)
    if not np.isfinite(parameters).all() or min(parameters) < 0:
        raise ValueError("DPID exponent and feature weights must be finite and nonnegative")
    if not 0 <= edge_crispness <= 1:
        raise ValueError("Edge crispness must be between 0 and 1")
    for feature in (extra_saliency, landmark_boost):
        if feature is not None and feature.shape != mask.shape:
            raise ValueError("Additional feature maps must match the RGB image dimensions")

    saliency = compute_saliency_map(rgb, center_bias=center_bias)
    if extra_saliency is not None:
        saliency = np.maximum(saliency, extra_saliency)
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

    exponent = lambda_dpid
    crispness = edge_crispness
    landmark_features = None
    if landmark_boost is not None:
        landmark_patches = landmark_boost[patch]
        pooled_landmarks = landmark_patches.max(axis=(-2, -1), where=touches_cell, initial=0)
        active_cells = pooled_landmarks > 0.25
        if active_cells.any():
            active_boost = pooled_landmarks * active_cells
            exponent = (lambda_dpid + 1.15 * active_boost)[..., None, None]
            landmark_features = 1.8 * landmark_patches * active_cells[..., None, None]
            # Let the weighted landmark color compete with the dominant skin tone.
            crispness = edge_crispness * (1 - 0.35 * active_boost)

    use_dpid = bool(lambda_dpid) or landmark_features is not None
    use_features = any(parameters) or edge_crispness or use_dpid
    output = guidance
    if use_features:
        if use_dpid or edge_crispness:
            pixel_lab = _to_lab(colors)[patch]
        features = 1 + alpha_sal * saliency_patches + alpha_edge * edge_patches
        if alpha_line:
            features += alpha_line * dark_lines[patch]
        if landmark_features is not None:
            features += landmark_features
        weights = foreground_area * features
        if use_dpid:
            smooth_guidance = cv2.filter2D(guidance, -1, _BINOMIAL_3X3, borderType=cv2.BORDER_REPLICATE)
            delta = pixel_lab - _to_lab(smooth_guidance)[:, :, None, None, :]
            distance = np.sqrt(np.einsum("ijxyc,ijxyc->ijxy", delta, delta))
            # Scaling every weight in a cell equally keeps the power well conditioned.
            distance += 1e-3
            distance /= np.maximum(
                distance.max(axis=(-2, -1), where=foreground_area > 0, initial=0, keepdims=True),
                1e-3,
            )
            distance[foreground_area == 0] = 0
            weights *= distance**exponent
        total_weight = weights.sum(axis=(-2, -1))[..., None]
        weighted_rgb = np.einsum(pool, weights, pixels, dtype=np.float32)
        output = np.divide(weighted_rgb, total_weight, out=guidance, where=total_weight > 0)
        if edge_crispness:
            _blend_dominant_color(output, pixels, pixel_lab, weights, total_weight, crispness)

    result_rgb = np.rint(output).clip(0, 255).astype(np.uint8)
    if not use_features and (mask.all() or empty.all()):
        result_rgb = downscale_box_average(colors, target_h, target_w)
    return DownscaleResult(
        rgb=result_rgb,
        mask=coverage >= 0.4 * src_h * src_w,
        saliency=pooled_saliency,
        edge_map=pooled_edges,
    )
