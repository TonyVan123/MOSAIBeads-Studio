"""Compare a finished bead pattern with its source and measure ease of assembly."""

from collections.abc import Callable
from dataclasses import dataclass
from math import exp, isfinite

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.measure import label
from skimage.metrics import structural_similarity

from ..palettes import ciede2000, srgb_to_lab
from .downscale import compute_saliency_map, downscale_box_average, downscale_nearest
from .pipeline import BeadPattern, ImageSource
from .preprocess import extract_foreground_mask, load_image_rgba

_COMPARISON_MAX_SIDE = 256
_PREWITT_X = np.array([[-1, 0, 1]] * 3, dtype=np.float64) / 3
_GMS_STABILITY = 0.0026  # Xue et al. (2014), for luminance on the 0–1 scale.


@dataclass
class PatternMetrics:
    ssim: float
    edge_similarity: float
    gmsd: float
    mean_delta_e: float
    salient_delta_e: float
    color_count: int
    total_beads: int
    orphan_ratio: float
    fragmentation: float
    fidelity_score: float
    craftability_score: float
    balanced_score: float
    ai_score: float | None = None


def _ssim(reference: NDArray[np.uint8], preview: NDArray[np.uint8]) -> float:
    # Extremely narrow sources need at least three pixels for a local SSIM window.
    padding = tuple((0, max(0, 3 - side)) for side in reference.shape[:2]) + ((0, 0),)
    if min(reference.shape[:2]) < 3:
        reference = np.pad(reference, padding, mode="edge")
        preview = np.pad(preview, padding, mode="edge")
    window = min(7, min(reference.shape[:2]))
    score = structural_similarity(
        reference, preview, channel_axis=-1, data_range=255, win_size=window - (window % 2 == 0)
    )
    return float(np.clip(score, -1, 1))


def _sobel_magnitude(gray: NDArray[np.uint8]) -> NDArray[np.float64]:
    dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    return np.hypot(dx, dy)


def _edge_similarity(reference: NDArray[np.uint8], preview: NDArray[np.uint8]) -> float:
    first, second = _sobel_magnitude(reference).ravel(), _sobel_magnitude(preview).ravel()
    first_energy, second_energy = np.sum(first**2), np.sum(second**2)
    if first_energy == 0 or second_energy == 0:
        return float(first_energy == second_energy)
    cosine = np.sum(first * second) / np.sqrt(first_energy * second_energy)
    return float(np.clip(cosine, 0, 1))


def _gmsd(reference: NDArray[np.uint8], preview: NDArray[np.uint8]) -> float:
    """Return Xue et al.'s standard deviation of local gradient similarity."""
    gradients = []
    for image in (reference, preview):
        gray = image.astype(np.float64) / 255
        pooled = cv2.blur(gray, (2, 2), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)[::2, ::2]
        dx = cv2.filter2D(pooled, -1, _PREWITT_X)
        dy = cv2.filter2D(pooled, -1, _PREWITT_X.T)
        gradients.append(np.hypot(dx, dy))
    first, second = gradients
    similarity = (2 * first * second + _GMS_STABILITY) / (first**2 + second**2 + _GMS_STABILITY)
    return float(similarity.std())


class PatternReference:
    """Share source-side metric work across patterns with the same background."""

    def __init__(self, source: ImageSource, bg_color: tuple[int, int, int]):
        self.source, _ = extract_foreground_mask(load_image_rgba(source), bg_color=bg_color)
        source_height, source_width = self.source.shape[:2]
        scale = _COMPARISON_MAX_SIDE / max(source_height, source_width)
        height = max(1, round(source_height * scale))
        width = max(1, round(source_width * scale))
        self.rgb = downscale_box_average(self.source, height, width)
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self._saliency = None
        self._samples: dict[tuple[int, int], tuple[NDArray, NDArray]] = {}

    def color_errors(self, pattern: BeadPattern) -> tuple[float, float]:
        mask = pattern.mask
        if not mask.any():
            return 0.0, 0.0
        size = pattern.height, pattern.width
        if size not in self._samples:
            if self._saliency is None:
                self._saliency = compute_saliency_map(self.source)
            colors = srgb_to_lab(downscale_box_average(self.source, *size))
            saliency = downscale_box_average(self._saliency, *size)
            self._samples[size] = colors, saliency
        colors, saliency = self._samples[size]
        delta_e = ciede2000(colors[mask], srgb_to_lab(pattern.grid_rgb[mask]), pairwise=False)
        mean = float(delta_e.mean())
        weights = saliency[mask].astype(np.float64)
        salient = float(np.average(delta_e, weights=weights)) if weights.any() else mean
        return mean, salient


def evaluate_pattern(
    source: ImageSource,
    pattern: BeadPattern,
    *,
    ai_scorer: Callable[[NDArray[np.uint8], NDArray[np.uint8]], float] | None = None,
) -> PatternMetrics:
    """Evaluate RGB appearance on a shared canvas and craftability on the bead grid.

    Compare the original colors with transparency composited over the pattern's
    background color. Color errors use foreground beads only. An optional scorer
    receives the two aligned uint8 RGB canvases, reference first. Its finite
    score is clipped to 0–100 and contributes 20% of the fidelity score.
    """
    reference = PatternReference(source, pattern.config.bg_color)
    return evaluate_against_reference(reference, pattern, ai_scorer=ai_scorer)


def evaluate_against_reference(
    reference: PatternReference,
    pattern: BeadPattern,
    *,
    ai_scorer: Callable[[NDArray[np.uint8], NDArray[np.uint8]], float] | None = None,
) -> PatternMetrics:
    height, width = reference.gray.shape
    preview = downscale_nearest(pattern.grid_rgb, height, width)
    ssim = _ssim(reference.rgb, preview)
    gray_preview = cv2.cvtColor(preview, cv2.COLOR_RGB2GRAY)
    edge_similarity = _edge_similarity(reference.gray, gray_preview)
    gmsd = _gmsd(reference.gray, gray_preview)
    mean_delta_e, salient_delta_e = reference.color_errors(pattern)

    total_beads = pattern.total_beads()
    color_count = pattern.used_color_count()
    labels = label(np.where(pattern.mask, pattern.grid_indices, -1), background=-1, connectivity=1)
    sizes = np.bincount(labels.ravel())[1:]
    orphan_ratio = np.count_nonzero(sizes == 1) / max(total_beads, 1)
    fragmentation = sizes.size / max(total_beads, 1)

    # A salient error of 20 lowers the color term to 1/e. At 28 colors the
    # palette term is half its single-color value.
    fidelity = 100 * (
        0.35 * ((ssim + 1) / 2)
        + 0.20 * edge_similarity
        + 0.20 * (1 - gmsd)
        + 0.25 * exp(-salient_delta_e / 20)
    )
    palette_score = 1 / (1 + max(color_count - 1, 0) / 27)
    craftability = 100 * (0.50 * (1 - orphan_ratio) + 0.35 * (1 - fragmentation) + 0.15 * palette_score)
    ai_score = None
    if ai_scorer is not None:
        ai_score = float(ai_scorer(reference.rgb, preview))
        if not isfinite(ai_score):
            raise ValueError("AI scorer must return a finite score")
        ai_score = float(np.clip(ai_score, 0, 100))
        fidelity = 0.8 * fidelity + 0.2 * ai_score
    balanced = 2 * fidelity * craftability / (fidelity + craftability)

    return PatternMetrics(
        ssim=ssim,
        edge_similarity=edge_similarity,
        gmsd=gmsd,
        mean_delta_e=mean_delta_e,
        salient_delta_e=salient_delta_e,
        color_count=color_count,
        total_beads=total_beads,
        orphan_ratio=orphan_ratio,
        fragmentation=fragmentation,
        fidelity_score=fidelity,
        craftability_score=craftability,
        balanced_score=balanced,
        ai_score=ai_score,
    )
