"""Estimate and sample an axis-aligned flat or round-bead image lattice."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, find_peaks

from ..core.pipeline import BeadPattern, ConvertConfig, ImageSource, _build_pattern, _resolve_palette
from ..core.preprocess import extract_foreground_mask, load_image_rgba
from ..palettes import srgb_to_lab


GridMode = Literal["flat", "beads"]
MAX_GRID_CELLS = 256


@dataclass(frozen=True)
class GridGeometry:
    cols: int
    rows: int
    offset_x: float
    offset_y: float
    pitch_x: float
    pitch_y: float


@dataclass(frozen=True)
class GridDetection:
    grid: GridGeometry
    confidence: float
    source_width: int
    source_height: int


@dataclass
class ParsedGrid:
    pattern: BeadPattern
    grid: GridGeometry
    reference: Image.Image


@dataclass(frozen=True)
class _Axis:
    count: int
    offset: float
    pitch: float
    score: float


def _foreground_extent(rgba: np.ndarray) -> tuple[int, int, int, int]:
    height, width = rgba.shape[:2]
    opaque = rgba[..., 3] > 127
    if opaque.all():
        rgb = rgba[..., :3].astype(np.float32)
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        background = np.median(border, axis=0)
        noise = np.quantile(np.max(abs(border - background), axis=1), 0.75)
        if noise > 24:
            return 0, 0, width, height
        # Only use the background to locate the perimeter. Interior cells
        # with the same color can still represent actual beads.
        opaque = np.max(abs(rgb - background), axis=2) > max(17, noise * 2.0)
    xs = np.flatnonzero(opaque.mean(axis=0) >= 0.035)
    ys = np.flatnonzero(opaque.mean(axis=1) >= 0.035)
    if xs.size < 8 or ys.size < 8:
        return 0, 0, width, height
    # Cropping most of the frame from a few matching perimeter colors often
    # truncates flat art with no drawn grid. Keep the original in that case.
    if rgba[..., 3].min() == 255 and (xs.size < width * 0.5 or ys.size < height * 0.5):
        return 0, 0, width, height
    return int(xs[0]), int(ys[0]), int(xs[-1] + 1), int(ys[-1] + 1)


def _period_candidates(profile: np.ndarray, minimum: float, maximum: float) -> list[float]:
    n = len(profile)
    centered = profile - profile.mean()
    size = 8 * n
    spectrum = abs(np.fft.rfft(centered, size))
    peaks = find_peaks(spectrum)[0]
    peaks = peaks[(peaks >= size / maximum) & (peaks <= size / minimum)]
    strongest = sorted(peaks, key=lambda i: spectrum[i], reverse=True)[:12]
    result = [size / i for i in strongest]
    autocorrelation = correlate(centered, centered, mode="full", method="fft")[n - 1:]
    autocorrelation /= np.arange(n, 0, -1)
    peaks = find_peaks(autocorrelation)[0]
    peaks = peaks[(peaks >= minimum) & (peaks <= maximum)]
    for index in sorted(peaks, key=lambda i: autocorrelation[i], reverse=True)[:8]:
        a, b, c = autocorrelation[index - 1:index + 2]
        adjustment = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0
        result.append(index + adjustment)
    return result


def _axis_candidates(
    edges: np.ndarray, gray: np.ndarray, start: int, end: int, mode: GridMode
) -> list[_Axis]:
    span = end - start
    if span < 8:
        return []
    # Exclude crop boundaries while determining the repeat frequency.
    margin = max(1, round(span * 0.015))
    gradient = gaussian_filter1d(edges[start + margin:end - margin], 0.75)
    tone = gray[start + margin:end - margin]
    gradient = np.maximum(0, gradient - np.quantile(gradient, 0.25))
    minimum, maximum = max(2.7, span / MAX_GRID_CELLS), span / 2
    periods = _period_candidates(gradient, minimum, maximum)
    if mode == "beads":
        periods += _period_candidates(tone, minimum, maximum)
    coordinates = np.arange(start + margin, end - margin) + 0.5
    candidates = []
    for raw_pitch in periods:
        best: dict[int, _Axis] = {}
        for pitch in np.linspace(raw_pitch * 0.986, raw_pitch * 1.014, 7):
            angle = 2 * np.pi / pitch
            phase = np.exp(1j * angle * coordinates)
            gradient_wave = np.dot(phase, gradient)
            gradient_strength = abs(gradient_wave) / max(gradient.sum(), 1e-6)
            if mode == "beads":
                dark_peaks = gaussian_filter1d(tone, pitch * 0.23) - tone
                hole_wave = np.dot(phase, dark_peaks)
                hole_strength = abs(hole_wave) / max(np.abs(dark_peaks).sum(), 1e-6)
                phase_center = np.angle(hole_wave) / angle
                edge = phase_center - pitch / 2
                strength = 0.25 * gradient_strength + 0.75 * hole_strength
            else:
                edge = np.angle(gradient_wave) / angle
                strength = gradient_strength
            origins = (edge, edge + pitch / 2, float(start)) if mode == "beads" else (edge,)
            for variant, shifted in enumerate(origins):
                offset = shifted + round((start - shifted) / pitch) * pitch
                count = round((end - offset) / pitch)
                if not 2 <= count <= MAX_GRID_CELLS:
                    continue
                mismatch = (abs(offset - start) + abs(offset + count * pitch - end)) / pitch
                score = strength * (pitch / minimum) ** 0.12 - 0.13 * mismatch
                if variant not in best or score > best[variant].score:
                    best[variant] = _Axis(count, float(offset), float(pitch), float(score))
        candidates.extend(best.values())
    distinct = []
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        if any(abs(candidate.pitch / old.pitch - 1) < 0.022 and
               abs(candidate.offset - old.offset) < candidate.pitch * 0.11 for old in distinct):
            continue
        distinct.append(candidate)
    return distinct


def _bead_hole_evidence(gray: np.ndarray, x: _Axis, y: _Axis) -> float:
    """Distinguish true bead centers from the half-pitch shadows between beads."""
    centers_x = x.offset + (np.arange(x.count) + 0.5) * x.pitch - 0.5
    centers_y = y.offset + (np.arange(y.count) + 0.5) * y.pitch - 0.5
    xx, yy = np.meshgrid(centers_x.astype(np.float32), centers_y.astype(np.float32))

    def sample(dx, dy):
        return cv2.remap(gray, xx + float(dx * x.pitch), yy + float(dy * y.pitch), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    ring = [sample(np.cos(angle) * 0.30, np.sin(angle) * 0.30) for angle in np.arange(8) * np.pi / 4]
    difference = np.median(ring, axis=0) - sample(0, 0)
    return float(np.clip(difference, -0.32, 0.32).mean())


def detect_grid(source: ImageSource, mode: GridMode) -> GridDetection:
    """Detect noninteger pitches and offsets in the oriented source coordinates."""
    if mode not in ("flat", "beads"):
        raise ValueError(f"Unknown grid mode: {mode!r}")
    rgba = load_image_rgba(source)
    height, width = rgba.shape[:2]
    if min(height, width) < 8 or max(height, width) > 8192 or height * width > 16_000_000:
        raise ValueError("Grid detection supports images 8 to 8192 px per side and up to 16 megapixels")
    scale = min(1.0, 1400 / max(height, width))
    if scale < 1:
        rgba = cv2.resize(rgba, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = _foreground_extent(rgba)
    rgb, _ = extract_foreground_mask(rgba)
    rgb = rgb.astype(np.float32) / 255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dx = np.max(abs(cv2.Sobel(rgb, cv2.CV_32F, 1, 0)), axis=2) / 4
    dy = np.max(abs(cv2.Sobel(rgb, cv2.CV_32F, 0, 1)), axis=2) / 4
    xa = _axis_candidates(dx[y0:y1, :].mean(axis=0), gray[y0:y1, :].mean(axis=0), x0, x1, mode)
    ya = _axis_candidates(dy[:, x0:x1].mean(axis=1), gray[:, x0:x1].mean(axis=1), y0, y1, mode)
    if not xa or not ya or min(xa[0].score, ya[0].score) < 0.09:
        raise ValueError("No clear regular grid was detected. Enter the rows, columns, pitch and offsets manually.")
    def match(x, y):
        score = x.score + y.score - 1.05 * abs(np.log(x.pitch / y.pitch))
        return score + (7.0 * _bead_hole_evidence(gray, x, y) if mode == "beads" else 0)

    x, y = max(((x, y) for x in xa[:12] for y in ya[:12]), key=lambda pair: match(*pair))
    scale_x, scale_y = rgba.shape[1] / width, rgba.shape[0] / height
    grid = GridGeometry(x.count, y.count, round(x.offset / scale_x, 3), round(y.offset / scale_y, 3),
                        round(x.pitch / scale_x, 4), round(y.pitch / scale_y, 4))
    evidence = _bead_hole_evidence(gray, x, y) * 2.5 if mode == "beads" else 0.0
    confidence = float(np.clip((min(x.score, y.score) + evidence) / 0.75, 0, 1))
    return GridDetection(grid, confidence, width, height)


def _validate_geometry(grid: GridGeometry, width: int, height: int) -> None:
    for count, offset, pitch, length in (
        (grid.cols, grid.offset_x, grid.pitch_x, width), (grid.rows, grid.offset_y, grid.pitch_y, height)
    ):
        if not 1 <= count <= MAX_GRID_CELLS or not np.isfinite((offset, pitch)).all() or not 1 <= pitch <= length:
            raise ValueError("Grid dimensions or pitch are outside the supported range")
        if offset + pitch * 0.5 < -0.01 or offset + (count - 0.5) * pitch > length + 0.01:
            raise ValueError("The grid extends beyond the source image. Adjust its pitch, dimensions or offsets.")


def _sample_cells(rgba: np.ndarray, grid: GridGeometry, mode: GridMode) -> tuple[np.ndarray, np.ndarray]:
    # Sample the core without touching the antialiased boundaries. For a
    # round bead use its annulus, away from the central hole and edge shadow.
    relative = np.linspace(-0.42, 0.42, 15)
    local_x, local_y = np.meshgrid(relative, relative)
    if mode == "flat":
        keep = (abs(local_x) <= 0.26) & (abs(local_y) <= 0.26)
    else:
        radius = np.hypot(local_x, local_y)
        keep = (radius >= 0.22) & (radius <= 0.39)
    col_offsets = grid.offset_x + (np.arange(grid.cols) + 0.5) * grid.pitch_x - 0.5
    row_offsets = grid.offset_y + (np.arange(grid.rows) + 0.5) * grid.pitch_y - 0.5
    horizontal = col_offsets[:, None] + grid.pitch_x * local_x[keep]
    vertical = row_offsets[:, None] + grid.pitch_y * local_y[keep]
    lab = np.zeros((grid.rows, grid.cols, 3))
    mask = np.zeros((grid.rows, grid.cols), dtype=bool)
    for start in range(0, grid.rows, 12):
        end = min(grid.rows, start + 12)
        patch_rows = end - start
        shape = (patch_rows, grid.cols, int(keep.sum()))
        map_x = np.broadcast_to(horizontal, shape).reshape(patch_rows, -1)
        map_y = np.broadcast_to(vertical[start:end, None, :], shape).reshape(patch_rows, -1)
        pixels = cv2.remap(rgba, map_x.astype(np.float32), map_y.astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(*shape, 4)
        opaque = pixels[..., 3] > 127
        mask[start:end] = opaque.mean(axis=-1) >= 0.45
        sampled = srgb_to_lab(pixels[..., :3])
        for row, col in np.argwhere(mask[start:end]):
            colors = sampled[row, col, opaque[row, col]]
            if mode == "beads" and len(colors) >= 5:
                order = np.argsort(colors[:, 0])
                colors = colors[order[int(len(order) * 0.12):max(1, int(len(order) * 0.78))]]
            lab[start + row, col] = np.median(colors, axis=0)
    return lab, mask


def parse_grid(
    source: ImageSource, mode: GridMode, grid: GridGeometry, config: ConvertConfig | None = None
) -> ParsedGrid:
    """Map sampled cells to official bead codes and retain the aligned source."""
    if mode not in ("flat", "beads"):
        raise ValueError(f"Unknown grid mode: {mode!r}")
    rgba = load_image_rgba(source)
    height, width = rgba.shape[:2]
    if max(height, width) > 8192 or height * width > 16_000_000:
        raise ValueError("Grid parsing supports images up to 8192 px per side and 16 megapixels")
    _validate_geometry(grid, width, height)
    config = config or ConvertConfig()
    palette = _resolve_palette(config)
    lab, mask = _sample_cells(rgba, grid, mode)
    indices = np.full(mask.shape, -1, dtype=np.intp)
    if mask.any():
        indices[mask], _ = palette.match_lab(lab[mask])
    pattern = _build_pattern(indices, mask, palette, config, {"grid_mode": mode, "source_size": (width, height)})
    region = (grid.offset_x, grid.offset_y, grid.offset_x + grid.cols * grid.pitch_x,
              grid.offset_y + grid.rows * grid.pitch_y)
    reference = Image.fromarray(rgba).transform(
        (max(1, round(region[2] - region[0])), max(1, round(region[3] - region[1]))),
        Image.Transform.EXTENT, region, Image.Resampling.BILINEAR
    )
    return ParsedGrid(pattern, grid, reference)
