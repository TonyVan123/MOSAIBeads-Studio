"""Convert source images into bead patterns and render their previews."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..palettes import BeadPalette, ciede2000, load_mard_kit, load_palette, srgb_to_lab
from .cleanup import cleanup_orphan_beads
from .downscale import (
    compute_target_size,
    downscale_bilinear,
    downscale_box_average,
    downscale_content_aware,
    pool_mask_any,
)
from .face_protect import build_face_feature_maps, detect_faces, enhance_face_microcontrast
from .preprocess import adjust_image_rgb, extract_foreground_mask, load_image_rgba
from .quantize import Dithering, quantize_to_palette

ImageType = Literal["auto", "portrait", "pet", "anime", "landscape", "logo"]
BackgroundMode = Literal["keep", "floodfill", "remove_bg"]
ImageSource = str | Path | Image.Image | NDArray


@dataclass
class ConvertConfig:
    palette_id: str = "mard-221"
    mard_kit_size: int | None = None
    include_codes: tuple[str, ...] | None = None
    exclude_codes: tuple[str, ...] = ()
    target_width: int = 48
    target_height: int | None = None
    max_colors: int | None = 28
    image_type: ImageType = "auto"
    bg_mode: BackgroundMode = "keep"
    bg_tolerance: float = 24.0
    bg_color: tuple[int, int, int] = (255, 255, 255)
    saturation: float = 1.0
    contrast: float = 1.0
    gamma: float = 1.0
    lambda_dpid: float | None = None
    alpha_sal: float | None = None
    alpha_edge: float | None = None
    alpha_line: float | None = None
    slic_strength: float | None = None
    dithering: Dithering | None = None
    dither_strength: float | None = None
    cleanup_strength: float | None = None
    edge_crispness: float | None = None
    face_protect: bool | None = None


class PresetParams(TypedDict):
    lambda_dpid: float
    alpha_sal: float
    alpha_edge: float
    alpha_line: float
    slic_strength: float
    dithering: Dithering
    dither_strength: float
    cleanup_strength: float
    edge_crispness: float | None


_PRESETS: dict[ImageType, PresetParams] = {
    "portrait": dict(lambda_dpid=0.45, alpha_sal=0.45, alpha_edge=0.2, alpha_line=0.5,
                     slic_strength=0.0, edge_crispness=0.25, dithering="none",
                     dither_strength=0.0, cleanup_strength=0.45),
    "pet": dict(lambda_dpid=0.45, alpha_sal=0.45, alpha_edge=0.2, alpha_line=0.5,
                slic_strength=0.0, edge_crispness=0.25, dithering="none",
                dither_strength=0.0, cleanup_strength=0.45),
    "anime": dict(lambda_dpid=0.55, alpha_sal=0.35, alpha_edge=0.15, alpha_line=0.85,
                  slic_strength=0.0, edge_crispness=0.85, dithering="none",
                  dither_strength=0.0, cleanup_strength=0.45),
    "landscape": dict(lambda_dpid=0.35, alpha_sal=0.25, alpha_edge=0.15, alpha_line=0.25,
                      slic_strength=0.0, edge_crispness=0.15, dithering="bayer",
                      dither_strength=0.12, cleanup_strength=0.35),
    "logo": dict(lambda_dpid=0.45, alpha_sal=0.25, alpha_edge=0.1, alpha_line=0.6,
                 slic_strength=0.0, edge_crispness=0.95, dithering="none",
                 dither_strength=0.0, cleanup_strength=0.50),
    "auto": dict(lambda_dpid=0.45, alpha_sal=0.4, alpha_edge=0.2, alpha_line=0.6,
                 slic_strength=0.0, edge_crispness=0.4, dithering="none",
                 dither_strength=0.0, cleanup_strength=0.45),
}


def resolve_preset(image_type: ImageType) -> PresetParams:
    """Return an independent dictionary of tuning defaults for the image type."""
    if image_type not in _PRESETS:
        raise ValueError(f"Unknown image type: {image_type!r}")
    return _PRESETS[image_type].copy()


@dataclass
class BeadPattern:
    width: int
    height: int
    palette_id: str
    palette: BeadPalette
    grid_codes: list[list[str | None]]
    grid_indices: NDArray[np.intp]
    grid_rgb: NDArray[np.uint8]
    mask: NDArray[np.bool_]
    counts: dict[str, int]
    config: ConvertConfig
    metadata: dict[str, object]

    def total_beads(self) -> int:
        return sum(self.counts.values())

    def used_color_count(self) -> int:
        return len(self.counts)

    def render_preview(
        self,
        cell_size: int = 16,
        draw_grid: bool = True,
        bg_rgb: tuple[int, int, int] = (245, 245, 245),
    ) -> NDArray[np.uint8]:
        """Render an RGB canvas with one square per bead or background cell."""
        if not isinstance(cell_size, (int, np.integer)) or cell_size < 1:
            raise ValueError("Preview cell size must be a positive integer")
        cells = self.grid_rgb.copy()
        cells[~self.mask] = bg_rgb
        preview = cells.repeat(cell_size, axis=0).repeat(cell_size, axis=1)
        if draw_grid and cell_size > 1:
            preview[cell_size::cell_size, :] = (185, 185, 185)
            preview[:, cell_size::cell_size] = (185, 185, 185)
        return preview


def _resize_mask(mask: NDArray[np.bool_], height: int, width: int) -> NDArray[np.bool_]:
    # Use the same minimum foreground coverage as content-aware pooling.
    return downscale_box_average(mask.astype(np.float32), height, width) >= 0.4


def _build_pattern(
    indices: NDArray[np.intp],
    mask: NDArray[np.bool_],
    palette: BeadPalette,
    config: ConvertConfig,
    metadata: dict[str, object],
) -> BeadPattern:
    height, width = mask.shape
    colors = [color.code for color in palette.colors]
    grid_codes = [[colors[index] if index >= 0 else None for index in row] for row in indices]
    counts = Counter(colors[index] for index in indices[mask])
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[~mask] = config.bg_color
    rgb[mask] = palette.rgb_array[indices[mask]]
    return BeadPattern(
        width=width, height=height, palette_id=palette.id, palette=palette,
        grid_codes=grid_codes, grid_indices=indices, grid_rgb=rgb, mask=mask,
        counts=dict(sorted(counts.items())), config=config, metadata=metadata,
    )


def _resolve_palette(config: ConvertConfig) -> BeadPalette:
    palette = load_palette(config.palette_id) if config.mard_kit_size is None else load_mard_kit(config.mard_kit_size)
    if config.include_codes is not None or config.exclude_codes:
        return palette.subset(include_codes=config.include_codes, exclude_codes=config.exclude_codes)
    return palette


@dataclass
class PreparedImage:
    """Keep identical foreground work shared within one conversion search."""

    rgba: NDArray[np.uint8]
    _foregrounds: dict = field(default_factory=dict, init=False, repr=False)

    def foreground(self, config: ConvertConfig) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
        key = config.bg_mode, config.bg_tolerance, config.bg_color
        if key not in self._foregrounds:
            self._foregrounds[key] = extract_foreground_mask(
                self.rgba, mode=config.bg_mode, bg_tolerance=config.bg_tolerance, bg_color=config.bg_color
            )
        return self._foregrounds[key]


def convert_image(source: ImageSource, config: ConvertConfig | None = None) -> BeadPattern:
    """Convert an image using content-aware sampling and perceptual color matching."""
    return convert_prepared_image(PreparedImage(load_image_rgba(source)), config or ConvertConfig())


def convert_prepared_image(source: PreparedImage, config: ConvertConfig) -> BeadPattern:
    params = resolve_preset(config.image_type)
    params.update({name: value for name in params if (value := getattr(config, name)) is not None})

    source_h, source_w = source.rgba.shape[:2]
    target_h, target_w = compute_target_size(source_h, source_w, config.target_width, config.target_height)
    rgb, mask = source.foreground(config)
    rgb = adjust_image_rgb(rgb, saturation=config.saturation, contrast=config.contrast, gamma=config.gamma)
    max_side = max(source_h, source_w)
    if max_side > 1024 and max(source_h / target_h, source_w / target_w) > 12:
        scale = 1024 / max_side
        height, width = max(1, round(source_h * scale)), max(1, round(source_w * scale))
        rgb = downscale_box_average(rgb, height, width)
        mask = _resize_mask(mask, height, width)

    face_enabled = config.face_protect
    if face_enabled is None:
        face_enabled = config.image_type in ("portrait", "auto")
    faces = detect_faces(rgb) if face_enabled else []
    face_saliency = landmark_boost = protect_mask = None
    if faces:
        face_saliency, landmark_boost, face_mask = build_face_feature_maps(rgb.shape[:2], faces)
        rgb = enhance_face_microcontrast(rgb, faces, strength=0.65)
        protect_mask = pool_mask_any(face_mask, target_h, target_w)

    downscaled = downscale_content_aware(
        rgb, mask, target_h, target_w,
        lambda_dpid=params["lambda_dpid"], alpha_sal=params["alpha_sal"],
        alpha_edge=params["alpha_edge"], alpha_line=params["alpha_line"],
        slic_strength=params["slic_strength"], edge_crispness=params["edge_crispness"] or 0.0,
        extra_saliency=face_saliency, landmark_boost=landmark_boost,
    )
    palette = _resolve_palette(config)
    mask = downscaled.mask
    indices, _, palette = quantize_to_palette(
        downscaled.rgb, mask, downscaled.saliency, palette, max_colors=config.max_colors,
        dithering=params["dithering"], dither_strength=params["dither_strength"],
    )
    indices = cleanup_orphan_beads(
        indices, mask, downscaled.saliency, downscaled.edge_map, palette,
        strength=params["cleanup_strength"], protect_mask=protect_mask,
    )
    # Measure the finished pattern against the undithered grid after cleanup.
    delta_e = ciede2000(srgb_to_lab(downscaled.rgb[mask]), palette.lab_array[indices[mask]], pairwise=False)
    metadata = {
        "delta_e_mean": float(delta_e.mean()) if delta_e.size else 0.0,
        "source_size": (source_w, source_h),
        "resolved_params": params,
    }
    if faces:
        metadata["detected_faces"] = len(faces)
    return _build_pattern(indices, mask, palette, config, metadata)


def _match_box_rgb(pixels: NDArray[np.uint8], palette: BeadPalette) -> NDArray[np.intp]:
    if not palette.colors:
        raise ValueError("Cannot match colors against an empty palette.")
    matches = np.empty(len(pixels), dtype=np.intp)
    colors = palette.rgb_array.astype(np.int32)
    for start in range(0, len(pixels), 1024):
        batch = slice(start, start + 1024)
        offsets = pixels[batch, None, :] - colors
        matches[batch] = np.einsum("ijk,ijk->ij", offsets, offsets).argmin(axis=1)
    return matches


def convert_baseline(
    source: ImageSource,
    *,
    method: Literal["box_rgb", "bilinear_ciede2000"] = "box_rgb",
    target_width: int = 48,
    target_height: int | None = None,
    palette_id: str = "mard-221",
    max_colors: int | None = None,
    bg_mode: BackgroundMode = "keep",
) -> BeadPattern:
    """Convert with ordinary resizing and nearest-color matching."""
    if method not in ("box_rgb", "bilinear_ciede2000"):
        raise ValueError(f"Unknown baseline method: {method!r}")
    if max_colors is not None and (not isinstance(max_colors, (int, np.integer)) or max_colors < 1):
        raise ValueError("max_colors must be a positive integer or None")
    config = ConvertConfig(
        palette_id=palette_id, target_width=target_width, target_height=target_height,
        max_colors=max_colors, bg_mode=bg_mode, dithering="none", dither_strength=0.0,
        cleanup_strength=0.0,
    )
    rgb, mask = extract_foreground_mask(load_image_rgba(source), mode=bg_mode)
    source_h, source_w = mask.shape
    height, width = compute_target_size(source_h, source_w, target_width, target_height)
    mask = _resize_mask(mask, height, width)
    palette = load_palette(palette_id)
    metadata: dict[str, object] = {"method": method, "source_size": (source_w, source_h)}
    if method == "box_rgb":
        pixels = downscale_box_average(rgb, height, width)[mask]
        indices = np.full(mask.shape, -1, dtype=np.intp)
        if len(pixels):
            matched = _match_box_rgb(pixels, palette)
            used, counts = np.unique(matched, return_counts=True)
            if max_colors is not None and len(used) > max_colors:
                # Limit the baseline to its most frequent RGB matches, with palette-order ties.
                keep = np.argsort(-counts, kind="stable")[:max_colors]
                palette = palette.subset(include_codes=[palette.colors[index].code for index in used[keep]])
                matched = _match_box_rgb(pixels, palette)
            indices[mask] = matched
    else:
        grid = downscale_bilinear(rgb, height, width)
        indices, delta_e, palette = quantize_to_palette(
            grid, mask, np.zeros(mask.shape), palette, max_colors=max_colors
        )
        metadata["delta_e_mean"] = float(delta_e[mask].mean()) if mask.any() else 0.0
    return _build_pattern(indices, mask, palette, config, metadata)
