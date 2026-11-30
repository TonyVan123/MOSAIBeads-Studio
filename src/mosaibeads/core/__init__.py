"""Image conversion and color processing for bead grids."""

from .cleanup import cleanup_orphan_beads
from .pipeline import BeadPattern, ConvertConfig, ImageType, convert_baseline, convert_image, resolve_preset
from .quantize import quantize_to_palette, select_limited_palette

__all__ = [
    "BeadPattern",
    "ConvertConfig",
    "ImageType",
    "cleanup_orphan_beads",
    "convert_baseline",
    "convert_image",
    "quantize_to_palette",
    "resolve_preset",
    "select_limited_palette",
]
