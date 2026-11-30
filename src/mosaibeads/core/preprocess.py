"""Load source images, adjust their colors, and extract foreground masks."""

from importlib.util import find_spec
from os import environ
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps


def load_image_rgba(source: str | Path | Image.Image | NDArray) -> NDArray[np.uint8]:
    """Load RGBA pixels, honoring EXIF orientation and Pillow transparency.

    NumPy inputs use channel values on the 0–255 scale.
    """
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return load_image_rgba(image)
    if isinstance(source, Image.Image):
        return np.array(ImageOps.exif_transpose(source).convert("RGBA"), dtype=np.uint8)

    pixels = np.asarray(source)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or not pixels.size:
        raise ValueError("Expected a nonempty image with shape (height, width, 3 or 4)")
    pixels = np.ascontiguousarray(np.clip(pixels, 0, 255), dtype=np.uint8)
    if pixels.shape[2] == 3:
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2RGBA)
    return pixels


def adjust_image_rgb(
    rgb: NDArray[np.uint8],
    *,
    saturation: float = 1.0,
    contrast: float = 1.0,
    gamma: float = 1.0,
) -> NDArray[np.uint8]:
    """Adjust HSV saturation and contrast about midgray. Gamma above 1 brightens."""
    if not np.isfinite((saturation, contrast, gamma)).all():
        raise ValueError("Image adjustments must be finite")
    if saturation < 0 or contrast < 0 or gamma <= 0:
        raise ValueError("Saturation and contrast must be nonnegative and gamma positive")

    colors = rgb.astype(np.float32) / 255
    if saturation != 1:
        hsv = cv2.cvtColor(colors, cv2.COLOR_RGB2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 1)
        colors = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if contrast != 1:
        colors = (colors - 0.5) * contrast + 0.5
    colors = np.clip(colors, 0, 1)
    if gamma != 1:
        colors **= 1 / gamma
    return np.rint(colors * 255).astype(np.uint8)


def has_neural_bg_remover() -> bool:
    """Check for rembg and its local default weights without importing it."""
    try:
        default_dir = Path(environ.get("XDG_DATA_HOME", Path.home())) / ".u2net"
        model_dir = Path(environ.get("U2NET_HOME", default_dir))
        return (model_dir / "u2net.onnx").is_file() and find_spec("rembg") is not None
    except (ImportError, ValueError):
        return False


def _border_pixels(image: NDArray) -> NDArray:
    if min(image.shape[:2]) == 1:
        return image.reshape((-1,) + image.shape[2:])
    return np.concatenate((image[0], image[-1], image[1:-1, 0], image[1:-1, -1]))


def _border_floodfill(
    rgb: NDArray[np.uint8], opaque: NDArray[np.bool_], tolerance: float
) -> tuple[NDArray[np.bool_], bool]:
    border_opaque = _border_pixels(opaque)
    border_rgb = _border_pixels(rgb)[border_opaque]
    if not border_rgb.size:
        return opaque.copy(), True

    reference = np.median(border_rgb, axis=0).astype(np.float32)
    offsets = rgb.astype(np.float32) - reference
    similar = np.einsum("ijk,ijk->ij", offsets, offsets) <= tolerance**2
    uniform = np.mean(_border_pixels(similar | ~opaque)) >= 0.85

    # The artificial outer border connects all eligible seeds around the image.
    seeds = np.pad(similar | ~opaque, 1, constant_values=True).astype(np.uint8)
    cv2.floodFill(seeds, None, (0, 0), 2, flags=4)
    return opaque & (seeds[1:-1, 1:-1] != 2), bool(uniform)


def _grabcut_mask(
    rgb: NDArray[np.uint8],
    opaque: NDArray[np.bool_],
    flood_mask: NDArray[np.bool_],
    uniform_border: bool,
) -> NDArray[np.bool_]:
    fallback = flood_mask if uniform_border else opaque
    if min(opaque.shape) < 3 or not fallback.any():
        return fallback

    labels = np.full(opaque.shape, cv2.GC_PR_FGD, dtype=np.uint8)
    if uniform_border and not flood_mask.all():
        labels[~flood_mask] = cv2.GC_BGD
    else:
        margin = max(1, round(min(opaque.shape) * 0.025))
        labels[:margin] = labels[-margin:] = cv2.GC_BGD
        labels[:, :margin] = labels[:, -margin:] = cv2.GC_BGD
    labels[~opaque] = cv2.GC_BGD
    if not np.any(labels == cv2.GC_PR_FGD):
        return fallback

    try:
        cv2.grabCut(rgb, labels, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fallback
    foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    return foreground & fallback if foreground.any() else fallback


def extract_foreground_mask(
    rgba: NDArray[np.uint8],
    *,
    mode: Literal["keep", "floodfill", "remove_bg"] = "keep",
    bg_tolerance: float = 24.0,
    bg_color: tuple[int, int, int] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Return RGB composited against bg_color and a binary foreground mask."""
    if mode not in ("keep", "floodfill", "remove_bg"):
        raise ValueError(f"Unknown background removal mode: {mode!r}")
    if not np.isfinite(bg_tolerance) or bg_tolerance < 0:
        raise ValueError("Background tolerance must be finite and nonnegative")

    rgb = np.ascontiguousarray(rgba[..., :3])
    alpha = rgba[..., 3]
    opaque = alpha > 127
    if np.any(alpha != 255):
        background = np.asarray(bg_color if bg_color is not None else (255, 255, 255))
        opacity = alpha[..., None].astype(np.float32) / 255
        rgb = np.rint(rgb * opacity + background.astype(np.float32) * (1 - opacity))
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    if mode == "keep" or not opaque.any():
        return rgb, opaque
    if mode == "remove_bg" and has_neural_bg_remover():
        try:
            from rembg import remove

            output = remove(Image.fromarray(rgb), only_mask=True)
            return rgb, (np.asarray(output.convert("L")) > 127) & opaque
        except Exception:
            # Missing model files, optional dependencies, and inference errors
            # all leave the OpenCV fallback available.
            pass

    mask, uniform_border = _border_floodfill(rgba[..., :3], opaque, bg_tolerance)
    if mode == "remove_bg":
        mask = _grabcut_mask(rgb, opaque, mask, uniform_border)
    return rgb, mask
