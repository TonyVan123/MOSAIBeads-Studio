"""Built-in bead palettes and perceptual color matching in CIELAB."""

import json
import re
from bisect import bisect_right
from collections.abc import Iterable
from colorsys import rgb_to_hsv
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .paths import get_palettes_dir

_PALETTE_IDS = ("mard-221", "mard-291", "perler-midi", "hama-midi", "artkal-s")
_ALIASES = {
    "mard": "mard-221",
    "perler": "perler-midi",
    "hama": "hama-midi",
    "artkal": "artkal-s",
}

_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883])
_LAB_DELTA = 6 / 29
# CIEDE2000 uses several temporary arrays per query/palette pair.
_MAX_PAIRS_PER_CHUNK = 65_536

_HUE_BOUNDARIES = (15, 45, 75, 165, 195, 255, 285, 345)
_HUE_FAMILIES = ("Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Pink")


def _triplets(values: ArrayLike) -> NDArray:
    array = np.asarray(values)
    if array.ndim == 0 or array.shape[-1] != 3:
        raise ValueError("Expected a color array with shape (..., 3).")
    return array


def srgb_to_lab(rgb: ArrayLike) -> NDArray[np.float64]:
    """Convert sRGB channels on the 0–255 scale to D65 CIELAB."""
    srgb = _triplets(rgb).astype(np.float64, copy=False) / 255
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((np.maximum(srgb, 0) + 0.055) / 1.055) ** 2.4,
    )
    # Keep summation identical for one color, a batch, or an image.
    xyz = np.einsum("...j,ij->...i", linear, _RGB_TO_XYZ) / _D65_WHITE
    x, y, z = np.moveaxis(
        np.where(
            xyz > _LAB_DELTA**3,
            np.cbrt(xyz),
            xyz / (3 * _LAB_DELTA**2) + 4 / 29,
        ),
        -1,
        0,
    )
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


def lab_to_srgb(lab: ArrayLike) -> NDArray[np.uint8]:
    """Convert D65 CIELAB to sRGB, clipping to gamut and rounding to uint8."""
    lightness, a, b = np.moveaxis(_triplets(lab).astype(np.float64, copy=False), -1, 0)
    y = (lightness + 16) / 116
    f = np.stack((y + a / 500, y, y - b / 200), axis=-1)
    xyz = np.where(f > _LAB_DELTA, f**3, 3 * _LAB_DELTA**2 * (f - 4 / 29))
    linear = np.clip((xyz * _D65_WHITE) @ _XYZ_TO_RGB.T, 0, 1)
    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * linear ** (1 / 2.4) - 0.055,
    )
    return np.rint(srgb * 255).astype(np.uint8)


def ciede2000(
    lab1: ArrayLike, lab2: ArrayLike, *, pairwise: bool | None = None
) -> NDArray[np.float64]:
    """Compute CIEDE2000 with unit parametric weights (Sharma et al., 2005).

    Each input has shape (..., 3). Two 2-D inputs produce an (M, N) distance
    matrix by default. Other inputs broadcast over their leading dimensions.
    Pass pairwise=False to broadcast two 2-D inputs, or pairwise=True to
    explicitly request a distance matrix between two 2-D inputs.
    """
    first = _triplets(lab1).astype(np.float64, copy=False)
    second = _triplets(lab2).astype(np.float64, copy=False)
    two_matrices = first.ndim == second.ndim == 2
    if pairwise is None:
        pairwise = two_matrices
    if pairwise:
        if not two_matrices:
            raise ValueError("Pairwise distances require inputs with shapes (M, 3) and (N, 3).")
        first = first[:, None, :]
        second = second[None, :, :]
    l1, a1, b1 = np.moveaxis(first, -1, 0)
    l2, a2, b2 = np.moveaxis(second, -1, 0)

    mean_chroma7 = ((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2) ** 7
    g = (1 - np.sqrt(mean_chroma7 / (mean_chroma7 + 25**7))) / 2
    a1_prime = (1 + g) * a1
    a2_prime = (1 + g) * a2
    c1_prime = np.hypot(a1_prime, b1)
    c2_prime = np.hypot(a2_prime, b2)
    h1_prime = np.where(c1_prime == 0, 0, np.mod(np.degrees(np.arctan2(b1, a1_prime)), 360))
    h2_prime = np.where(c2_prime == 0, 0, np.mod(np.degrees(np.arctan2(b2, a2_prime)), 360))

    both_chromatic = (c1_prime != 0) & (c2_prime != 0)
    hue_difference = h2_prime - h1_prime
    # Opposite hues can round just past 180 degrees in atan2/degrees.
    crosses_half_turn = np.abs(hue_difference) > 180 + 1e-12
    wrapped_difference = hue_difference - np.copysign(360, hue_difference)
    delta_hue = np.where(
        both_chromatic, np.where(crosses_half_turn, wrapped_difference, hue_difference), 0
    )
    delta_h = 2 * np.sqrt(c1_prime * c2_prime) * np.sin(np.radians(delta_hue / 2))

    mean_l = (l1 + l2) / 2
    mean_c = (c1_prime + c2_prime) / 2
    hue_sum = h1_prime + h2_prime
    adjusted_sum = hue_sum + np.where(hue_sum < 360, 360, -360)
    mean_hue = np.where(
        both_chromatic, np.where(crosses_half_turn, adjusted_sum, hue_sum) / 2, hue_sum
    )

    t = (
        1
        - 0.17 * np.cos(np.radians(mean_hue - 30))
        + 0.24 * np.cos(np.radians(2 * mean_hue))
        + 0.32 * np.cos(np.radians(3 * mean_hue + 6))
        - 0.20 * np.cos(np.radians(4 * mean_hue - 63))
    )
    lightness_offset2 = (mean_l - 50) ** 2
    s_l = 1 + 0.015 * lightness_offset2 / np.sqrt(20 + lightness_offset2)
    s_c = 1 + 0.045 * mean_c
    s_h = 1 + 0.015 * mean_c * t
    delta_theta = 30 * np.exp(-((mean_hue - 275) / 25) ** 2)
    mean_c7 = mean_c**7
    r_t = -2 * np.sqrt(mean_c7 / (mean_c7 + 25**7)) * np.sin(np.radians(2 * delta_theta))

    lightness = (l2 - l1) / s_l
    chroma = (c2_prime - c1_prime) / s_c
    hue = delta_h / s_h
    return np.sqrt(lightness**2 + chroma**2 + hue**2 + r_t * chroma * hue)


@dataclass(frozen=True)
class BeadColor:
    code: str
    name: str
    hex: str
    rgb: tuple[int, int, int]
    lab: tuple[float, float, float]


def _hue_family(color: BeadColor) -> str:
    _, a, b = color.lab
    if a * a + b * b < 8**2:
        return "Neutral"
    hue, _, _ = rgb_to_hsv(*color.rgb)
    family_index = bisect_right(_HUE_BOUNDARIES, hue * 360) % len(_HUE_FAMILIES)
    return _HUE_FAMILIES[family_index]


def _letter_prefix(color: BeadColor) -> str:
    match = re.match(r"[A-Za-z]+", color.code)
    return match.group().upper() if match else "Other"


@dataclass(frozen=True)
class BeadPalette:
    id: str
    brand: str
    product: str
    colors: tuple[BeadColor, ...]
    rgb_array: NDArray[np.uint8] = field(init=False, repr=False, compare=False)
    lab_array: NDArray[np.float64] = field(init=False, repr=False, compare=False)
    code_to_idx: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        rgb = np.array([color.rgb for color in self.colors], dtype=np.uint8).reshape(-1, 3)
        lab = np.array([color.lab for color in self.colors], dtype=np.float64).reshape(-1, 3)
        codes = {color.code: index for index, color in enumerate(self.colors)}
        if len(codes) != len(self.colors):
            raise ValueError(f"Palette {self.id!r} contains duplicate color codes.")
        rgb.setflags(write=False)
        lab.setflags(write=False)
        object.__setattr__(self, "rgb_array", rgb)
        object.__setattr__(self, "lab_array", lab)
        object.__setattr__(self, "code_to_idx", codes)

    def subset(
        self,
        *,
        include_codes: Iterable[str] | None = None,
        exclude_codes: Iterable[str] = (),
    ) -> "BeadPalette":
        """Keep matching codes in palette order, with exclusions taking priority."""
        included = set(self.code_to_idx if include_codes is None else include_codes)
        included.difference_update(exclude_codes)
        colors = tuple(color for color in self.colors if color.code in included)
        return BeadPalette(self.id, self.brand, self.product, colors)

    def match_rgb(self, rgb_array: ArrayLike) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Match sRGB colors on the 0–255 scale, preserving the input shape before RGB."""
        return self._match(rgb_array, rgb=True)

    def match_lab(self, lab_array: ArrayLike) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Return nearest palette indices and Delta E, with ties in palette order."""
        return self._match(lab_array, rgb=False)

    def _match(
        self, values: ArrayLike, *, rgb: bool
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        if not self.colors:
            raise ValueError("Cannot match colors against an empty palette.")
        array = _triplets(values)
        flat = array.reshape(-1, 3)
        indices = np.empty(len(flat), dtype=np.intp)
        delta_e = np.empty(len(flat), dtype=np.float64)
        chunk_size = max(1, _MAX_PAIRS_PER_CHUNK // len(self.colors))
        for start in range(0, len(flat), chunk_size):
            chunk = slice(start, start + chunk_size)
            lab = srgb_to_lab(flat[chunk]) if rgb else flat[chunk]
            distances = ciede2000(lab, self.lab_array)
            best = distances.argmin(axis=1)
            indices[chunk] = best
            delta_e[chunk] = distances[np.arange(len(best)), best]
        return indices.reshape(array.shape[:-1]), delta_e.reshape(array.shape[:-1])

    def group_colors(
        self, by: Literal["hue", "prefix"] = "hue"
    ) -> dict[str, tuple[BeadColor, ...]]:
        """Group by hue family or code prefix, with each group sorted dark to light."""
        if by == "hue":
            group_key = _hue_family
            group_order = ("Neutral", *_HUE_FAMILIES)
        elif by == "prefix":
            group_key = _letter_prefix
            group_order = sorted({_letter_prefix(color) for color in self.colors})
        else:
            raise ValueError(f"Unknown palette grouping: {by!r}.")

        groups: dict[str, list[BeadColor]] = {}
        for color in sorted(self.colors, key=lambda color: (color.lab[0], color.code)):
            groups.setdefault(group_key(color), []).append(color)
        return {name: tuple(groups[name]) for name in group_order if name in groups}


def load_palette(palette_id: str = "mard-221") -> BeadPalette:
    """Load a built-in palette by ID or friendly alias."""
    key = palette_id.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _PALETTE_IDS:
        raise ValueError(f"Unknown palette {palette_id!r}. Choose from {', '.join(_PALETTE_IDS)}.")
    with (get_palettes_dir() / f"{key}.json").open(encoding="utf-8") as source:
        data = json.load(source)

    rows = data["colors"]
    labs = srgb_to_lab([row["rgb"] for row in rows])
    colors = tuple(
        BeadColor(row["code"], row["name"], row["hex"], tuple(row["rgb"]), tuple(lab.tolist()))
        for row, lab in zip(rows, labs, strict=True)
    )
    return BeadPalette(data["id"], data["brand"], data["product"], colors)


def _read_mard_kits() -> dict[int, dict]:
    with (get_palettes_dir() / "mard-kits.json").open(encoding="utf-8") as source:
        return {kit["size"]: kit for kit in json.load(source)["sets"]}


def list_mard_kits() -> list[int]:
    """Return the available MARD kit sizes in ascending order."""
    return sorted(_read_mard_kits())


def load_mard_kit(size: int) -> BeadPalette:
    """Load the colors of a retail kit from its declared MARD palette."""
    kits = _read_mard_kits()
    if size not in kits:
        available = ", ".join(map(str, sorted(kits)))
        raise ValueError(f"Unknown MARD kit size {size!r}. Available sizes: {available}.")
    kit = kits[size]
    palette = load_palette(kit["palette"])
    if kit["codes"] != "all":
        palette = palette.subset(include_codes=kit["codes"])
    if len(palette.colors) != size:
        raise ValueError(f"MARD kit {size} does not define {size} distinct palette colors.")
    return palette
