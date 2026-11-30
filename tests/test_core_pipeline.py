from collections import Counter

import numpy as np
import pytest
from PIL import Image

from mosaibeads.core import (
    ConvertConfig,
    cleanup_orphan_beads,
    convert_baseline,
    convert_image,
    quantize_to_palette,
    resolve_preset,
    select_limited_palette,
)
from mosaibeads.palettes import BeadColor, BeadPalette, load_mard_kit, srgb_to_lab
from mosaibeads.paths import get_project_root

SAMPLES = get_project_root() / "assets" / "samples"


def gray_palette(*levels):
    return BeadPalette(
        "test", "Test", "Grayscale", tuple(
            BeadColor(str(level), str(level), f"#{level:02x}" + f"{level:02x}" * 2,
                      (level,) * 3, tuple(srgb_to_lab([level] * 3)))
            for level in levels
        ),
    )


def test_limited_palette_keeps_salient_black_and_merges_midtones():
    palette = gray_palette(0, 105, 112, 235)
    values = np.repeat([0, 105, 112, 235], [2, 40, 40, 14]).reshape(8, 12)
    rgb = np.repeat(values[..., None], 3, axis=-1)
    mask = np.ones(values.shape, dtype=bool)
    lab = srgb_to_lab(rgb)
    saliency = (values == 0).astype(float)

    active = select_limited_palette(lab, mask, saliency, palette, 3)
    assert len(active.colors) == 3
    assert {"0", "235"} < set(active.code_to_idx)
    assert len(active.code_to_idx.keys() & {"105", "112"}) == 1
    assert "0" not in select_limited_palette(lab, mask, np.zeros_like(saliency), palette, 3).code_to_idx
    assert select_limited_palette(lab, mask, saliency, palette, 4) is palette
    assert select_limited_palette(lab, mask, saliency, palette, None) is palette

    indices, _, matched_palette = quantize_to_palette(rgb, mask, saliency, palette, max_colors=3)
    assert matched_palette == active
    assert np.all(indices[values == 0] == active.code_to_idx["0"])


@pytest.mark.parametrize("mode", ["none", "bayer", "floyd_steinberg"])
def test_quantization_modes_preserve_background_and_color_cap(mode):
    palette = gray_palette(96, 128)
    rgb = np.full((4, 4, 3), 108, dtype=np.uint8)
    mask = np.ones((4, 4), dtype=bool)
    mask[1, 1] = False
    saliency = np.zeros(mask.shape)

    indices, delta_e, active = quantize_to_palette(
        rgb, mask, saliency, palette, dithering=mode, dither_strength=1,
    )
    assert active is palette
    assert indices.dtype == np.intp and delta_e.dtype == np.float64
    assert indices[1, 1] == -1 and delta_e[1, 1] == 0
    assert np.isfinite(delta_e).all() and (delta_e >= 0).all()
    expected_colors = {0} if mode == "none" else {0, 1}
    assert set(indices[mask]) == expected_colors

    direct, distances = palette.match_rgb(rgb[mask])
    undithered, undithered_distances, _ = quantize_to_palette(rgb, mask, saliency, palette, dithering=mode)
    np.testing.assert_array_equal(undithered[mask], direct)
    np.testing.assert_allclose(undithered_distances[mask], distances)
    limited, _, limited_palette = quantize_to_palette(
        rgb, mask, saliency, palette, max_colors=1, dithering=mode, dither_strength=1,
    )
    assert np.unique(limited[mask]).size == 1
    assert len(limited_palette.colors) == (2 if mode == "none" else 1)


@pytest.mark.parametrize("pupil_saliency", [0.4, 0.95])
def test_cleanup_removes_speckle_and_keeps_pupil(pupil_saliency):
    palette = gray_palette(0, 200, 210)
    indices = np.ones((5, 6), dtype=np.intp)
    indices[1, 1] = 2
    indices[3, 3] = 0
    indices[0, 0] = -1
    mask = indices >= 0
    saliency = np.zeros(indices.shape)
    saliency[3, 3] = pupil_saliency
    edges = np.zeros(indices.shape)

    cleaned = cleanup_orphan_beads(indices, mask, saliency, edges, palette)
    expected = indices.copy()
    expected[1, 1] = 1
    np.testing.assert_array_equal(cleaned, expected)
    assert indices[1, 1] == 2
    disabled = cleanup_orphan_beads(indices, mask, saliency, edges, palette, strength=0)
    np.testing.assert_array_equal(disabled, indices)
    assert not np.shares_memory(disabled, indices)


def test_cleanup_size_threshold_and_diagonal_fallback():
    indices = np.array([[0, 0, -1], [-1, -1, 1], [-1, -1, 1]], dtype=np.intp)
    mask = indices >= 0
    saliency = np.zeros(mask.shape)
    edges = np.zeros(mask.shape)
    edges[2, 2] = 1
    palette = gray_palette(100, 110)

    np.testing.assert_array_equal(cleanup_orphan_beads(indices, mask, saliency, edges, palette), indices)
    cleaned = cleanup_orphan_beads(indices, mask, saliency, edges, palette, strength=0.7)
    np.testing.assert_array_equal(cleaned, np.where(mask, 1, -1))


@pytest.mark.parametrize(("name", "image_type"), [
    ("portrait_astronaut.png", "portrait"),
    ("pet_chelsea.png", "pet"),
    ("anime_wikipetan.png", "anime"),
    ("logo_tux.png", "logo"),
])
def test_sample_conversion_and_baselines(name, image_type):
    source = SAMPLES / name
    options = dict(target_width=24, target_height=20, max_colors=8)
    pattern = convert_image(source, ConvertConfig(image_type=image_type, **options))
    patterns = [pattern, *(
        convert_baseline(source, method=method, **options) for method in ("box_rgb", "bilinear_ciede2000")
    )]
    assert pattern.metadata["resolved_params"] == resolve_preset(image_type)
    assert np.isfinite(pattern.metadata["delta_e_mean"])
    with Image.open(source) as image:
        assert pattern.metadata["source_size"] == image.size

    for result in patterns:
        assert (result.width, result.height) == (24, 20)
        assert result.grid_rgb.shape == (20, 24, 3) and result.grid_rgb.dtype == np.uint8
        assert result.grid_indices.shape == result.mask.shape == (20, 24)
        assert result.mask.dtype == np.bool_ and result.grid_indices.dtype == np.intp
        assert 0 < result.used_color_count() <= 8
        assert result.total_beads() == result.mask.sum()
        assert list(result.counts) == sorted(result.counts)
        assert result.counts == Counter(code for row in result.grid_codes for code in row if code is not None)
        assert (result.grid_indices[~result.mask] == -1).all()
        np.testing.assert_array_equal(
            result.grid_rgb[result.mask], result.palette.rgb_array[result.grid_indices[result.mask]],
        )

        background = (7, 8, 9)
        preview = result.render_preview(3, draw_grid=False, bg_rgb=background)
        assert preview.shape == (60, 72, 3) and preview.dtype == np.uint8
        cells = result.grid_rgb.copy()
        cells[~result.mask] = background
        np.testing.assert_array_equal(preview, cells.repeat(3, axis=0).repeat(3, axis=1))
        assert np.any(result.render_preview(3, bg_rgb=background) != preview)


def test_config_overrides_and_kit_filters():
    kit = load_mard_kit(24)
    first, second = kit.colors[:2]
    source = np.full((4, 4, 3), first.rgb, dtype=np.uint8)
    config = ConvertConfig(
        mard_kit_size=24, include_codes=(first.code, second.code), exclude_codes=(first.code,),
        target_width=4, image_type="landscape", lambda_dpid=0.0, dither_strength=0.0, cleanup_strength=0.0,
    )
    pattern = convert_image(source, config)
    assert pattern.palette.colors == (second,)
    assert pattern.counts == {second.code: 16}
    assert pattern.metadata["resolved_params"] == {
        **resolve_preset("landscape"), "lambda_dpid": 0.0, "dither_strength": 0.0, "cleanup_strength": 0.0,
    }


def test_fully_transparent_source_produces_empty_patterns():
    source = np.zeros((4, 4, 4), dtype=np.uint8)
    for result in (convert_image(source, ConvertConfig(target_width=4)), convert_baseline(source, target_width=4)):
        assert not result.mask.any()
        assert result.total_beads() == result.used_color_count() == 0
        assert (result.grid_indices == -1).all()
        assert result.grid_codes == [[None] * 4 for _ in range(4)]
