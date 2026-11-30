from statistics import median
from time import perf_counter

import cv2
import numpy as np
import pytest
from PIL import Image

from mosaibeads.core import preprocess
from mosaibeads.core.downscale import (
    compute_target_size,
    downscale_bilinear,
    downscale_box_average,
    downscale_content_aware,
    downscale_nearest,
    pre_abstract_slic,
)
from mosaibeads.core.preprocess import adjust_image_rgb, extract_foreground_mask, load_image_rgba
from mosaibeads.paths import get_project_root


SAMPLES = get_project_root() / "assets" / "samples"
BOX_ONLY = dict(lambda_dpid=0, alpha_sal=0, alpha_edge=0, alpha_line=0)


def test_load_image_rgba():
    rgb = np.array([[[1, 2, 3], [220, 230, 240]]], dtype=np.uint8)
    expected = np.dstack((rgb, np.full((1, 2), 255, dtype=np.uint8)))
    for source in (rgb, Image.fromarray(rgb), expected):
        loaded = load_image_rgba(source)
        assert loaded.dtype == np.uint8
        np.testing.assert_array_equal(loaded, expected)
    assert load_image_rgba(str(SAMPLES / "portrait_astronaut.png")).shape == (512, 512, 4)
    with pytest.raises(ValueError, match="shape"):
        load_image_rgba(rgb[0])


def test_adjust_image_rgb():
    rgb = np.array([[[24, 128, 232], [64, 64, 64]]], dtype=np.uint8)
    np.testing.assert_array_equal(adjust_image_rgb(rgb), rgb)
    desaturated = adjust_image_rgb(rgb, saturation=0)
    np.testing.assert_array_equal(desaturated[..., 0], desaturated[..., 1])
    np.testing.assert_array_equal(desaturated[..., 1], desaturated[..., 2])
    assert tuple(adjust_image_rgb(rgb, contrast=3)[0, 0]) == (0, 129, 255)
    assert tuple(adjust_image_rgb(rgb, gamma=2)[0, 1]) == (128, 128, 128)


def test_keep_alpha_and_composite():
    rgba = np.array([[[200, 0, 0, 0], [200, 0, 0, 128], [200, 0, 0, 255]]], dtype=np.uint8)
    rgb, mask = extract_foreground_mask(rgba, bg_color=(0, 0, 200))
    np.testing.assert_array_equal(mask, [[False, True, True]])
    np.testing.assert_array_equal(rgb, [[[0, 0, 200], [100, 0, 100], [200, 0, 0]]])
    assert extract_foreground_mask(load_image_rgba(rgb))[1].all()


def subject_image():
    rgba = np.full((24, 24, 4), 255, dtype=np.uint8)
    rgba[..., :3] = 240
    rgba[7:17, 7:17, :3] = (50, 40, 70)
    return rgba


def test_floodfill_only_removes_connected_background_and_transparency():
    rgba = subject_image()
    rgba[10, 10, :3] = 240
    rgba[11, 11, 3] = 0
    _, mask = extract_foreground_mask(rgba, mode="floodfill")
    expected = np.zeros((24, 24), dtype=bool)
    expected[7:17, 7:17] = True
    expected[11, 11] = False
    np.testing.assert_array_equal(mask, expected)


def test_remove_bg_uses_grabcut_without_rembg(monkeypatch):
    monkeypatch.setattr(preprocess, "find_spec", lambda _: None)
    assert not preprocess.has_neural_bg_remover()
    calls = []
    grabcut = cv2.grabCut

    def track_grabcut(*args):
        calls.append(True)
        return grabcut(*args)

    monkeypatch.setattr(cv2, "grabCut", track_grabcut)
    rgba = subject_image()
    _, mask = extract_foreground_mask(rgba, mode="remove_bg")
    assert calls and mask[7:17, 7:17].all() and mask.sum() == 100
    assert not extract_foreground_mask(rgba[:1, :1], mode="remove_bg")[1].any()

    def fail_grabcut(*args):
        raise cv2.error("GrabCut could not fit a model")

    monkeypatch.setattr(cv2, "grabCut", fail_grabcut)
    np.testing.assert_array_equal(extract_foreground_mask(rgba, mode="remove_bg")[1], mask)


@pytest.mark.parametrize("gradient", [False, True])
def test_zero_weights_match_box_average(gradient):
    values = np.full((61, 73), 160, dtype=np.uint8)
    if gradient:
        values = np.add.outer(np.arange(61), 2 * np.arange(73)).astype(np.uint8)
    rgb = np.repeat(values[..., None], 3, axis=2)
    result = downscale_content_aware(rgb, np.ones_like(values, dtype=bool), 13, 17, **BOX_ONLY)
    np.testing.assert_allclose(result.rgb.astype(int), downscale_box_average(rgb, 13, 17), atol=1)
    assert result.mask.all()


def test_masked_box_average_and_coverage_threshold():
    rgb = np.full((5, 10, 3), 250, dtype=np.uint8)
    mask = np.zeros((5, 10), dtype=bool)
    mask[:2, :] = True
    mask[1, 5] = False
    rgb[mask] = 20
    result = downscale_content_aware(rgb, mask, 1, 2, **BOX_ONLY)
    np.testing.assert_array_equal(result.mask, [[True, False]])
    np.testing.assert_array_equal(result.rgb, np.full((1, 2, 3), 20, dtype=np.uint8))


def test_content_aware_preserves_a_two_pixel_dark_cross():
    rgb = np.full((256, 256, 3), 245, dtype=np.uint8)
    rgb[123:125, :] = rgb[:, 123:125] = 15
    result = downscale_content_aware(rgb, np.ones(rgb.shape[:2], dtype=bool), 32, 32)
    box = downscale_box_average(rgb, 32, 32)
    assert result.rgb[15, :12].mean() < box[15, :12].mean() - 65
    assert result.rgb[:12, 15].mean() < box[:12, 15].mean() - 65
    assert result.rgb[0, 0, 0] == box[0, 0, 0]
    assert result.edge_map[15, 0] > 0.5


def test_edge_crispness_removes_gray_halo_at_black_white_boundary():
    rgb = np.full((40, 40, 3), 255, dtype=np.uint8)
    rgb[:, :14] = 0
    mask = np.ones(rgb.shape[:2], dtype=bool)
    mean = downscale_content_aware(rgb, mask, 4, 4, **BOX_ONLY)
    crisp = downscale_content_aware(rgb, mask, 4, 4, edge_crispness=0.9, **BOX_ONLY)

    assert (mean.rgb[:, 1] == 153).all()
    assert (crisp.rgb[:, 1] >= 244).all()
    np.testing.assert_array_equal(crisp.rgb[:, [0, 2, 3]], mean.rgb[:, [0, 2, 3]])


def test_target_sizes_baselines_and_optional_slic():
    assert compute_target_size(100, 200, 40) == (20, 40)
    assert compute_target_size(200, 100, 1) == (8, 4)
    assert compute_target_size(200, 100, 8, 2) == (4, 8)
    rgb = np.random.default_rng(0).integers(0, 256, (32, 40, 3), dtype=np.uint8)
    for downscale in (downscale_box_average, downscale_bilinear, downscale_nearest):
        assert downscale(rgb, 5, 6).shape == (5, 6, 3)
    np.testing.assert_array_equal(pre_abstract_slic(rgb, 5, 6), rgb)
    abstracted = pre_abstract_slic(rgb, 5, 6, strength=1)
    assert abstracted.shape == rgb.shape and abstracted.dtype == np.uint8
    assert np.unique(abstracted.reshape(-1, 3), axis=0).shape[0] < 200


@pytest.mark.parametrize(("filename", "budget"), [
    ("portrait_astronaut.png", 0.15),
    ("logo_tux.png", 0.35),
])
def test_sample_shapes_and_performance(filename, budget):
    rgb, mask = extract_foreground_mask(load_image_rgba(SAMPLES / filename))
    target = compute_target_size(*mask.shape, 48)
    downscale_content_aware(rgb, mask, *target)
    elapsed = []
    for _ in range(3):
        start = perf_counter()
        result = downscale_content_aware(rgb, mask, *target)
        elapsed.append(perf_counter() - start)
    assert median(elapsed) < budget
    assert result.rgb.shape == (*target, 3) and result.rgb.dtype == np.uint8
    assert result.mask.shape == target and result.mask.dtype == np.bool_
    assert result.mask.any() and result.mask.all() == mask.all()
    for feature in (result.saliency, result.edge_map):
        assert feature.shape == target and feature.dtype == np.float32
        assert 0 <= feature.min() < feature.max() <= 1
