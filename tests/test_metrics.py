import numpy as np
import pytest

from mosaibeads.core import ConvertConfig, PatternMetrics, convert_baseline, convert_image, evaluate_pattern
from mosaibeads.palettes import load_palette
from mosaibeads.paths import get_project_root

SAMPLES = get_project_root() / "assets" / "samples"


@pytest.fixture
def two_block_grid():
    colors = load_palette("mard-221").rgb_array
    lightness = colors.sum(axis=1)
    grid = np.empty((16, 16, 3), dtype=np.uint8)
    grid[:, :8] = colors[lightness.argmin()]
    grid[:, 8:] = colors[lightness.argmax()]
    return grid


@pytest.mark.parametrize("two_colors", [False, True])
def test_exact_pattern(two_block_grid, two_colors):
    if not two_colors:
        two_block_grid[:, 8:] = two_block_grid[:, :8]
    source = two_block_grid.repeat(16, axis=0).repeat(16, axis=1)
    pattern = convert_baseline(source, target_width=16)
    metrics = evaluate_pattern(source, pattern)

    expected_colors = 2 if two_colors else 1
    assert isinstance(metrics, PatternMetrics)
    assert metrics.ssim > 0.95
    assert metrics.edge_similarity == pytest.approx(1.0)
    assert metrics.gmsd == pytest.approx(0.0)
    assert metrics.mean_delta_e < 1.0
    assert metrics.salient_delta_e < 1.0
    assert metrics.color_count == expected_colors
    assert metrics.total_beads == 256
    assert metrics.orphan_ratio == 0.0
    assert metrics.fragmentation == expected_colors / 256
    assert metrics.fidelity_score > 95
    assert metrics.craftability_score > 95
    assert metrics.balanced_score > 95


def test_isolated_speckles_reduce_craftability(two_block_grid):
    rng = np.random.default_rng(42)
    candidates = [(y, x) for y in (2, 5, 8, 11, 14) for x in (2, 5, 10, 13)]
    speckled = two_block_grid.copy()
    for index in rng.choice(len(candidates), size=10, replace=False):
        y, x = candidates[index]
        speckled[y, x] = two_block_grid[y, 15 - x]

    clean = evaluate_pattern(two_block_grid, convert_baseline(two_block_grid, target_width=16))
    noisy = evaluate_pattern(two_block_grid, convert_baseline(speckled, target_width=16))
    assert noisy.color_count == clean.color_count == 2
    assert noisy.orphan_ratio == 10 / 256 > clean.orphan_ratio
    assert noisy.fragmentation == 12 / 256 > clean.fragmentation
    assert noisy.craftability_score < clean.craftability_score
    assert noisy.gmsd > clean.gmsd


def test_components_follow_four_way_connectivity_and_ignore_background(two_block_grid):
    source = np.zeros((4, 4, 4), dtype=np.uint8)
    source[..., :3] = two_block_grid[0, 0]
    source[0, 0, 3] = source[1, 1, 3] = source[1, 2, 3] = 255
    metrics = evaluate_pattern(source, convert_baseline(source, target_width=4))

    assert metrics.total_beads == 3
    assert metrics.color_count == 1
    assert metrics.orphan_ratio == 1 / 3
    assert metrics.fragmentation == 2 / 3
    assert metrics.mean_delta_e == pytest.approx(0.0)
    assert metrics.salient_delta_e == pytest.approx(0.0)


def test_ai_scorer_receives_aligned_rgb_and_contributes_to_fidelity(two_block_grid):
    source = two_block_grid[:8]
    pattern = convert_baseline(source, target_width=16)

    def scorer(source_rgb, pattern_rgb):
        assert source_rgb.shape == pattern_rgb.shape == (128, 256, 3)
        assert source_rgb.dtype == pattern_rgb.dtype == np.uint8
        np.testing.assert_array_equal(source_rgb, pattern_rgb)
        return 50

    base = evaluate_pattern(source, pattern)
    scored = evaluate_pattern(source, pattern, ai_scorer=scorer)
    assert base.ai_score is None
    assert scored.ai_score == 50
    assert scored.fidelity_score == pytest.approx(0.8 * base.fidelity_score + 10)
    assert scored.craftability_score == base.craftability_score
    assert scored.balanced_score < base.balanced_score


def test_empty_narrow_pattern():
    source = np.zeros((1, 256, 4), dtype=np.uint8)
    pattern = convert_baseline(source, target_width=16)
    metrics = evaluate_pattern(source, pattern)

    assert metrics.total_beads == metrics.color_count == 0
    assert metrics.orphan_ratio == metrics.fragmentation == 0
    assert metrics.mean_delta_e == metrics.salient_delta_e == 0
    assert metrics.ssim == pytest.approx(1.0)
    assert metrics.edge_similarity == pytest.approx(1.0)
    assert metrics.gmsd == pytest.approx(0.0)


@pytest.mark.parametrize(("name", "image_type"), [
    ("portrait_astronaut.png", "portrait"),
    ("logo_tux.png", "logo"),
])
def test_sample_metrics(name, image_type):
    source = SAMPLES / name
    pattern = convert_image(source, ConvertConfig(target_width=24, max_colors=12, image_type=image_type))
    metrics = evaluate_pattern(source, pattern)

    assert -1 <= metrics.ssim <= 1
    assert 0 <= metrics.edge_similarity <= 1
    assert 0 <= metrics.gmsd <= 0.5
    assert 0 < metrics.mean_delta_e < 100
    assert 0 < metrics.salient_delta_e < 100
    assert 0 <= metrics.orphan_ratio <= metrics.fragmentation <= 1
    assert 0 < metrics.color_count <= 12
    assert metrics.total_beads == pattern.total_beads()
    assert all(0 <= score <= 100 for score in (
        metrics.fidelity_score, metrics.craftability_score, metrics.balanced_score,
    ))
