import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from mosaibeads.palettes import (
    ciede2000,
    lab_to_srgb,
    list_mard_kits,
    load_mard_kit,
    load_palette,
    srgb_to_lab,
)
from mosaibeads.paths import get_data_dir, get_palettes_dir, get_project_root


@pytest.mark.parametrize(
    ("palette_id", "count"),
    [
        ("mard-221", 221),
        ("mard-291", 291),
        ("perler-midi", 103),
        ("hama-midi", 92),
        ("artkal-s", 199),
    ],
)
def test_builtin_palettes(palette_id, count):
    palette = load_palette(palette_id)
    assert palette.id == palette_id
    assert palette.brand and palette.product
    assert len(palette.colors) == count
    assert palette.code_to_idx == {color.code: i for i, color in enumerate(palette.colors)}
    assert len(palette.code_to_idx) == count
    assert palette.rgb_array.shape == palette.lab_array.shape == (count, 3)
    assert palette.rgb_array.dtype == np.uint8
    assert np.isfinite(palette.lab_array).all()


@pytest.mark.parametrize(
    ("alias", "palette_id"),
    [(" MARD ", "mard-221"), ("perler", "perler-midi"), ("hama", "hama-midi"), ("artkal", "artkal-s")],
)
def test_palette_aliases(alias, palette_id):
    assert load_palette(alias).id == palette_id


def test_unknown_palette():
    with pytest.raises(ValueError, match="Unknown palette"):
        load_palette("missing")


def test_default_palette_and_kit_list():
    assert load_palette().id == "mard-221"
    assert list_mard_kits() == [24, 48, 72, 96, 120, 144, 168, 192, 216, 221, 240, 264]


@pytest.mark.parametrize(
    "size", [24, 48, 72, 96, 120, 144, 168, 192, 216, 221, 240, 264]
)
def test_mard_kits(size):
    with (get_palettes_dir() / "mard-kits.json").open(encoding="utf-8") as source:
        kit = next(kit for kit in json.load(source)["sets"] if kit["size"] == size)

    palette = load_mard_kit(size)
    assert palette.id == ("mard-291" if size > 221 else "mard-221")
    assert len(palette.colors) == len(palette.code_to_idx) == size
    if size == 221:
        assert palette == load_palette()
    else:
        assert set(palette.code_to_idx) == set(kit["codes"])


def test_unknown_kit():
    with pytest.raises(ValueError, match="Unknown MARD kit size"):
        load_mard_kit(25)


def test_subset_include_exclude_and_index_alignment():
    palette = load_palette()
    smaller = palette.subset(include_codes=["A3", "A2", "A1"], exclude_codes=["A2"])
    assert smaller.code_to_idx == {"A1": 0, "A3": 1}
    np.testing.assert_array_equal(smaller.rgb_array, palette.rgb_array[[0, 2]])
    np.testing.assert_array_equal(smaller.lab_array, palette.lab_array[[0, 2]])

    without_a1 = palette.subset(exclude_codes=["A1"])
    assert "A1" not in without_a1.code_to_idx
    assert without_a1.code_to_idx["A2"] == 0
    assert len(without_a1.colors) == len(palette.colors) - 1
    assert "A1" in palette.code_to_idx


def test_empty_subset():
    empty = load_palette().subset(include_codes=[])
    assert empty.lab_array.shape == empty.rgb_array.shape == (0, 3)
    with pytest.raises(ValueError, match="empty palette"):
        empty.match_lab([50, 0, 0])


SHARMA_PAIRS = [
    # Sharma, Wu, and Dalal (2005), Table 1. Cases 9–15 straddle the hue discontinuity.
    (1, (50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
    (2, (50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
    (3, (50, 2.8361, -74.0200), (50, 0, -82.7485), 3.4412),
    (7, (50, 0, 0), (50, -1, 2), 2.3669),
    (8, (50, -1, 2), (50, 0, 0), 2.3669),
    (9, (50, 2.49, -0.0010), (50, -2.49, 0.0009), 7.1792),
    (10, (50, 2.49, -0.0010), (50, -2.49, 0.0010), 7.1792),
    (11, (50, 2.49, -0.0010), (50, -2.49, 0.0011), 7.2195),
    (13, (50, -0.0010, 2.49), (50, 0.0009, -2.49), 4.8045),
    (14, (50, -0.0010, 2.49), (50, 0.0010, -2.49), 4.8045),
    (15, (50, -0.0010, 2.49), (50, 0.0011, -2.49), 4.7461),
    (17, (50, 2.5, 0), (73, 25, -18), 27.1492),
    (18, (50, 2.5, 0), (61, -5, 29), 22.8977),
]


@pytest.mark.parametrize(
    ("case", "first", "second", "expected"),
    SHARMA_PAIRS,
    ids=[f"table-1-pair-{case}" for case, *_ in SHARMA_PAIRS],
)
def test_ciede2000_table_1(case, first, second, expected):
    assert ciede2000(first, second) == pytest.approx(expected, abs=1e-4)
    assert ciede2000(second, first) == pytest.approx(expected, abs=1e-4)


def test_ciede2000_broadcasting_and_distance_matrix():
    first = np.array([row[1] for row in SHARMA_PAIRS])
    second = np.array([row[2] for row in SHARMA_PAIRS])
    expected = np.array([row[3] for row in SHARMA_PAIRS])

    matrix = ciede2000(first, second)
    assert matrix.shape == (len(first), len(second))
    np.testing.assert_allclose(matrix.diagonal(), expected, rtol=0, atol=1e-4)
    np.testing.assert_allclose(ciede2000(first, second, pairwise=False), matrix.diagonal())
    np.testing.assert_allclose(ciede2000(first[:, None, :], second[None, :4, :]), matrix[:, :4])
    np.testing.assert_allclose(ciede2000(first, second[0]), matrix[:, 0])
    assert ciede2000(first, second[:4]).shape == (len(first), 4)


def test_d65_reference_colors():
    rgb = [[0, 0, 0], [255, 255, 255], [255, 0, 0]]
    lab = [[0, 0, 0], [100, 0, 0], [53.2408, 80.0925, 67.2032]]
    np.testing.assert_allclose(srgb_to_lab(rgb), lab, rtol=0, atol=1e-4)


def test_srgb_round_trip():
    rng = np.random.default_rng(10)
    rgb = rng.integers(0, 256, (60, 70, 3), dtype=np.uint8)
    restored = lab_to_srgb(srgb_to_lab(rgb))
    assert restored.dtype == np.uint8
    assert np.max(np.abs(restored.astype(int) - rgb)) <= 1
    rgb_near_black = np.repeat(np.arange(20)[:, None], 3, axis=1)
    np.testing.assert_array_equal(lab_to_srgb(srgb_to_lab(rgb_near_black)), rgb_near_black)
    np.testing.assert_array_equal(lab_to_srgb([[-10, 0, 0], [110, 0, 0]]), [[0] * 3, [255] * 3])


def test_match_rgb_exact_matches_and_ties():
    palette = load_palette("mard-291")
    # One RGB is shared by two codes. The first code wins wherever it occurs.
    _, first_idx, inverse = np.unique(
        palette.rgb_array, axis=0, return_index=True, return_inverse=True
    )
    indices, distances = palette.match_rgb(palette.rgb_array)
    np.testing.assert_array_equal(indices, first_idx[inverse])
    np.testing.assert_array_equal(distances, np.zeros_like(distances))
    scalar_idx, scalar_distance = palette.match_rgb(palette.colors[-1].rgb)
    assert scalar_idx == indices[-1]
    assert scalar_distance == 0.0


def test_matching_preserves_shape_across_chunks(monkeypatch):
    import mosaibeads.palettes as palettes

    palette = load_mard_kit(24)
    monkeypatch.setattr(palettes, "_MAX_PAIRS_PER_CHUNK", 2 * len(palette.colors))
    rgb = np.random.default_rng(5).integers(0, 256, (6, 3, 3), dtype=np.uint8)[::2]
    lab = srgb_to_lab(rgb)
    reference = ciede2000(lab.reshape(-1, 3), palette.lab_array)
    expected_indices = reference.argmin(axis=1).reshape(rgb.shape[:2])
    expected_distances = reference.min(axis=1).reshape(rgb.shape[:2])
    for values, match in [(rgb, palette.match_rgb), (lab, palette.match_lab)]:
        indices, distances = match(values)
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_allclose(distances, expected_distances)


def test_empty_query_preserves_shape():
    indices, distances = load_palette().match_rgb(np.empty((2, 0, 3)))
    assert indices.shape == distances.shape == (2, 0)


@pytest.mark.parametrize("by", ["hue", "prefix"])
def test_grouping_is_complete_and_sorted(by):
    palette = load_palette("mard-291")
    groups = palette.group_colors(by)
    assert sorted(color.code for colors in groups.values() for color in colors) == sorted(
        palette.code_to_idx
    )
    for colors in groups.values():
        lightness = [color.lab[0] for color in colors]
        assert lightness == sorted(lightness)
    if by == "prefix":
        assert all(color.code.startswith("ZG") for color in groups["ZG"])
    else:
        assert "Neutral" in groups


def test_resource_paths_use_source_root_independent_of_cwd(monkeypatch, tmp_path):
    repository = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    assert get_project_root() == repository
    assert get_data_dir() == repository / "data"
    assert get_palettes_dir() == repository / "data" / "palettes"
    assert load_palette().id == "mard-221"


def test_resource_paths_use_pyinstaller_root(monkeypatch, tmp_path):
    source = get_palettes_dir() / "mard-221.json"
    destination = tmp_path / "data" / "palettes"
    destination.mkdir(parents=True)
    shutil.copyfile(source, destination / source.name)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert get_project_root() == tmp_path
    assert get_data_dir() == tmp_path / "data"
    assert get_palettes_dir() == destination
    assert len(load_palette().colors) == 221
