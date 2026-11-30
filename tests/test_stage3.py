from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mosaibeads.ai import vision_scorer
from mosaibeads.ai.tuner import TUNABLE_FIELDS, _effective, _variant, tune_image
from mosaibeads.api.app import create_app
from mosaibeads.core import ConvertConfig
from mosaibeads.palettes import load_palette
from mosaibeads.parser.grid_parser import GridGeometry, detect_grid, parse_grid
from mosaibeads.paths import get_parser_samples_dir, get_samples_dir


def test_search_keeps_multiple_locks_and_selects_from_pareto():
    config = ConvertConfig(target_width=32, palette_id="mard-221", image_type="pet", max_colors=20)
    locks = set(TUNABLE_FIELDS) - {"max_colors", "edge_crispness", "cleanup_strength"}
    result = tune_image(get_samples_dir() / "pet_chelsea.png", config, locked_fields=locks)
    assert result.baseline.pattern.config == config
    assert result.coarse_count > 1 and result.final_count > 1
    assert result.frontier_size >= 1
    for candidate in result.recommendations.values():
        assert all(_effective(config, field) == _effective(candidate.pattern.config, field) for field in locks)
        assert candidate.pattern.width == 32
    plans = result.recommendations
    assert plans["balanced"].balance_score >= result.baseline.balance_score
    assert plans["fidelity"].metrics.fidelity_score >= plans["balanced"].metrics.fidelity_score
    assert plans["craftability"].craft_score >= plans["balanced"].craft_score


def test_lock_freezes_preset_value_when_type_changes():
    base = ConvertConfig(image_type="portrait", target_width=48)
    fields = frozenset({"lambda_dpid", "face_protect", "target_width", "dithering"})
    trial = _variant(base, base, fields, {"image_type": "landscape", "target_width": 90})
    assert trial.image_type == "landscape"
    assert trial.target_width == 48
    for field in fields:
        assert _effective(trial, field) == _effective(base, field)


def test_learned_metrics_are_consistent_if_an_ai_run_fails(monkeypatch):
    calls = 0

    def scorer(_reference, _preview):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("CUDA unavailable")
        return 90

    monkeypatch.setattr(vision_scorer, "_load_model", lambda *_: ("cuda", scorer))
    selected = vision_scorer.create_vision_scorer("lpips")
    source = get_samples_dir() / "logo_tux.png"
    config = ConvertConfig(target_width=18, image_type="logo", max_colors=14)
    result = tune_image(source, config, locked_fields=set(TUNABLE_FIELDS) - {"max_colors"}, scorer=selected)
    assert calls == 2
    assert selected.status.engine == "math"
    assert selected.status.reason == "inference_failed"
    assert result.baseline.metrics.ai_score is None
    assert all(item.metrics.ai_score is None for item in result.recommendations.values())


def test_missing_ai_dependency_and_weights_have_a_math_fallback(monkeypatch):
    def unavailable(engine, _location, _quick_gelu):
        if engine == "lpips":
            raise ImportError("lpips")
        raise FileNotFoundError(engine)

    monkeypatch.setattr(vision_scorer, "_load_model", unavailable)
    assert vision_scorer.create_vision_scorer("math").status.reason is None
    assert vision_scorer.create_vision_scorer("lpips").status.reason == "not_installed"
    scorer = vision_scorer.create_vision_scorer("auto")
    assert not scorer.enabled
    assert scorer.status.engine == "math" and scorer.status.reason == "weights_unavailable"


def _reference_board(mode):
    """Create a measured fractional lattice with known codes and optical artifacts."""
    geometry = GridGeometry(14, 12, 9.35, 8.2, 12.4, 12.8)
    palette = load_palette()
    codes = ("A10", "B12", "C7", "H7", "H13")
    colors = np.array([palette.colors[palette.code_to_idx[code]].rgb for code in codes])
    expected_ids = np.random.default_rng(419).integers(0, len(codes), (geometry.rows, geometry.cols))
    y, x = np.mgrid[:171, :188]
    u = (x + 0.5 - geometry.offset_x) / geometry.pitch_x
    v = (y + 0.5 - geometry.offset_y) / geometry.pitch_y
    col, row = np.floor(u).astype(int), np.floor(v).astype(int)
    interior = (col >= 0) & (col < geometry.cols) & (row >= 0) & (row < geometry.rows)
    rgb = np.full((*x.shape, 3), 246, dtype=np.float64)
    rgb[interior] = colors[expected_ids[row[interior], col[interior]]]
    fx, fy = u - col - 0.5, v - row - 0.5
    if mode == "flat":
        rgb[interior & ((abs(fx) > 0.46) | (abs(fy) > 0.46))] *= 0.57
    else:
        radius = np.hypot(fx, fy)
        rgb[interior & (radius > 0.48)] = [31, 31, 32]
        rgb[interior & (radius < 0.18)] *= 0.10
        highlight = interior & (np.hypot(fx + 0.22, fy + 0.25) < 0.11)
        rgb[highlight] = (rgb[highlight] + 255 * 2) / 3
    alpha = np.where(interior, 255, 0)
    return np.dstack((rgb, alpha)).astype(np.uint8), np.array(codes)[expected_ids], geometry


@pytest.mark.parametrize("mode", ["flat", "beads"])
def test_recovers_fractional_grid_and_known_cells(mode):
    image, expected, geometry = _reference_board(mode)
    found = detect_grid(image, mode)
    assert (found.grid.cols, found.grid.rows) == (geometry.cols, geometry.rows)
    assert found.grid.pitch_x == pytest.approx(geometry.pitch_x, abs=0.25)
    assert found.grid.pitch_y == pytest.approx(geometry.pitch_y, abs=0.25)
    assert found.grid.offset_x == pytest.approx(geometry.offset_x, abs=1.8)
    assert found.grid.offset_y == pytest.approx(geometry.offset_y, abs=1.8)
    parsed = parse_grid(image, mode, found.grid)
    assert np.mean(np.array(parsed.pattern.grid_codes) == expected) >= 0.99
    assert parsed.pattern.total_beads() == expected.size
    assert parsed.reference.width == round(found.grid.cols * found.grid.pitch_x)
    with pytest.raises(ValueError, match="extends beyond"):
        parse_grid(image, mode, replace(found.grid, offset_x=1000))
    with pytest.raises(ValueError, match="outside the supported range"):
        parse_grid(image, mode, replace(found.grid, cols=1, pitch_x=1e12, offset_x=-5e11))


@pytest.mark.parametrize(
    ("filename", "mode", "cols", "rows", "offset_x", "offset_y", "pitch_x", "pitch_y", "max_colors"),
    [
        ("flat_fox.png", "flat", 32, 31, 19, 19, 39.2, 37.55, 12),
        ("beads_koi.png", "beads", 33, 33, 16, 15, 36.6, 36.65, 12),
    ],
)
def test_generated_regression_images(filename, mode, cols, rows, offset_x, offset_y, pitch_x, pitch_y, max_colors):
    path = get_parser_samples_dir() / filename
    found = detect_grid(path, mode)
    assert (found.grid.cols, found.grid.rows) == (cols, rows)
    assert found.grid.offset_x == pytest.approx(offset_x, abs=3)
    assert found.grid.offset_y == pytest.approx(offset_y, abs=3)
    assert found.grid.pitch_x == pytest.approx(pitch_x, abs=0.3)
    assert found.grid.pitch_y == pytest.approx(pitch_y, abs=0.3)
    result = parse_grid(path, mode, found.grid)
    assert 4 <= result.pattern.used_color_count() <= max_colors
    assert result.pattern.total_beads() == cols * rows


def test_rejects_uniform_image():
    with pytest.raises(ValueError, match="No clear regular grid"):
        detect_grid(np.zeros((80, 80, 3), dtype=np.uint8), "flat")


def test_stage3_api_tuning_and_parser_round_trip():
    import json

    client = TestClient(create_app())
    result = client.post("/api/tune", data={
        "sample_name": "logo_tux.png",
        "config_json": '{"target_width": 24, "image_type": "logo"}',
        "locked_fields": json.dumps(list(TUNABLE_FIELDS)),
    })
    assert result.status_code == 200, result.text
    body = result.json()
    assert set(body["recommendations"]) == {"fidelity", "balanced", "craftability"}
    assert body["final_count"] == 1 and body["scoring"]["engine"] == "math"
    assert body["recommendations"]["balanced"]["pattern"]["width"] == 24
    bad = client.post("/api/tune", data={"sample_name": "logo_tux.png", "locked_fields": '["typo"]'})
    assert bad.status_code == 400

    samples = client.get("/api/grid/samples").json()
    assert {sample["parser_mode"] for sample in samples} == {"flat", "beads"}
    detected = client.post("/api/grid/detect", data={"sample_name": "flat_fox.png", "mode": "flat"})
    assert detected.status_code == 200, detected.text
    grid = detected.json()["grid"]
    grid["cols"] -= 1
    grid["offset_x"] += grid["pitch_x"]
    with (get_parser_samples_dir() / "flat_fox.png").open("rb") as sample:
        parsed = client.post(
            "/api/grid/parse", data={"mode": "flat", "grid_json": json.dumps(grid), "config_json": '{"palette_id":"perler-midi"}'},
            files={"file": ("fox.png", sample, "image/png")},
        )
    assert parsed.status_code == 200, parsed.text
    pattern = parsed.json()
    assert pattern["width"] == 31 and pattern["palette_id"] == "perler-midi"
    codes = set(load_palette("perler-midi").code_to_idx)
    assert all(item["code"] in codes for item in pattern["used_colors"])
    preview = client.post("/api/preview/png", json={
        field: pattern[field] for field in ("width", "height", "palette_id", "grid_codes")
    })
    assert preview.status_code == 200 and preview.content.startswith(b"\x89PNG")
