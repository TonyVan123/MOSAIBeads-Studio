import json
from collections import Counter
from dataclasses import fields
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import mosaibeads.api.app as api_app
from mosaibeads.api.app import create_app
from mosaibeads.core import PatternMetrics
from mosaibeads.core.preprocess import has_neural_bg_remover
from mosaibeads.palettes import list_mard_kits, load_mard_kit, load_palette


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert response.json() == {
        "status": "ok",
        "version": "0.1.0",
        "capabilities": {"neural_bg_remover": has_neural_bg_remover(), "face_detector": True},
    }


def test_palettes(client):
    response = client.get("/api/palettes")
    assert response.status_code == 200
    data = response.json()
    assert len(data["palettes"]) == 5
    assert {palette["id"] for palette in data["palettes"]} == {
        "mard-221", "mard-291", "perler-midi", "hama-midi", "artkal-s",
    }
    for summary in data["palettes"]:
        palette = load_palette(summary["id"])
        assert summary == {
            "id": palette.id, "brand": palette.brand, "product": palette.product,
            "count": len(palette.colors),
        }
    assert data["mard_kits"] == list_mard_kits()


@pytest.mark.parametrize("kit_size", [None, 48])
def test_mard_palette(client, kit_size):
    params = {"kit_size": kit_size} if kit_size is not None else {}
    response = client.get("/api/palettes/mard-221", params=params)
    assert response.status_code == 200
    data = response.json()
    expected = load_mard_kit(kit_size) if kit_size is not None else load_palette("mard-221")
    assert data["id"] == expected.id
    assert data["count"] == len(data["colors"]) == len(expected.colors)
    first = expected.colors[0]
    assert data["colors"][0] == {
        "code": first.code, "name": first.name, "hex": first.hex, "rgb": list(first.rgb)
    }
    for grouping in ("hue", "prefix"):
        assert data[f"groups_by_{grouping}"] == {
            key: [color.code for color in colors]
            for key, colors in expected.group_colors(grouping).items()
        }


@pytest.mark.parametrize("path", [
    "/api/palettes/invalid",
    "/api/palettes/mard-221?kit_size=47",
    "/api/palettes/mard-221?kit_size=invalid",
])
def test_invalid_palette_or_kit(client, path):
    assert client.get(path).status_code == 400


def test_samples(client):
    response = client.get("/api/samples")
    assert response.status_code == 200
    samples = response.json()
    assert {item["filename"]: item["recommended_type"] for item in samples} == {
        "anime_wikipetan.png": "anime",
        "landscape_moraine.jpg": "landscape",
        "logo_tux.png": "logo",
        "pet_chelsea.png": "pet",
        "portrait_astronaut.png": "portrait",
    }
    assert all(sample["label"] for sample in samples)
    image = client.get("/api/samples/logo_tux.png")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    with Image.open(BytesIO(image.content)) as png:
        assert png.format == "PNG"
        png.verify()


@pytest.mark.parametrize("name", ["../pyproject.toml", "..%2Fpyproject.toml", "..%5Cpyproject.toml"])
def test_sample_path_traversal(client, name):
    assert client.get(f"/api/samples/{name}").status_code in (400, 404)


def test_convert_sample(client):
    response = client.post("/api/convert", data={"sample_name": "portrait_astronaut.png"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["metadata"]["detected_faces"] == 1
    assert result["metadata"]["source_size"] == [512, 512]
    assert set(result["metadata"]) >= {"source_size", "detected_faces", "delta_e_mean", "resolved_params"}
    assert (result["width"], result["height"]) == (48, 48)
    assert result["palette_id"] == "mard-221"
    assert result["palette_brand"] and result["palette_product"]
    assert len(result["grid_codes"]) == result["height"]
    assert all(len(row) == result["width"] for row in result["grid_codes"])
    counts = Counter(code for row in result["grid_codes"] for code in row if code is not None)
    assert counts and result["counts"] == counts
    assert result["total_beads"] == counts.total()
    assert result["used_color_count"] == len(counts)
    assert [(color["count"], color["code"]) for color in result["used_colors"]] == [
        (count, code) for code, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    for color in result["used_colors"]:
        assert set(color) == {"code", "name", "hex", "rgb", "count", "ratio"}
        assert color["ratio"] == pytest.approx(color["count"] / result["total_beads"])
    assert set(result["metrics"]) == {field.name for field in fields(PatternMetrics)}
    assert result["metrics"]["total_beads"] == result["total_beads"]
    assert result["metrics"]["color_count"] == result["used_color_count"]


def test_convert_upload_with_config(client):
    first, second = load_palette("mard-221").colors[:2]
    image = Image.new("RGBA", (4, 4), (*first.rgb, 255))
    image.putpixel((0, 0), (0, 0, 0, 0))
    config = {
        "target_width": 4,
        "target_height": 4,
        "include_codes": [first.code, second.code],
        "exclude_codes": [first.code],
        "bg_color": [12, 34, 56],
    }
    with BytesIO() as buf:
        image.save(buf, format="PNG")
        buf.seek(0)
        response = client.post(
            "/api/convert",
            files={"file": ("tiny.png", buf, "image/png")},
            data={"config_json": json.dumps(config)},
        )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["counts"] == {second.code: 15}
    assert result["grid_codes"][0] == [None, second.code, second.code, second.code]
    assert result["metadata"]["detected_faces"] == 0


@pytest.mark.parametrize("data", [
    {},
    {"sample_name": "missing.png"},
    {"sample_name": "../pyproject.toml"},
    {"sample_name": "logo_tux.png", "config_json": "{"},
    {"sample_name": "logo_tux.png", "config_json": "[]"},
    {"sample_name": "logo_tux.png", "config_json": '{"target_width": "4"}'},
    {"sample_name": "logo_tux.png", "config_json": '{"unknown_field": true}'},
])
def test_convert_invalid_form(client, data):
    assert client.post("/api/convert", data=data).status_code == 400


def test_convert_invalid_image(client):
    response = client.post("/api/convert", files={"file": ("bad.png", b"bad", "image/png")})
    assert response.status_code == 400


def test_preview_png(client):
    first, second = load_palette("mard-221").colors[:2]
    request = {
        "width": 3, "height": 2, "palette_id": "mard-221", "cell_size": 20,
        "grid_codes": [[first.code, None, second.code], [None, first.code, second.code]],
    }
    response = client.post("/api/preview/png", json=request)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    with Image.open(BytesIO(response.content)) as image:
        assert image.format == "PNG"
        assert image.size == (60, 40)
        assert image.getpixel((1, 1)) == first.rgb
        assert image.getpixel((21, 1)) == (248, 250, 252)
        assert image.getpixel((20, 1)) != (248, 250, 252)
        assert len(image.crop((1, 1, 19, 19)).getcolors()) > 1

    request.update(cell_size=8, draw_grid=False, bg_rgb=[1, 2, 3])
    response = client.post("/api/preview/png", json=request)
    assert response.status_code == 200
    with Image.open(BytesIO(response.content)) as image:
        assert image.size == (24, 16)
        assert image.crop((0, 0, 8, 8)).getcolors() == [(64, first.rgb)]
        assert image.getpixel((8, 0)) == (1, 2, 3)


def test_static_frontend_preserves_api_routes(monkeypatch):
    with TemporaryDirectory() as directory:
        dist = Path(directory)
        (dist / "index.html").write_text("<!doctype html><title>MOSAIBeads</title>", encoding="utf-8")
        (dist / "main.js").write_text("export {};", encoding="utf-8")
        monkeypatch.setattr(api_app, "get_frontend_dist_dir", lambda: dist)
        with TestClient(create_app()) as client:
            assert client.get("/").text == client.get("/convert/review").text
            assert "MOSAIBeads" in client.get("/").text
            assert client.get("/main.js").text == "export {};"
            assert client.get("/missing.js").status_code == 404
            assert client.get("/api/health").json()["status"] == "ok"
            assert client.get("/api/missing").status_code == 404
