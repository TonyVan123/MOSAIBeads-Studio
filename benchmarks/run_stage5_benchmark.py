"""Run the final benchmark from source, or check a running portable server over HTTP."""

import argparse
import csv
import json
import subprocess
import sys
from io import BytesIO, StringIO
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from mosaibeads.api.app import create_app
from mosaibeads.palettes import ciede2000, load_palette, srgb_to_lab
from mosaibeads.paths import get_project_root

ROOT = get_project_root()
OUTPUT = ROOT / "benchmarks/outputs/stage5"
AXIS = (3, 8, 13, 18, 23, 28)  # fixed one-based rows and columns
# Visual labels read from source cells using the independently measured grid in STAGE3.md.
# Combine ivory and near-white into one light-neutral family.
SAMPLES = {
    "flat_fox.png": ("flat", (32, 31), ("LLLLLL", "LLLLLL", "GGOLGG", "LOOOOL", "LLOOOL", "LLLOLL")),
    "beads_koi.png": ("beads", (33, 33), ("BBLBBL", "LLLBOL", "BBBOKL", "BLOOBL", "BOLKLB", "BLLBBB")),
}
SWATCHES = {"L": (250, 245, 226), "G": (0, 95, 40), "O": (248, 108, 15),
            "B": (0, 117, 221), "K": (30, 28, 29)}


def post(client, route, **kwargs):
    response = client.post("/api/" + route, **kwargs)
    response.raise_for_status()
    return response


def grid_payload(pattern):
    return {k: pattern[k] for k in ("grid_codes", "width", "height", "palette_id")}


def roundtrip(client, pattern, save_example=False):
    grid = grid_payload(pattern)
    excel = post(client, "export/xlsx", json=grid).content
    restored = post(client, "import/xlsx", files={"file": ("pattern.xlsx", excel)}).json()
    assert grid_payload(restored) == grid and restored["counts"] == pattern["counts"]

    book = load_workbook(BytesIO(excel))
    expected = [row.copy() for row in grid["grid_codes"]]
    occupied = [(r, c) for r, row in enumerate(expected) for c, code in enumerate(row) if code]
    palette = load_palette(grid["palette_id"])
    r1, c1 = occupied[0] if occupied else (0, 0)
    new_code = next(code for code in palette.code_to_idx if code != expected[r1][c1])
    expected[r1][c1] = new_code
    book.worksheets[0].cell(5 + r1, 2 + c1).value = new_code
    if len(occupied) >= 2:
        r2, c2 = occupied[1]
        expected[r2][c2] = None
        book.worksheets[0].cell(5 + r2, 2 + c2).value = None
    edited = BytesIO()
    book.save(edited)
    book.close()
    rebuilt = post(client, "import/xlsx", files={"file": ("edited.xlsx", edited.getvalue())}).json()
    assert rebuilt["grid_codes"] == expected
    assert rebuilt["total_beads"] == sum(code is not None for row in expected for code in row)
    for kind, signature in (("png", b"\x89PNG"), ("pdf", b"%PDF-"), ("csv", b"\xef\xbb\xbf")):
        data = post(client, "export/" + kind, json=grid_payload(rebuilt)).content
        assert data.startswith(signature)
        if kind == "csv":
            inventory = csv.DictReader(StringIO(data.decode("utf-8-sig")))
            assert {r["色号"]: int(r["颗数"]) for r in inventory} == rebuilt["counts"]
        if save_example:
            (OUTPUT / ("chelsea-edited." + kind)).write_bytes(data)
    if save_example:
        (OUTPUT / "chelsea-edited.xlsx").write_bytes(edited.getvalue())
    return {"size": [grid["width"], grid["height"]], "beads": pattern["total_beads"],
            "colors": pattern["used_color_count"], "edited_beads": rebuilt["total_beads"]}


def run(client):
    palette = load_palette()
    refs = srgb_to_lab(list(SWATCHES.values()))
    results = {"excel": {}, "parser": {}}
    for image in sorted((ROOT / "assets/samples").iterdir()):
        kind = image.stem.split("_")[0]
        config = json.dumps({"image_type": kind})
        pattern = post(client, "convert", data={"sample_name": image.name, "config_json": config}).json()
        if kind == "portrait":
            assert pattern["metadata"]["detected_faces"] > 0
        results["excel"][kind] = roundtrip(client, pattern, save_example=kind == "pet")
    for filename, (mode, size, labels) in SAMPLES.items():
        form = {"sample_name": filename, "mode": mode}
        geometry = post(client, "grid/detect", data=form).json()["grid"]
        assert (geometry["cols"], geometry["rows"]) == size
        parsed = post(client, "grid/parse", data={**form, "grid_json": json.dumps(geometry)}).json()
        matched = 0
        for i, row in enumerate(AXIS):
            for j, col in enumerate(AXIS):
                code = parsed["grid_codes"][row - 1][col - 1]
                color = palette.colors[palette.code_to_idx[code]]
                family = list(SWATCHES)[int(np.argmin(ciede2000(color.lab, refs)))]
                matched += family == labels[i][j]
        results["parser"][filename] = {"size": size, "color_family_correct": matched, "labeled": len(AXIS)**2}
        results["excel"][filename] = roundtrip(client, parsed)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Run the API checks against a running instance.")
    parser.add_argument("--api-only", action="store_true", help="Skip the seven baseline and five Pareto searches.")
    parser.add_argument("--image", type=Path, help="Additional local input image.")
    parser.add_argument("--xlsx", type=Path, help="Additional local workbook to check independently.")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not args.api_only:
        for script, extra in (("run_stage1_benchmark.py", []), ("run_stage3_benchmark.py", ["--output", str(OUTPUT)])):
            subprocess.run([sys.executable, str(ROOT / "benchmarks" / script), *extra], check=True)
    with (httpx.Client(base_url=args.url, timeout=180, trust_env=False) if args.url else TestClient(create_app())) as client:
        result = run(client)
        if args.image:
            with args.image.open("rb") as file:
                pattern = post(client, "convert", files={"file": ("input.jpg", file)}).json()
            result["local_image"] = roundtrip(client, pattern)
        if args.xlsx:
            with args.xlsx.open("rb") as file:
                pattern = post(client, "import/xlsx", files={"file": ("input.xlsx", file)}).json()
            result["local_excel"] = roundtrip(client, pattern)
    report = json.dumps(result, indent=2)
    print(report)
    (OUTPUT / ("portable.json" if args.url else "roundtrip.json")).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
