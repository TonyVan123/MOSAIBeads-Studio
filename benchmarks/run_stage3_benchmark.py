"""Measure parameter search, grid recovery, and optional learned vision metrics."""

import argparse
from dataclasses import asdict
from json import dumps
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from mosaibeads.ai.tuner import tune_image
from mosaibeads.ai.vision_scorer import create_vision_scorer
from mosaibeads.core import ConvertConfig, convert_image
from mosaibeads.core.preprocess import extract_foreground_mask, load_image_rgba
from mosaibeads.parser.grid_parser import detect_grid, parse_grid
from mosaibeads.paths import get_parser_samples_dir, get_project_root, get_samples_dir


def _strip(images, labels, target):
    board = Image.new("RGB", (312 * len(images), 322), "#15202c")
    title = ImageDraw.Draw(board)
    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        x = index * 312
        title.text((x + 12, 7), label, fill="#e9f3fc")
        preview = ImageOps.contain(image, (296, 292), Image.Resampling.NEAREST)
        board.paste(preview, (x + (312 - preview.width) // 2, 25 + (292 - preview.height) // 2))
    board.save(target, optimize=True)


def _pattern_image(pattern):
    return Image.fromarray(pattern.render_preview(cell_size=5, draw_grid=False))


def _tune(output: Path) -> dict:
    results = {}
    for image in sorted(get_samples_dir().iterdir()):
        if image.suffix.lower() not in (".png", ".jpg"):
            continue
        config = ConvertConfig(image_type=image.stem.split("_")[0])
        start = perf_counter()
        result = tune_image(image, config)
        elapsed = perf_counter() - start
        plans = {"baseline": result.baseline, **result.recommendations}
        images, labels, scores = [], [], {}
        for name, item in plans.items():
            images.append(_pattern_image(item.pattern))
            images[-1].save(output / f"{image.stem}-{name}.png")
            labels.append(f"{name} | {item.pattern.width}x{item.pattern.height} | {item.balance_score:.1f}")
            scores[name] = {
                "config": asdict(item.pattern.config),
                "size": [item.pattern.width, item.pattern.height],
                "metrics": asdict(item.metrics),
                "craft_score": item.craft_score,
                "balance_score": item.balance_score,
            }
        with Image.open(image) as original:
            _strip([original.convert("RGB"), *images], ["source", *labels], output / f"tune-{image.stem}.png")
        results[image.stem] = {
            "elapsed_s": round(elapsed, 3),
            "coarse_count": result.coarse_count,
            "final_count": result.final_count,
            "frontier_size": result.frontier_size,
            "plans": scores,
        }
        print(f"{image.stem}: {elapsed:.1f}s, {result.frontier_size} Pareto plans", flush=True)
    return results


def _parse(output: Path) -> dict:
    results = {}
    for filename, mode in (("flat_fox.png", "flat"), ("beads_koi.png", "beads")):
        image = get_parser_samples_dir() / filename
        start = perf_counter()
        estimate = detect_grid(image, mode)
        parsed = parse_grid(image, mode, estimate.grid)
        elapsed = perf_counter() - start
        grid = estimate.grid
        with Image.open(image) as original:
            overlay = original.convert("RGB")
            draw = ImageDraw.Draw(overlay)
            left, top = grid.offset_x, grid.offset_y
            right = left + grid.pitch_x * grid.cols
            bottom = top + grid.pitch_y * grid.rows
            for column in range(grid.cols + 1):
                x = left + column * grid.pitch_x
                draw.line((x, top, x, bottom), fill="#38d897", width=2)
            for row in range(grid.rows + 1):
                y = top + row * grid.pitch_y
                draw.line((left, y, right, y), fill="#38d897", width=2)
            _strip([original.convert("RGB"), overlay, _pattern_image(parsed.pattern)],
                   ["source", "detected grid", "brand palette"], output / f"parse-{mode}.png")
        results[filename] = {
            "geometry": asdict(grid), "confidence": estimate.confidence,
            "beads": parsed.pattern.total_beads(), "colors": parsed.pattern.used_color_count(),
            "elapsed_s": round(elapsed, 3), "counts": parsed.pattern.counts,
        }
        print(f"{filename}: {grid.cols}x{grid.rows}, {elapsed:.2f}s", flush=True)
    return results


def _vision(engines: list[str]) -> dict:
    prepared = {}
    for image in sorted(get_samples_dir().iterdir()):
        if image.suffix.lower() not in (".png", ".jpg"):
            continue
        reference, _ = extract_foreground_mask(load_image_rgba(image))
        height, width = reference.shape[:2]
        scale = 256 / max(height, width)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        reference = cv2.resize(reference, size, interpolation=cv2.INTER_AREA)
        previews = []
        for target in (48, 16):
            pattern = convert_image(image, ConvertConfig(image_type=image.stem.split("_")[0], target_width=target))
            previews.append(cv2.resize(pattern.grid_rgb, size, interpolation=cv2.INTER_NEAREST))
        prepared[image.stem] = (reference, *previews)

    results = {}
    for engine in engines:
        start = perf_counter()
        scorer = create_vision_scorer(engine)
        load_ms = (perf_counter() - start) * 1000
        if not scorer.enabled:
            results[engine] = {"status": asdict(scorer.status)}
            print(f"{engine}: {scorer.status.reason}", flush=True)
            continue
        results[engine] = {"load_ms": round(load_ms, 1), "comparisons": {}}
        times = []
        names = list(prepared)
        scorer(prepared[names[0]][0], prepared[names[0]][1])
        for index, name in enumerate(names):
            reference, standard, coarse = prepared[name]
            differently_sized = prepared[names[(index + 1) % len(names)]][1]
            other_subject = cv2.resize(differently_sized, reference.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            pairs = {"identity": reference, "48_beads": standard, "16_beads": coarse,
                     "shifted": np.roll(standard, standard.shape[1] // 5, axis=1), "different_subject": other_subject}
            scores = {}
            for label, preview in pairs.items():
                start = perf_counter()
                scores[label] = round(scorer(reference, preview), 3)
                times.append((perf_counter() - start) * 1000)
            results[engine]["comparisons"][name] = scores
        record = results[engine]
        record["status"] = asdict(scorer.status)
        if scorer.enabled:
            record["median_score_ms"] = round(median(times), 2)
            record["standard_over"] = {
                label: sum(row["48_beads"] > row[label] for row in record["comparisons"].values())
                for label in ("16_beads", "shifted", "different_subject")
            }
        print(f"{engine}: {record['status']}, {record.get('standard_over')}, {record.get('median_score_ms')} ms", flush=True)
    return results


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--only", choices=("all", "tune", "parse", "vision"), default="all")
    args.add_argument("--vision", choices=("lpips", "dinov2", "openclip"), nargs="+", default=[])
    args.add_argument("--output", type=Path, default=get_project_root() / "benchmarks" / "outputs" / "stage3")
    options = args.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    sections = {
        "tune": lambda: _tune(options.output),
        "parse": lambda: _parse(options.output),
        "vision": lambda: _vision(options.vision),
    }
    for name, benchmark in sections.items():
        if options.only not in (name, "all") or (name == "vision" and not options.vision):
            continue
        result = benchmark()
        (options.output / f"{name}.json").write_text(dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
