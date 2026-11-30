"""Compare Stage 1 conversions on the sample images bundled in this checkout."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mosaibeads.core import BeadPattern, ConvertConfig, PatternMetrics, convert_baseline, convert_image, evaluate_pattern
from mosaibeads.core.pipeline import BackgroundMode, ImageType
from mosaibeads.core.preprocess import extract_foreground_mask, load_image_rgba

PALETTE_ID = "mard-221"
SAMPLES = ROOT / "assets" / "samples"
OUTPUTS = ROOT / "benchmarks" / "outputs"
METHODS = {
    "box_rgb": "Box+RGB",
    "bilinear_ciede2000": "Bilinear+dE2000",
    "mosaibeads": "MOSAIBeads",
}
COLUMNS = (
    ("ssim", "SSIM", ".3f"),
    ("edge_similarity", "Edge similarity", ".3f"),
    ("gmsd", "GMSD ↓", ".3f"),
    ("mean_delta_e", "Mean ΔE ↓", ".2f"),
    ("salient_delta_e", "Salient ΔE ↓", ".2f"),
    ("color_count", "Colors", "d"),
    ("total_beads", "Beads", "d"),
    ("orphan_ratio", "Orphans ↓", ".1%"),
    ("fragmentation", "Fragmentation ↓", ".1%"),
    ("fidelity_score", "Fidelity", ".2f"),
    ("craftability_score", "Craftability", ".2f"),
    ("balanced_score", "Balanced", ".2f"),
)


class Case(NamedTuple):
    sample: str
    image_type: ImageType
    target_width: int
    max_colors: int
    bg_mode: BackgroundMode

    @property
    def id(self) -> str:
        return f"{self.image_type}_{self.target_width}"


CASES = (
    Case("portrait_astronaut.png", "portrait", 48, 28, "keep"),
    Case("pet_chelsea.png", "pet", 48, 28, "keep"),
    Case("anime_wikipetan.png", "anime", 48, 24, "keep"),
    Case("landscape_moraine.jpg", "landscape", 48, 28, "keep"),
    Case("logo_tux.png", "logo", 48, 16, "keep"),
    Case("anime_wikipetan.png", "anime", 32, 18, "keep"),
    Case("logo_tux.png", "logo", 32, 14, "keep"),
)

PANEL_WIDTH = 256
MARGIN = 20
GAP = 14
BACKGROUND = "#f2f5f8"
PANEL = "#ffffff"
INK = "#182537"
MUTED = "#44566c"
TITLE_FONT = ImageFont.load_default(size=22)
PANEL_FONT = ImageFont.load_default(size=17)
CAPTION_FONT = ImageFont.load_default(size=13)


def render_comparison(
    source: Image.Image,
    case: Case,
    patterns: dict[str, BeadPattern],
    scores: dict[str, PatternMetrics],
) -> Image.Image:
    pattern = patterns["mosaibeads"]
    cell_size = max(1, round(PANEL_WIDTH / pattern.width))
    preview_height = pattern.height * cell_size
    caption_y = preview_height + 120
    height = caption_y + 72
    width = 2 * MARGIN + 4 * PANEL_WIDTH + 3 * GAP
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((MARGIN, 16), case.image_type.title(), fill=INK, font=TITLE_FONT)
    draw.text(
        (MARGIN, 46),
        f"{case.sample}  |  {pattern.width} x {pattern.height} beads  |  "
        f"Up to {case.max_colors} colors  |  {PALETTE_ID}",
        fill=MUTED,
        font=CAPTION_FONT,
    )

    originals = ImageOps.contain(source, (PANEL_WIDTH, preview_height), Image.Resampling.LANCZOS)
    panels = [("Original", originals, [f"{source.width} x {source.height} px"])]
    for method, title in METHODS.items():
        result = patterns[method]
        preview = Image.fromarray(
            result.render_preview(cell_size, draw_grid=False, bg_rgb=result.config.bg_color)
        )
        metrics = scores[method]
        captions = [
            f"SSIM {metrics.ssim:.3f}  |  GMSD {metrics.gmsd:.3f}",
            f"Salient dE {metrics.salient_delta_e:.2f}  |  Colors {metrics.color_count}",
            f"Craft {metrics.craftability_score:.1f}  |  Balanced {metrics.balanced_score:.1f}",
        ]
        panels.append((title, preview, captions))

    for index, (title, image, captions) in enumerate(panels):
        x = MARGIN + index * (PANEL_WIDTH + GAP)
        draw.rectangle((x, 76, x + PANEL_WIDTH - 1, height - 13), fill=PANEL)
        draw.text((x + 12, 84), title, fill=INK, font=PANEL_FONT)
        canvas.paste(image, (x + (PANEL_WIDTH - image.width) // 2, 112 + (preview_height - image.height) // 2))
        for line, caption in enumerate(captions):
            draw.text((x + 12, caption_y + 17 * line), caption, fill=MUTED, font=CAPTION_FONT)
    return canvas


def write_summary(rows: list[tuple[Case, dict[str, PatternMetrics]]], averages: dict) -> None:
    def table_row(values):
        return "| " + " | ".join(values) + " |"

    headings = [title for _, title, _ in COLUMNS]
    lines = [
        "# Stage 1 benchmark",
        "",
        f"Palette **{PALETTE_ID}** with the same grid width and color cap for every method in a case.",
        "Background mode is `keep` for all cases. Lower values are better for columns marked ↓.",
        "",
        "## Per-case metrics",
        "",
        table_row(["Case", "Width", "Color cap", "Method", *headings]),
        table_row(["---", "---:", "---:", "---", *(["---:"] * len(headings))]),
    ]
    for case, scores in rows:
        for method, label in METHODS.items():
            values = [format(getattr(scores[method], key), spec) for key, _, spec in COLUMNS]
            lines.append(table_row([case.image_type.title(), str(case.target_width), str(case.max_colors), label, *values]))

    lines.extend([
        "",
        "## Overall averages",
        "",
        "Each of the seven cases contributes equally, including the two 32-wide stress cases.",
        "",
        table_row(["Method", *headings]),
        table_row(["---", *(["---:"] * len(headings))]),
    ])
    for method, label in METHODS.items():
        values = [format(averages[method][key], ".1f" if spec == "d" else spec) for key, _, spec in COLUMNS]
        lines.append(table_row([label, *values]))
    (OUTPUTS / "stage1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_contact_sheet(comparisons: list[Image.Image]) -> None:
    header_height = 78
    height = header_height + sum(image.height for image in comparisons) + GAP * (len(comparisons) - 1)
    sheet = Image.new("RGB", (comparisons[0].width, height), PANEL)
    draw = ImageDraw.Draw(sheet)
    draw.text((MARGIN, 15), "Stage 1 comparison", fill=INK, font=TITLE_FONT)
    draw.text((MARGIN, 45), "Five sample categories at 48 beads wide", fill=MUTED, font=CAPTION_FONT)
    y = header_height
    for image in comparisons:
        sheet.paste(image, (0, y))
        y += image.height + GAP
    sheet.save(OUTPUTS / "stage1_contact_sheet.png")


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rows = []
    case_data = []
    comparisons = []
    for case in CASES:
        print(f"Evaluating {case.id} ({case.sample})", flush=True)
        source = load_image_rgba(SAMPLES / case.sample)
        options = dict(target_width=case.target_width, palette_id=PALETTE_ID, max_colors=case.max_colors,
                       bg_mode=case.bg_mode)
        patterns = {
            "box_rgb": convert_baseline(source, method="box_rgb", **options),
            "bilinear_ciede2000": convert_baseline(source, method="bilinear_ciede2000", **options),
            "mosaibeads": convert_image(source, ConvertConfig(image_type=case.image_type, **options)),
        }
        scores = {method: evaluate_pattern(source, pattern) for method, pattern in patterns.items()}
        rows.append((case, scores))
        case_data.append({
            "id": case.id,
            **case._asdict(),
            "grid_height": patterns["mosaibeads"].height,
            "methods": {method: asdict(metrics) for method, metrics in scores.items()},
        })

        original_rgb, _ = extract_foreground_mask(source)
        comparison = render_comparison(Image.fromarray(original_rgb), case, patterns, scores)
        comparison.save(OUTPUTS / f"compare_{case.id}.png")
        if case.target_width == 48:
            comparisons.append(comparison)

    averages = {
        method: {key: mean(getattr(scores[method], key) for _, scores in rows) for key, _, _ in COLUMNS}
        for method in METHODS
    }
    report = {"palette_id": PALETTE_ID, "cases": case_data, "overall_averages": averages}
    (OUTPUTS / "stage1_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_summary(rows, averages)
    save_contact_sheet(comparisons)
    print(f"Wrote {len(rows)} comparisons and the Stage 1 reports to {OUTPUTS}")


if __name__ == "__main__":
    main()
