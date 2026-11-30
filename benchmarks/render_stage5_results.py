"""Publish the reproducible, public-sample subset of a completed Stage 5 run."""

import json
import shutil

from PIL import Image, ImageDraw, ImageFont, ImageOps

from mosaibeads.paths import get_project_root, get_samples_dir

ROOT = get_project_root() / "benchmarks"
RUN = ROOT / "outputs/stage5"
DEST = ROOT / "results"


def main():
    DEST.mkdir(exist_ok=True)
    scores = json.loads((RUN / "tune.json").read_text())
    canvas = Image.new("RGB", (944, 1144), "#f4f3ef")
    draw = ImageDraw.Draw(canvas)
    def label(x, y, text, size=16, color="#203a36"):
        draw.text((x, y), text, fill=color, font=ImageFont.load_default(size=size))

    label(24, 15, "From photograph to pegboard", 33)
    label(25, 58, "Five subjects   /   Three Pareto choices per image   /   Counts are individual beads", 17)
    for index, title in enumerate(("Source", "Highest fidelity", "Balanced", "Easiest to make")):
        label(24 + index * 228, 96, title, 19)
    for r, image in enumerate(sorted(get_samples_dir().iterdir())):
        x0, y = 24, 130 + 200 * r
        record = scores[image.stem]
        with Image.open(image) as original:
            rgba = original.convert("RGBA")
            back = Image.new("RGB", rgba.size, "white")
            back.paste(rgba, mask=rgba.getchannel("A"))
        entries = [(back, image.stem.split("_")[1].title(), Image.Resampling.LANCZOS)]
        for key in ("fidelity", "balanced", "craftability"):
            plan = record["plans"][key]
            width, height = plan["size"]
            with Image.open(RUN / f"{image.stem}-{key}.png") as snapshot:
                assert snapshot.size == (width * 5, height * 5)
                entries.append((snapshot.copy(), f"{width} x {height}   /   {plan['metrics']['total_beads']:,} beads",
                                Image.Resampling.NEAREST))
        for c, (picture, caption, resample) in enumerate(entries):
            x = x0 + c * 228
            tile = ImageOps.contain(picture, (210, 144), resample)
            draw.rectangle((x, y, x + 211, y + 150), fill="white")
            canvas.paste(tile, (x + (212 - tile.width) // 2, y + (152 - tile.height) // 2))
            label(x + 2, y + 158, caption, 15)
    canvas.save(DEST / "pareto.png", optimize=True)
    for name in ("tune.json", "parse.json", "parse-flat.png", "parse-beads.png"):
        shutil.copyfile(RUN / name, DEST / name)
    for name in ("stage1_metrics.json", "stage1_summary.md"):
        shutil.copyfile(ROOT / "outputs" / name, DEST / name)
    public = json.loads((RUN / "roundtrip.json").read_text())
    (DEST / "roundtrip.json").write_text(
        json.dumps({key: public[key] for key in ("excel", "parser")}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
