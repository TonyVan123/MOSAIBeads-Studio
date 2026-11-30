"""FastAPI routes for palettes, bundled samples, conversion, and previews."""

from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont
from pydantic import TypeAdapter
from starlette.exceptions import HTTPException
from starlette.types import Scope

from ..ai.tuner import Candidate, tune_image
from ..ai.vision_scorer import VisionEngine, create_vision_scorer
from ..core import BeadPattern, convert_image, evaluate_pattern
from ..core.metrics import PatternMetrics
from ..core.preprocess import has_neural_bg_remover
from ..io.excel import export_excel, import_excel
from ..io.exporters import export_inventory_csv, export_pattern_pdf, export_pattern_png
from ..io.grid import pattern_from_codes
from ..palettes import BeadColor, BeadPalette, _PALETTE_IDS, list_mard_kits, load_mard_kit, load_palette
from ..parser.grid_parser import GridMode, detect_grid, parse_grid
from ..paths import get_frontend_dist_dir, get_models_dir, get_parser_samples_dir, get_samples_dir
from .schemas import ExportRequest, GridOptions, PreviewRequest, parse_convert_config


_SAMPLE_TYPES = {"portrait", "pet", "anime", "landscape", "logo"}
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
_GRID_SAMPLES = {
    "flat_fox.png": ("像素狐狸", "flat"),
    "beads_koi.png": ("拼豆锦鲤", "beads"),
}
_LOCKS = TypeAdapter(list[str])


def _sample_file(filename: str, *, parser: bool = False) -> Path:
    if not filename or filename in (".", "..") or any(c in filename for c in "/\\:\0"):
        raise HTTPException(400, "Invalid sample filename")
    root = (get_parser_samples_dir() if parser else get_samples_dir()).resolve()
    try:
        path = (root / filename).resolve()
        if path.is_relative_to(root) and path.suffix.lower() in _IMAGE_SUFFIXES and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    raise HTTPException(404, "Sample image not found")


def _image_input(file: UploadFile | None, sample_name: str | None, *, parser: bool = False):
    if file is not None:
        return file.file
    if not sample_name:
        raise HTTPException(400, "Provide an image file or sample_name")
    if parser and sample_name not in _GRID_SAMPLES:
        raise HTTPException(400, "Unknown grid sample")
    try:
        return _sample_file(sample_name, parser=parser or sample_name in _GRID_SAMPLES)
    except HTTPException as exc:
        raise HTTPException(400, exc.detail) from exc


def _palette_summary(palette: BeadPalette) -> dict:
    return {
        "id": palette.id,
        "brand": palette.brand,
        "product": palette.product,
        "count": len(palette.colors),
    }


def _color_details(color: BeadColor) -> dict:
    return {"code": color.code, "name": color.name, "hex": color.hex, "rgb": color.rgb}


def _used_colors(pattern: BeadPattern, total_beads: int) -> list[dict]:
    return [
        {
            **_color_details(pattern.palette.colors[pattern.palette.code_to_idx[code]]),
            "count": count,
            "ratio": count / total_beads,
        }
        for code, count in sorted(pattern.counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def _pattern_payload(pattern: BeadPattern, metrics: PatternMetrics | None) -> dict:
    total_beads = pattern.total_beads()
    return {
        "width": pattern.width,
        "height": pattern.height,
        "palette_id": pattern.palette_id,
        "palette_brand": pattern.palette.brand,
        "palette_product": pattern.palette.product,
        "grid_codes": pattern.grid_codes,
        "counts": pattern.counts,
        "total_beads": total_beads,
        "used_color_count": pattern.used_color_count(),
        "used_colors": _used_colors(pattern, total_beads),
        "metrics": asdict(metrics) if metrics is not None else None,
        "metadata": jsonable_encoder({"detected_faces": 0, **pattern.metadata}),
    }


def _candidate_payload(candidate: Candidate) -> dict:
    return {
        "config": asdict(candidate.pattern.config),
        "pattern": _pattern_payload(candidate.pattern, candidate.metrics),
        "craft_score": candidate.craft_score,
        "balance_score": candidate.balance_score,
    }


def _render_png(preview: PreviewRequest, palette: BeadPalette) -> bytes:
    size = preview.cell_size
    width, height = preview.width * size, preview.height * size
    canvas = Image.new("RGB", (width, height), preview.bg_rgb)
    draw = ImageDraw.Draw(canvas)
    font = None
    if preview.draw_codes and size >= 16:
        font = ImageFont.load_default(size=min(14, max(7, size // 3)))
    colors = {color.code: color for color in palette.colors}
    for row_index, row in enumerate(preview.grid_codes):
        y = row_index * size
        for column_index, code in enumerate(row):
            if code is None:
                continue
            if code not in colors:
                raise HTTPException(400, f"Unknown color code {code!r} for palette {palette.id}")
            color = colors[code]
            x = column_index * size
            draw.rectangle((x, y, x + size - 1, y + size - 1), fill=color.rgb)
            if font is not None:
                ink = "black" if color.lab[0] >= 50 else "white"
                draw.text((x + size / 2, y + size / 2), code, fill=ink, font=font, anchor="mm")

    if preview.draw_grid and size > 1:
        for x in range(size, width, size):
            draw.line((x, 0, x, height - 1), fill=(185, 185, 185))
        for y in range(size, height, size):
            draw.line((0, y, width - 1, y), fill=(185, 185, 185))

    with BytesIO() as output:
        canvas.save(output, format="PNG")
        return output.getvalue()


class _FrontendFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        if Path(path).parts[:1] == ("api",):
            raise HTTPException(404)
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404 or Path(path).suffix:
                raise
            return await super().get_response("index.html", scope)


def create_app() -> FastAPI:
    """Create an application with the API and optional built frontend."""
    app = FastAPI(title="MOSAIBeads", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8765",
            "http://127.0.0.1:8765",
        ],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> Response:
        response = await request_validation_exception_handler(request, exc)
        if request.url.path.endswith("/api/convert") or any(
            error["loc"] == ("query", "kit_size") for error in exc.errors()
        ):
            response.status_code = 400
        return response

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": app.version,
            "capabilities": {
                "neural_bg_remover": has_neural_bg_remover(),
                "face_detector": (get_models_dir() / "face_detection_yunet_2023mar.onnx").is_file(),
            },
        }

    @app.get("/api/palettes")
    def palettes() -> dict:
        return {
            "palettes": [_palette_summary(load_palette(key)) for key in _PALETTE_IDS],
            "mard_kits": list_mard_kits(),
        }

    @app.get("/api/palettes/{palette_id}")
    def palette_detail(palette_id: str, kit_size: int | None = None) -> dict:
        try:
            palette = load_palette(palette_id)
            if kit_size is not None and palette.brand.casefold() == "mard":
                palette = load_mard_kit(kit_size)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            **_palette_summary(palette),
            "colors": [_color_details(color) for color in palette.colors],
            "groups_by_hue": {
                name: [color.code for color in colors]
                for name, colors in palette.group_colors("hue").items()
            },
            "groups_by_prefix": {
                prefix: [color.code for color in colors]
                for prefix, colors in palette.group_colors("prefix").items()
            },
        }

    @app.get("/api/samples")
    def samples() -> list[dict]:
        root = get_samples_dir().resolve()
        if not root.is_dir():
            return []
        result = []
        for path in sorted(root.iterdir()):
            if path.suffix.lower() not in _IMAGE_SUFFIXES or not path.is_file():
                continue
            if not path.resolve().is_relative_to(root):
                continue
            prefix, _, subject = path.stem.partition("_")
            image_type = prefix.lower() if prefix.lower() in _SAMPLE_TYPES else "auto"
            label = subject if image_type != "auto" and subject else path.stem
            result.append({
                "filename": path.name,
                "label": label.replace("_", " ").replace("-", " ").title(),
                "recommended_type": image_type,
            })
        return result

    @app.get("/api/samples/{filename}", response_class=FileResponse)
    def sample_file(filename: str) -> FileResponse:
        return FileResponse(_sample_file(filename))

    @app.post("/api/convert")
    def convert(
        file: UploadFile | None = File(None),
        sample_name: str | None = Form(None),
        config_json: str | None = Form(None),
        vision_engine: VisionEngine = Form("math"),
    ) -> dict:
        try:
            config = parse_convert_config(config_json)
            with Image.open(_image_input(file, sample_name)) as source:
                pattern = convert_image(source, config)
                scorer = create_vision_scorer(vision_engine)
                metrics = evaluate_pattern(source, pattern, ai_scorer=scorer if scorer.enabled else None)
                if metrics.ai_score is not None and not scorer.enabled:
                    metrics = evaluate_pattern(source, pattern)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, str(exc)) from exc

        pattern.metadata["scoring"] = asdict(scorer.status)
        return _pattern_payload(pattern, metrics)

    @app.post("/api/tune")
    def tune(
        file: UploadFile | None = File(None),
        sample_name: str | None = Form(None),
        config_json: str | None = Form(None),
        locked_fields: str = Form("[]"),
        vision_engine: VisionEngine = Form("math"),
    ) -> dict:
        try:
            config = parse_convert_config(config_json)
            locks = _LOCKS.validate_json(locked_fields, strict=True)
            with Image.open(_image_input(file, sample_name)) as source:
                scorer = create_vision_scorer(vision_engine)
                result = tune_image(source, config, locked_fields=locks, scorer=scorer)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "baseline": _candidate_payload(result.baseline),
            "recommendations": {name: _candidate_payload(candidate) for name, candidate in result.recommendations.items()},
            "coarse_count": result.coarse_count,
            "final_count": result.final_count,
            "frontier_size": result.frontier_size,
            "scoring": asdict(scorer.status),
        }

    @app.get("/api/grid/samples")
    def grid_samples() -> list[dict]:
        root = get_parser_samples_dir()
        return [
            {"filename": filename, "label": label, "parser_mode": mode, "recommended_type": "auto"}
            for filename, (label, mode) in _GRID_SAMPLES.items() if (root / filename).is_file()
        ]

    @app.get("/api/grid/samples/{filename}", response_class=FileResponse)
    def grid_sample_image(filename: str) -> FileResponse:
        if filename not in _GRID_SAMPLES:
            raise HTTPException(404, "Unknown grid sample")
        return FileResponse(_sample_file(filename, parser=True))

    @app.post("/api/grid/detect")
    def grid_detect(
        mode: GridMode = Form(...),
        file: UploadFile | None = File(None),
        sample_name: str | None = Form(None),
    ) -> dict:
        try:
            with Image.open(_image_input(file, sample_name, parser=True)) as source:
                return asdict(detect_grid(source, mode))
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/grid/parse")
    def grid_parse(
        mode: GridMode = Form(...),
        grid_json: str = Form(...),
        config_json: str | None = Form(None),
        file: UploadFile | None = File(None),
        sample_name: str | None = Form(None),
    ) -> dict:
        try:
            config = parse_convert_config(config_json)
            geometry = GridOptions.model_validate_json(grid_json).geometry()
            with Image.open(_image_input(file, sample_name, parser=True)) as source:
                result = parse_grid(source, mode, geometry, config)
            return _pattern_payload(result.pattern, evaluate_pattern(result.reference, result.pattern))
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post(
        "/api/preview/png",
        response_class=Response,
        responses={200: {"content": {"image/png": {}}}},
    )
    def preview_png(preview: PreviewRequest) -> Response:
        try:
            palette = load_palette(preview.palette_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return Response(content=_render_png(preview, palette), media_type="image/png")

    @app.post("/api/export/{kind}", response_class=Response)
    def export_file(kind: Literal["png", "pdf", "csv", "xlsx"], options: ExportRequest) -> Response:
        try:
            pattern = pattern_from_codes(options.grid_codes, options.palette_id)
            if kind == "png":
                body = export_pattern_png(pattern, cell_size=options.cell_size,
                                          major_every=options.major_every, board_guides=options.board_guides)
                media_type = "image/png"
            elif kind == "pdf":
                body = export_pattern_pdf(pattern, layout=options.pdf_layout,
                                          major_every=options.major_every, board_guides=options.board_guides)
                media_type = "application/pdf"
            elif kind == "csv":
                body, media_type = export_inventory_csv(pattern), "text/csv; charset=utf-8"
            else:
                body = export_excel(pattern)
                media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        suffix = "-boards" if kind == "pdf" and options.pdf_layout == "boards" else ""
        name = f"mosaibeads-{pattern.width}x{pattern.height}{suffix}.{kind}"
        return Response(content=body, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/import/xlsx")
    def import_workbook(file: UploadFile = File(...), fallback_palette_id: str | None = Form(None)) -> dict:
        try:
            pattern = import_excel(file.file, fallback_palette_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return _pattern_payload(pattern, None)

    frontend = get_frontend_dist_dir()
    if frontend.is_dir() and (frontend / "index.html").is_file():
        app.mount("/", _FrontendFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()
