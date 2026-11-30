"""Render print-quality patterns and their bead shopping lists."""

import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
from math import ceil
from typing import Literal

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from ..core.pipeline import BeadPattern
from .grid import bead_inventory, contrast_ink


PrintLayout = Literal["a4", "boards"]
MajorInterval = Literal[0, 5, 10]
_BOARD_SIDE = 29
_INK = "#111F30"
_MUTED = "#40536A"
_PALE = "#EFF3F8"
_MINOR = "#B6BFCA"
_MAJOR = "#33465C"
_BOARD = "#B36220"
_MAX_PNG_GRID_PIXELS = 7600


@dataclass(frozen=True)
class _Tile:
    left: int
    top: int
    cols: int
    rows: int
    board_col: int
    board_row: int


def _grid_lines(start: int, length: int, major_every: MajorInterval, board_guides: bool):
    """Yield local line positions with the appropriate global line style."""
    for local in range(length + 1):
        absolute = start + local
        if board_guides and absolute and absolute % _BOARD_SIDE == 0:
            yield local, _BOARD, 3
        elif local in (0, length) or (major_every and absolute % major_every == 0):
            yield local, _MAJOR, 2
        else:
            yield local, _MINOR, 1


def export_inventory_csv(pattern: BeadPattern) -> bytes:
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(("品牌", "色板", "色号", "名称", "HEX", "颗数"))
    for color, quantity in bead_inventory(pattern):
        writer.writerow((pattern.palette.brand, pattern.palette.id, color.code, color.name, color.hex.upper(), quantity))
    return buffer.getvalue().encode("utf-8-sig")


def _fit_pillow_font(text: str, size: int, max_width: float, fonts: dict[int, ImageFont.FreeTypeFont]):
    while size > 4:
        if size not in fonts:
            fonts[size] = ImageFont.load_default(size=size)
        if fonts[size].getlength(text) <= max_width:
            return fonts[size]
        size -= 1
    if size not in fonts:
        fonts[size] = ImageFont.load_default(size=size)
    return fonts[size]


def export_pattern_png(
    pattern: BeadPattern, *, cell_size: int = 36, major_every: MajorInterval = 10, board_guides: bool = True
) -> bytes:
    """Draw the entire chart, one-based coordinates and a complete swatch legend."""
    if not 24 <= cell_size <= 64:
        raise ValueError("高清 PNG 格宽须为 24–64 像素。")
    side = min(cell_size, _MAX_PNG_GRID_PIXELS // max(pattern.width, pattern.height))
    gutter = max(28, side)
    margin = 24
    board_w, board_h = pattern.width * side, pattern.height * side
    canvas_w = max(660, board_w + 2 * (margin + gutter))
    legend = bead_inventory(pattern)
    legend_cols = max(1, (canvas_w - 2 * margin) // 196)
    legend_rows = ceil(len(legend) / legend_cols)
    x0 = (canvas_w - board_w) // 2
    y0 = 82 + gutter
    legend_top = y0 + board_h + gutter + 18
    canvas_h = legend_top + 47 + max(1, legend_rows) * 43 + margin
    image = Image.new("RGB", (canvas_w, canvas_h), "#FFFFFF")
    draw = ImageDraw.Draw(image)
    font_title = ImageFont.load_default(size=26)
    font_label = ImageFont.load_default(size=15)
    font_coord = ImageFont.load_default(size=max(6, min(13, side // 3)))
    fonts: dict[int, ImageFont.FreeTypeFont] = {}
    draw.text((margin, 20), "MOSAIBeads Pattern", fill=_INK, font=font_title)
    draw.text((margin, 56),
              f"{pattern.palette.brand}  /  {pattern.palette.id}     {pattern.width} x {pattern.height}     "
              f"{pattern.total_beads():,} beads     {len(legend)} colors", fill=_MUTED, font=font_label)
    draw.rectangle((x0, y0 - gutter, x0 + board_w, y0), fill=_PALE)
    draw.rectangle((x0, y0 + board_h, x0 + board_w, y0 + board_h + gutter), fill=_PALE)
    draw.rectangle((x0 - gutter, y0, x0, y0 + board_h), fill=_PALE)
    draw.rectangle((x0 + board_w, y0, x0 + board_w + gutter, y0 + board_h), fill=_PALE)

    colors = {color.code: color for color, _ in legend}
    lettering = {code: (contrast_ink(color.rgb), _fit_pillow_font(code, max(6, side // 3), side - 3, fonts))
                 for code, color in colors.items()}
    for row, cells in enumerate(pattern.grid_codes):
        top = y0 + row * side
        for col, code in enumerate(cells):
            if code is None:
                continue
            left = x0 + col * side
            draw.rectangle((left, top, left + side - 1, top + side - 1), fill=colors[code].rgb)
            ink, font = lettering[code]
            draw.text((left + side / 2, top + side / 2), code, font=font, fill=ink, anchor="mm")
    for col in range(pattern.width):
        x = x0 + (col + 0.5) * side
        for y in (y0 - gutter / 2, y0 + board_h + gutter / 2):
            draw.text((x, y), str(col + 1), font=font_coord, fill=_INK, anchor="mm")
    for row in range(pattern.height):
        y = y0 + (row + 0.5) * side
        for x in (x0 - gutter / 2, x0 + board_w + gutter / 2):
            draw.text((x, y), str(row + 1), font=font_coord, fill=_INK, anchor="mm")
    for local, ink, weight in _grid_lines(0, pattern.width, major_every, board_guides):
        x = x0 + local * side
        draw.line((x, y0, x, y0 + board_h), fill=ink, width=weight)
    for local, ink, weight in _grid_lines(0, pattern.height, major_every, board_guides):
        y = y0 + local * side
        draw.line((x0, y, x0 + board_w, y), fill=ink, width=weight)

    draw.line((margin, legend_top, canvas_w - margin, legend_top), fill=_MINOR)
    draw.text((margin, legend_top + 13), "Bead inventory", fill=_INK, font=ImageFont.load_default(size=20))
    legend_stride = (canvas_w - 2 * margin) // legend_cols
    for index, (color, quantity) in enumerate(legend):
        row, col = divmod(index, legend_cols)
        x, y = margin + col * legend_stride, legend_top + 45 + 43 * row
        draw.rectangle((x, y, x + 26, y + 26), fill=color.rgb, outline=_MINOR)
        label = f"{color.code}  {color.name}"
        font = _fit_pillow_font(label, 14, legend_stride - 45, fonts)
        draw.text((x + 36, y), label, fill=_INK, font=font)
        draw.text((x + 36, y + 17), f"{quantity:,} beads", fill=_MUTED, font=font_label)
    if not legend:
        draw.text((margin, legend_top + 45), "No beads in this pattern.", fill=_MUTED, font=font_label)

    output = BytesIO()
    image.save(output, format="PNG", dpi=(300, 300))
    return output.getvalue()


def _tiles(pattern: BeadPattern, cols: int, rows: int):
    for board_row, top in enumerate(range(0, pattern.height, rows), start=1):
        for board_col, left in enumerate(range(0, pattern.width, cols), start=1):
            yield _Tile(left, top, min(cols, pattern.width - left), min(rows, pattern.height - top), board_col, board_row)


def _pdf_heading(pdf: Canvas, title: str, subtitle: str) -> None:
    width, height = A4
    pdf.setFillColor(_INK)
    pdf.setFont("Helvetica-Bold", 19)
    pdf.drawString(30, height - 45, title)
    pdf.setFillColor(_MUTED)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(30, height - 64, subtitle)
    pdf.setStrokeColor(_MINOR)
    pdf.setLineWidth(0.6)
    pdf.line(30, height - 75, width - 30, height - 75)


def _pdf_footer(pdf: Canvas, page: int, pages: int, note: str = "") -> None:
    pdf.setFillColor(_MUTED)
    pdf.setFont("Helvetica", 8)
    if note:
        pdf.drawString(30, 27, note)
    pdf.drawRightString(A4[0] - 30, 27, f"{page} / {pages}")
    pdf.showPage()


def _pdf_chart(
    pdf: Canvas, pattern: BeadPattern, tile: _Tile, size: float, padded: bool,
    major_every: MajorInterval, board_guides: bool
) -> None:
    cols, rows = (_BOARD_SIDE, _BOARD_SIDE) if padded else (tile.cols, tile.rows)
    x0, y0 = (A4[0] - cols * size) / 2, A4[1] - 127
    colors = {color.code: color for color, _ in bead_inventory(pattern)}
    pdf.setFillColor(_PALE)
    for y in (y0, y0 - (rows + 1) * size):
        pdf.rect(x0, y, cols * size, size, stroke=0, fill=1)
    for x in (x0 - size, x0 + cols * size):
        pdf.rect(x, y0 - rows * size, size, rows * size, stroke=0, fill=1)
    fonts = {code: min(8, size * 0.46, (size - 1.5) / stringWidth(code, "Helvetica-Bold", 1)) for code in colors}
    for row in range(rows):
        for col in range(cols):
            x, y = x0 + col * size, y0 - (row + 1) * size
            if row >= tile.rows or col >= tile.cols:
                pdf.setFillColor(_PALE)
                pdf.rect(x, y, size, size, stroke=0, fill=1)
                continue
            code = pattern.grid_codes[tile.top + row][tile.left + col]
            if code is None:
                continue
            color = colors[code]
            pdf.setFillColor(color.hex)
            pdf.rect(x, y, size, size, stroke=0, fill=1)
            pdf.setFillColor(contrast_ink(color.rgb))
            font_size = fonts[code]
            pdf.setFont("Helvetica-Bold", font_size)
            pdf.drawCentredString(x + size / 2, y + size / 2 - font_size * 0.33, code)
    pdf.setFillColor(_INK)
    pdf.setFont("Helvetica", min(8, size * 0.57))
    for col in range(tile.cols):
        x = x0 + (col + 0.5) * size
        for y in (y0 + size * 0.33, y0 - (rows + 0.68) * size):
            pdf.drawCentredString(x, y, str(tile.left + col + 1))
    for row in range(tile.rows):
        y = y0 - (row + 0.67) * size
        for x in (x0 - size / 2, x0 + (cols + 0.5) * size):
            pdf.drawCentredString(x, y, str(tile.top + row + 1))
    for local, ink, weight in _grid_lines(tile.left, cols, major_every, board_guides):
        x = x0 + local * size
        pdf.setStrokeColor(ink)
        pdf.setLineWidth(weight * 0.28)
        pdf.line(x, y0, x, y0 - rows * size)
    for local, ink, weight in _grid_lines(tile.top, rows, major_every, board_guides):
        y = y0 - local * size
        pdf.setStrokeColor(ink)
        pdf.setLineWidth(weight * 0.28)
        pdf.line(x0, y, x0 + cols * size, y)


def export_pattern_pdf(
    pattern: BeadPattern, *, layout: PrintLayout = "a4", major_every: MajorInterval = 10,
    board_guides: bool = True
) -> bytes:
    """Export A4 vector pages and a total bead shopping list."""
    if layout not in ("a4", "boards"):
        raise ValueError("未知 PDF 分页模式。")
    padded = layout == "boards"
    tile_size = (_BOARD_SIDE, _BOARD_SIDE) if padded else (48, 59)
    tiles = list(_tiles(pattern, *tile_size))
    inventory = bead_inventory(pattern)
    inventory_per_page = 34
    list_pages = max(1, ceil(len(inventory) / inventory_per_page))
    pages = len(tiles) + list_pages
    output = BytesIO()
    pdf = Canvas(output, pagesize=A4, pageCompression=1)
    pdf.setTitle("MOSAIBeads Pattern")
    pdf.setAuthor("MOSAIBeads")
    for page, tile in enumerate(tiles, start=1):
        title = f"MOSAIBeads Board {tile.board_col},{tile.board_row}" if padded else "MOSAIBeads Pattern"
        subtitle = (f"{pattern.palette.brand} / {pattern.palette.id}     Columns {tile.left + 1}-{tile.left + tile.cols}"
                    f"     Rows {tile.top + 1}-{tile.top + tile.rows}")
        _pdf_heading(pdf, title, subtitle)
        size = 5 * mm if padded else min(17, (A4[0] - 60) / (min(48, pattern.width) + 2),
                                         (A4[1] - 167) / (min(59, pattern.height) + 1))
        _pdf_chart(pdf, pattern, tile, size, padded, major_every, board_guides)
        note = ("5 mm bead pitch. Print at actual size (100%)." if padded
                else f"Pattern part {page} of {len(tiles)}")
        _pdf_footer(pdf, page, pages, note)

    for section in range(list_pages):
        _pdf_heading(pdf, "Bead shopping list",
                     f"{pattern.palette.brand} / {pattern.palette.id}     "
                     f"{pattern.total_beads():,} beads     {len(inventory)} colors")
        y = A4[1] - 106
        pdf.setFont("Helvetica-Bold", 9)
        pdf.setFillColor(_INK)
        for x, label in ((32, "Color"), (70, "Code"), (136, "Name"), (388, "HEX")):
            pdf.drawString(x, y, label)
        pdf.drawRightString(A4[0] - 32, y, "Quantity")
        start = section * inventory_per_page
        pdf.setFont("Helvetica", 10)
        for index, (color, quantity) in enumerate(inventory[start:start + inventory_per_page]):
            y = A4[1] - 128 - index * 19
            if index % 2 == 0:
                pdf.setFillColor(_PALE)
                pdf.rect(30, y - 4, A4[0] - 60, 18, stroke=0, fill=1)
            pdf.setFillColor(color.hex)
            pdf.setStrokeColor(_MINOR)
            pdf.setLineWidth(0.4)
            pdf.rect(34, y - 1, 20, 10, stroke=1, fill=1)
            pdf.setFillColor(_INK)
            pdf.drawString(70, y, color.code)
            pdf.drawString(136, y, color.name)
            pdf.drawString(388, y, color.hex.upper())
            pdf.drawRightString(A4[0] - 32, y, f"{quantity:,}")
        if not inventory:
            pdf.drawString(32, y - 24, "No beads in this pattern.")
        _pdf_footer(pdf, len(tiles) + section + 1, pages)
    pdf.save()
    return output.getvalue()
