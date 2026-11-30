"""Write editable Excel patterns and read colors from their first worksheet."""

from dataclasses import dataclass
from io import BytesIO
from typing import BinaryIO
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.exceptions import InvalidFileException
from openpyxl.worksheet.worksheet import Worksheet

from ..core.pipeline import BeadPattern
from ..palettes import BeadColor, load_palette
from .grid import MAX_PATTERN_SIDE, bead_inventory, contrast_ink, pattern_from_codes


MAIN_SHEET = "总图纸"
META_SHEET = "_MOSAIBeads_Meta"
_VERSION = 1
_HEADER_MARK = "行/列"
_GRID_ROW = 5
_GRID_COL = 2
_CELL_WIDTH = 3.43
_CELL_HEIGHT = 19
_MAX_ARCHIVE_BYTES = 192 * 1024 * 1024
_MAX_PART_BYTES = 64 * 1024 * 1024

_CENTER = Alignment(horizontal="center", vertical="center")
_BORDER_SIDE = Side(style="thin", color="FFD4DBE3")
_BORDER = Border(left=_BORDER_SIDE, right=_BORDER_SIDE, top=_BORDER_SIDE, bottom=_BORDER_SIDE)
_AXIS_FONT = Font(name="Calibri", size=9, bold=True, color="FF26394C")
_MARK_FONT = Font(name="Calibri", size=7, bold=True, color="FF26394C")
_TEXT_FONT = Font(name="Calibri", size=11, color="FF233445")
_TITLE_FONT = Font(name="Calibri", size=15, bold=True, color="FF152938")
_BOLD_FONT = Font(name="Calibri", size=11, bold=True, color="FF152938")
_AXIS_FILL = PatternFill("solid", fgColor="FFE8EEF5")
_BLACK = PatternFill("solid", fgColor="FF000000")


@dataclass(frozen=True)
class _Area:
    row: int
    col: int
    height: int
    width: int


def _cell(sheet, value=None, *, font=None, fill=None, bordered=False, center=False, text=False):
    cell = WriteOnlyCell(sheet, value=value)
    if font is not None:
        cell.font = font
    if fill is not None:
        cell.fill = fill
    if bordered:
        cell.border = _BORDER
    if center:
        cell.alignment = _CENTER
    if text:
        cell.data_type = "s"
        cell.number_format = "@"
    return cell


def _swatch(color: BeadColor):
    return PatternFill("solid", fgColor="FF" + color.hex.removeprefix("#").upper())


def _code_font(ink: str):
    return Font(name="Calibri", size=8, bold=True, color="FF" + ink)


def _layout_sheet(sheet, pattern: BeadPattern, color: BeadColor | None) -> int:
    sheet.sheet_view.showGridLines = False
    sheet.sheet_view.zoomScale = 90
    sheet.freeze_panes = "A5"
    sheet.sheet_format.defaultRowHeight = _CELL_HEIGHT
    sheet.sheet_format.customHeight = True
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.paperSize = Worksheet.PAPERSIZE_A4
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.column_dimensions["A"].width = _CELL_WIDTH
    sheet.column_dimensions["A"].min = 1
    sheet.column_dimensions["A"].max = pattern.width + 2
    legend_col = pattern.width + 4
    widths = (_CELL_WIDTH, 10, 34, 10) if color is None else (_CELL_WIDTH,) * 4 + (36,)
    for index, width in enumerate(widths):
        sheet.column_dimensions[get_column_letter(legend_col + index)].width = width
    sheet.column_dimensions[get_column_letter(legend_col - 1)].width = 3.2
    sheet.row_dimensions[1].height = 24
    last_row = max(_GRID_ROW + pattern.height, 5 + pattern.used_color_count() if color is None else 8)
    for row in range(2, last_row + 1):
        sheet.row_dimensions[row].height = _CELL_HEIGHT
    last_col = legend_col + len(widths) - 1
    sheet.print_area = f"A1:{get_column_letter(last_col)}{last_row}"
    return legend_col


def _write_sheet(sheet, pattern: BeadPattern, inventory: list[tuple[BeadColor, int]], color: BeadColor | None = None):
    legend_col = _layout_sheet(sheet, pattern, color)
    main_sheet = color is None
    title = "MOSAIBeads 总图纸" if main_sheet else f"MOSAIBeads 色号 {color.code}"
    guide = ("修改格内色号，留空可删豆。保存后在 MOSAIBeads 中重新导入。"
             if main_sheet else "按黑底白字的位置摆放当前色号。")
    sheet.append([_cell(sheet, title, font=_TITLE_FONT)])
    sheet.append([_cell(sheet, guide, font=_TEXT_FONT)])
    summary = f"{pattern.palette.brand}   {pattern.width} × {pattern.height} 格"
    if main_sheet:
        summary += f"   共 {pattern.total_beads():,} 颗   {len(inventory)} 色"
    sheet.append([_cell(sheet, summary, font=_TEXT_FONT)])

    def axis(value):
        return _cell(sheet, value, font=_MARK_FONT if value == _HEADER_MARK else _AXIS_FONT,
                     fill=_AXIS_FILL, center=True)

    blank = _cell(sheet, bordered=True)
    if main_sheet:
        tiles = {
            item.code: _cell(sheet, item.code, font=_code_font(contrast_ink(item.rgb)[1:]), fill=_swatch(item),
                             bordered=True, center=True, text=True)
            for item, _ in inventory
        }
    else:
        tiles = {color.code: _cell(sheet, color.code, font=_code_font("FFFFFF"), fill=_BLACK,
                                  bordered=True, center=True, text=True)}
    sheet.append([axis(_HEADER_MARK), *(axis(i) for i in range(1, pattern.width + 1)), None, None,
                  _cell(sheet, "豆量统计" if main_sheet else "颜色与用量", font=_BOLD_FONT)])
    row_count = max(pattern.height + 1, len(inventory) + 1 if main_sheet else 4)
    for offset in range(row_count):
        if offset < pattern.height:
            axis_value = offset + 1
            row = [axis(axis_value), *(tiles.get(code, blank) for code in pattern.grid_codes[offset]), axis(axis_value)]
        elif offset == pattern.height:
            row = [None, *(axis(i) for i in range(1, pattern.width + 1)), None]
        else:
            row = [None] * (pattern.width + 2)
        if main_sheet:
            if offset == 0:
                right = [None, *(_cell(sheet, value, font=_BOLD_FONT) for value in ("色号", "名称", "颗数"))]
            elif offset <= len(inventory):
                item, quantity = inventory[offset - 1]
                right = [_cell(sheet, fill=_swatch(item), bordered=True), _cell(sheet, item.code, text=True),
                         _cell(sheet, item.name, font=_TEXT_FONT), _cell(sheet, quantity)]
            else:
                right = []
        else:
            labels = (f"色号  {color.code}", f"名称  {color.name}", f"颗数  {pattern.counts[color.code]:,}")
            right = ([_cell(sheet, fill=_swatch(color))] * 3 + [None, _cell(sheet, labels[offset], font=_TEXT_FONT)]
                     if offset < 3 else [])
        if right:
            row.extend([None] * (legend_col - len(row) - 1))
            row.extend(right)
        sheet.append(row)


def export_excel(pattern: BeadPattern) -> bytes:
    """Stream the master grid, one grid per used color, and format metadata."""
    workbook = Workbook(write_only=True)
    inventory = bead_inventory(pattern)
    _write_sheet(workbook.create_sheet(MAIN_SHEET), pattern, inventory)
    for color, _ in inventory:
        _write_sheet(workbook.create_sheet(color.code), pattern, inventory, color)
    meta = workbook.create_sheet(META_SHEET)
    meta.sheet_state = "hidden"
    for key, value in (
        ("format_version", _VERSION), ("palette_id", pattern.palette.id), ("brand", pattern.palette.brand),
        ("product", pattern.palette.product), ("width", pattern.width), ("height", pattern.height),
        ("grid_row", _GRID_ROW), ("grid_col", _GRID_COL),
    ):
        meta.append((key, value))
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def _validate_archive(file: BinaryIO) -> None:
    size = file.seek(0, 2)
    file.seek(0)
    if size > _MAX_ARCHIVE_BYTES:
        raise ValueError("Excel 文件过大。")
    with ZipFile(file) as archive:
        parts = archive.infolist()
        if len(parts) > 4096 or any(item.file_size > _MAX_PART_BYTES for item in parts):
            raise ValueError("Excel 工作簿内部部件过大。")
    file.seek(0)


def _validate_area(area: _Area) -> _Area:
    if not 1 <= area.width <= MAX_PATTERN_SIDE or not 1 <= area.height <= MAX_PATTERN_SIDE:
        raise ValueError(f"Excel 图纸每边须为 1–{MAX_PATTERN_SIDE} 格。")
    return area


def _from_metadata(sheet) -> tuple[_Area, str]:
    data = {key: value for key, value in sheet.iter_rows(min_row=1, max_row=24, max_col=2, values_only=True)
            if key is not None}
    if type(data.get("format_version")) is not int or data["format_version"] != _VERSION:
        raise ValueError("Excel 图纸格式版本无效或暂不支持。")
    if data.get("grid_row") != _GRID_ROW or data.get("grid_col") != _GRID_COL:
        raise ValueError("Excel 图纸起点元数据无效。")
    height, width = data.get("height"), data.get("width")
    if type(height) is not int or type(width) is not int or not isinstance(data.get("palette_id"), str):
        raise ValueError("Excel 图纸的尺寸或色板元数据无效。")
    return _validate_area(_Area(_GRID_ROW, _GRID_COL, height, width)), data["palette_id"]


def _axis_length(values) -> int:
    length = 0
    for index, value in enumerate(values, start=1):
        if type(value) is not int or value != index:
            break
        length = index
    return length


def _without_metadata(sheet) -> _Area:
    header = next(sheet.iter_rows(min_row=_GRID_ROW - 1, max_row=_GRID_ROW - 1,
                                  max_col=MAX_PATTERN_SIDE + 2, values_only=True), ())
    if header and header[0] == _HEADER_MARK:
        rows = sheet.iter_rows(min_row=_GRID_ROW, max_row=_GRID_ROW + MAX_PATTERN_SIDE,
                               max_col=1, values_only=True)
        width, height = _axis_length(header[1:]), _axis_length(value for (value,) in rows)
        if not width or not height:
            raise ValueError("总图纸的行列坐标损坏，无法确定图纸尺寸。")
        return _validate_area(_Area(_GRID_ROW, _GRID_COL, height, width))
    if sheet.max_row is not None and sheet.max_column is not None:
        return _validate_area(_Area(1, 1, sheet.max_row, sheet.max_column))
    # Some streaming XLSX producers omit the used-range dimensions.
    width = height = 0
    for row, cells in enumerate(sheet.iter_rows(max_row=MAX_PATTERN_SIDE + 1, max_col=MAX_PATTERN_SIDE + 1,
                                                values_only=True), start=1):
        for col, value in enumerate(cells, start=1):
            if value is not None:
                width = max(width, col)
                height = row
    return _validate_area(_Area(1, 1, height, width))


def import_excel(file: BinaryIO, fallback_palette_id: str | None = None) -> BeadPattern:
    """Read literal codes from Sheet 1. Blank cells remove beads."""
    try:
        _validate_archive(file)
        workbook = load_workbook(file, read_only=True, data_only=False, keep_links=False)
        try:
            sheet = workbook.worksheets[0]
            if sheet.title == META_SHEET:
                raise ValueError("第一张工作表应为总图纸。")
            if META_SHEET in workbook.sheetnames:
                area, palette_id = _from_metadata(workbook[META_SHEET])
            else:
                if not fallback_palette_id:
                    raise ValueError("工作簿缺少色板元数据，请选择导入色板后重试。")
                area, palette_id = _without_metadata(sheet), fallback_palette_id
            palette = load_palette(palette_id)
            lookup = {color.code.casefold(): color.code for color in palette.colors}
            # Ignore stale dimension hints for the known grid area.
            sheet.reset_dimensions()
            grid = []
            rows = sheet.iter_rows(min_row=area.row, max_row=area.row + area.height - 1,
                                   min_col=area.col, max_col=area.col + area.width - 1)
            for row, cells in enumerate(rows, start=1):
                codes = []
                for col, cell in enumerate(cells, start=1):
                    value = cell.value
                    coordinate = f"{get_column_letter(area.col + col - 1)}{area.row + row - 1}"
                    location = f"第 {row} 行、第 {col} 列（{coordinate}）"
                    if cell.data_type == "f":
                        raise ValueError(f"{location}含有公式，请粘贴色号文字。")
                    text = str(value).strip() if value is not None else ""
                    if text and text.casefold() not in lookup:
                        shown = text[:50]
                        raise ValueError(f"{location}的色号“{shown}”不在 {palette.brand} 色板中。")
                    codes.append(lookup[text.casefold()] if text else None)
                grid.append(codes)
            grid.extend([[None] * area.width for _ in range(area.height - len(grid))])
            pattern = pattern_from_codes(grid, palette)
            pattern.metadata["source_kind"] = "excel"
            return pattern
        finally:
            workbook.close()
    except (BadZipFile, InvalidFileException, ParseError, ImportError, OSError, KeyError, IndexError) as exc:
        raise ValueError("无法读取此 Excel 文件，请使用有效的 .xlsx 工作簿。") from exc
