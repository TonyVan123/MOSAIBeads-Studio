import csv
import re
from io import BytesIO, StringIO

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook
from openpyxl.styles import PatternFill
from PIL import Image

from mosaibeads.api.app import create_app
from mosaibeads.io.excel import MAIN_SHEET, META_SHEET, export_excel, import_excel
from mosaibeads.io.exporters import export_inventory_csv, export_pattern_pdf, export_pattern_png
from mosaibeads.io.grid import pattern_from_codes


def _save(workbook):
    file = BytesIO()
    workbook.save(file)
    file.seek(0)
    return file


def _page_count(pdf):
    return len(re.findall(rb"/Type\s+/Page\b", pdf))


def test_workbook_layout_hidden_metadata_and_color_sheets():
    grid = [["H7", "H13", None], ["H13", "H7", "H13"]]
    pattern = pattern_from_codes(grid, "mard-221")
    workbook = load_workbook(BytesIO(export_excel(pattern)))
    assert workbook.sheetnames == [MAIN_SHEET, "H13", "H7", META_SHEET]
    sheet = workbook.worksheets[0]
    assert sheet["A4"].value == "行/列"
    assert [sheet.cell(4, col).value for col in (2, 3, 4)] == [1, 2, 3]
    assert [sheet.cell(7, col).value for col in (2, 3, 4)] == [1, 2, 3]
    assert [sheet[address].value for address in ("A5", "E5", "A6", "E6")] == [1, 1, 2, 2]
    assert sheet.sheet_format.defaultRowHeight == 19
    assert sheet.sheet_format.customHeight
    assert sheet.row_dimensions[5].height == 19
    assert sheet.column_dimensions["A"].width == 3.43
    assert sheet.column_dimensions["A"].max == 5

    for row, cells in enumerate(grid, start=5):
        for col, code in enumerate(cells, start=2):
            cell = sheet.cell(row, col)
            assert cell.value == code
            assert cell.border.left.style == "thin"
            if code is not None:
                expected = pattern.palette.colors[pattern.palette.code_to_idx[code]]
                assert cell.fill.fgColor.rgb == "FF" + expected.hex[1:].upper()
                assert cell.data_type == "s" and cell.number_format == "@"
    assert sheet["B5"].font.color.rgb == "FFFFFFFF"
    assert sheet["C5"].font.color.rgb == "FF000000"
    assert sheet["J6"].value == 3 and sheet["J7"].value == 2

    for code in ("H13", "H7"):
        single = workbook[code]
        expected = pattern.palette.colors[pattern.palette.code_to_idx[code]]
        for row, cells in enumerate(grid, start=5):
            for col, original in enumerate(cells, start=2):
                cell = single.cell(row, col)
                assert cell.border.left.style == "thin"
                if original == code:
                    assert cell.value == code and cell.fill.fgColor.rgb == "FF000000"
                    assert cell.font.color.rgb == "FFFFFFFF"
                else:
                    assert cell.value is None and cell.fill.patternType is None
        swatches = [single.cell(row, col).fill.fgColor.rgb for row in (5, 6, 7) for col in (7, 8, 9)]
        assert swatches == ["FF" + expected.hex[1:].upper()] * 9
        assert code in single["K5"].value and expected.name in single["K6"].value
        assert str(pattern.counts[code]) in single["K7"].value

    meta = workbook[META_SHEET]
    assert meta.sheet_state == "hidden"
    detail = dict(meta.values)
    assert (detail["format_version"], detail["brand"], detail["palette_id"], detail["width"], detail["height"]) == (
        1, "MARD", "mard-221", 3, 2,
    )


def test_metadata_free_import_keeps_empty_boundary_and_uses_selected_palette():
    source = pattern_from_codes([["P02", None], [None, None]], "perler-midi")
    workbook = load_workbook(BytesIO(export_excel(source)))
    del workbook[META_SHEET]
    workbook.worksheets[0]["B5"] = " p01 "
    workbook.worksheets[0].title = "Sheet 1"
    file = _save(workbook)
    with pytest.raises(ValueError, match="请选择导入色板"):
        import_excel(file)
    updated = import_excel(file, "perler-midi")
    assert updated.grid_codes == [["P01", None], [None, None]]
    assert updated.palette_id == "perler-midi"


def test_plain_workbook_allows_literal_grid_when_palette_is_known():
    workbook = Workbook()
    workbook.active.append(["A1", None, "A2"])
    workbook.active.append([None, "H7"])
    result = import_excel(_save(workbook), "mard-221")
    assert result.grid_codes == [["A1", None, "A2"], [None, "H7", None]]


@pytest.mark.parametrize("value,message", [
    ("ZZZ", "色号“ZZZ”不在 MARD 色板中"),
    ('="H7"', "含有公式，请粘贴色号文字"),
])
def test_import_rejects_invalid_cell_with_grid_and_excel_coordinates(value, message):
    source = pattern_from_codes([["H7", None], [None, "H13"]], "mard-221")
    workbook = load_workbook(BytesIO(export_excel(source)))
    workbook.worksheets[0]["C6"] = value
    with pytest.raises(ValueError) as error:
        import_excel(_save(workbook))
    assert "第 2 行、第 2 列（C6）" in str(error.value)
    assert message in str(error.value)


def test_empty_patterns_and_invalid_archives():
    pattern = pattern_from_codes([[None, None]], "mard-221")
    file = BytesIO(export_excel(pattern))
    assert load_workbook(file).sheetnames == [MAIN_SHEET, META_SHEET]
    assert import_excel(file).grid_codes == [[None, None]]
    assert len(export_inventory_csv(pattern).decode("utf-8-sig").splitlines()) == 1
    assert _page_count(export_pattern_pdf(pattern)) == 2
    with pytest.raises(ValueError, match="有效的 .xlsx"):
        import_excel(BytesIO(b"not a workbook"))


def test_print_layout_high_resolution_guides_and_csv_counts():
    grid = [[None] * 31 for _ in range(30)]
    grid[0][0] = "H7"
    grid[29][30] = "H13"
    grid[0][30] = "H13"
    pattern = pattern_from_codes(grid, "mard-221")
    with Image.open(BytesIO(export_pattern_png(pattern, cell_size=36, major_every=5))) as png:
        assert png.info["dpi"][0] == pytest.approx(300, abs=0.1)
        assert png.width > 31 * 36 and png.height > 30 * 36
        x, y = (png.width - 31 * 36) // 2, 82 + 36
        assert png.getpixel((x + 3, y + 3)) == pattern.palette.colors[pattern.palette.code_to_idx["H7"]].rgb
        assert png.getpixel((x + 36, y + 7)) == (182, 191, 202)
        assert png.getpixel((x + 5 * 36, y + 7)) == (51, 70, 92)
        assert png.getpixel((x + 29 * 36, y + 7)) == (179, 98, 32)

    a4 = export_pattern_pdf(pattern)
    boards = export_pattern_pdf(pattern, layout="boards")
    assert a4.startswith(b"%PDF-") and boards.startswith(b"%PDF-")
    assert _page_count(a4) == 2
    assert _page_count(boards) == 5
    raw = export_inventory_csv(pattern)
    assert raw.startswith(b"\xef\xbb\xbf")
    by_code = {row["色号"]: int(row["颗数"]) for row in csv.DictReader(StringIO(raw.decode("utf-8-sig")))}
    assert by_code == {"H7": 1, "H13": 2}


def test_api_excel_round_trip_on_real_image_and_reexport():
    with TestClient(create_app()) as client:
        generated = client.post("/api/convert", data={
            "sample_name": "pet_chelsea.png", "config_json": '{"target_width":32, "image_type":"pet"}',
        })
        assert generated.status_code == 200, generated.text
        exported = {key: generated.json()[key] for key in ("width", "height", "palette_id", "grid_codes")}
        excel = client.post("/api/export/xlsx", json=exported)
        assert excel.status_code == 200
        assert 'filename="mosaibeads-32x21.xlsx"' in excel.headers["content-disposition"]
        workbook = load_workbook(BytesIO(excel.content))
        main = workbook.worksheets[0]
        grid = exported["grid_codes"]
        changed_code = "H7" if grid[0][0] != "H7" else "H13"
        original_fill = main["B5"].fill.fgColor.rgb
        main["B5"] = changed_code
        main["C5"] = None
        main["C5"].fill = PatternFill("solid", fgColor="FFFF0000")
        main["E6"].fill = PatternFill("solid", fgColor="FF0000FF")
        workbook.worksheets[1]["B5"] = "IGNORE THIS"
        assert main["B5"].fill.fgColor.rgb == original_fill

        response = client.post("/api/import/xlsx", data={"fallback_palette_id": "perler-midi"},
                               files={"file": ("edited.xlsx", _save(workbook).getvalue())})
        assert response.status_code == 200, response.text
        parsed = response.json()
        grid[0][0], grid[0][1] = changed_code, None
        assert parsed["grid_codes"] == grid
        assert parsed["total_beads"] == sum(code is not None for row in grid for code in row)
        assert parsed["palette_id"] == "mard-221" and parsed["metrics"] is None

        for kind, magic in (("png", b"\x89PNG"), ("pdf", b"%PDF-"), ("csv", b"\xef\xbb\xbf")):
            response = client.post(f"/api/export/{kind}", json=exported)
            assert response.status_code == 200 and response.content.startswith(magic)
        edited = client.post("/api/export/xlsx", json=exported)
        assert import_excel(BytesIO(edited.content)).grid_codes == grid
        grid[0][0] = "not a code"
        assert client.post("/api/export/png", json=exported).status_code == 400
