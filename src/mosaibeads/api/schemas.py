"""Validate the API's JSON configuration and preview requests."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter, model_validator
from pydantic.dataclasses import dataclass

from ..core import ConvertConfig
from ..io.exporters import MajorInterval, PrintLayout
from ..io.grid import MAX_PATTERN_SIDE
from ..parser.grid_parser import MAX_GRID_CELLS, GridGeometry


Channel = Annotated[int, Field(ge=0, le=255)]
RGB = tuple[Channel, Channel, Channel]


@dataclass(config=ConfigDict(extra="forbid", strict=True, allow_inf_nan=False))
class _ConvertOptions(ConvertConfig):
    bg_color: RGB = ConvertConfig.bg_color
    target_width: PositiveInt = ConvertConfig.target_width
    target_height: PositiveInt | None = ConvertConfig.target_height


_CONFIG_ADAPTER = TypeAdapter(_ConvertOptions)


def parse_convert_config(config_json: str | None) -> ConvertConfig:
    if config_json is None:
        return ConvertConfig()
    return _CONFIG_ADAPTER.validate_json(config_json)


class GridOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    cols: int = Field(ge=1, le=MAX_GRID_CELLS)
    rows: int = Field(ge=1, le=MAX_GRID_CELLS)
    offset_x: float
    offset_y: float
    pitch_x: float = Field(ge=1)
    pitch_y: float = Field(ge=1)

    def geometry(self) -> GridGeometry:
        return GridGeometry(**self.model_dump())


class PreviewRequest(BaseModel):
    width: PositiveInt
    height: PositiveInt
    palette_id: str
    grid_codes: list[list[str | None]]
    cell_size: PositiveInt = 24
    draw_grid: bool = True
    draw_codes: bool = True
    bg_rgb: RGB = (248, 250, 252)

    @model_validator(mode="after")
    def check_grid_dimensions(self) -> "PreviewRequest":
        if len(self.grid_codes) != self.height or any(
            len(row) != self.width for row in self.grid_codes
        ):
            raise ValueError("grid_codes must match the specified width and height")
        return self


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    width: int = Field(ge=1, le=MAX_PATTERN_SIDE)
    height: int = Field(ge=1, le=MAX_PATTERN_SIDE)
    palette_id: str
    grid_codes: list[list[str | None]]
    cell_size: int = Field(default=36, ge=24, le=64)
    major_every: MajorInterval = 10
    board_guides: bool = True
    pdf_layout: PrintLayout = "a4"

    @model_validator(mode="after")
    def check_grid_dimensions(self) -> "ExportRequest":
        if len(self.grid_codes) != self.height or any(len(row) != self.width for row in self.grid_codes):
            raise ValueError("图纸行列数与色号矩阵不一致。")
        return self
