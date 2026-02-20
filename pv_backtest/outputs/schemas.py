"""Output schemas for charts and tables.

Defines Pydantic v2 models for Highcharts-compatible chart output
and structured table output. All models are JSON-serializable.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


def date_utc(year: int, month: int, day: int) -> str:
    """Format a date as Date.UTC(y, m0, d) where m0 is 0-indexed month.

    This produces a string representation compatible with Highcharts
    JavaScript Date.UTC() calls.
    """
    return f"Date.UTC({year}, {month - 1}, {day})"


class TableCell(BaseModel):
    """A single cell in a table header or body row."""

    text: str
    rowspan: int = 1
    colspan: int = 1
    align_class: str = ""


class TableOutput(BaseModel):
    """Structured table output with header, body, and optional footer rows."""

    caption: str | None = None
    header_rows: list[list[TableCell]]
    body_rows: list[list[Any]]
    footer_rows: list[list[Any]] | None = None
    _table_id: int = 0

    def __init__(self, *, _table_id: int = 0, **data: Any) -> None:
        super().__init__(**data)
        object.__setattr__(self, "_table_id", _table_id)


class ChartOutput(BaseModel):
    """Highcharts-compatible chart output schema.

    All fields map to Highcharts configuration options.
    Datetime values in series data use Date.UTC(y, m0, d) format
    where m0 is 0-indexed month.
    """

    chart: dict[str, Any] = {}
    title: dict[str, Any] = {}
    xAxis: dict[str, Any] = {}
    yAxis: dict[str, Any] | list[dict[str, Any]] = {}
    series: list[dict[str, Any]] = []
    tooltip: dict[str, Any] = {}
    plotOptions: dict[str, Any] = {}
    legend: dict[str, Any] = {}
    _placeholder: bool = False
    _chart_id: int = 0

    def __init__(
        self,
        *,
        _placeholder: bool = False,
        _chart_id: int = 0,
        **data: Any,
    ) -> None:
        super().__init__(**data)
        object.__setattr__(self, "_placeholder", _placeholder)
        object.__setattr__(self, "_chart_id", _chart_id)
