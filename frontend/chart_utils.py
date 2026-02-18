"""Highcharts JSON to Plotly conversion utility."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped]
from plotly.subplots import make_subplots  # type: ignore[import-untyped]


def _parse_date_utc(val: str) -> datetime:
    """Parse a 'Date.UTC(year, month0, day)' string into a datetime."""
    m = re.match(r"Date\.UTC\((\d+),\s*(\d+),\s*(\d+)\)", val)
    if m is None:
        raise ValueError(f"Cannot parse Date.UTC string: {val}")
    year = int(m.group(1))
    month = int(m.group(2)) + 1  # JS months are 0-indexed
    day = int(m.group(3))
    return datetime(year, month, day)


def _parse_x_value(val: Any) -> Any:
    """Parse an x-axis value: Date.UTC string, ms timestamp, or passthrough."""
    if isinstance(val, str) and val.startswith("Date.UTC("):
        return _parse_date_utc(val)
    if isinstance(val, (int, float)) and val > 1e12:
        # Millisecond timestamp
        return pd.to_datetime(val, unit="ms")
    return val


def _extract_xy(
    data: list[Any],
) -> tuple[list[Any], list[Any]]:
    """Extract x and y values from a Highcharts series data array.

    Handles:
    - [[x, y], ...] pairs
    - [{"x": ..., "y": ...}, ...]
    - [y, y, ...] plain numbers (x will be index-based)
    """
    xs: list[Any] = []
    ys: list[Any] = []
    for i, point in enumerate(data):
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            xs.append(_parse_x_value(point[0]))
            ys.append(point[1])
        elif isinstance(point, dict):
            if "x" in point:
                xs.append(_parse_x_value(point["x"]))
            else:
                xs.append(i)
            ys.append(point.get("y", 0))
        else:
            # Plain number
            xs.append(i)
            ys.append(point)
    return xs, ys


def _get_chart_type(chart_json: dict[str, Any]) -> str:
    """Determine the top-level chart type."""
    return str(chart_json.get("chart", {}).get("type", "line")).lower()


def _get_series_type(series: dict[str, Any], default: str) -> str:
    """Get the type for a specific series, falling back to chart default."""
    return str(series.get("type", default)).lower()


def _has_dual_axis(chart_json: dict[str, Any]) -> bool:
    """Check if the chart has two yAxis entries."""
    y_axis = chart_json.get("yAxis", {})
    return isinstance(y_axis, list) and len(y_axis) >= 2


def _build_pie(chart_json: dict[str, Any]) -> go.Figure:
    """Build a Plotly Pie chart."""
    fig = go.Figure()
    for series in chart_json.get("series", []):
        data = series.get("data", [])
        labels: list[str] = []
        values: list[float] = []
        for point in data:
            if isinstance(point, dict):
                labels.append(str(point.get("name", "")))
                values.append(float(point.get("y", 0)))
        fig.add_trace(go.Pie(labels=labels, values=values, name=series.get("name", "")))
    return fig


def _build_line(
    chart_json: dict[str, Any], fill: str | None = None
) -> go.Figure:
    """Build a Plotly Scatter (line/area) chart, optionally with dual y-axis."""
    dual = _has_dual_axis(chart_json)
    categories = chart_json.get("xAxis", {}).get("categories")

    if dual:
        y_axes = chart_json.get("yAxis", [{}, {}])
        y1_title = y_axes[0].get("title", {}).get("text", "")
        y2_title = y_axes[1].get("title", {}).get("text", "") if len(y_axes) > 1 else ""
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.update_yaxes(title_text=y1_title, secondary_y=False)
        fig.update_yaxes(title_text=y2_title, secondary_y=True)
    else:
        fig = go.Figure()

    for series in chart_json.get("series", []):
        s_type = _get_series_type(series, "line")
        data = series.get("data", [])
        xs, ys = _extract_xy(data)

        if categories is not None and all(isinstance(x, int) for x in xs):
            xs = [categories[x] if x < len(categories) else x for x in xs]

        mode = "lines"
        series_fill = fill
        if s_type in ("area", "areaspline"):
            series_fill = "tozeroy"

        trace = go.Scatter(
            x=xs,
            y=ys,
            mode=mode,
            name=series.get("name", ""),
            fill=series_fill,
        )

        if dual:
            secondary = series.get("yAxis", 0) == 1
            fig.add_trace(trace, secondary_y=secondary)
        else:
            fig.add_trace(trace)

    return fig


def _build_bar(chart_json: dict[str, Any], orientation: str = "v") -> go.Figure:
    """Build a Plotly Bar chart (column = vertical, bar = horizontal)."""
    fig = go.Figure()
    categories = chart_json.get("xAxis", {}).get("categories")

    for series in chart_json.get("series", []):
        data = series.get("data", [])
        xs, ys = _extract_xy(data)

        if categories is not None and all(isinstance(x, int) for x in xs):
            xs = [categories[x] if x < len(categories) else x for x in xs]

        if orientation == "h":
            fig.add_trace(
                go.Bar(y=xs, x=ys, name=series.get("name", ""), orientation="h")
            )
        else:
            fig.add_trace(
                go.Bar(x=xs, y=ys, name=series.get("name", ""))
            )

    return fig


def highcharts_to_plotly(chart_json: dict[str, Any]) -> go.Figure:
    """Convert a Highcharts JSON config dict into a Plotly Figure.

    Handles pie, line, spline, column, bar, area, and areaspline chart types.
    Supports dual-axis charts via make_subplots with secondary_y.
    Falls back to an error annotation figure if conversion fails.
    """
    try:
        chart_type = _get_chart_type(chart_json)

        if chart_type == "pie":
            fig = _build_pie(chart_json)
        elif chart_type in ("line", "spline"):
            fig = _build_line(chart_json)
        elif chart_type in ("column",):
            fig = _build_bar(chart_json, orientation="v")
        elif chart_type == "bar":
            fig = _build_bar(chart_json, orientation="h")
        elif chart_type in ("area", "areaspline"):
            fig = _build_line(chart_json, fill="tozeroy")
        else:
            # Unknown type — try as line
            fig = _build_line(chart_json)

        # Apply title and axis labels
        title_text = chart_json.get("title", {}).get("text", "")
        fig.update_layout(title_text=title_text)

        # x-axis label
        x_title = chart_json.get("xAxis", {}).get("title", {}).get("text")
        if x_title:
            fig.update_xaxes(title_text=x_title)

        # y-axis label (skip if dual-axis — already set)
        if not _has_dual_axis(chart_json):
            y_axis = chart_json.get("yAxis", {})
            if isinstance(y_axis, dict):
                y_title = y_axis.get("title", {}).get("text")
                if y_title:
                    fig.update_yaxes(title_text=y_title)

            # Handle reversed y-axis (used by drawdown charts)
            if isinstance(y_axis, dict) and y_axis.get("reversed"):
                fig.update_yaxes(autorange="reversed")

        return fig

    except Exception as exc:
        # Fallback: return a figure with error text
        fig = go.Figure()
        fig.add_annotation(
            text=f"Chart conversion error: {exc}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 14, "color": "red"},
        )
        fig.update_layout(
            title_text=chart_json.get("title", {}).get("text", "Chart Error")
        )
        return fig
