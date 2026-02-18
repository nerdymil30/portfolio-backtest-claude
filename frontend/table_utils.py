"""Table rendering utilities — converts engine TableOutput JSON to DataFrames."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def table_to_dataframe(table_json: dict[str, Any]) -> tuple[str, pd.DataFrame]:
    """Convert a TableOutput dict into a (caption, DataFrame) pair.

    Parameters
    ----------
    table_json:
        A dict matching the ``TableOutput`` schema with keys
        ``caption``, ``header_rows``, ``body_rows``, and optionally
        ``footer_rows``.

    Returns
    -------
    tuple[str, pd.DataFrame]
        The table caption (or ``""`` if absent) and the resulting
        DataFrame.
    """
    caption: str = table_json.get("caption") or ""

    # --- Column names from header_rows ---
    header_rows: list[list[Any]] = table_json.get("header_rows", [])
    columns: list[str] = _flatten_headers(header_rows)

    # --- Body rows ---
    body_rows: list[list[Any]] = table_json.get("body_rows", [])

    # --- Footer rows (append to body if present) ---
    footer_rows: list[list[Any]] | None = table_json.get("footer_rows")
    if footer_rows:
        body_rows = body_rows + footer_rows

    if not body_rows:
        return caption, pd.DataFrame(columns=columns if columns else None)

    df = pd.DataFrame(body_rows, columns=columns if columns else None)
    return caption, df


def _flatten_headers(header_rows: list[list[Any]]) -> list[str]:
    """Flatten potentially multi-row headers into a single list of column names.

    Each row is a list of ``TableCell`` dicts (with ``text``, ``rowspan``,
    ``colspan``) or plain strings.  For multi-row headers we join the
    text of each column across rows with `` — `` as separator.
    """
    if not header_rows:
        return []

    # Determine total number of columns from the first row, accounting
    # for colspans.
    total_cols = 0
    for cell in header_rows[0]:
        colspan = _cell_colspan(cell)
        total_cols += colspan

    if total_cols == 0:
        return []

    # Build a grid: rows × cols of cell text values, handling spans.
    num_rows = len(header_rows)
    grid: list[list[str]] = [[""] * total_cols for _ in range(num_rows)]

    for r_idx, row in enumerate(header_rows):
        col_cursor = 0
        for cell in row:
            text = _cell_text(cell)
            rowspan = _cell_rowspan(cell)
            colspan = _cell_colspan(cell)

            # Advance past cells already filled by a prior rowspan
            while col_cursor < total_cols and grid[r_idx][col_cursor] != "":
                col_cursor += 1

            for dr in range(rowspan):
                for dc in range(colspan):
                    target_r = r_idx + dr
                    target_c = col_cursor + dc
                    if target_r < num_rows and target_c < total_cols:
                        grid[target_r][target_c] = text

            col_cursor += colspan

    # Collapse rows into single column names
    columns: list[str] = []
    for c in range(total_cols):
        parts: list[str] = []
        seen: set[str] = set()
        for r in range(num_rows):
            val = grid[r][c].strip()
            if val and val not in seen:
                parts.append(val)
                seen.add(val)
        columns.append(" — ".join(parts) if parts else f"col_{c}")

    return columns


def _cell_text(cell: Any) -> str:
    if isinstance(cell, dict):
        return str(cell.get("text", ""))
    return str(cell)


def _cell_rowspan(cell: Any) -> int:
    if isinstance(cell, dict):
        return int(cell.get("rowspan", 1))
    return 1


def _cell_colspan(cell: Any) -> int:
    if isinstance(cell, dict):
        return int(cell.get("colspan", 1))
    return 1


def render_table(
    table_json: dict[str, Any], *, use_container_width: bool = True
) -> None:
    """Render a ``TableOutput`` dict into Streamlit as a subheader + dataframe.

    Shows *"No data available"* when the table body is empty.
    """
    caption, df = table_to_dataframe(table_json)

    if caption:
        st.subheader(caption)

    if df.empty:
        st.info("No data available")
    else:
        st.dataframe(df, use_container_width=use_container_width, hide_index=True)
