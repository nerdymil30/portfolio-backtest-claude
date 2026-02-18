"""PV Backtest Engine — Streamlit Frontend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from api_client import BacktestAPIClient

st.set_page_config(
    page_title="PV Backtest Engine",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CATEGORY_MAP: dict[str, str] = {
    "Large Cap": "Equity Scheme - Large Cap Fund",
    "Small Cap": "Equity Scheme - Small Cap Fund",
    "Mid Cap": "Equity Scheme - Mid Cap Fund",
    "Flexi Cap": "Equity Scheme - Flexi Cap Fund",
    "Value": "Equity Scheme - Value Fund",
    "ELSS": "Equity Scheme - ELSS",
    "Index": "Other Scheme - Index Funds",
    "Multi Cap": "Equity Scheme - Multi Cap Fund",
    "Focused": "Equity Scheme - Focused Fund",
    "Hybrid": "Hybrid Scheme - Aggressive Hybrid Fund",
    "Sectoral/Thematic": "Equity Scheme - Sectoral/ Thematic",
}

REBALANCE_OPTIONS = ["None", "Monthly", "Quarterly", "Annual"]

# ---------------------------------------------------------------------------
# Helpers — scheme data loading
# ---------------------------------------------------------------------------

_api_client = BacktestAPIClient()


@st.cache_data(ttl=300)
def _load_schemes_from_api() -> pd.DataFrame | None:
    """Try loading scheme list from the API."""
    try:
        # Search with empty query to get all schemes
        results = _api_client.search_schemes("", limit=5000)
        if results is not None and len(results) > 0:
            return pd.DataFrame(results)
    except Exception:
        pass
    return None


@st.cache_data(ttl=300)
def _load_schemes_from_parquet() -> pd.DataFrame | None:
    """Fallback: read metadata.parquet directly."""
    parquet_path = Path(__file__).resolve().parent.parent / "metadata.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    return None


def load_scheme_data() -> pd.DataFrame:
    """Load scheme data from API (preferred) or parquet fallback."""
    df = _load_schemes_from_api()
    if df is None or df.empty:
        df = _load_schemes_from_parquet()
    if df is None or df.empty:
        return pd.DataFrame(
            columns=["scheme_code", "scheme_name", "scheme_category", "fund_house"]
        )
    return df


def get_filtered_schemes(
    df: pd.DataFrame, category_label: str
) -> list[tuple[int, str]]:
    """Return list of (scheme_code, display_label) for a category."""
    raw_cat = CATEGORY_MAP.get(category_label)
    if raw_cat is None:
        return []
    filtered = df[df["scheme_category"] == raw_cat]
    result: list[tuple[int, str]] = []
    for _, row in filtered.iterrows():
        code = int(row["scheme_code"])
        name = str(row["scheme_name"])
        result.append((code, f"{name} ({code})"))
    return sorted(result, key=lambda x: x[1])


# ---------------------------------------------------------------------------
# Portfolio builder widget
# ---------------------------------------------------------------------------


def render_portfolio_builder(
    label: str, key_prefix: str, scheme_df: pd.DataFrame
) -> dict[str, Any]:
    """Render a single portfolio builder inside an expander.

    Returns a dict with name, allocations, and rebalance strategy.
    """
    with st.expander(label, expanded=True):
        name = st.text_input("Portfolio name", value=label, key=f"{key_prefix}_name")

        category = st.selectbox(
            "Category filter",
            options=["All"] + list(CATEGORY_MAP.keys()),
            key=f"{key_prefix}_category",
        )

        # Get schemes for selected category
        if category == "All":
            all_schemes: list[tuple[int, str]] = []
            for cat_label in CATEGORY_MAP:
                all_schemes.extend(get_filtered_schemes(scheme_df, cat_label))
            all_schemes = sorted(set(all_schemes), key=lambda x: x[1])
        else:
            all_schemes = get_filtered_schemes(scheme_df, category)

        # Build option labels and a lookup from label -> code
        option_labels = [s[1] for s in all_schemes]
        label_to_code = {s[1]: s[0] for s in all_schemes}

        selected_labels: list[str] = st.multiselect(
            "Select schemes",
            options=option_labels,
            key=f"{key_prefix}_schemes",
        )

        # Allocation inputs for each selected scheme
        allocations: dict[str, float] = {}
        for lbl in selected_labels:
            code = label_to_code[lbl]
            alloc = st.number_input(
                f"Allocation % — {lbl}",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=1.0,
                key=f"{key_prefix}_alloc_{code}",
            )
            allocations[str(code)] = alloc

        # Live validation of allocation sum
        total = sum(allocations.values())
        if len(allocations) > 0:
            if abs(total - 100.0) < 0.01:
                st.markdown(
                    f":green[Total allocation: **{total:.1f}%** ✓]"
                )
            else:
                st.markdown(
                    f":red[Total allocation: **{total:.1f}%** (must equal 100%)]"
                )

        rebalance = st.selectbox(
            "Rebalance strategy",
            options=REBALANCE_OPTIONS,
            key=f"{key_prefix}_rebalance",
        )

    return {
        "name": name,
        "allocations": allocations,
        "rebalance": rebalance,
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

scheme_df = load_scheme_data()

with st.sidebar:
    st.header("Configuration")

    p1_config = render_portfolio_builder("Portfolio 1", "p1", scheme_df)
    p2_config = render_portfolio_builder("Portfolio 2", "p2", scheme_df)

# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------

st.title("PV Backtest Engine")
st.markdown("Configure and run a backtest")
