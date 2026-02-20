"""PV Backtest Engine — Streamlit Frontend."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from api_client import APIError, BacktestAPIClient
from chart_utils import highcharts_to_plotly
import plotly.graph_objects as go  # type: ignore[import-untyped]
from table_utils import render_table, table_to_dataframe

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
# Preset definitions
# ---------------------------------------------------------------------------

# Each preset pair: (display_name, p1_def, p2_def, benchmark_code, benchmark_name)
# p1_def / p2_def: (name, {scheme_code_str: alloc_pct, ...}, rebalance_strategy)

PresetPortfolio = dict[str, Any]  # name, allocations, rebalance

PRESET_PORTFOLIOS: dict[str, PresetPortfolio] = {
    "P01": {
        "name": "Large Cap Stalwarts",
        "allocations": {"102000": 40.0, "101635": 30.0, "100475": 30.0},
        "rebalance": "Quarterly",
    },
    "P02": {
        "name": "Small Cap Rockets",
        "allocations": {"100177": 40.0, "103360": 30.0, "102875": 30.0},
        "rebalance": "Quarterly",
    },
    "P03": {
        "name": "Deep Value",
        "allocations": {"100254": 40.0, "103098": 30.0, "101672": 30.0},
        "rebalance": "Annual",
    },
    "P04": {
        "name": "Flexi Growth",
        "allocations": {"100520": 35.0, "100669": 35.0, "103166": 30.0},
        "rebalance": "Quarterly",
    },
    "P05": {
        "name": "ELSS Tax Savers",
        "allocations": {"100175": 35.0, "100354": 35.0, "101979": 30.0},
        "rebalance": "Annual",
    },
    "P06": {
        "name": "Passive Index",
        "allocations": {"100484": 34.0, "100822": 33.0, "102272": 33.0},
        "rebalance": "None",
    },
    "P07": {
        "name": "Mid Cap Dynamos",
        "allocations": {"101065": 35.0, "101539": 30.0, "102528": 35.0},
        "rebalance": "Quarterly",
    },
    "P08": {
        "name": "Aggressive Hybrid",
        "allocations": {"100356": 35.0, "103155": 35.0, "100081": 30.0},
        "rebalance": "Annual",
    },
    "P09": {
        "name": "Multi Cap Blend",
        "allocations": {"100631": 35.0, "101228": 35.0, "101161": 30.0},
        "rebalance": "Quarterly",
    },
    "P10": {
        "name": "Concentrated Focused",
        "allocations": {"103309": 35.0, "102756": 35.0, "104637": 30.0},
        "rebalance": "Quarterly",
    },
}

PRESET_PAIRS: list[tuple[str, str, str]] = [
    ("Large Cap vs Small Cap", "P01", "P02"),
    ("Deep Value vs Flexi Growth", "P03", "P04"),
    ("ELSS vs Passive Index", "P05", "P06"),
    ("Mid Cap vs Aggressive Hybrid", "P07", "P08"),
    ("Multi Cap vs Concentrated Focused", "P09", "P10"),
]

PRESET_OPTIONS = ["Custom"] + [p[0] for p in PRESET_PAIRS]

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


def _resolve_scheme_name(scheme_df: pd.DataFrame, code: int | str) -> str:
    """Look up a scheme name from metadata, fall back to code string."""
    code_int = int(code)
    match = scheme_df[scheme_df["scheme_code"] == code_int]
    if not match.empty:
        return str(match.iloc[0]["scheme_name"])
    return str(code_int)


def render_preset_portfolio(
    label: str, preset: dict[str, Any], scheme_df: pd.DataFrame
) -> None:
    """Render a read-only display of a preset portfolio's holdings."""
    with st.expander(label, expanded=True):
        st.markdown(f"**{preset['name']}**")
        st.caption(f"Rebalance: {preset['rebalance']}")
        for code_str, alloc in preset["allocations"].items():
            name = _resolve_scheme_name(scheme_df, code_str)
            st.markdown(f"- {name} (`{code_str}`) — **{alloc:.0f}%**")
        total = sum(preset["allocations"].values())
        st.markdown(f":green[Total: **{total:.0f}%** ✓]")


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

        # Track selection changes to reset allocations to equal-weight
        n_selected = len(selected_labels)
        prev_count_key = f"__{key_prefix}_prev_count"
        prev_count = st.session_state.get(prev_count_key, 0)

        if n_selected != prev_count:
            # Selection changed — clear stored allocation values so defaults apply
            for lbl in selected_labels:
                code = label_to_code[lbl]
                alloc_key = f"{key_prefix}_alloc_{code}"
                if alloc_key in st.session_state:
                    del st.session_state[alloc_key]
            st.session_state[prev_count_key] = n_selected

        # Equal-weight default: 100 / n_schemes, rounded to 1 decimal
        default_alloc = round(100.0 / n_selected, 1) if n_selected > 0 else 0.0

        # Allocation inputs for each selected scheme
        allocations: dict[str, float] = {}
        for lbl in selected_labels:
            code = label_to_code[lbl]
            alloc = st.number_input(
                f"Allocation % — {lbl}",
                min_value=0.0,
                max_value=100.0,
                value=default_alloc,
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
# Preset helpers
# ---------------------------------------------------------------------------


def _get_preset_config(
    preset_name: str,
) -> tuple[PresetPortfolio, PresetPortfolio] | None:
    """Return (p1_config, p2_config) for a named preset, or None for Custom."""
    for display, p1_key, p2_key in PRESET_PAIRS:
        if display == preset_name:
            return PRESET_PORTFOLIOS[p1_key], PRESET_PORTFOLIOS[p2_key]
    return None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

scheme_df = load_scheme_data()

with st.sidebar:
    st.header("Configuration")

    # --- Preset selector ---
    preset = st.selectbox("Preset", options=PRESET_OPTIONS, key="preset_selector")

    preset_active = preset != "Custom"
    preset_configs = _get_preset_config(preset) if preset_active else None

    # --- Portfolio builders ---
    if preset_configs is not None:
        # Show read-only preset display
        render_preset_portfolio("Portfolio 1", preset_configs[0], scheme_df)
        render_preset_portfolio("Portfolio 2", preset_configs[1], scheme_df)
        p1_config = dict(preset_configs[0])
        p2_config = dict(preset_configs[1])
    else:
        # Custom mode — full interactive builder
        p1_config = render_portfolio_builder("Portfolio 1", "p1", scheme_df)
        p2_config = render_portfolio_builder("Portfolio 2", "p2", scheme_df)

    # --- Benchmark ---
    st.subheader("Benchmark")
    bench_code = st.number_input(
        "Scheme code",
        min_value=0,
        value=100484,
        step=1,
        key="bench_code",
    )
    bench_name = st.text_input(
        "Benchmark name",
        value="Nifty 50 Index",
        key="bench_name",
    )

    # --- Settings ---
    st.subheader("Settings")
    start_date = st.date_input(
        "Start date",
        value=date(2015, 1, 1),
        key="start_date",
    )
    end_date = st.date_input(
        "End date",
        value=date(2025, 12, 31),
        key="end_date",
    )
    initial_amount = st.number_input(
        "Initial amount (Rs)",
        min_value=0,
        value=1_000_000,
        step=100_000,
        key="initial_amount",
    )
    inflation_adjusted = st.checkbox(
        "Inflation adjusted",
        value=False,
        key="inflation_adjusted",
    )

    # --- Run button ---
    run_clicked = st.button("Run Backtest", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Helpers — build API request payload
# ---------------------------------------------------------------------------


def _build_api_config(
    p1: dict[str, Any],
    p2: dict[str, Any],
    benchmark: dict[str, Any],
    start: str,
    end: str,
    amount: int,
    inflation: bool,
) -> dict[str, Any]:
    """Convert UI-level config dicts into the BacktestConfig API payload."""

    def _portfolio_payload(
        portfolio: dict[str, Any], portfolio_id: str
    ) -> dict[str, Any]:
        # API expects percentage allocations (e.g. 40.0), not decimals
        allocs = {
            str(k): float(v) for k, v in portfolio["allocations"].items()
        }
        strategy = str(portfolio.get("rebalance", "None")).lower()
        return {
            "portfolio_id": portfolio_id,
            "name": portfolio.get("name", portfolio_id),
            "target_allocations": allocs,
            "rebalance": {"type": strategy},
            "dividends": {"reinvest": True},
            "transaction_costs": {"buy_bps": 0, "sell_bps": 0},
        }

    return {
        "portfolios": [
            _portfolio_payload(p1, "p1"),
            _portfolio_payload(p2, "p2"),
        ],
        "benchmark": benchmark,
        "initial_amount": amount,
        "start_date": start,
        "end_date": end,
        "frequency": "ME",
        "inflation_adjusted": inflation,
        "cash_flows": [],
        "data": {
            "nav_history": "nav_history.parquet",
            "metadata": "metadata.parquet",
            "cpi": None,
            "risk_free": None,
        },
    }


# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------

st.title("PV Backtest Engine")

_CONNECTION_ERROR_MSG = (
    "Could not connect to the backend API. "
    "Start it with:\n\n"
    "```\nuvicorn pv_backtest.api.app:app --port 8000\n```"
)

if run_clicked:
    # Build config from sidebar state
    ui_config: dict[str, Any] = {
        "p1": p1_config,
        "p2": p2_config,
        "benchmark": {"scheme_code": bench_code, "name": bench_name},
        "start_date": str(start_date),
        "end_date": str(end_date),
        "initial_amount": initial_amount,
        "inflation_adjusted": inflation_adjusted,
    }
    st.session_state["config"] = ui_config

    api_config = _build_api_config(
        p1=p1_config,
        p2=p2_config,
        benchmark={"scheme_code": bench_code, "name": bench_name},
        start=str(start_date),
        end=str(end_date),
        amount=initial_amount,
        inflation=inflation_adjusted,
    )

    # ---- Step 1: Validate ----
    try:
        validation = _api_client.validate(api_config)
    except APIError as exc:
        st.error(f"Validation error: {exc}")
        validation = None
    except Exception as exc:
        st.error(f"Unexpected error during validation: {exc}")
        validation = None

    if validation is None:
        st.error(_CONNECTION_ERROR_MSG)
    elif not validation.get("is_valid", False):
        for err in validation.get("errors", []):
            st.error(err)
        for warn in validation.get("warnings", []):
            st.warning(warn)
    else:
        # Show any warnings even on success
        for warn in validation.get("warnings", []):
            st.warning(warn)

        # ---- Step 2: Run backtest ----
        try:
            with st.spinner("Running backtest..."):
                run_response = _api_client.run_backtest(api_config)
        except APIError as exc:
            st.error(f"Backtest failed: {exc}")
            run_response = None
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
            run_response = None

        if run_response is None:
            st.error(_CONNECTION_ERROR_MSG)
        else:
            run_id = run_response.get("run_id", "")
            st.session_state["run_id"] = run_id

            # ---- Step 3: Fetch results ----
            try:
                results = _api_client.get_results(run_id)
            except APIError as exc:
                st.error(f"Failed to fetch results: {exc}")
                results = None
            except Exception as exc:
                st.error(f"Unexpected error fetching results: {exc}")
                results = None

            if results is None:
                st.error(_CONNECTION_ERROR_MSG)
            else:
                st.session_state["results"] = results
                st.success("Backtest completed successfully!")

# ---------------------------------------------------------------------------
# Display results (if available in session state)
# ---------------------------------------------------------------------------

if "results" in st.session_state and st.session_state["results"] is not None:
    _results: dict[str, Any] = st.session_state["results"]
    _cfg: dict[str, Any] = st.session_state.get("config", {})

    st.markdown("---")

    # ------------------------------------------------------------------
    # US-006 — Summary dashboard with metric cards
    # ------------------------------------------------------------------

    def _extract_summary_metrics(
        results: dict[str, Any], config: dict[str, Any]
    ) -> dict[str, dict[str, str]]:
        """Extract key metrics from the Performance Summary table (table 3, index 2).

        Returns a dict keyed by entity label ("p1", "p2", "benchmark") with
        metric name -> formatted value string.
        """
        metrics_out: dict[str, dict[str, str]] = {
            "p1": {}, "p2": {}, "benchmark": {}
        }

        # --- End Value from metrics dict ---
        raw_metrics = results.get("metrics", {})
        for key in raw_metrics:
            entity: str | None = None
            if key == "p1":
                entity = "p1"
            elif key == "p2":
                entity = "p2"
            elif key.startswith("benchmark"):
                entity = "benchmark"
            if entity is not None:
                end_bal = raw_metrics[key].get("end_balance")
                if end_bal is not None:
                    metrics_out[entity]["end_value"] = f"Rs {end_bal:,.0f}"

        # --- Parse Performance Summary table (index 2) ---
        tables = results.get("tables", [])
        if len(tables) > 2:
            perf_table = tables[2]  # Table 3 = index 2
            header_rows = perf_table.get("header_rows", [])
            body_rows = perf_table.get("body_rows", [])

            # Determine column mapping from header
            # Headers typically: ["Metric", "Portfolio 1", "Portfolio 2", "Benchmark"]
            col_entity_map: dict[int, str] = {}
            if header_rows:
                last_header = header_rows[-1]
                for i, cell in enumerate(last_header):
                    text = cell.get("text", "") if isinstance(cell, dict) else str(cell)
                    text_lower = text.lower()
                    if "portfolio 1" in text_lower or "p1" == text_lower:
                        col_entity_map[i] = "p1"
                    elif "portfolio 2" in text_lower or "p2" == text_lower:
                        col_entity_map[i] = "p2"
                    elif "benchmark" in text_lower or "nifty" in text_lower:
                        col_entity_map[i] = "benchmark"

            # Metric name mapping
            metric_keys = {
                "cagr": "cagr",
                "sharpe": "sharpe",
                "max drawdown": "max_dd",
                "std dev": "volatility",
                "volatility": "volatility",
                "alpha": "alpha",
            }

            for row in body_rows:
                if not row:
                    continue
                row_label = str(row[0]).lower().strip()
                matched_key: str | None = None
                for pattern, key in metric_keys.items():
                    if pattern in row_label:
                        matched_key = key
                        break
                if matched_key is None:
                    continue
                for col_idx, entity in col_entity_map.items():
                    if col_idx < len(row):
                        metrics_out[entity][matched_key] = str(row[col_idx])

        return metrics_out

    summary_metrics = _extract_summary_metrics(_results, _cfg)

    # Determine portfolio names from config
    p1_name = _cfg.get("p1", {}).get("name", "Portfolio 1")
    p2_name = _cfg.get("p2", {}).get("name", "Portfolio 2")
    bench_display = _cfg.get("benchmark", {}).get("name", "Benchmark")

    st.subheader("Performance Summary")

    col1, col2, col3 = st.columns(3)

    def _render_metric_column(
        col: Any,
        label: str,
        data: dict[str, str],
        bench_data: dict[str, str],
        is_benchmark: bool = False,
    ) -> None:
        """Render metric cards for one entity in a column."""
        with col:
            st.markdown(f"**{label}**")

            # End Value
            st.metric("End Value", data.get("end_value", "N/A"))

            # CAGR with delta vs benchmark
            cagr_val = data.get("cagr", "N/A")
            cagr_delta: str | None = None
            if not is_benchmark:
                try:
                    own = float(cagr_val.replace("%", "").replace(",", ""))
                    bench_cagr = bench_data.get("cagr", "")
                    bval = float(bench_cagr.replace("%", "").replace(",", ""))
                    diff = own - bval
                    cagr_delta = f"{diff:+.2f}%"
                except (ValueError, AttributeError):
                    cagr_delta = None
            st.metric("CAGR", cagr_val, delta=cagr_delta)

            # Sharpe Ratio
            st.metric("Sharpe Ratio", data.get("sharpe", "N/A"))

            # Max Drawdown
            st.metric("Max Drawdown", data.get("max_dd", "N/A"))

            # Volatility (Ann %)
            st.metric("Volatility (Ann)", data.get("volatility", "N/A"))

            # Alpha (only for portfolios)
            if not is_benchmark:
                st.metric("Alpha", data.get("alpha", "N/A"))

    _render_metric_column(
        col1, p1_name, summary_metrics["p1"], summary_metrics["benchmark"]
    )
    _render_metric_column(
        col2, p2_name, summary_metrics["p2"], summary_metrics["benchmark"]
    )
    _render_metric_column(
        col3, bench_display, summary_metrics["benchmark"], summary_metrics["benchmark"],
        is_benchmark=True,
    )

    # ------------------------------------------------------------------
    # US-008 — Charts 1-4: Allocation pies, growth, annual returns
    # ------------------------------------------------------------------

    charts: list[dict[str, Any]] = _results.get("charts", [])

    if len(charts) >= 4:
        st.markdown("---")
        st.subheader("Charts")

        # Charts 1-2: Allocation pie charts side by side
        pie_col1, pie_col2 = st.columns(2)
        with pie_col1:
            fig1 = highcharts_to_plotly(charts[0])  # Chart 1 (index 0)
            st.plotly_chart(fig1, use_container_width=True)
        with pie_col2:
            fig2 = highcharts_to_plotly(charts[1])  # Chart 2 (index 1)
            st.plotly_chart(fig2, use_container_width=True)

        # Chart 3: Portfolio growth line chart — full width
        fig3 = highcharts_to_plotly(charts[2])  # Chart 3 (index 2)
        st.plotly_chart(fig3, use_container_width=True)

        # Chart 4: Annual returns grouped bar chart — full width
        fig4 = highcharts_to_plotly(charts[3])  # Chart 4 (index 3)
        st.plotly_chart(fig4, use_container_width=True)

    # ------------------------------------------------------------------
    # US-009 — Charts 5-12: Style and sector analysis
    # ------------------------------------------------------------------

    if len(charts) >= 12:
        st.markdown("---")
        st.subheader("Style & Sector Analysis")

        # Charts 5-6 (P1 Style) and 10-11 (P2 Style) — 2-column layout
        # Row 1: Chart 5 (P1 Style Allocation) | Chart 10 (P2 Style Allocation)
        style_col1, style_col2 = st.columns(2)
        with style_col1:
            fig5 = highcharts_to_plotly(charts[4])  # Chart 5 (index 4)
            st.plotly_chart(fig5, use_container_width=True)
        with style_col2:
            fig10 = highcharts_to_plotly(charts[9])  # Chart 10 (index 9)
            st.plotly_chart(fig10, use_container_width=True)

        # Row 2: Chart 6 (P1 Market Cap) | Chart 11 (P2 Market Cap)
        cap_col1, cap_col2 = st.columns(2)
        with cap_col1:
            fig6 = highcharts_to_plotly(charts[5])  # Chart 6 (index 5)
            st.plotly_chart(fig6, use_container_width=True)
        with cap_col2:
            fig11 = highcharts_to_plotly(charts[10])  # Chart 11 (index 10)
            st.plotly_chart(fig11, use_container_width=True)

        # Chart 7: P1 Equity Sectors horizontal bar — full width
        fig7 = highcharts_to_plotly(charts[6])  # Chart 7 (index 6)
        st.plotly_chart(fig7, use_container_width=True)

        # Charts 8-9: P1 FI Credit Quality and FI Maturity — side by side
        fi_col1, fi_col2 = st.columns(2)
        with fi_col1:
            fig8 = highcharts_to_plotly(charts[7])  # Chart 8 (index 7)
            st.plotly_chart(fig8, use_container_width=True)
        with fi_col2:
            fig9 = highcharts_to_plotly(charts[8])  # Chart 9 (index 8)
            st.plotly_chart(fig9, use_container_width=True)

        # Chart 12: P2 Equity Sectors horizontal bar — full width
        fig12 = highcharts_to_plotly(charts[11])  # Chart 12 (index 11)
        st.plotly_chart(fig12, use_container_width=True)

    # ------------------------------------------------------------------
    # US-010 — Charts 13-18: Active return analysis
    # ------------------------------------------------------------------

    if len(charts) >= 18:
        st.markdown("---")
        st.subheader("Active Return Analysis")

        # Chart 13: Annualized active return column chart — full width
        fig13 = highcharts_to_plotly(charts[12])  # Chart 13 (index 12)
        st.plotly_chart(fig13, use_container_width=True)

        # Chart 14: Cumulative active return contribution stacked area — full width
        fig14 = highcharts_to_plotly(charts[13])  # Chart 14 (index 13)
        st.plotly_chart(fig14, use_container_width=True)

        # Charts 15-16: Rolling 36-month active return (P1 and P2) — side by side
        roll_col1, roll_col2 = st.columns(2)
        with roll_col1:
            fig15 = highcharts_to_plotly(charts[14])  # Chart 15 (index 14)
            st.plotly_chart(fig15, use_container_width=True)
        with roll_col2:
            fig16 = highcharts_to_plotly(charts[15])  # Chart 16 (index 15)
            st.plotly_chart(fig16, use_container_width=True)

        # Charts 17-18: Return vs benchmark binned column (P1 and P2) — side by side
        bin_col1, bin_col2 = st.columns(2)
        with bin_col1:
            fig17 = highcharts_to_plotly(charts[16])  # Chart 17 (index 16)
            st.plotly_chart(fig17, use_container_width=True)
        with bin_col2:
            fig18 = highcharts_to_plotly(charts[17])  # Chart 18 (index 17)
            st.plotly_chart(fig18, use_container_width=True)

    # ------------------------------------------------------------------
    # US-011 — Charts 19-22: Drawdowns and rolling returns
    # ------------------------------------------------------------------

    if len(charts) >= 22:
        st.markdown("---")
        st.subheader("Drawdowns & Rolling Returns")

        # Chart 19: Drawdowns line chart (inverted y-axis) — full width
        fig19 = highcharts_to_plotly(charts[18])  # Chart 19 (index 18)
        st.plotly_chart(fig19, use_container_width=True)

        # Chart 20: Annual asset returns column chart — full width
        fig20 = highcharts_to_plotly(charts[19])  # Chart 20 (index 19)
        st.plotly_chart(fig20, use_container_width=True)

        # Charts 21-22: Rolling 3-year and 5-year returns — side by side
        roll3_col, roll5_col = st.columns(2)
        with roll3_col:
            fig21 = highcharts_to_plotly(charts[20])  # Chart 21 (index 20)
            st.plotly_chart(fig21, use_container_width=True)
        with roll5_col:
            fig22 = highcharts_to_plotly(charts[21])  # Chart 22 (index 21)
            st.plotly_chart(fig22, use_container_width=True)

    # ------------------------------------------------------------------
    # US-013 — Tables 1-6: Holdings, performance summary, style analysis
    # ------------------------------------------------------------------

    _tables: list[dict[str, Any]] = _results.get("tables", [])

    if len(_tables) >= 6:
        st.markdown("---")
        st.subheader("Tables")

        # Tables 1-2: Portfolio holdings — side by side
        tbl_col1, tbl_col2 = st.columns(2)
        with tbl_col1:
            render_table(_tables[0])  # Table 1 (index 0): P1 holdings
        with tbl_col2:
            render_table(_tables[1])  # Table 2 (index 1): P2 holdings

        # Table 3: Performance summary — full width
        render_table(_tables[2])  # Table 3 (index 2)

        # Table 4: Trailing returns — full width
        render_table(_tables[3])  # Table 4 (index 3)

        # Table 5: P1 style analysis — in expander
        with st.expander("Portfolio 1 Style Analysis"):
            render_table(_tables[4])  # Table 5 (index 4)

        # Table 6: P2 style analysis — in expander
        with st.expander("Portfolio 2 Style Analysis"):
            render_table(_tables[5])  # Table 6 (index 5)

    # ------------------------------------------------------------------
    # US-014 — Tables 7-10: Active return, market conditions, metrics
    # ------------------------------------------------------------------

    if len(_tables) >= 10:
        # Table 7: Active return by asset — full width
        render_table(_tables[6])  # Table 7 (index 6)

        # Tables 8-9: Up vs down market analysis — side by side
        mkt_col1, mkt_col2 = st.columns(2)
        with mkt_col1:
            render_table(_tables[7])  # Table 8 (index 7): P1 up/down market
        with mkt_col2:
            render_table(_tables[8])  # Table 9 (index 8): P2 up/down market

        # Table 10: Comprehensive risk & return metrics — full width
        render_table(_tables[9])  # Table 10 (index 9)

    # ------------------------------------------------------------------
    # US-015 — Tables 11-16: Returns and drawdowns
    # ------------------------------------------------------------------

    if len(_tables) >= 16:
        # Table 11: Annual returns — full width
        render_table(_tables[10])  # Table 11 (index 10)

        # Table 12: Monthly returns — in expander (large table)
        with st.expander("Monthly Returns"):
            render_table(_tables[11])  # Table 12 (index 11)

        # Table 13: Stress period drawdowns — full width
        render_table(_tables[12])  # Table 13 (index 12)

        # Table 14: P1 worst 10 drawdowns — in expander
        with st.expander("Portfolio 1 Worst 10 Drawdowns"):
            render_table(_tables[13])  # Table 14 (index 13)

        # Table 15: P2 worst 10 drawdowns — in expander
        with st.expander("Portfolio 2 Worst 10 Drawdowns"):
            render_table(_tables[14])  # Table 15 (index 14)

        # Table 16: Benchmark worst 10 drawdowns — in expander
        with st.expander("Benchmark Worst 10 Drawdowns"):
            render_table(_tables[15])  # Table 16 (index 15)

    # ------------------------------------------------------------------
    # US-016 — Tables 17-22: Per-scheme stats, correlation, decomposition, rolling
    # ------------------------------------------------------------------

    if len(_tables) >= 22:
        # Table 17: Per-scheme performance stats — full width
        render_table(_tables[16])  # Table 17 (index 16)

        # Table 18: Per-scheme trailing returns — full width
        render_table(_tables[17])  # Table 18 (index 17)

        # Table 19: Correlation matrix — rendered as Plotly heatmap
        _corr_caption, _corr_df = table_to_dataframe(_tables[18])  # Table 19 (index 18)
        if _corr_caption:
            st.subheader(_corr_caption)
        if _corr_df.empty:
            st.info("No data available")
        else:
            # Use first column as row labels if it contains non-numeric text
            _corr_labels: list[str] = []
            _corr_numeric = _corr_df.copy()
            first_col = _corr_df.columns[0]
            try:
                pd.to_numeric(_corr_df[first_col])
            except (ValueError, TypeError):
                _corr_labels = _corr_df[first_col].astype(str).tolist()
                _corr_numeric = _corr_df.drop(columns=[first_col])

            # Convert to numeric for heatmap
            _corr_vals = _corr_numeric.apply(
                pd.to_numeric, errors="coerce"
            )
            _y_labels = _corr_labels if _corr_labels else [str(i) for i in range(len(_corr_vals))]
            _x_labels = list(_corr_numeric.columns)

            _hm_fig = go.Figure(
                data=go.Heatmap(
                    z=_corr_vals.values,
                    x=_x_labels,
                    y=_y_labels,
                    colorscale="RdBu",
                    zmid=0,
                    text=_corr_vals.values,
                    texttemplate="%{text:.2f}",
                    hovertemplate="Row: %{y}<br>Col: %{x}<br>Value: %{z:.4f}<extra></extra>",
                )
            )
            _hm_fig.update_layout(
                title=None,
                xaxis_title=None,
                yaxis_title=None,
                yaxis_autorange="reversed",
                height=400 + len(_y_labels) * 20,
            )
            st.plotly_chart(_hm_fig, use_container_width=True)

        # Table 20: Return decomposition — full width
        render_table(_tables[19])  # Table 20 (index 19)

        # Table 21: Risk decomposition — full width
        render_table(_tables[20])  # Table 21 (index 20)

        # Table 22: Rolling returns summary — full width
        render_table(_tables[21])  # Table 22 (index 21)

    st.markdown("---")

elif "run_id" not in st.session_state:
    st.markdown("Configure and run a backtest")
