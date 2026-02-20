"""Table builder functions for backtest outputs.

Each build_table_XX function produces a TableOutput with structured
rows for a specific table in the PV Replica output bundle.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from pv_backtest.core.models import (
    BacktestConfig,
    FrequencyConfig,
    SimulationResult,
)
import numpy as np

from pv_backtest.metrics.attribution import (
    return_attribution_dollars,
    risk_attribution_percent,
)
from pv_backtest.metrics.drawdowns import stress_period_drawdowns
from pv_backtest.metrics.advanced import (
    cvar,
    downside_capture,
    gain_loss_ratio,
    historical_var,
    information_ratio,
    perpetual_withdrawal_rate,
    positive_periods,
    safe_withdrawal_rate,
    skewness,
    excess_kurtosis,
    tracking_error,
    upside_capture,
)
from pv_backtest.metrics.regression import beta_alpha_r2, correlation
from pv_backtest.metrics.returns import (
    annual_returns,
    arithmetic_mean,
    cagr,
    geometric_mean,
    trailing_returns,
    ytd_return,
)
from pv_backtest.metrics.risk import (
    DrawdownEvent,
    downside_deviation,
    drawdown_events_top_n,
    max_drawdown,
    volatility,
)
from pv_backtest.metrics.rolling import rolling_return_by_years
from pv_backtest.metrics.risk_adjusted import (
    calmar_ratio,
    m2_modigliani,
    sharpe_ratio,
    sortino_ratio,
    treynor_ratio,
)
from pv_backtest.outputs.schemas import TableCell, TableOutput


def _build_portfolio_composition(
    config: BacktestConfig,
    metadata_df: pd.DataFrame,
    portfolio_index: int,
    table_id: int,
) -> TableOutput:
    """Build a portfolio composition table for the given portfolio.

    Columns: Scheme Code | Name | Category | Allocation (%)
    Sorted by allocation descending with a total row at bottom.
    """
    portfolio = config.portfolios[portfolio_index]

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Scheme Code"),
            TableCell(text="Name"),
            TableCell(text="Category"),
            TableCell(text="Allocation (%)"),
        ]
    ]

    rows: list[tuple[int, str, str, float]] = []
    for scheme_code, alloc_pct in portfolio.target_allocations.items():
        if scheme_code in metadata_df.index:
            name = str(metadata_df.loc[scheme_code, "scheme_name"])
            category = str(metadata_df.loc[scheme_code, "scheme_category"])
        else:
            name = f"Scheme {scheme_code}"
            category = "N/A"
        rows.append((scheme_code, name, category, alloc_pct))

    rows.sort(key=lambda x: x[3], reverse=True)

    body_rows: list[list[Any]] = []
    for scheme_code, name, category, alloc_pct in rows:
        body_rows.append([scheme_code, name, category, f"{alloc_pct:.2f}%"])

    total_alloc = sum(r[3] for r in rows)
    footer_rows: list[list[Any]] = [
        ["", "Total", "", f"{total_alloc:.2f}%"]
    ]

    return TableOutput(
        caption=f"{portfolio.name} Composition",
        header_rows=header_rows,
        body_rows=body_rows,
        footer_rows=footer_rows,
        _table_id=table_id,
    )


def build_table_01(
    config: BacktestConfig, metadata_df: pd.DataFrame
) -> TableOutput:
    """Table 1: Portfolio 1 composition with scheme name, category, allocation."""
    return _build_portfolio_composition(config, metadata_df, 0, 1)


def build_table_02(
    config: BacktestConfig, metadata_df: pd.DataFrame
) -> TableOutput:
    """Table 2: Portfolio 2 composition with scheme name, category, allocation."""
    return _build_portfolio_composition(config, metadata_df, 1, 2)


def _fmt_currency(value: float) -> str:
    """Format a value as INR currency with commas, no decimals."""
    return f"\u20b9{value:,.0f}"


def _fmt_pct(value: float) -> str:
    """Format a decimal value as percentage with 2 decimal places."""
    return f"{value * 100:.2f}%"


def _fmt_ratio(value: float | None) -> str:
    """Format a ratio with 2 decimal places, or N/A if None."""
    if value is None:
        return "N/A"
    return f"{value:.2f}"


def _get_total_values(result: SimulationResult) -> pd.Series:
    """Get total portfolio value series from a SimulationResult.

    Only sums columns where the portfolio has holdings (initial value > 0).
    Forward-fills missing NAV values to handle data gaps without shortening the series.
    """
    initial = result.eom_values.iloc[0]
    active_cols = initial[initial > 0].index.tolist()
    if not active_cols:
        return result.eom_values.sum(axis=1)
    # Forward-fill NaN in active columns (use last known NAV for missing dates)
    filled = result.eom_values[active_cols].ffill()
    total: pd.Series = filled.sum(axis=1)
    return total


def _get_total_returns(result: SimulationResult) -> pd.Series:
    """Get total portfolio return series from a SimulationResult."""
    returns: pd.Series = result.eom_returns["total"]
    # Replace NaN returns with 0 (no change) to maintain series length
    return returns.fillna(0.0)


def _compute_summary_metrics(
    result: SimulationResult,
    freq: FrequencyConfig,
    rf_returns: pd.Series,
    benchmark_result: SimulationResult | None,
) -> dict[str, str]:
    """Compute all summary metrics for a single portfolio/benchmark result."""
    values = _get_total_values(result)
    returns = _get_total_returns(result)
    dates = pd.DatetimeIndex(values.index)

    start_bal = float(values.iloc[0])
    end_bal = float(values.iloc[-1])
    portfolio_cagr = cagr(values, freq)
    _, vol_annual = volatility(returns, freq)
    max_dd = max_drawdown(values)
    sharpe = sharpe_ratio(returns, rf_returns, freq)
    sort_ratio = sortino_ratio(returns, freq)

    year_rets = annual_returns(returns, dates)
    best_year = max(year_rets.values()) if year_rets else 0.0
    worst_year = min(year_rets.values()) if year_rets else 0.0

    if benchmark_result is not None:
        bench_returns = _get_total_returns(benchmark_result)
        corr = correlation(returns, bench_returns)
    else:
        corr = 1.0  # benchmark vs itself

    return {
        "Start Balance": _fmt_currency(start_bal),
        "End Balance": _fmt_currency(end_bal),
        "CAGR": _fmt_pct(portfolio_cagr),
        "Std Dev": _fmt_pct(vol_annual),
        "Best Year": _fmt_pct(best_year),
        "Worst Year": _fmt_pct(worst_year),
        "Max Drawdown": _fmt_pct(max_dd),
        "Sharpe Ratio": _fmt_ratio(sharpe),
        "Sortino Ratio": _fmt_ratio(sort_ratio),
        "Benchmark Correlation": _fmt_ratio(corr),
    }


def build_table_03(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
    rf_returns: pd.Series,
) -> TableOutput:
    """Table 3: Portfolio Performance Summary.

    Columns: Metric | Portfolio 1 | Portfolio 2 | Benchmark
    Rows: Start Balance, End Balance, CAGR, Std Dev, Best Year,
          Worst Year, Max Drawdown, Sharpe, Sortino, Benchmark Correlation.
    """
    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id
    bench_key = f"benchmark_{config.benchmark.scheme_code}"

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]
    bench_result = simulation_results[bench_key]

    p1_metrics = _compute_summary_metrics(p1_result, freq, rf_returns, bench_result)
    p2_metrics = _compute_summary_metrics(p2_result, freq, rf_returns, bench_result)
    bench_metrics = _compute_summary_metrics(bench_result, freq, rf_returns, None)

    metric_names = [
        "Start Balance",
        "End Balance",
        "CAGR",
        "Std Dev",
        "Best Year",
        "Worst Year",
        "Max Drawdown",
        "Sharpe Ratio",
        "Sortino Ratio",
        "Benchmark Correlation",
    ]

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Metric"),
            TableCell(text=config.portfolios[0].name),
            TableCell(text=config.portfolios[1].name),
            TableCell(text=config.benchmark.name),
        ]
    ]

    body_rows: list[list[Any]] = []
    for metric in metric_names:
        body_rows.append([
            metric,
            p1_metrics[metric],
            p2_metrics[metric],
            bench_metrics[metric],
        ])

    return TableOutput(
        caption="Portfolio Performance Summary",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=3,
    )


def _compute_trailing_row(
    result: SimulationResult,
    name: str,
    freq: FrequencyConfig,
) -> list[Any]:
    """Compute a trailing returns row for a single portfolio/benchmark.

    Returns: [name, 3M_total, YTD_total, 1Y_total, 3Y_ann, 5Y_ann, Full_ann,
              3Y_stddev, 5Y_stddev]
    """
    values = _get_total_values(result)
    returns = _get_total_returns(result)
    dates = pd.DatetimeIndex(values.index)

    # Trailing total returns
    trail = trailing_returns(values, freq)

    total_3m = _fmt_pct(trail["3M"][0]) if "3M" in trail else "N/A"
    ytd_val = ytd_return(values, dates)
    total_ytd = _fmt_pct(ytd_val)
    total_1y = _fmt_pct(trail["1Y"][0]) if "1Y" in trail else "N/A"

    # Annualized returns
    ann_3y = _fmt_pct(trail["3Y"][1]) if "3Y" in trail and trail["3Y"][1] is not None else "N/A"
    ann_5y = _fmt_pct(trail["5Y"][1]) if "5Y" in trail and trail["5Y"][1] is not None else "N/A"
    ann_full = _fmt_pct(trail["Full"][1]) if "Full" in trail and trail["Full"][1] is not None else "N/A"

    # Annualized std dev for 3Y and 5Y windows
    n = len(returns)
    window_3y = 3 * freq.periods_per_year
    window_5y = 5 * freq.periods_per_year
    if n >= window_3y:
        tail_3y: pd.Series = returns.iloc[-window_3y:]
        _, vol_3y_ann = volatility(tail_3y, freq)
        stddev_3y = _fmt_pct(vol_3y_ann)
    else:
        stddev_3y = "N/A"

    if n >= window_5y:
        tail_5y: pd.Series = returns.iloc[-window_5y:]
        _, vol_5y_ann = volatility(tail_5y, freq)
        stddev_5y = _fmt_pct(vol_5y_ann)
    else:
        stddev_5y = "N/A"

    return [name, total_3m, total_ytd, total_1y, ann_3y, ann_5y, ann_full, stddev_3y, stddev_5y]


def build_table_04(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
) -> TableOutput:
    """Table 4: Trailing Returns across multiple time horizons.

    Two header rows with colspan:
    Row 1: Name | Total Return (3 cols) | Annualized Return (3 cols) | Annualized Std Dev (2 cols)
    Row 2: (blank) | 3M | YTD | 1Y | 3Y | 5Y | Full | 3Y | 5Y

    One body row per portfolio + benchmark.
    """
    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Name", rowspan=2),
            TableCell(text="Total Return", colspan=3),
            TableCell(text="Annualized Return", colspan=3),
            TableCell(text="Annualized Std Dev", colspan=2),
        ],
        [
            TableCell(text="3M"),
            TableCell(text="YTD"),
            TableCell(text="1Y"),
            TableCell(text="3Y"),
            TableCell(text="5Y"),
            TableCell(text="Full"),
            TableCell(text="3Y"),
            TableCell(text="5Y"),
        ],
    ]

    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id
    bench_key = f"benchmark_{config.benchmark.scheme_code}"

    body_rows: list[list[Any]] = [
        _compute_trailing_row(simulation_results[p1_id], config.portfolios[0].name, freq),
        _compute_trailing_row(simulation_results[p2_id], config.portfolios[1].name, freq),
        _compute_trailing_row(simulation_results[bench_key], config.benchmark.name, freq),
    ]

    return TableOutput(
        caption="Trailing Returns",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=4,
    )


def _get_metadata_field(
    metadata_df: pd.DataFrame, scheme_code: int, field: str
) -> str:
    """Get optional metadata field, returning 'N/A' if missing or null."""
    if scheme_code not in metadata_df.index:
        return "N/A"
    if field not in metadata_df.columns:
        return "N/A"
    val = metadata_df.loc[scheme_code, field]
    if pd.isna(val):
        return "N/A"
    numeric_val: float = float(str(val))
    return f"{numeric_val:.2f}"


def _build_holdings_style_analysis(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
    portfolio_index: int,
    table_id: int,
) -> TableOutput:
    """Build a holdings style analysis table for the given portfolio.

    Columns: Scheme Code | Name | Category | Weight | SEC Yield | TTM Yield |
             ER Net | ER Gross | P/E | Duration | Contrib Return | Contrib Risk

    Price-derived fields: Weight, Contrib Return, Contrib Risk
    Metadata fields: SEC Yield, TTM Yield, ER Net, ER Gross, P/E, Duration (typically N/A)
    """
    portfolio = config.portfolios[portfolio_index]
    p_id = portfolio.portfolio_id
    result = simulation_results[p_id]

    # Compute contributions
    ret_attr = return_attribution_dollars(result.eom_values)
    risk_attr = risk_attribution_percent(result.eom_weights, result.eom_values)

    # Total gain per scheme (sum of dollar contributions)
    total_gain_per_scheme = ret_attr.sum(axis=0)
    total_gain = float(total_gain_per_scheme.sum())

    # Effective weights at end of period (last row of eom_weights)
    end_weights = result.eom_weights.iloc[-1]

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Scheme Code"),
            TableCell(text="Name"),
            TableCell(text="Category"),
            TableCell(text="Weight"),
            TableCell(text="SEC Yield"),
            TableCell(text="TTM Yield"),
            TableCell(text="ER Net"),
            TableCell(text="ER Gross"),
            TableCell(text="P/E"),
            TableCell(text="Duration"),
            TableCell(text="Contrib Return"),
            TableCell(text="Contrib Risk"),
        ]
    ]

    body_rows: list[list[Any]] = []
    for scheme_code in portfolio.target_allocations:
        if scheme_code in metadata_df.index:
            name = str(metadata_df.loc[scheme_code, "scheme_name"])
            category = str(metadata_df.loc[scheme_code, "scheme_category"])
        else:
            name = f"Scheme {scheme_code}"
            category = "N/A"

        # Weight (effective end-of-period weight)
        weight = float(end_weights.get(scheme_code, 0.0))

        # Metadata fields
        sec_yield = _get_metadata_field(metadata_df, scheme_code, "sec_yield")
        ttm_yield = _get_metadata_field(metadata_df, scheme_code, "ttm_yield")
        er_net = _get_metadata_field(metadata_df, scheme_code, "expense_ratio_net")
        er_gross = _get_metadata_field(metadata_df, scheme_code, "expense_ratio_gross")
        pe = _get_metadata_field(metadata_df, scheme_code, "pe_ratio")
        duration = _get_metadata_field(metadata_df, scheme_code, "duration_years")

        # Contrib return: scheme gain as percentage of total gain
        if abs(total_gain) > 1e-10:
            contrib_return = float(total_gain_per_scheme.get(scheme_code, 0.0))
            contrib_return_str = _fmt_currency(contrib_return)
        else:
            contrib_return_str = _fmt_currency(0.0)

        # Risk contribution percentage
        risk_pct = float(risk_attr.get(scheme_code, 0.0))

        body_rows.append([
            scheme_code,
            name,
            category,
            _fmt_pct(weight),
            sec_yield,
            ttm_yield,
            er_net,
            er_gross,
            pe,
            duration,
            contrib_return_str,
            _fmt_pct(risk_pct),
        ])

    # Footer with totals
    total_weight = sum(
        float(end_weights.get(sc, 0.0)) for sc in portfolio.target_allocations
    )
    total_risk = sum(
        float(risk_attr.get(sc, 0.0)) for sc in portfolio.target_allocations
    )
    footer_rows: list[list[Any]] = [
        [
            "",
            "Total",
            "",
            _fmt_pct(total_weight),
            "",
            "",
            "",
            "",
            "",
            "",
            _fmt_currency(total_gain),
            _fmt_pct(total_risk),
        ]
    ]

    return TableOutput(
        caption=f"{portfolio.name} Holdings Style Analysis",
        header_rows=header_rows,
        body_rows=body_rows,
        footer_rows=footer_rows,
        _table_id=table_id,
    )


def build_table_05(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
) -> TableOutput:
    """Table 5: Holdings Style Analysis for Portfolio 1.

    Per-scheme weights, yields, contribution metrics.
    Price-derived: Weight, Contrib Return, Contrib Risk.
    Metadata columns = null/N/A.
    """
    return _build_holdings_style_analysis(
        config, simulation_results, metadata_df, 0, 5
    )


def build_table_06(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
) -> TableOutput:
    """Table 6: Holdings Style Analysis for Portfolio 2.

    Same structure as Table 5 but for Portfolio 2.
    """
    return _build_holdings_style_analysis(
        config, simulation_results, metadata_df, 1, 6
    )


def _compute_scheme_trailing_active_return(
    scheme_values: pd.Series,
    benchmark_values: pd.Series,
    window: int,
) -> str:
    """Compute trailing total return for a scheme minus benchmark over a window.

    Returns formatted percentage string or 'N/A' if insufficient data.
    """
    n = len(scheme_values)
    if window >= n:
        return "N/A"
    sv_start = float(scheme_values.iloc[-(window + 1)])
    sv_end = float(scheme_values.iloc[-1])
    bv_start = float(benchmark_values.iloc[-(window + 1)])
    bv_end = float(benchmark_values.iloc[-1])
    if sv_start <= 0 or bv_start <= 0:
        return "N/A"
    scheme_ret = sv_end / sv_start - 1.0
    bench_ret = bv_end / bv_start - 1.0
    active = scheme_ret - bench_ret
    return _fmt_pct(active)


def build_table_07(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
    freq: FrequencyConfig,
) -> TableOutput:
    """Table 7: Cumulative Active Return (P1 vs Benchmark).

    Columns: Asset | 1-Year | 3-Year | 5-Year
    One row per scheme in P1 + benchmark row (all 0.00%).
    """
    portfolio = config.portfolios[0]
    p1_id = portfolio.portfolio_id
    p1_result = simulation_results[p1_id]
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    bench_result = simulation_results[bench_key]

    # Benchmark total values for computing benchmark return
    bench_values = _get_total_values(bench_result)

    # Windows in periods
    window_1y = freq.periods_per_year
    window_3y = 3 * freq.periods_per_year
    window_5y = 5 * freq.periods_per_year

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Asset"),
            TableCell(text="1-Year"),
            TableCell(text="3-Year"),
            TableCell(text="5-Year"),
        ]
    ]

    body_rows: list[list[Any]] = []
    for scheme_code in portfolio.target_allocations:
        if scheme_code in metadata_df.index:
            name = str(metadata_df.loc[scheme_code, "scheme_name"])
        else:
            name = f"Scheme {scheme_code}"

        # Per-scheme values from the simulation result
        scheme_values: pd.Series = p1_result.eom_values[scheme_code]

        # Compute cumulative value series for this scheme
        # We need to compute scheme total return vs benchmark total return
        # First, build a cumulative value index from scheme prices
        # The scheme_values are dollar amounts; to get returns we use value ratios
        # For active return: (scheme_return - benchmark_return) over each horizon
        ar_1y = _compute_scheme_trailing_active_return(scheme_values, bench_values, window_1y)
        ar_3y = _compute_scheme_trailing_active_return(scheme_values, bench_values, window_3y)
        ar_5y = _compute_scheme_trailing_active_return(scheme_values, bench_values, window_5y)

        body_rows.append([name, ar_1y, ar_3y, ar_5y])

    # Benchmark row — active return vs itself is always 0.00%
    body_rows.append([config.benchmark.name, _fmt_pct(0.0), _fmt_pct(0.0), _fmt_pct(0.0)])

    return TableOutput(
        caption="Cumulative Active Return (Portfolio 1 vs Benchmark)",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=7,
    )


def _build_up_down_market(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    portfolio_index: int,
    table_id: int,
) -> TableOutput:
    """Build an up vs down market analysis table for the given portfolio.

    Header: Market Type | Occurrences (Above, Below, Total, %Above) |
            Avg Active Return (Above, Below, Total)
    Rows: Up Market (bench > 0), Down Market (bench < 0)
    """
    portfolio = config.portfolios[portfolio_index]
    p_id = portfolio.portfolio_id
    p_result = simulation_results[p_id]
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    bench_result = simulation_results[bench_key]

    port_returns = _get_total_returns(p_result)
    bench_returns = _get_total_returns(bench_result)

    # Active return per month
    active_returns: pd.Series = port_returns - bench_returns

    # Up market months: benchmark return > 0
    up_mask = bench_returns > 0
    # Down market months: benchmark return < 0
    down_mask = bench_returns < 0

    def _compute_row(label: str, mask: pd.Series) -> list[Any]:
        """Compute a row for a given market condition mask."""
        active_in_market = active_returns[mask]
        total_months = int(mask.sum())

        if total_months == 0:
            return [label, 0, 0, 0, "N/A", "N/A", "N/A", "N/A"]

        # Above: portfolio outperformed (active > 0)
        above = int((active_in_market > 0).sum())
        # Below: portfolio underperformed (active <= 0)
        below = total_months - above
        pct_above = above / total_months

        # Average active returns
        above_mask_sub = active_in_market > 0
        below_mask_sub = active_in_market <= 0
        avg_above = float(active_in_market[above_mask_sub].mean()) if above > 0 else 0.0
        avg_below = float(active_in_market[below_mask_sub].mean()) if below > 0 else 0.0
        avg_total = float(active_in_market.mean())

        return [
            label,
            above,
            below,
            total_months,
            _fmt_pct(pct_above),
            _fmt_pct(avg_above),
            _fmt_pct(avg_below),
            _fmt_pct(avg_total),
        ]

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Market Type", rowspan=2),
            TableCell(text="Occurrences", colspan=4),
            TableCell(text="Avg Active Return", colspan=3),
        ],
        [
            TableCell(text="Above"),
            TableCell(text="Below"),
            TableCell(text="Total"),
            TableCell(text="% Above"),
            TableCell(text="Above"),
            TableCell(text="Below"),
            TableCell(text="Total"),
        ],
    ]

    body_rows: list[list[Any]] = [
        _compute_row("Up Market", up_mask),
        _compute_row("Down Market", down_mask),
    ]

    return TableOutput(
        caption=f"{portfolio.name} Up vs Down Market Analysis",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=table_id,
    )


def build_table_08(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> TableOutput:
    """Table 8: Up vs Down Market analysis for Portfolio 1.

    Performance in up-market vs down-market months relative to benchmark.
    """
    return _build_up_down_market(config, simulation_results, 0, 8)


def build_table_09(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> TableOutput:
    """Table 9: Up vs Down Market analysis for Portfolio 2.

    Same structure as Table 8 but for Portfolio 2.
    """
    return _build_up_down_market(config, simulation_results, 1, 9)


def _fmt_int(value: int) -> str:
    """Format an integer count."""
    return str(value)


def _fmt_capture(value: float) -> str:
    """Format a capture ratio (already in percentage form, e.g. 105.2)."""
    return f"{value:.2f}%"


def _compute_all_metrics(
    result: SimulationResult,
    freq: FrequencyConfig,
    rf_returns: pd.Series,
    benchmark_result: SimulationResult | None,
) -> dict[str, str]:
    """Compute all PV return and risk metrics for a single result.

    Returns dict of metric_name -> formatted string.
    """
    values = _get_total_values(result)
    returns = _get_total_returns(result)

    # Return metrics
    arith_monthly, arith_annual = arithmetic_mean(returns, freq)
    geo_monthly, geo_annual = geometric_mean(returns, freq)

    # Risk metrics
    vol_monthly, vol_annual = volatility(returns, freq)
    dd_monthly, dd_annual = downside_deviation(returns, freq)
    max_dd = max_drawdown(values)

    # Risk-adjusted metrics
    sharpe = sharpe_ratio(returns, rf_returns, freq)
    sortino = sortino_ratio(returns, freq)

    # Annualized risk-free rate for treynor
    rf_arr = np.asarray(rf_returns.values, dtype=np.float64) if len(rf_returns) > 0 else np.zeros(1)
    rf_annual = float(np.mean(rf_arr)) * freq.periods_per_year

    calmar = calmar_ratio(values, freq)

    # Advanced metrics
    var_hist = historical_var(returns)
    var_cvar = cvar(returns)
    skew = skewness(returns)
    kurt = excess_kurtosis(returns)
    gl_ratio = gain_loss_ratio(returns)
    pos_count, pos_total, pos_frac = positive_periods(returns)
    swr = safe_withdrawal_rate(values, freq)
    pwr = perpetual_withdrawal_rate(returns, freq)

    metrics: dict[str, str] = {
        "Arithmetic Mean (Monthly)": _fmt_pct(arith_monthly),
        "Arithmetic Mean (Annualized)": _fmt_pct(arith_annual),
        "Geometric Mean (Monthly)": _fmt_pct(geo_monthly),
        "Geometric Mean (Annualized)": _fmt_pct(geo_annual),
        "Std Dev (Monthly)": _fmt_pct(vol_monthly),
        "Std Dev (Annualized)": _fmt_pct(vol_annual),
        "Downside Deviation (Monthly)": _fmt_pct(dd_monthly),
        "Downside Deviation (Annualized)": _fmt_pct(dd_annual),
        "Max Drawdown": _fmt_pct(max_dd),
        "Sharpe Ratio": _fmt_ratio(sharpe),
        "Sortino Ratio": _fmt_ratio(sortino),
        "Calmar Ratio": _fmt_ratio(calmar),
        "Skewness": _fmt_ratio(skew),
        "Excess Kurtosis": _fmt_ratio(kurt),
        "Historical VaR (5%)": _fmt_pct(var_hist),
        "CVaR (5%)": _fmt_pct(var_cvar),
        "Gain/Loss Ratio": _fmt_ratio(gl_ratio),
        "Positive Periods": f"{pos_count}/{pos_total}",
        "Positive Period Ratio": _fmt_pct(pos_frac),
        "Safe Withdrawal Rate": _fmt_pct(swr),
        "Perpetual Withdrawal Rate": _fmt_pct(pwr),
    }

    # Benchmark-relative metrics (only computed for portfolios, not benchmark itself)
    if benchmark_result is not None:
        bench_returns = _get_total_returns(benchmark_result)
        bench_values = _get_total_values(benchmark_result)

        corr = correlation(returns, bench_returns)
        beta, alpha_ann, r2 = beta_alpha_r2(returns, bench_returns, rf_returns, freq)
        treynor = treynor_ratio(returns, values, beta, rf_annual, freq)
        m2 = m2_modigliani(returns, rf_returns, bench_returns, freq)

        # Active return = annualized geo mean portfolio - benchmark
        _, bench_geo_annual = geometric_mean(bench_returns, freq)
        active_return = geo_annual - bench_geo_annual

        te = tracking_error(returns, bench_returns, freq)
        ir = information_ratio(returns, bench_returns, freq)
        up_cap = upside_capture(returns, bench_returns, freq)
        down_cap = downside_capture(returns, bench_returns, freq)

        metrics["Benchmark Correlation"] = _fmt_ratio(corr)
        metrics["Beta"] = _fmt_ratio(beta)
        metrics["Alpha (Annualized)"] = _fmt_pct(alpha_ann)
        metrics["R-Squared"] = _fmt_ratio(r2)
        metrics["Treynor Ratio"] = _fmt_ratio(treynor)
        metrics["M2 (Modigliani)"] = _fmt_pct(m2)
        metrics["Active Return (Annualized)"] = _fmt_pct(active_return)
        metrics["Tracking Error"] = _fmt_pct(te)
        metrics["Information Ratio"] = _fmt_ratio(ir)
        metrics["Upside Capture"] = _fmt_capture(up_cap)
        metrics["Downside Capture"] = _fmt_capture(down_cap)
    else:
        # Benchmark vs itself
        metrics["Benchmark Correlation"] = _fmt_ratio(1.0)
        metrics["Beta"] = _fmt_ratio(1.0)
        metrics["Alpha (Annualized)"] = _fmt_pct(0.0)
        metrics["R-Squared"] = _fmt_ratio(1.0)
        metrics["Treynor Ratio"] = "N/A"
        metrics["M2 (Modigliani)"] = "N/A"
        metrics["Active Return (Annualized)"] = _fmt_pct(0.0)
        metrics["Tracking Error"] = _fmt_pct(0.0)
        metrics["Information Ratio"] = "N/A"
        metrics["Upside Capture"] = "N/A"
        metrics["Downside Capture"] = "N/A"

    return metrics


def build_table_10(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
    rf_returns: pd.Series,
) -> TableOutput:
    """Table 10: Portfolio Return and Risk Metrics.

    Comprehensive table of all PV return and risk metrics.
    Columns: Metric | P1 | P2 | Benchmark
    """
    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id
    bench_key = f"benchmark_{config.benchmark.scheme_code}"

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]
    bench_result = simulation_results[bench_key]

    p1_metrics = _compute_all_metrics(p1_result, freq, rf_returns, bench_result)
    p2_metrics = _compute_all_metrics(p2_result, freq, rf_returns, bench_result)
    bench_metrics = _compute_all_metrics(bench_result, freq, rf_returns, None)

    metric_names = [
        "Arithmetic Mean (Monthly)",
        "Arithmetic Mean (Annualized)",
        "Geometric Mean (Monthly)",
        "Geometric Mean (Annualized)",
        "Std Dev (Monthly)",
        "Std Dev (Annualized)",
        "Downside Deviation (Monthly)",
        "Downside Deviation (Annualized)",
        "Max Drawdown",
        "Benchmark Correlation",
        "Beta",
        "Alpha (Annualized)",
        "R-Squared",
        "Sharpe Ratio",
        "Sortino Ratio",
        "Treynor Ratio",
        "Calmar Ratio",
        "M2 (Modigliani)",
        "Active Return (Annualized)",
        "Tracking Error",
        "Information Ratio",
        "Skewness",
        "Excess Kurtosis",
        "Historical VaR (5%)",
        "CVaR (5%)",
        "Upside Capture",
        "Downside Capture",
        "Safe Withdrawal Rate",
        "Perpetual Withdrawal Rate",
        "Gain/Loss Ratio",
        "Positive Periods",
        "Positive Period Ratio",
    ]

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Metric"),
            TableCell(text=config.portfolios[0].name),
            TableCell(text=config.portfolios[1].name),
            TableCell(text=config.benchmark.name),
        ]
    ]

    body_rows: list[list[Any]] = []
    for metric in metric_names:
        body_rows.append([
            metric,
            p1_metrics[metric],
            p2_metrics[metric],
            bench_metrics[metric],
        ])

    return TableOutput(
        caption="Portfolio Return and Risk Metrics",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=10,
    )


def _get_eom_balance_at_year_end(
    result: SimulationResult, year: int
) -> float | None:
    """Get the end-of-year (last month-end in the year) total portfolio balance."""
    values = _get_total_values(result)
    dates = pd.DatetimeIndex(values.index)
    year_mask = dates.year == year
    if not year_mask.any():
        return None
    return float(values[year_mask].iloc[-1])


def _get_scheme_result_for_code(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    scheme_code: int,
) -> SimulationResult:
    """Find the SimulationResult that contains the given scheme_code."""
    p1_id = config.portfolios[0].portfolio_id
    p1_result = simulation_results[p1_id]
    if scheme_code in p1_result.eom_values.columns:
        return p1_result
    p2_id = config.portfolios[1].portfolio_id
    return simulation_results[p2_id]


def build_table_11(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
    freq: FrequencyConfig,
) -> TableOutput:
    """Table 11: Annual Returns with balances for each year.

    Header: Year | Inflation | P1 Return | P1 Balance | P2 Return | P2 Balance |
            Bench Return | Bench Balance | per-scheme returns
    Annual returns reconcile with compounded monthly returns.
    Balances formatted as INR with commas; Inflation = N/A if no CPI.
    """
    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id
    bench_key = f"benchmark_{config.benchmark.scheme_code}"

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]
    bench_result = simulation_results[bench_key]

    # Compute annual returns for portfolios and benchmark
    p1_annual = _compute_annual_returns_from_result(p1_result)
    p2_annual = _compute_annual_returns_from_result(p2_result)
    bench_annual = _compute_annual_returns_from_result(bench_result)

    # Collect unique scheme codes across both portfolios
    scheme_codes: list[int] = []
    seen: set[int] = set()
    for portfolio in config.portfolios:
        for sc in portfolio.target_allocations:
            if sc not in seen:
                scheme_codes.append(sc)
                seen.add(sc)

    # Compute per-scheme annual returns
    scheme_annual: dict[int, dict[int, float]] = {}
    for sc in scheme_codes:
        result_for_sc = _get_scheme_result_for_code(config, simulation_results, sc)
        scheme_values: pd.Series = result_for_sc.eom_values[sc]
        scheme_rets = scheme_values.pct_change().dropna()
        dates_sc = pd.DatetimeIndex(scheme_rets.index)
        scheme_annual[sc] = annual_returns(scheme_rets, dates_sc)

    # Determine years from the union of all annual return keys
    all_years: set[int] = set()
    all_years.update(p1_annual.keys())
    all_years.update(p2_annual.keys())
    all_years.update(bench_annual.keys())
    years_sorted = sorted(all_years)

    # Check for CPI / inflation data
    has_inflation = (
        config.inflation_adjusted
        and p1_result.real_eom_values is not None
    )

    # Build header
    scheme_header_cells: list[TableCell] = []
    for sc in scheme_codes:
        if sc in metadata_df.index:
            name = str(metadata_df.loc[sc, "scheme_name"])
        else:
            name = f"Scheme {sc}"
        scheme_header_cells.append(TableCell(text=name))

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Year"),
            TableCell(text="Inflation"),
            TableCell(text=f"{config.portfolios[0].name} Return"),
            TableCell(text=f"{config.portfolios[0].name} Balance"),
            TableCell(text=f"{config.portfolios[1].name} Return"),
            TableCell(text=f"{config.portfolios[1].name} Balance"),
            TableCell(text=f"{config.benchmark.name} Return"),
            TableCell(text=f"{config.benchmark.name} Balance"),
        ]
        + scheme_header_cells
    ]

    body_rows: list[list[Any]] = []
    for year in years_sorted:
        p1_ret = _fmt_pct(p1_annual[year]) if year in p1_annual else "N/A"
        p1_bal_val = _get_eom_balance_at_year_end(p1_result, year)
        p1_bal = _fmt_currency(p1_bal_val) if p1_bal_val is not None else "N/A"

        p2_ret = _fmt_pct(p2_annual[year]) if year in p2_annual else "N/A"
        p2_bal_val = _get_eom_balance_at_year_end(p2_result, year)
        p2_bal = _fmt_currency(p2_bal_val) if p2_bal_val is not None else "N/A"

        bench_ret = _fmt_pct(bench_annual[year]) if year in bench_annual else "N/A"
        bench_bal_val = _get_eom_balance_at_year_end(bench_result, year)
        bench_bal = _fmt_currency(bench_bal_val) if bench_bal_val is not None else "N/A"

        inflation = "N/A"  # Default when no CPI data

        row: list[Any] = [
            str(year),
            inflation,
            p1_ret,
            p1_bal,
            p2_ret,
            p2_bal,
            bench_ret,
            bench_bal,
        ]

        # Per-scheme returns
        for sc in scheme_codes:
            sc_annual = scheme_annual.get(sc, {})
            if year in sc_annual:
                row.append(_fmt_pct(sc_annual[year]))
            else:
                row.append("N/A")

        body_rows.append(row)

    return TableOutput(
        caption="Annual Returns",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=11,
    )


def _compute_annual_returns_from_result(
    result: SimulationResult,
) -> dict[int, float]:
    """Compute calendar-year returns from a SimulationResult."""
    returns = _get_total_returns(result)
    dates = pd.DatetimeIndex(result.eom_returns.index)
    return annual_returns(returns, dates)


def build_table_12(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
) -> TableOutput:
    """Table 12: Monthly Returns with EOM balances.

    Header: Year | Month | P1 Return | P1 Balance | P2 Return | P2 Balance |
            Bench Return | Bench Balance | per-scheme returns
    Balance = simulated EOM value; pct 2dp, balances as INR.
    """
    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id
    bench_key = f"benchmark_{config.benchmark.scheme_code}"

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]
    bench_result = simulation_results[bench_key]

    p1_returns = _get_total_returns(p1_result)
    p2_returns = _get_total_returns(p2_result)
    bench_returns = _get_total_returns(bench_result)

    p1_values = _get_total_values(p1_result)
    p2_values = _get_total_values(p2_result)
    bench_values = _get_total_values(bench_result)

    dates = pd.DatetimeIndex(p1_result.eom_returns.index)

    # Collect unique scheme codes across both portfolios
    scheme_codes: list[int] = []
    seen: set[int] = set()
    for portfolio in config.portfolios:
        for sc in portfolio.target_allocations:
            if sc not in seen:
                scheme_codes.append(sc)
                seen.add(sc)

    # Per-scheme monthly returns
    scheme_monthly_returns: dict[int, pd.Series] = {}
    for sc in scheme_codes:
        result_for_sc = _get_scheme_result_for_code(config, simulation_results, sc)
        scheme_vals: pd.Series = result_for_sc.eom_values[sc]
        scheme_monthly_returns[sc] = scheme_vals.pct_change()

    # Build header
    scheme_header_cells: list[TableCell] = []
    for sc in scheme_codes:
        if sc in metadata_df.index:
            name = str(metadata_df.loc[sc, "scheme_name"])
        else:
            name = f"Scheme {sc}"
        scheme_header_cells.append(TableCell(text=name))

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Year"),
            TableCell(text="Month"),
            TableCell(text=f"{config.portfolios[0].name} Return"),
            TableCell(text=f"{config.portfolios[0].name} Balance"),
            TableCell(text=f"{config.portfolios[1].name} Return"),
            TableCell(text=f"{config.portfolios[1].name} Balance"),
            TableCell(text=f"{config.benchmark.name} Return"),
            TableCell(text=f"{config.benchmark.name} Balance"),
        ]
        + scheme_header_cells
    ]

    # Month names for display
    month_names = [
        "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]

    body_rows: list[list[Any]] = []
    for i, dt in enumerate(dates):
        year_str = str(dt.year)
        month_str = month_names[dt.month]

        p1_ret = _fmt_pct(float(p1_returns.iloc[i]))
        p1_bal = _fmt_currency(float(p1_values.iloc[i]))
        p2_ret = _fmt_pct(float(p2_returns.iloc[i]))
        p2_bal = _fmt_currency(float(p2_values.iloc[i]))
        b_ret = _fmt_pct(float(bench_returns.iloc[i]))
        b_bal = _fmt_currency(float(bench_values.iloc[i]))

        row: list[Any] = [
            year_str, month_str,
            p1_ret, p1_bal,
            p2_ret, p2_bal,
            b_ret, b_bal,
        ]

        # Per-scheme returns
        for sc in scheme_codes:
            sc_ret_series = scheme_monthly_returns[sc]
            val = sc_ret_series.iloc[i]
            if pd.isna(val):
                row.append("N/A")
            else:
                row.append(_fmt_pct(float(val)))

        body_rows.append(row)

    return TableOutput(
        caption="Monthly Returns",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=12,
    )


def build_table_13(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> TableOutput:
    """Table 13: Stress Period Drawdowns.

    Columns: Stress Period | Start | End | P1 | P2 | Benchmark
    Uses stress periods from drawdowns module; only shows periods
    intersecting the backtest window. Values = cumulative returns
    (negative = drawdown).
    """
    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id
    bench_key = f"benchmark_{config.benchmark.scheme_code}"

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]
    bench_result = simulation_results[bench_key]

    p1_values = _get_total_values(p1_result)
    p2_values = _get_total_values(p2_result)
    bench_values = _get_total_values(bench_result)

    dates = pd.DatetimeIndex(p1_values.index)

    backtest_start = config.start_date
    backtest_end = config.end_date

    # Compute stress period returns for each series
    p1_stress = stress_period_drawdowns(
        p1_values, dates, backtest_start, backtest_end
    )
    p2_stress = stress_period_drawdowns(
        p2_values, dates, backtest_start, backtest_end
    )
    bench_stress = stress_period_drawdowns(
        bench_values, dates, backtest_start, backtest_end
    )

    # Build lookup dicts by period name for P2 and benchmark
    p2_by_name = {r.name: r.return_pct for r in p2_stress}
    bench_by_name = {r.name: r.return_pct for r in bench_stress}

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Stress Period"),
            TableCell(text="Start"),
            TableCell(text="End"),
            TableCell(text=config.portfolios[0].name),
            TableCell(text=config.portfolios[1].name),
            TableCell(text=config.benchmark.name),
        ]
    ]

    body_rows: list[list[Any]] = []
    for sp_result in p1_stress:
        p1_ret = _fmt_pct(sp_result.return_pct)
        p2_ret = _fmt_pct(p2_by_name[sp_result.name]) if sp_result.name in p2_by_name else "N/A"
        b_ret = _fmt_pct(bench_by_name[sp_result.name]) if sp_result.name in bench_by_name else "N/A"

        body_rows.append([
            sp_result.name,
            sp_result.start_date.strftime("%Y-%m-%d"),
            sp_result.end_date.strftime("%Y-%m-%d"),
            p1_ret,
            p2_ret,
            b_ret,
        ])

    return TableOutput(
        caption="Stress Period Drawdowns",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=13,
    )


def _build_drawdowns_table(
    values: pd.Series,
    dates: pd.DatetimeIndex,
    caption: str,
    table_id: int,
    n: int = 10,
) -> TableOutput:
    """Build a worst-N drawdowns table for any value series.

    Columns: Rank | Start | Trough | Recovery | Depth | Length (months) | Recovery Time (months)
    Max N rows ordered by depth; unrecovered = N/A for Recovery and Recovery Time.
    """
    events = drawdown_events_top_n(values, dates, n=n)

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Rank"),
            TableCell(text="Start"),
            TableCell(text="Trough"),
            TableCell(text="Recovery"),
            TableCell(text="Depth"),
            TableCell(text="Length (months)"),
            TableCell(text="Recovery Time (months)"),
        ]
    ]

    body_rows: list[list[Any]] = []
    for event in events:
        recovery_str = (
            event.recovery.strftime("%Y-%m-%d")
            if event.recovery is not None
            else "N/A"
        )
        recovery_months_str = (
            str(event.recovery_months)
            if event.recovery_months is not None
            else "N/A"
        )
        body_rows.append([
            event.rank,
            event.start.strftime("%Y-%m-%d"),
            event.trough.strftime("%Y-%m-%d"),
            recovery_str,
            _fmt_pct(event.depth),
            event.length_months,
            recovery_months_str,
        ])

    return TableOutput(
        caption=caption,
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=table_id,
    )


def build_table_14(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> TableOutput:
    """Table 14: Portfolio 1's 10 worst drawdowns with full detail.

    Columns: Rank | Start | Trough | Recovery | Depth | Length (months) | Recovery Time (months)
    Max 10 rows ordered by depth; unrecovered = N/A for Recovery and Recovery Time.
    """
    p1_id = config.portfolios[0].portfolio_id
    p1_result = simulation_results[p1_id]
    values = _get_total_values(p1_result)
    dates = pd.DatetimeIndex(values.index)
    return _build_drawdowns_table(
        values, dates,
        caption=f"{config.portfolios[0].name} Worst Drawdowns",
        table_id=14,
    )


def build_table_15(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> TableOutput:
    """Table 15: Portfolio 2's 10 worst drawdowns with full detail.

    Same structure as Table 14 but for Portfolio 2.
    """
    p2_id = config.portfolios[1].portfolio_id
    p2_result = simulation_results[p2_id]
    values = _get_total_values(p2_result)
    dates = pd.DatetimeIndex(values.index)
    return _build_drawdowns_table(
        values, dates,
        caption=f"{config.portfolios[1].name} Worst Drawdowns",
        table_id=15,
    )


def build_table_16(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> TableOutput:
    """Table 16: Benchmark's 10 worst drawdowns with full detail.

    Same structure as Table 14 but for benchmark.
    """
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    bench_result = simulation_results[bench_key]
    values = _get_total_values(bench_result)
    dates = pd.DatetimeIndex(values.index)
    return _build_drawdowns_table(
        values, dates,
        caption=f"{config.benchmark.name} Worst Drawdowns",
        table_id=16,
    )


def build_table_17(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
    freq: FrequencyConfig,
    rf_returns: pd.Series,
) -> TableOutput:
    """Table 17: Performance Statistics for Portfolio Components.

    Per-scheme performance statistics across both portfolios.
    Columns: Scheme Code | Name | CAGR | Std Dev | Best Year | Worst Year |
             Max DD | Sharpe | Sortino
    One row per unique scheme across both portfolios.
    """
    # Collect unique scheme codes across both portfolios (preserving order)
    scheme_codes: list[int] = []
    seen: set[int] = set()
    for portfolio in config.portfolios:
        for sc in portfolio.target_allocations:
            if sc not in seen:
                scheme_codes.append(sc)
                seen.add(sc)

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Scheme Code"),
            TableCell(text="Name"),
            TableCell(text="CAGR"),
            TableCell(text="Std Dev"),
            TableCell(text="Best Year"),
            TableCell(text="Worst Year"),
            TableCell(text="Max Drawdown"),
            TableCell(text="Sharpe"),
            TableCell(text="Sortino"),
        ]
    ]

    body_rows: list[list[Any]] = []
    for sc in scheme_codes:
        # Get scheme name from metadata
        if sc in metadata_df.index:
            name = str(metadata_df.loc[sc, "scheme_name"])
        else:
            name = f"Scheme {sc}"

        # Get per-scheme value series
        result_for_sc = _get_scheme_result_for_code(config, simulation_results, sc)
        scheme_values: pd.Series = result_for_sc.eom_values[sc]
        scheme_returns: pd.Series = scheme_values.pct_change().dropna()
        dates = pd.DatetimeIndex(scheme_returns.index)

        # CAGR
        sc_cagr = cagr(scheme_values, freq)

        # Std Dev (annualized)
        _, sc_vol_annual = volatility(scheme_returns, freq)

        # Best/Worst Year
        sc_annual = annual_returns(scheme_returns, dates)
        best_year = max(sc_annual.values()) if sc_annual else 0.0
        worst_year = min(sc_annual.values()) if sc_annual else 0.0

        # Max Drawdown
        sc_max_dd = max_drawdown(scheme_values)

        # Sharpe Ratio
        sc_sharpe = sharpe_ratio(scheme_returns, rf_returns, freq)

        # Sortino Ratio
        sc_sortino = sortino_ratio(scheme_returns, freq)

        body_rows.append([
            sc,
            name,
            _fmt_pct(sc_cagr),
            _fmt_pct(sc_vol_annual),
            _fmt_pct(best_year),
            _fmt_pct(worst_year),
            _fmt_pct(sc_max_dd),
            _fmt_ratio(sc_sharpe),
            _fmt_ratio(sc_sortino),
        ])

    return TableOutput(
        caption="Performance Statistics for Portfolio Components",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=17,
    )


def build_table_18(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
    freq: FrequencyConfig,
) -> TableOutput:
    """Table 18: Performance of Portfolio Assets.

    Trailing returns and expense ratios for each unique asset across both portfolios.
    Columns: Scheme Code | Name | 3M | YTD | 1Y | 3Y | 5Y | ER Net | ER Gross
    Expense ratio columns = N/A (pending metadata).
    """
    # Collect unique scheme codes across both portfolios (preserving order)
    scheme_codes: list[int] = []
    seen: set[int] = set()
    for portfolio in config.portfolios:
        for sc in portfolio.target_allocations:
            if sc not in seen:
                scheme_codes.append(sc)
                seen.add(sc)

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Scheme Code"),
            TableCell(text="Name"),
            TableCell(text="3M"),
            TableCell(text="YTD"),
            TableCell(text="1Y"),
            TableCell(text="3Y"),
            TableCell(text="5Y"),
            TableCell(text="ER Net"),
            TableCell(text="ER Gross"),
        ]
    ]

    body_rows: list[list[Any]] = []
    for sc in scheme_codes:
        # Get scheme name from metadata
        if sc in metadata_df.index:
            name = str(metadata_df.loc[sc, "scheme_name"])
        else:
            name = f"Scheme {sc}"

        # Get per-scheme value series
        result_for_sc = _get_scheme_result_for_code(config, simulation_results, sc)
        scheme_values: pd.Series = result_for_sc.eom_values[sc]
        dates = pd.DatetimeIndex(scheme_values.index)

        # Trailing returns for this scheme
        trail = trailing_returns(scheme_values, freq)

        total_3m = _fmt_pct(trail["3M"][0]) if "3M" in trail else "N/A"
        ytd_val = ytd_return(scheme_values, dates)
        total_ytd = _fmt_pct(ytd_val)
        total_1y = _fmt_pct(trail["1Y"][0]) if "1Y" in trail else "N/A"
        ann_3y = _fmt_pct(trail["3Y"][1]) if "3Y" in trail and trail["3Y"][1] is not None else "N/A"
        ann_5y = _fmt_pct(trail["5Y"][1]) if "5Y" in trail and trail["5Y"][1] is not None else "N/A"

        # Expense ratios from metadata (typically N/A)
        er_net = _get_metadata_field(metadata_df, sc, "expense_ratio_net")
        er_gross = _get_metadata_field(metadata_df, sc, "expense_ratio_gross")

        body_rows.append([
            sc,
            name,
            total_3m,
            total_ytd,
            total_1y,
            ann_3y,
            ann_5y,
            er_net,
            er_gross,
        ])

    return TableOutput(
        caption="Performance of Portfolio Assets",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=18,
    )


def build_table_19(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
) -> TableOutput:
    """Table 19: Correlations for Portfolio Assets.

    Symmetric correlation matrix of all unique schemes + aggregate portfolios + benchmark.
    Rows/columns: all unique schemes, P1 aggregate, P2 aggregate, benchmark.
    Diagonal = 1.00; values in [-1, 1] with 2dp.
    """
    # Collect unique scheme codes across both portfolios (preserving order)
    scheme_codes: list[int] = []
    seen: set[int] = set()
    for portfolio in config.portfolios:
        for sc in portfolio.target_allocations:
            if sc not in seen:
                scheme_codes.append(sc)
                seen.add(sc)

    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id
    bench_key = f"benchmark_{config.benchmark.scheme_code}"

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]
    bench_result = simulation_results[bench_key]

    # Build return series for each entity
    # Per-scheme returns from eom_values
    return_series: dict[str, pd.Series] = {}
    labels: list[str] = []

    for sc in scheme_codes:
        result_for_sc = _get_scheme_result_for_code(config, simulation_results, sc)
        scheme_values: pd.Series = result_for_sc.eom_values[sc]
        scheme_rets: pd.Series = scheme_values.pct_change().dropna()
        if sc in metadata_df.index:
            name = str(metadata_df.loc[sc, "scheme_name"])
        else:
            name = f"Scheme {sc}"
        return_series[name] = scheme_rets
        labels.append(name)

    # Aggregate portfolio returns
    p1_returns = _get_total_returns(p1_result)
    p2_returns = _get_total_returns(p2_result)
    bench_returns = _get_total_returns(bench_result)

    p1_name = config.portfolios[0].name
    p2_name = config.portfolios[1].name
    bench_name = config.benchmark.name

    return_series[p1_name] = p1_returns
    labels.append(p1_name)
    return_series[p2_name] = p2_returns
    labels.append(p2_name)
    return_series[bench_name] = bench_returns
    labels.append(bench_name)

    n = len(labels)

    # Build header row
    header_cells: list[TableCell] = [TableCell(text="")]
    for label in labels:
        header_cells.append(TableCell(text=label))
    header_rows: list[list[TableCell]] = [header_cells]

    # Build correlation matrix
    body_rows: list[list[Any]] = []
    for i in range(n):
        row: list[Any] = [labels[i]]
        r_i = return_series[labels[i]]
        for j in range(n):
            if i == j:
                row.append("1.00")
            else:
                r_j = return_series[labels[j]]
                corr = correlation(r_i, r_j)
                row.append(f"{corr:.2f}")
        body_rows.append(row)

    return TableOutput(
        caption="Correlations for Portfolio Assets",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=19,
    )


def build_table_20(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
) -> TableOutput:
    """Table 20: Portfolio Return Decomposition.

    Per-scheme INR return contributions for each portfolio.
    Columns: Scheme Code | Name | P1 Contribution (INR) | P2 Contribution (INR)
    Sum = total gain (end_balance - start_balance in no-flows case).
    Currency formatted with commas, no decimals.
    """
    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]

    # Compute per-scheme dollar attribution for each portfolio
    p1_attr = return_attribution_dollars(p1_result.eom_values)
    p2_attr = return_attribution_dollars(p2_result.eom_values)

    # Total gain per scheme (sum of dollar contributions across all periods)
    p1_gains: pd.Series = p1_attr.sum(axis=0)
    p2_gains: pd.Series = p2_attr.sum(axis=0)

    # Collect unique scheme codes across both portfolios (preserving order)
    scheme_codes: list[int] = []
    seen: set[int] = set()
    for portfolio in config.portfolios:
        for sc in portfolio.target_allocations:
            if sc not in seen:
                scheme_codes.append(sc)
                seen.add(sc)

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Scheme Code"),
            TableCell(text="Name"),
            TableCell(text=f"{config.portfolios[0].name} Contribution (INR)"),
            TableCell(text=f"{config.portfolios[1].name} Contribution (INR)"),
        ]
    ]

    body_rows: list[list[Any]] = []
    total_p1 = 0.0
    total_p2 = 0.0

    for sc in scheme_codes:
        if sc in metadata_df.index:
            name = str(metadata_df.loc[sc, "scheme_name"])
        else:
            name = f"Scheme {sc}"

        p1_contrib = float(p1_gains.get(sc, 0.0))
        p2_contrib = float(p2_gains.get(sc, 0.0))
        total_p1 += p1_contrib
        total_p2 += p2_contrib

        body_rows.append([
            sc,
            name,
            _fmt_currency(p1_contrib),
            _fmt_currency(p2_contrib),
        ])

    footer_rows: list[list[Any]] = [
        ["", "Total", _fmt_currency(total_p1), _fmt_currency(total_p2)]
    ]

    return TableOutput(
        caption="Portfolio Return Decomposition",
        header_rows=header_rows,
        body_rows=body_rows,
        footer_rows=footer_rows,
        _table_id=20,
    )


def build_table_21(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
) -> TableOutput:
    """Table 21: Portfolio Risk Decomposition.

    Per-scheme percent risk contributions for each portfolio.
    Columns: Scheme Code | Name | P1 Risk % | P2 Risk %
    Sums to 100% per portfolio; pct 2dp.
    """
    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]

    # Compute per-scheme risk attribution for each portfolio
    p1_risk = risk_attribution_percent(p1_result.eom_weights, p1_result.eom_values)
    p2_risk = risk_attribution_percent(p2_result.eom_weights, p2_result.eom_values)

    # Collect unique scheme codes across both portfolios (preserving order)
    scheme_codes: list[int] = []
    seen: set[int] = set()
    for portfolio in config.portfolios:
        for sc in portfolio.target_allocations:
            if sc not in seen:
                scheme_codes.append(sc)
                seen.add(sc)

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Scheme Code"),
            TableCell(text="Name"),
            TableCell(text=f"{config.portfolios[0].name} Risk %"),
            TableCell(text=f"{config.portfolios[1].name} Risk %"),
        ]
    ]

    body_rows: list[list[Any]] = []
    total_p1 = 0.0
    total_p2 = 0.0

    for sc in scheme_codes:
        if sc in metadata_df.index:
            name = str(metadata_df.loc[sc, "scheme_name"])
        else:
            name = f"Scheme {sc}"

        p1_pct = float(p1_risk.get(sc, 0.0))
        p2_pct = float(p2_risk.get(sc, 0.0))
        total_p1 += p1_pct
        total_p2 += p2_pct

        body_rows.append([
            sc,
            name,
            _fmt_pct(p1_pct),
            _fmt_pct(p2_pct),
        ])

    footer_rows: list[list[Any]] = [
        ["", "Total", _fmt_pct(total_p1), _fmt_pct(total_p2)]
    ]

    return TableOutput(
        caption="Portfolio Risk Decomposition",
        header_rows=header_rows,
        body_rows=body_rows,
        footer_rows=footer_rows,
        _table_id=21,
    )


def build_table_22(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
) -> TableOutput:
    """Table 22: Rolling Returns Summary.

    Header: Roll Period | P1 (Avg, High, Low) | P2 (Avg, High, Low) | Bench (Avg, High, Low)
    Roll periods: 1y, 3y, 5y, 7y; pct 2dp.
    """
    p1_id = config.portfolios[0].portfolio_id
    p2_id = config.portfolios[1].portfolio_id
    bench_key = f"benchmark_{config.benchmark.scheme_code}"

    p1_result = simulation_results[p1_id]
    p2_result = simulation_results[p2_id]
    bench_result = simulation_results[bench_key]

    header_rows: list[list[TableCell]] = [
        [
            TableCell(text="Roll Period", rowspan=2),
            TableCell(text=config.portfolios[0].name, colspan=3),
            TableCell(text=config.portfolios[1].name, colspan=3),
            TableCell(text=config.benchmark.name, colspan=3),
        ],
        [
            TableCell(text="Avg"),
            TableCell(text="High"),
            TableCell(text="Low"),
            TableCell(text="Avg"),
            TableCell(text="High"),
            TableCell(text="Low"),
            TableCell(text="Avg"),
            TableCell(text="High"),
            TableCell(text="Low"),
        ],
    ]

    roll_periods = [
        ("1 Year", 1.0),
        ("3 Years", 3.0),
        ("5 Years", 5.0),
        ("7 Years", 7.0),
    ]

    body_rows: list[list[Any]] = []
    for label, years in roll_periods:
        row: list[Any] = [label]
        for result in [p1_result, p2_result, bench_result]:
            values = _get_total_values(result)
            dates = pd.DatetimeIndex(values.index)
            rolling = rolling_return_by_years(values, dates, years, freq)
            valid = rolling.dropna()
            if len(valid) == 0:
                row.extend(["N/A", "N/A", "N/A"])
            else:
                avg = float(valid.mean())
                high = float(valid.max())
                low = float(valid.min())
                row.extend([_fmt_pct(avg), _fmt_pct(high), _fmt_pct(low)])
        body_rows.append(row)

    return TableOutput(
        caption="Rolling Returns Summary",
        header_rows=header_rows,
        body_rows=body_rows,
        _table_id=22,
    )
