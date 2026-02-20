"""Chart builder functions for backtest outputs.

Each build_chart_XX function produces a ChartOutput with Highcharts-compatible
configuration for a specific chart in the PV Replica output bundle.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pv_backtest.core.models import BacktestConfig, SimulationResult
from pv_backtest.core.models import FrequencyConfig
from pv_backtest.metrics.attribution import active_return_contribution
from pv_backtest.metrics.returns import annual_returns
from pv_backtest.metrics.risk import drawdown_series
from pv_backtest.metrics.rolling import (
    rolling_active_return,
    rolling_return_by_years,
    rolling_tracking_error,
)
from pv_backtest.outputs.schemas import ChartOutput, date_utc


def _safe_total_values(result: SimulationResult) -> pd.Series:
    """Sum only active columns (initial value > 0), ffill NaN gaps."""
    initial = result.eom_values.iloc[0]
    active_cols = initial[initial > 0].index.tolist()
    if not active_cols:
        return result.eom_values.sum(axis=1)
    filled = result.eom_values[active_cols].ffill()
    total: pd.Series = filled.sum(axis=1)
    return total


def _resolve_scheme_names(
    config: BacktestConfig,
    metadata_df: pd.DataFrame,
    portfolio_index: int,
) -> list[dict[str, Any]]:
    """Resolve scheme names and allocations for a portfolio.

    Returns list of {name: str, y: float} sorted by allocation descending.
    """
    portfolio = config.portfolios[portfolio_index]
    data: list[dict[str, Any]] = []
    for scheme_code, alloc_pct in portfolio.target_allocations.items():
        if scheme_code in metadata_df.index:
            name = str(metadata_df.loc[scheme_code, "scheme_name"])
        else:
            name = f"Scheme {scheme_code}"
        data.append({"name": name, "y": alloc_pct})
    data.sort(key=lambda x: float(x["y"]), reverse=True)
    return data


def build_chart_01(
    config: BacktestConfig, metadata_df: pd.DataFrame
) -> ChartOutput:
    """Chart 1: Portfolio 1 target allocation pie chart.

    Args:
        config: Backtest configuration with portfolio definitions.
        metadata_df: Scheme metadata DataFrame indexed by scheme_code.

    Returns:
        ChartOutput with Highcharts pie chart configuration.
    """
    portfolio = config.portfolios[0]
    series_data = _resolve_scheme_names(config, metadata_df, 0)

    return ChartOutput(
        _chart_id=1,
        _placeholder=False,
        chart={"type": "pie"},
        title={"text": f"Portfolio Allocation — {portfolio.name}"},
        tooltip={"pointFormat": "{point.name}: <b>{point.y:.1f}%</b>"},
        plotOptions={
            "pie": {
                "allowPointSelect": True,
                "cursor": "pointer",
                "dataLabels": {
                    "enabled": True,
                    "format": "{point.name}: {point.y:.1f}%",
                },
            }
        },
        series=[{"name": "Allocation", "type": "pie", "data": series_data}],
    )


def _build_growth_series(
    result: SimulationResult,
    name: str,
) -> dict[str, Any]:
    """Build a Highcharts line series from a SimulationResult's total values."""
    total_values = _safe_total_values(result)
    dates = total_values.index
    data_points: list[list[Any]] = []
    for dt, val in zip(dates, total_values):
        ts = pd.Timestamp(dt)
        data_points.append(
            [date_utc(ts.year, ts.month, ts.day), float(val)]
        )
    return {"name": name, "type": "line", "data": data_points}


def build_chart_02(
    config: BacktestConfig, metadata_df: pd.DataFrame
) -> ChartOutput:
    """Chart 2: Portfolio 2 target allocation pie chart.

    Args:
        config: Backtest configuration with portfolio definitions.
        metadata_df: Scheme metadata DataFrame indexed by scheme_code.

    Returns:
        ChartOutput with Highcharts pie chart configuration.
    """
    portfolio = config.portfolios[1]
    series_data = _resolve_scheme_names(config, metadata_df, 1)

    return ChartOutput(
        _chart_id=2,
        _placeholder=False,
        chart={"type": "pie"},
        title={"text": f"Portfolio Allocation — {portfolio.name}"},
        tooltip={"pointFormat": "{point.name}: <b>{point.y:.1f}%</b>"},
        plotOptions={
            "pie": {
                "allowPointSelect": True,
                "cursor": "pointer",
                "dataLabels": {
                    "enabled": True,
                    "format": "{point.name}: {point.y:.1f}%",
                },
            }
        },
        series=[{"name": "Allocation", "type": "pie", "data": series_data}],
    )


def build_chart_03(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> ChartOutput:
    """Chart 3: Portfolio growth line chart.

    Shows growth of each portfolio and benchmark over time.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult
            (includes benchmark keyed as "benchmark_{scheme_code}").

    Returns:
        ChartOutput with Highcharts line chart configuration.
    """
    all_series: list[dict[str, Any]] = []

    for portfolio in config.portfolios:
        all_series.append(
            _build_growth_series(
                simulation_results[portfolio.portfolio_id], portfolio.name
            )
        )

    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    all_series.append(
        _build_growth_series(
            simulation_results[bench_key], config.benchmark.name
        )
    )

    return ChartOutput(
        _chart_id=3,
        _placeholder=False,
        chart={"type": "line"},
        title={"text": "Portfolio Growth"},
        xAxis={"type": "datetime", "title": {"text": "Date"}},
        yAxis={
            "title": {"text": "Portfolio Value (INR)"},
            "labels": {"format": "₹{value:,.0f}"},
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>₹{point.y:,.0f}</b><br/>",
        },
        legend={"enabled": True},
        series=all_series,
    )


def _compute_annual_returns(
    result: SimulationResult,
) -> dict[int, float]:
    """Compute calendar-year returns from a SimulationResult."""
    returns = result.eom_returns["total"]
    dates = pd.DatetimeIndex(result.eom_returns.index)
    return annual_returns(returns, dates)


def _build_placeholder_pie(
    chart_id: int,
    title: str,
    categories: list[str],
) -> ChartOutput:
    """Build a placeholder pie chart with all categories at 0%.

    Args:
        chart_id: The chart ID number.
        title: Chart title text.
        categories: List of category names for pie slices.

    Returns:
        ChartOutput with _placeholder=True and all values at 0%.
    """
    series_data = [{"name": cat, "y": 0.0} for cat in categories]
    return ChartOutput(
        _chart_id=chart_id,
        _placeholder=True,
        chart={"type": "pie"},
        title={"text": title},
        tooltip={"pointFormat": "{point.name}: <b>{point.y:.1f}%</b>"},
        plotOptions={
            "pie": {
                "allowPointSelect": True,
                "cursor": "pointer",
                "dataLabels": {
                    "enabled": True,
                    "format": "{point.name}: {point.y:.1f}%",
                },
            }
        },
        series=[{"name": "Allocation", "type": "pie", "data": series_data}],
    )


def _build_placeholder_bar(
    chart_id: int,
    title: str,
    categories: list[str],
) -> ChartOutput:
    """Build a placeholder bar chart with all categories at 0%.

    Args:
        chart_id: The chart ID number.
        title: Chart title text.
        categories: List of category names for bars.

    Returns:
        ChartOutput with _placeholder=True and all values at 0%.
    """
    return ChartOutput(
        _chart_id=chart_id,
        _placeholder=True,
        chart={"type": "bar"},
        title={"text": title},
        xAxis={"categories": categories},
        yAxis={
            "title": {"text": "Weight (%)"},
            "labels": {"format": "{value:.0f}%"},
        },
        tooltip={"pointFormat": "{point.name}: <b>{point.y:.1f}%</b>"},
        plotOptions={"bar": {"dataLabels": {"enabled": True}}},
        series=[
            {
                "name": "Weight",
                "type": "bar",
                "data": [0.0] * len(categories),
            }
        ],
    )


_STYLE_CATEGORIES = ["Stocks", "Bonds", "Other", "Cash"]
_MARKET_CAP_CATEGORIES = ["Large", "Mid", "Small"]
_EQUITY_SECTOR_CATEGORIES = [
    "Basic Materials",
    "Communication Services",
    "Consumer Cyclical",
    "Consumer Defensive",
    "Energy",
    "Financial Services",
    "Healthcare",
    "Industrials",
    "Real Estate",
    "Technology",
    "Utilities",
]
_FI_CREDIT_CATEGORIES = ["AAA", "AA", "A", "BBB", "Non-IG"]
_FI_MATURITY_CATEGORIES = [
    "0-1Y",
    "1-3Y",
    "3-5Y",
    "5-7Y",
    "7-10Y",
    "10-15Y",
    "15-20Y",
    "20-30Y",
    "30Y+",
]


def build_chart_05() -> ChartOutput:
    """Chart 5: Style Allocation Pie Stub (Portfolio 1).

    Placeholder pie chart with Stocks, Bonds, Other, Cash all at 0%.
    """
    return _build_placeholder_pie(5, "Style Allocation — Portfolio 1", _STYLE_CATEGORIES)


def build_chart_06() -> ChartOutput:
    """Chart 6: Equity Market Cap Pie Stub (Portfolio 1).

    Placeholder pie chart with Large, Mid, Small all at 0%.
    """
    return _build_placeholder_pie(6, "Equity Market Cap — Portfolio 1", _MARKET_CAP_CATEGORIES)


def build_chart_07() -> ChartOutput:
    """Chart 7: Equity Sectors Bar Stub (Portfolio 1).

    Placeholder bar chart with 11 sectors all at 0%.
    """
    return _build_placeholder_bar(7, "Equity Sectors — Portfolio 1", _EQUITY_SECTOR_CATEGORIES)


def build_chart_08() -> ChartOutput:
    """Chart 8: FI Credit Quality Pie Stub (Portfolio 1).

    Placeholder pie chart with AAA, AA, A, BBB, Non-IG all at 0%.
    """
    return _build_placeholder_pie(8, "FI Credit Quality — Portfolio 1", _FI_CREDIT_CATEGORIES)


def build_chart_09() -> ChartOutput:
    """Chart 9: FI Maturity Bar Stub (Portfolio 1).

    Placeholder bar chart with 9 maturity buckets all at 0%.
    """
    return _build_placeholder_bar(9, "FI Maturity Distribution — Portfolio 1", _FI_MATURITY_CATEGORIES)


def build_chart_10() -> ChartOutput:
    """Chart 10: Style Allocation Pie Stub (Portfolio 2).

    Placeholder pie chart with Stocks, Bonds, Other, Cash all at 0%.
    """
    return _build_placeholder_pie(10, "Style Allocation — Portfolio 2", _STYLE_CATEGORIES)


def build_chart_11() -> ChartOutput:
    """Chart 11: Equity Market Cap Pie Stub (Portfolio 2).

    Placeholder pie chart with Large, Mid, Small all at 0%.
    """
    return _build_placeholder_pie(11, "Equity Market Cap — Portfolio 2", _MARKET_CAP_CATEGORIES)


def build_chart_12() -> ChartOutput:
    """Chart 12: Equity Sectors Bar Stub (Portfolio 2).

    Placeholder bar chart with 11 sectors all at 0%.
    """
    return _build_placeholder_bar(12, "Equity Sectors — Portfolio 2", _EQUITY_SECTOR_CATEGORIES)


def build_chart_13(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> ChartOutput:
    """Chart 13: Annualized active return column chart.

    Shows active return (portfolio minus benchmark) per year for each portfolio.
    Benchmark is not shown.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.

    Returns:
        ChartOutput with Highcharts column chart configuration.
    """
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    bench_annual = _compute_annual_returns(simulation_results[bench_key])

    all_years: set[int] = set(bench_annual.keys())

    portfolio_annuals: dict[str, dict[int, float]] = {}
    for portfolio in config.portfolios:
        pid = portfolio.portfolio_id
        p_annual = _compute_annual_returns(simulation_results[pid])
        all_years.update(p_annual.keys())
        portfolio_annuals[portfolio.name] = p_annual

    years_sorted = sorted(all_years)

    all_series: list[dict[str, Any]] = []
    for name, p_annual in portfolio_annuals.items():
        data = [
            p_annual.get(y, 0.0) - bench_annual.get(y, 0.0)
            for y in years_sorted
        ]
        all_series.append({"name": name, "type": "column", "data": data})

    return ChartOutput(
        _chart_id=13,
        _placeholder=False,
        chart={"type": "column"},
        title={"text": "Annualized Active Return"},
        xAxis={"categories": [str(y) for y in years_sorted]},
        yAxis={
            "title": {"text": "Active Return"},
            "labels": {"format": "{value:.0%}"},
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>{point.y:.2%}</b><br/>",
        },
        plotOptions={"column": {"grouping": True, "shadow": False}},
        legend={"enabled": True},
        series=all_series,
    )


def build_chart_04(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> ChartOutput:
    """Chart 4: Annual returns column chart.

    Shows annual returns for each portfolio and benchmark as grouped columns.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.

    Returns:
        ChartOutput with Highcharts column chart configuration.
    """
    # Compute annual returns for each portfolio and benchmark
    all_annual: dict[str, dict[int, float]] = {}
    for portfolio in config.portfolios:
        pid = portfolio.portfolio_id
        all_annual[portfolio.name] = _compute_annual_returns(
            simulation_results[pid]
        )

    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    all_annual[config.benchmark.name] = _compute_annual_returns(
        simulation_results[bench_key]
    )

    # Collect all years across all series
    all_years: set[int] = set()
    for yr_dict in all_annual.values():
        all_years.update(yr_dict.keys())
    years_sorted = sorted(all_years)

    # Build series data
    all_series: list[dict[str, Any]] = []
    for name, yr_dict in all_annual.items():
        data = [yr_dict.get(y, 0.0) for y in years_sorted]
        all_series.append({"name": name, "type": "column", "data": data})

    return ChartOutput(
        _chart_id=4,
        _placeholder=False,
        chart={"type": "column"},
        title={"text": "Annual Returns"},
        xAxis={"categories": [str(y) for y in years_sorted]},
        yAxis={
            "title": {"text": "Return"},
            "labels": {"format": "{value:.0%}"},
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>{point.y:.2%}</b><br/>",
        },
        plotOptions={"column": {"grouping": True, "shadow": False}},
        legend={"enabled": True},
        series=all_series,
    )


def build_chart_14(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
) -> ChartOutput:
    """Chart 14: Cumulative active return contribution stacked area chart.

    Shows cumulative active return contribution by asset for Portfolio 1.
    Each series represents one scheme's contribution to active return
    over the benchmark.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.
        metadata_df: Scheme metadata DataFrame indexed by scheme_code.

    Returns:
        ChartOutput with Highcharts stacked area chart configuration.
    """
    portfolio = config.portfolios[0]
    pid = portfolio.portfolio_id
    p_result = simulation_results[pid]

    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    b_result = simulation_results[bench_key]

    # Get portfolio and benchmark returns
    p_returns = p_result.eom_returns["total"]
    b_returns = b_result.eom_returns["total"]

    # Compute cumulative active return contribution per scheme
    cumulative_df = active_return_contribution(
        eom_weights=p_result.eom_weights,
        portfolio_returns=p_returns,
        benchmark_returns=b_returns,
        eom_values=p_result.eom_values,
    )

    dates = cumulative_df.index
    all_series: list[dict[str, Any]] = []
    for col in cumulative_df.columns:
        scheme_code = int(col)
        if scheme_code in metadata_df.index:
            name = str(metadata_df.loc[scheme_code, "scheme_name"])
        else:
            name = f"Scheme {scheme_code}"

        data_points: list[list[Any]] = []
        for dt, val in zip(dates, cumulative_df[col]):
            ts = pd.Timestamp(dt)
            data_points.append(
                [date_utc(ts.year, ts.month, ts.day), float(val)]
            )
        all_series.append({"name": name, "type": "area", "data": data_points})

    return ChartOutput(
        _chart_id=14,
        _placeholder=False,
        chart={"type": "area"},
        title={"text": "Cumulative Active Return Contribution"},
        xAxis={"type": "datetime", "title": {"text": "Date"}},
        yAxis={
            "title": {"text": "Cumulative Active Return"},
            "labels": {"format": "{value:.2%}"},
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>{point.y:.4f}</b><br/>",
        },
        plotOptions={
            "area": {
                "stacking": "normal",
                "lineWidth": 1,
                "marker": {"enabled": False},
            }
        },
        legend={"enabled": True},
        series=all_series,
    )


def _build_rolling_active_return_te_chart(
    chart_id: int,
    portfolio_name: str,
    portfolio_result: SimulationResult,
    benchmark_result: SimulationResult,
    freq: FrequencyConfig,
    window: int = 36,
) -> ChartOutput:
    """Build a dual-series line chart with rolling active return and tracking error.

    Args:
        chart_id: The chart ID number.
        portfolio_name: Display name for the portfolio.
        portfolio_result: SimulationResult for the portfolio.
        benchmark_result: SimulationResult for the benchmark.
        freq: FrequencyConfig for annualization.
        window: Rolling window in periods (default 36 months).

    Returns:
        ChartOutput with dual-series line chart.
    """
    p_returns = portfolio_result.eom_returns["total"]
    b_returns = benchmark_result.eom_returns["total"]
    dates = pd.DatetimeIndex(portfolio_result.eom_returns.index)

    active_ret = rolling_active_return(p_returns, b_returns, dates, window, freq)
    te = rolling_tracking_error(p_returns, b_returns, dates, window, freq)

    # Build data points, skipping NaN entries
    active_data: list[list[Any]] = []
    te_data: list[list[Any]] = []
    for dt, ar_val, te_val in zip(dates, active_ret, te):
        ts = pd.Timestamp(dt)
        utc = date_utc(ts.year, ts.month, ts.day)
        if not pd.isna(ar_val):
            active_data.append([utc, float(ar_val)])
        if not pd.isna(te_val):
            te_data.append([utc, float(te_val)])

    all_series_out: list[dict[str, Any]] = [
        {"name": "Rolling Active Return", "type": "line", "data": active_data},
        {"name": "Rolling Tracking Error", "type": "line", "data": te_data},
    ]

    return ChartOutput(
        _chart_id=chart_id,
        _placeholder=False,
        chart={"type": "line"},
        title={
            "text": f"Rolling {window}m Active Return & Tracking Error — {portfolio_name}"
        },
        xAxis={"type": "datetime", "title": {"text": "Date"}},
        yAxis={
            "title": {"text": "Value"},
            "labels": {"format": "{value:.2%}"},
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>{point.y:.2%}</b><br/>",
        },
        legend={"enabled": True},
        series=all_series_out,
    )


def build_chart_15(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
) -> ChartOutput:
    """Chart 15: Rolling 36-month active return and tracking error for Portfolio 1.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.
        freq: FrequencyConfig for annualization.

    Returns:
        ChartOutput with dual-series line chart.
    """
    portfolio = config.portfolios[0]
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    return _build_rolling_active_return_te_chart(
        chart_id=15,
        portfolio_name=portfolio.name,
        portfolio_result=simulation_results[portfolio.portfolio_id],
        benchmark_result=simulation_results[bench_key],
        freq=freq,
        window=36,
    )


def build_chart_16(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
) -> ChartOutput:
    """Chart 16: Rolling 36-month active return and tracking error for Portfolio 2.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.
        freq: FrequencyConfig for annualization.

    Returns:
        ChartOutput with dual-series line chart.
    """
    portfolio = config.portfolios[1]
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    return _build_rolling_active_return_te_chart(
        chart_id=16,
        portfolio_name=portfolio.name,
        portfolio_result=simulation_results[portfolio.portfolio_id],
        benchmark_result=simulation_results[bench_key],
        freq=freq,
        window=36,
    )


def _build_return_vs_benchmark_binned(
    chart_id: int,
    portfolio_name: str,
    portfolio_result: SimulationResult,
    benchmark_result: SimulationResult,
    n_bins: int = 20,
) -> ChartOutput:
    """Build a column chart with benchmark returns binned into quantiles.

    For each quantile bin of benchmark monthly returns, computes the average
    portfolio monthly return in those same months.

    Args:
        chart_id: The chart ID number.
        portfolio_name: Display name for the portfolio.
        portfolio_result: SimulationResult for the portfolio.
        benchmark_result: SimulationResult for the benchmark.
        n_bins: Number of quantile bins (default 20).

    Returns:
        ChartOutput column chart with binned returns.
    """
    p_returns = np.asarray(portfolio_result.eom_returns["total"].values, dtype=np.float64)
    b_returns = np.asarray(benchmark_result.eom_returns["total"].values, dtype=np.float64)

    n = min(len(p_returns), len(b_returns))
    p_returns = p_returns[:n]
    b_returns = b_returns[:n]

    # Compute quantile bin edges
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bin_edges = np.quantile(b_returns, quantiles)
    # Make first and last edges inclusive
    bin_edges[0] = bin_edges[0] - 1e-10
    bin_edges[-1] = bin_edges[-1] + 1e-10

    # Assign each observation to a bin
    bin_indices = np.digitize(b_returns, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    # Compute average benchmark and portfolio return per bin
    categories: list[str] = []
    bench_avg: list[float] = []
    port_avg: list[float] = []

    for i in range(n_bins):
        mask = bin_indices == i
        if not np.any(mask):
            continue
        b_mean = float(np.mean(b_returns[mask]))
        p_mean = float(np.mean(p_returns[mask]))
        categories.append(f"{b_mean:.2%}")
        bench_avg.append(b_mean)
        port_avg.append(p_mean)

    return ChartOutput(
        _chart_id=chart_id,
        _placeholder=False,
        chart={"type": "column"},
        title={"text": f"Return vs Benchmark (Binned) — {portfolio_name}"},
        xAxis={
            "categories": categories,
            "title": {"text": "Benchmark Return Bin"},
        },
        yAxis={
            "title": {"text": "Average Return"},
            "labels": {"format": "{value:.1%}"},
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>{point.y:.2%}</b><br/>",
        },
        plotOptions={"column": {"grouping": True, "shadow": False}},
        legend={"enabled": True},
        series=[
            {"name": "Benchmark", "type": "column", "data": bench_avg},
            {"name": portfolio_name, "type": "column", "data": port_avg},
        ],
    )


def build_chart_17(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> ChartOutput:
    """Chart 17: Return vs Benchmark Binned (Portfolio 1).

    Benchmark returns binned into ~20 quantiles with average portfolio return
    per bin.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.

    Returns:
        ChartOutput with Highcharts column chart configuration.
    """
    portfolio = config.portfolios[0]
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    return _build_return_vs_benchmark_binned(
        chart_id=17,
        portfolio_name=portfolio.name,
        portfolio_result=simulation_results[portfolio.portfolio_id],
        benchmark_result=simulation_results[bench_key],
    )


def build_chart_18(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> ChartOutput:
    """Chart 18: Return vs Benchmark Binned (Portfolio 2).

    Same structure as Chart 17 for Portfolio 2.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.

    Returns:
        ChartOutput with Highcharts column chart configuration.
    """
    portfolio = config.portfolios[1]
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    return _build_return_vs_benchmark_binned(
        chart_id=18,
        portfolio_name=portfolio.name,
        portfolio_result=simulation_results[portfolio.portfolio_id],
        benchmark_result=simulation_results[bench_key],
    )


def build_chart_20(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
) -> ChartOutput:
    """Chart 20: Annual returns for each individual scheme as a column chart.

    One series per unique scheme across both portfolios, with scheme names
    resolved from metadata.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.
        metadata_df: Scheme metadata DataFrame indexed by scheme_code.

    Returns:
        ChartOutput with Highcharts column chart configuration.
    """
    # Collect unique scheme codes across both portfolios
    scheme_codes: list[int] = []
    seen: set[int] = set()
    for portfolio in config.portfolios:
        for sc in portfolio.target_allocations:
            if sc not in seen:
                scheme_codes.append(sc)
                seen.add(sc)

    # Use Portfolio 1's simulation result to derive per-scheme returns
    # (scheme NAVs are the same regardless of which portfolio holds them)
    pid = config.portfolios[0].portfolio_id
    p_result = simulation_results[pid]

    all_years: set[int] = set()
    scheme_annual: dict[int, dict[int, float]] = {}

    for sc in scheme_codes:
        # Get per-scheme values from eom_values
        if sc in p_result.eom_values.columns:
            result_to_use = p_result
        else:
            # Scheme might only be in Portfolio 2
            pid2 = config.portfolios[1].portfolio_id
            result_to_use = simulation_results[pid2]

        scheme_values = result_to_use.eom_values[sc]
        # Per-scheme returns: pct_change on values
        scheme_returns = scheme_values.pct_change().dropna()
        dates = pd.DatetimeIndex(scheme_returns.index)
        yr_dict = annual_returns(scheme_returns, dates)
        scheme_annual[sc] = yr_dict
        all_years.update(yr_dict.keys())

    years_sorted = sorted(all_years)

    all_series: list[dict[str, Any]] = []
    for sc in scheme_codes:
        if sc in metadata_df.index:
            name = str(metadata_df.loc[sc, "scheme_name"])
        else:
            name = f"Scheme {sc}"
        yr_dict = scheme_annual[sc]
        data = [yr_dict.get(y, 0.0) for y in years_sorted]
        all_series.append({"name": name, "type": "column", "data": data})

    return ChartOutput(
        _chart_id=20,
        _placeholder=False,
        chart={"type": "column"},
        title={"text": "Annual Asset Returns"},
        xAxis={"categories": [str(y) for y in years_sorted]},
        yAxis={
            "title": {"text": "Return"},
            "labels": {"format": "{value:.0%}"},
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>{point.y:.2%}</b><br/>",
        },
        plotOptions={"column": {"grouping": True, "shadow": False}},
        legend={"enabled": True},
        series=all_series,
    )


def _build_drawdown_series(
    result: SimulationResult,
    name: str,
) -> dict[str, Any]:
    """Build a Highcharts line series from a SimulationResult's drawdown series."""
    total_values = _safe_total_values(result)
    dd = drawdown_series(total_values)
    dates = result.eom_values.index
    data_points: list[list[Any]] = []
    for dt, val in zip(dates, dd):
        ts = pd.Timestamp(dt)
        data_points.append(
            [date_utc(ts.year, ts.month, ts.day), float(val)]
        )
    return {"name": name, "type": "line", "data": data_points}


def _build_rolling_return_chart(
    chart_id: int,
    title: str,
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
    years: float,
) -> ChartOutput:
    """Build a rolling annualized return line chart for portfolios and benchmark.

    Args:
        chart_id: The chart ID number.
        title: Chart title text.
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.
        freq: FrequencyConfig for annualization.
        years: Rolling window in years (e.g., 3.0 or 5.0).

    Returns:
        ChartOutput with one line series per portfolio + benchmark.
    """
    all_series: list[dict[str, Any]] = []

    for portfolio in config.portfolios:
        result = simulation_results[portfolio.portfolio_id]
        total_values = _safe_total_values(result)
        dates = pd.DatetimeIndex(total_values.index)
        rolling_ret = rolling_return_by_years(total_values, dates, years, freq)

        data_points: list[list[Any]] = []
        for dt, val in zip(dates, rolling_ret):
            if not pd.isna(val):
                ts = pd.Timestamp(dt)
                data_points.append(
                    [date_utc(ts.year, ts.month, ts.day), float(val)]
                )
        all_series.append(
            {"name": portfolio.name, "type": "line", "data": data_points}
        )

    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    b_result = simulation_results[bench_key]
    b_total = _safe_total_values(b_result)
    b_dates = pd.DatetimeIndex(b_total.index)
    b_rolling = rolling_return_by_years(b_total, b_dates, years, freq)

    b_data: list[list[Any]] = []
    for dt, val in zip(b_dates, b_rolling):
        if not pd.isna(val):
            ts = pd.Timestamp(dt)
            b_data.append([date_utc(ts.year, ts.month, ts.day), float(val)])
    all_series.append(
        {"name": config.benchmark.name, "type": "line", "data": b_data}
    )

    window_months = int(years * freq.periods_per_year)
    return ChartOutput(
        _chart_id=chart_id,
        _placeholder=False,
        chart={"type": "line"},
        title={"text": title},
        xAxis={"type": "datetime", "title": {"text": "Date"}},
        yAxis={
            "title": {"text": "Rolling Return (Annualized)"},
            "labels": {"format": "{value:.0%}"},
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>{point.y:.2%}</b><br/>",
        },
        legend={"enabled": True},
        series=all_series,
    )


def build_chart_21(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
) -> ChartOutput:
    """Chart 21: 3-year rolling returns line chart.

    Rolling 36-month annualized returns, one series per portfolio + benchmark.
    First data point after 36 months.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.
        freq: FrequencyConfig for annualization.

    Returns:
        ChartOutput with Highcharts line chart configuration.
    """
    return _build_rolling_return_chart(
        chart_id=21,
        title="Rolling 3-Year Returns",
        config=config,
        simulation_results=simulation_results,
        freq=freq,
        years=3.0,
    )


def build_chart_22(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    freq: FrequencyConfig,
) -> ChartOutput:
    """Chart 22: 5-year rolling returns line chart.

    Rolling 60-month annualized returns, one series per portfolio + benchmark.
    First data point after 60 months.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.
        freq: FrequencyConfig for annualization.

    Returns:
        ChartOutput with Highcharts line chart configuration.
    """
    return _build_rolling_return_chart(
        chart_id=22,
        title="Rolling 5-Year Returns",
        config=config,
        simulation_results=simulation_results,
        freq=freq,
        years=5.0,
    )


def build_chart_19(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> ChartOutput:
    """Chart 19: Drawdowns line chart.

    Shows drawdowns over time for all portfolios and benchmark.
    y-axis inverted; all values <= 0.

    Args:
        config: Backtest configuration.
        simulation_results: Dict of portfolio_id -> SimulationResult.

    Returns:
        ChartOutput with Highcharts line chart configuration.
    """
    all_series: list[dict[str, Any]] = []

    for portfolio in config.portfolios:
        all_series.append(
            _build_drawdown_series(
                simulation_results[portfolio.portfolio_id], portfolio.name
            )
        )

    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    all_series.append(
        _build_drawdown_series(
            simulation_results[bench_key], config.benchmark.name
        )
    )

    return ChartOutput(
        _chart_id=19,
        _placeholder=False,
        chart={"type": "line"},
        title={"text": "Drawdowns"},
        xAxis={"type": "datetime", "title": {"text": "Date"}},
        yAxis={
            "title": {"text": "Drawdown"},
            "labels": {"format": "{value:.0%}"},
            "reversed": True,
            "max": 0,
        },
        tooltip={
            "shared": True,
            "pointFormat": "{series.name}: <b>{point.y:.2%}</b><br/>",
        },
        legend={"enabled": True},
        series=all_series,
    )
