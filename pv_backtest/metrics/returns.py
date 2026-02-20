"""Return metrics: CAGR, arithmetic/geometric means, annual/trailing/YTD returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pv_backtest.core.models import FrequencyConfig


def cagr(
    values: pd.Series,
    freq: FrequencyConfig,
) -> float:
    """Compound Annual Growth Rate.

    Formula: (V_end / V_start)^(1/years) - 1
    Handles partial years by computing years from number of periods.
    """
    n_periods = len(values) - 1
    if n_periods <= 0:
        return 0.0
    v_start = float(values.iloc[0])
    v_end = float(values.iloc[-1])
    if v_start <= 0:
        return 0.0
    years = n_periods / freq.periods_per_year
    ratio = v_end / v_start
    if ratio <= 0:
        return -1.0
    return float(ratio ** (1.0 / years) - 1.0)


def arithmetic_mean(
    returns: pd.Series,
    freq: FrequencyConfig,
) -> tuple[float, float]:
    """Arithmetic mean of periodic returns.

    Returns (periodic_mean, annualized_mean) where
    annualized = periodic * freq.periods_per_year.
    """
    if len(returns) == 0:
        return (0.0, 0.0)
    arr = np.asarray(returns.values, dtype=np.float64)
    periodic = float(np.mean(arr))
    annualized = periodic * freq.periods_per_year
    return (periodic, annualized)


def geometric_mean(
    returns: pd.Series,
    freq: FrequencyConfig,
) -> tuple[float, float]:
    """Geometric mean of periodic returns.

    Returns (periodic_mean, annualized_mean) where
    annualized = product(1+r)^(ppy/n) - 1.
    """
    n = len(returns)
    if n == 0:
        return (0.0, 0.0)
    arr = np.asarray(returns.values, dtype=np.float64)
    product = float(np.prod(1.0 + arr))
    if product <= 0:
        periodic = -1.0
        annualized = -1.0
    else:
        periodic = float(product ** (1.0 / n) - 1.0)
        annualized = float(product ** (freq.periods_per_year / n) - 1.0)
    return (periodic, annualized)


def annual_returns(
    returns: pd.Series,
    dates: pd.DatetimeIndex,
) -> dict[int, float]:
    """Calendar year returns (Jan-Dec), including partial first/last years.

    Computes compounded return per calendar year from periodic returns.
    Returns dict mapping year -> annual return.
    """
    if len(returns) == 0:
        return {}
    idx = dates[: len(returns)]
    arr = np.asarray(returns.values, dtype=np.float64)
    years_arr = np.array([d.year for d in idx])
    result: dict[int, float] = {}
    for year in sorted(set(years_arr)):
        mask = years_arr == year
        compounded = float(np.prod(1.0 + arr[mask]) - 1.0)
        result[int(year)] = compounded
    return result


def trailing_returns(
    values: pd.Series,
    freq: FrequencyConfig,
    windows: list[int] | None = None,
) -> dict[str, tuple[float, float | None]]:
    """Trailing returns for specified windows (in periods).

    Default windows: 3M (3), 1Y (12), 3Y (36), 5Y (60), Full.
    Returns dict mapping label -> (total_return, annualized_return or None).
    Annualized is None for windows < 1 year.
    """
    n = len(values)
    if n < 2:
        return {}

    if windows is None:
        windows_map: dict[str, int] = {
            "3M": 3,
            "1Y": freq.periods_per_year,
            "3Y": 3 * freq.periods_per_year,
            "5Y": 5 * freq.periods_per_year,
        }
    else:
        windows_map = {f"{w}": w for w in windows}

    result: dict[str, tuple[float, float | None]] = {}

    for label, window in windows_map.items():
        if window >= n:
            continue
        v_start = float(values.iloc[-(window + 1)])
        v_end = float(values.iloc[-1])
        if v_start <= 0:
            continue
        total = v_end / v_start - 1.0
        years = window / freq.periods_per_year
        if years >= 1.0 and (v_end / v_start) > 0:
            annualized: float | None = float(
                (v_end / v_start) ** (1.0 / years) - 1.0
            )
        else:
            annualized = None
        result[label] = (total, annualized)

    # Full period
    v_start_full = float(values.iloc[0])
    v_end_full = float(values.iloc[-1])
    if v_start_full > 0:
        total_full = v_end_full / v_start_full - 1.0
        years_full = (n - 1) / freq.periods_per_year
        if years_full >= 1.0 and (v_end_full / v_start_full) > 0:
            ann_full: float | None = float(
                (v_end_full / v_start_full) ** (1.0 / years_full) - 1.0
            )
        else:
            ann_full = None
        result["Full"] = (total_full, ann_full)

    return result


def ytd_return(
    values: pd.Series,
    dates: pd.DatetimeIndex,
) -> float:
    """Year-to-date return: from last December month-end to end_date.

    If no December month-end exists before the final date (i.e., the entire
    series is within the first calendar year), returns the full-period return.
    """
    if len(values) < 2:
        return 0.0

    end_year = dates[-1].year
    # Find last date in December of prior year
    dec_indices = [
        i for i, d in enumerate(dates) if d.month == 12 and d.year < end_year
    ]
    if dec_indices:
        dec_idx = dec_indices[-1]
        v_start = float(values.iloc[dec_idx])
    else:
        # No prior December — use start of series
        v_start = float(values.iloc[0])

    v_end = float(values.iloc[-1])
    if v_start <= 0:
        return 0.0
    return float(v_end / v_start - 1.0)
