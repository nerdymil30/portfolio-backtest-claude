"""Rolling metrics: rolling return, rolling active return, rolling tracking error."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pv_backtest.core.models import FrequencyConfig


def rolling_return(
    values: pd.Series,
    dates: pd.DatetimeIndex,
    window: int,
    freq: FrequencyConfig,
) -> pd.Series:
    """Rolling annualized return over a fixed window of periods.

    First valid value is at index window (i.e., window periods after start).
    Returns a Series indexed by dates with NaN for the first window entries.
    """
    n = len(values)
    if n < window + 1 or window < 1:
        return pd.Series(dtype=np.float64, index=dates[:n])

    vals = np.asarray(values.values, dtype=np.float64)
    result = np.full(n, np.nan, dtype=np.float64)

    years = window / freq.periods_per_year

    # Vectorized: compute ratio of values[i] / values[i - window] for i >= window
    end_vals = vals[window:]
    start_vals = vals[:n - window]
    # Avoid division by zero / negative
    valid = start_vals > 0
    ratios = np.where(valid, end_vals / start_vals, np.nan)
    # Annualize: (ratio)^(1/years) - 1
    annualized = np.where(
        np.isnan(ratios) | (ratios <= 0),
        np.nan,
        np.power(ratios, 1.0 / years) - 1.0,
    )
    result[window:] = annualized

    return pd.Series(result, index=dates[:n])


def rolling_return_by_years(
    values: pd.Series,
    dates: pd.DatetimeIndex,
    years: float,
    freq: FrequencyConfig,
) -> pd.Series:
    """Convenience wrapper: rolling return with window = int(years * freq.periods_per_year)."""
    window = int(years * freq.periods_per_year)
    return rolling_return(values, dates, window, freq)


def rolling_active_return(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    dates: pd.DatetimeIndex,
    window: int,
    freq: FrequencyConfig,
) -> pd.Series:
    """Rolling annualized active return (portfolio - benchmark) over window periods.

    Computes rolling annualized return for both portfolio and benchmark value
    series derived from returns, then returns the difference.
    First valid value at index window.
    """
    n = min(len(portfolio_returns), len(benchmark_returns))
    if n < window or window < 1:
        return pd.Series(dtype=np.float64, index=dates[:n])

    p_arr = np.asarray(portfolio_returns.values[:n], dtype=np.float64)
    b_arr = np.asarray(benchmark_returns.values[:n], dtype=np.float64)

    # Build cumulative value series from returns (starting at 1.0)
    p_vals = np.concatenate([[1.0], np.cumprod(1.0 + p_arr)])
    b_vals = np.concatenate([[1.0], np.cumprod(1.0 + b_arr)])

    p_values = pd.Series(p_vals)
    b_values = pd.Series(b_vals)
    # Build a date index for the value series (length n+1).
    # Prepend a synthetic date before dates[0] for the t=0 value.
    if len(dates) >= 1:
        first_date = dates[0] - pd.DateOffset(months=1)
        val_dates = pd.DatetimeIndex(
            pd.DatetimeIndex([first_date]).append(dates[:n])
        )
    else:
        val_dates = dates[:n]

    p_rolling = rolling_return(p_values, val_dates, window, freq)
    b_rolling = rolling_return(b_values, val_dates, window, freq)

    active = p_rolling - b_rolling

    # Align back to return dates (drop the first element which is the t=0 placeholder)
    if len(active) > n:
        active = active.iloc[1:]
    active.index = dates[:len(active)]

    return active


def rolling_tracking_error(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    dates: pd.DatetimeIndex,
    window: int,
    freq: FrequencyConfig,
) -> pd.Series:
    """Rolling tracking error over window periods.

    TE = std(active_returns) * sqrt(periods_per_year), computed over rolling window.
    First valid value at index window - 1 (window observations needed).
    Uses vectorized rolling with raw=True for numpy performance.
    """
    n = min(len(portfolio_returns), len(benchmark_returns))
    if n < window or window < 1:
        return pd.Series(dtype=np.float64, index=dates[:n])

    p_arr = np.asarray(portfolio_returns.values[:n], dtype=np.float64)
    b_arr = np.asarray(benchmark_returns.values[:n], dtype=np.float64)
    active = pd.Series(p_arr - b_arr)

    annualize_factor = float(np.sqrt(freq.periods_per_year))

    rolling_std: pd.Series = active.rolling(window=window, min_periods=window).std(
        ddof=1
    )
    result = rolling_std * annualize_factor

    result.index = dates[:n]
    return result
