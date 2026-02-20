"""Risk-adjusted metrics: Sharpe, Sortino, Treynor, Calmar, M2."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pv_backtest.core.models import FrequencyConfig
from pv_backtest.metrics.returns import cagr, geometric_mean
from pv_backtest.metrics.risk import (
    downside_deviation,
    max_drawdown,
    volatility,
)


def sharpe_ratio(
    returns: pd.Series,
    rf_returns: pd.Series,
    freq: FrequencyConfig,
) -> float:
    """Sharpe ratio: (mean(r - rf) / std(r - rf)) * sqrt(ppy).

    Args:
        returns: Portfolio periodic returns.
        rf_returns: Risk-free periodic returns (same length or zero-filled).
        freq: Frequency configuration for annualization.

    Returns:
        Annualized Sharpe ratio. Returns 0.0 if volatility is zero.
    """
    if len(returns) < 2:
        return 0.0
    r = np.asarray(returns.values, dtype=np.float64)
    rf = _align_rf(rf_returns, len(returns))
    excess = r - rf
    std = float(np.std(excess, ddof=1))
    if std == 0.0:
        return 0.0
    mean_excess = float(np.mean(excess))
    return float(mean_excess / std * np.sqrt(freq.periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    freq: FrequencyConfig,
    target: float = 0.0,
) -> float:
    """Sortino ratio: (mean(r - target) / downside_dev) * sqrt(ppy).

    Args:
        returns: Portfolio periodic returns.
        freq: Frequency configuration for annualization.
        target: Target return (default 0).

    Returns:
        Annualized Sortino ratio. Returns 0.0 if downside deviation is zero.
    """
    if len(returns) < 2:
        return 0.0
    r = np.asarray(returns.values, dtype=np.float64)
    mean_excess = float(np.mean(r - target))
    dd_periodic, _ = downside_deviation(returns, freq, target=target)
    if dd_periodic == 0.0:
        return 0.0
    return float(mean_excess / dd_periodic * np.sqrt(freq.periods_per_year))


def treynor_ratio(
    returns: pd.Series,
    values: pd.Series,
    beta: float,
    rf_annual: float,
    freq: FrequencyConfig,
) -> float | None:
    """Treynor ratio: (geo_mean_annual - rf_annual) / beta.

    Args:
        returns: Portfolio periodic returns.
        values: Portfolio value series (for geo_mean computation).
        beta: Portfolio beta vs benchmark.
        rf_annual: Annualized risk-free rate.
        freq: Frequency configuration.

    Returns:
        Treynor ratio, or None if beta is zero.
    """
    if beta == 0.0:
        return None
    _, geo_annual = geometric_mean(returns, freq)
    return (geo_annual - rf_annual) / beta


def calmar_ratio(
    values: pd.Series,
    freq: FrequencyConfig,
) -> float | None:
    """Calmar ratio: CAGR / |max_drawdown|.

    Args:
        values: Portfolio value series.
        freq: Frequency configuration.

    Returns:
        Calmar ratio, or None if max drawdown is zero.
    """
    max_dd = max_drawdown(values)
    if max_dd == 0.0:
        return None
    portfolio_cagr = cagr(values, freq)
    return portfolio_cagr / abs(max_dd)


def m2_modigliani(
    returns: pd.Series,
    rf_returns: pd.Series,
    benchmark_returns: pd.Series,
    freq: FrequencyConfig,
) -> float:
    """M2 (Modigliani-Modigliani): rf_annual + sharpe * benchmark_vol_annual.

    Args:
        returns: Portfolio periodic returns.
        rf_returns: Risk-free periodic returns.
        benchmark_returns: Benchmark periodic returns.
        freq: Frequency configuration.

    Returns:
        M2 measure (annualized).
    """
    sharpe = sharpe_ratio(returns, rf_returns, freq)
    _, bench_vol_annual = volatility(benchmark_returns, freq)
    rf = _align_rf(rf_returns, len(rf_returns))
    rf_annual = float(np.mean(rf)) * freq.periods_per_year
    return rf_annual + sharpe * bench_vol_annual


def _align_rf(rf_returns: pd.Series, length: int) -> np.ndarray:
    """Align risk-free returns to target length, zero-filling if needed."""
    if len(rf_returns) == 0:
        return np.zeros(length, dtype=np.float64)
    rf = np.asarray(rf_returns.values, dtype=np.float64)
    if len(rf) >= length:
        return rf[:length]
    # Pad with last value if shorter
    padded = np.full(length, rf[-1], dtype=np.float64)
    padded[: len(rf)] = rf
    return padded
