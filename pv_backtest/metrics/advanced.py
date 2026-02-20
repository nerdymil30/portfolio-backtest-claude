"""Advanced metrics: VaR, CVaR, capture ratios, tracking error, IR, etc."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pv_backtest.core.models import FrequencyConfig
from pv_backtest.metrics.returns import geometric_mean
from pv_backtest.metrics.risk import volatility


def historical_var(
    returns: pd.Series,
    confidence: float = 0.05,
) -> float:
    """Historical Value at Risk at the given confidence level.

    Returns the percentile return (a negative number for losses).
    """
    if len(returns) == 0:
        return 0.0
    arr = np.asarray(returns.values, dtype=np.float64)
    return float(np.percentile(arr, confidence * 100))


def analytical_var(
    returns: pd.Series,
    confidence: float = 0.05,
) -> float:
    """Parametric (analytical) VaR assuming normal distribution.

    VaR = mean + z * std where z is the z-score for the confidence level.
    """
    if len(returns) < 2:
        return 0.0
    arr = np.asarray(returns.values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    from scipy.stats import norm  # type: ignore[import-untyped]

    z = float(norm.ppf(confidence))
    return mean + z * std


def cvar(
    returns: pd.Series,
    confidence: float = 0.05,
) -> float:
    """Conditional Value at Risk (Expected Shortfall) at confidence level.

    Average of returns at or below the VaR threshold.
    """
    if len(returns) == 0:
        return 0.0
    arr = np.asarray(returns.values, dtype=np.float64)
    var = historical_var(returns, confidence)
    tail = arr[arr <= var]
    if len(tail) == 0:
        return var
    return float(np.mean(tail))


def upside_capture(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    freq: FrequencyConfig,
) -> float:
    """Upside capture ratio: geo mean ratio over up-market months * 100.

    Up-market months are those where benchmark return > 0.
    """
    p = np.asarray(portfolio_returns.values, dtype=np.float64)
    b = np.asarray(benchmark_returns.values, dtype=np.float64)
    mask = b > 0
    if mask.sum() == 0:
        return 0.0
    p_up = pd.Series(p[mask])
    b_up = pd.Series(b[mask])
    geo_p, _ = geometric_mean(p_up, freq)
    geo_b, _ = geometric_mean(b_up, freq)
    if geo_b == -1.0:
        return 0.0
    return (1.0 + geo_p) / (1.0 + geo_b) * 100.0


def downside_capture(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    freq: FrequencyConfig,
) -> float:
    """Downside capture ratio: geo mean ratio over down-market months * 100.

    Down-market months are those where benchmark return < 0.
    """
    p = np.asarray(portfolio_returns.values, dtype=np.float64)
    b = np.asarray(benchmark_returns.values, dtype=np.float64)
    mask = b < 0
    if mask.sum() == 0:
        return 0.0
    p_down = pd.Series(p[mask])
    b_down = pd.Series(b[mask])
    geo_p, _ = geometric_mean(p_down, freq)
    geo_b, _ = geometric_mean(b_down, freq)
    if geo_b == -1.0:
        return 0.0
    return (1.0 + geo_p) / (1.0 + geo_b) * 100.0


def tracking_error(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    freq: FrequencyConfig,
) -> float:
    """Tracking error: std(active returns) * sqrt(periods_per_year).

    Active return = portfolio return - benchmark return.
    """
    if len(portfolio_returns) < 2:
        return 0.0
    p = np.asarray(portfolio_returns.values, dtype=np.float64)
    b = np.asarray(benchmark_returns.values, dtype=np.float64)
    active = p - b
    te_periodic = float(np.std(active, ddof=1))
    return te_periodic * float(np.sqrt(freq.periods_per_year))


def information_ratio(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    freq: FrequencyConfig,
) -> float:
    """Information ratio: mean(active) / std(active) * sqrt(ppy).

    Returns 0.0 if tracking error is zero.
    """
    if len(portfolio_returns) < 2:
        return 0.0
    p = np.asarray(portfolio_returns.values, dtype=np.float64)
    b = np.asarray(benchmark_returns.values, dtype=np.float64)
    active = p - b
    std_active = float(np.std(active, ddof=1))
    if std_active == 0.0:
        return 0.0
    mean_active = float(np.mean(active))
    return float(mean_active / std_active * np.sqrt(freq.periods_per_year))


def skewness(returns: pd.Series) -> float:
    """Sample skewness of periodic returns."""
    n = len(returns)
    if n < 3:
        return 0.0
    arr = np.asarray(returns.values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std == 0.0:
        return 0.0
    m3 = float(np.mean((arr - mean) ** 3))
    return m3 / (std**3)


def excess_kurtosis(returns: pd.Series) -> float:
    """Excess kurtosis of periodic returns (Fisher definition, normal=0)."""
    n = len(returns)
    if n < 4:
        return 0.0
    arr = np.asarray(returns.values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std == 0.0:
        return 0.0
    m4 = float(np.mean((arr - mean) ** 4))
    return m4 / (std**4) - 3.0


def gain_loss_ratio(returns: pd.Series) -> float:
    """Gain/loss ratio: average gain / average loss (absolute value).

    Returns 0.0 if no gains or no losses.
    """
    arr = np.asarray(returns.values, dtype=np.float64)
    gains = arr[arr > 0]
    losses = arr[arr < 0]
    if len(gains) == 0 or len(losses) == 0:
        return 0.0
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(np.abs(losses)))
    if avg_loss == 0.0:
        return 0.0
    return avg_gain / avg_loss


def positive_periods(returns: pd.Series) -> tuple[int, int, float]:
    """Count of positive return periods.

    Returns (positive_count, total_count, fraction).
    """
    n = len(returns)
    if n == 0:
        return (0, 0, 0.0)
    arr = np.asarray(returns.values, dtype=np.float64)
    pos = int(np.sum(arr > 0))
    return (pos, n, pos / n)


def safe_withdrawal_rate(
    values: pd.Series,
    freq: FrequencyConfig,
    tolerance: float = 0.0001,
) -> float:
    """Safe withdrawal rate via binary search.

    Finds the maximum constant annual withdrawal rate (as a fraction
    of initial balance) such that the inflation-adjusted portfolio
    survives the full period.

    Tolerance: 0.01% (0.0001).
    """
    n = len(values)
    if n < 2:
        return 0.0

    vals = np.asarray(values.values, dtype=np.float64)
    initial = vals[0]
    if initial <= 0:
        return 0.0

    # Growth factors between periods (guard against zero denominators)
    prev = vals[:-1]
    prev = np.where(prev == 0, np.nan, prev)
    growth = vals[1:] / prev
    if not np.all(np.isfinite(growth)):
        return 0.0

    def _survives(annual_rate: float) -> bool:
        periodic_withdrawal = annual_rate * initial / freq.periods_per_year
        balance = initial
        for t in range(len(growth)):
            balance = balance * growth[t] - periodic_withdrawal
            if balance <= 0:
                return False
        return True

    low = 0.0
    high = 1.0  # 100% annual withdrawal rate

    # Quick check: if even 0% doesn't survive, return 0
    if not _survives(0.0):
        return 0.0

    for _ in range(100):  # Max iterations for convergence
        mid = (low + high) / 2.0
        if _survives(mid):
            low = mid
        else:
            high = mid
        if high - low < tolerance:
            break

    return low


def perpetual_withdrawal_rate(
    returns: pd.Series,
    freq: FrequencyConfig,
) -> float:
    """Perpetual withdrawal rate: real_geo_mean - (real_variance / 2).

    Clamped to [0, 1]. Assumes returns are already real (inflation-adjusted)
    or nominal if no inflation adjustment.
    """
    if len(returns) < 2:
        return 0.0
    _, geo_annual = geometric_mean(returns, freq)
    _, vol_annual = volatility(returns, freq)
    variance = vol_annual**2
    pwr = geo_annual - variance / 2.0
    return float(max(0.0, min(1.0, pwr)))
