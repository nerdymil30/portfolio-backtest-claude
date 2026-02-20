"""Regression metrics: beta, alpha, R-squared, correlation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pv_backtest.core.models import FrequencyConfig


def beta_alpha_r2(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    rf_returns: pd.Series,
    freq: FrequencyConfig,
) -> tuple[float, float, float]:
    """OLS regression on excess returns: (r_p - rf) = alpha + beta * (r_b - rf).

    Args:
        portfolio_returns: Portfolio periodic returns.
        benchmark_returns: Benchmark periodic returns.
        rf_returns: Risk-free periodic returns (same length or zero-filled).
        freq: Frequency configuration for alpha annualization.

    Returns:
        Tuple of (beta, alpha_annualized, R_squared).
        alpha_annualized = alpha_period * freq.periods_per_year
    """
    n = min(len(portfolio_returns), len(benchmark_returns))
    if n < 2:
        return 0.0, 0.0, 0.0

    rp = np.asarray(portfolio_returns.values[:n], dtype=np.float64)
    rb = np.asarray(benchmark_returns.values[:n], dtype=np.float64)
    rf = _align_rf(rf_returns, n)

    excess_p = rp - rf
    excess_b = rb - rf

    # Drop NaN/Inf values that can cause SVD failure
    valid = np.isfinite(excess_p) & np.isfinite(excess_b)
    excess_p = excess_p[valid]
    excess_b = excess_b[valid]
    if len(excess_p) < 2:
        return 0.0, 0.0, 0.0

    # OLS via numpy.linalg.lstsq: excess_p = alpha + beta * excess_b
    # Design matrix: [excess_b, 1]
    a_mat = np.column_stack([excess_b, np.ones(len(excess_p), dtype=np.float64)])
    result, residuals, _, _ = np.linalg.lstsq(a_mat, excess_p, rcond=None)
    beta = float(result[0])
    alpha_period = float(result[1])

    # R-squared: 1 - SS_res / SS_tot
    predicted = a_mat @ result
    ss_res = float(np.sum((excess_p - predicted) ** 2))
    ss_tot = float(np.sum((excess_p - np.mean(excess_p)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot != 0.0 else 0.0

    alpha_annualized = alpha_period * freq.periods_per_year

    return beta, alpha_annualized, r_squared


def correlation(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Pearson correlation of period returns.

    Args:
        portfolio_returns: Portfolio periodic returns.
        benchmark_returns: Benchmark periodic returns.

    Returns:
        Pearson correlation coefficient in [-1, 1].
    """
    n = min(len(portfolio_returns), len(benchmark_returns))
    if n < 2:
        return 0.0

    rp = np.asarray(portfolio_returns.values[:n], dtype=np.float64)
    rb = np.asarray(benchmark_returns.values[:n], dtype=np.float64)

    valid = np.isfinite(rp) & np.isfinite(rb)
    rp, rb = rp[valid], rb[valid]
    if len(rp) < 2:
        return 0.0

    corr = float(np.corrcoef(rp, rb)[0, 1])
    if np.isnan(corr):
        return 0.0
    return corr


def _align_rf(rf_returns: pd.Series, length: int) -> np.ndarray:
    """Align risk-free returns to target length, zero-filling if needed."""
    if len(rf_returns) == 0:
        return np.zeros(length, dtype=np.float64)
    rf = np.asarray(rf_returns.values, dtype=np.float64)
    if len(rf) >= length:
        return rf[:length]
    padded = np.full(length, rf[-1], dtype=np.float64)
    padded[: len(rf)] = rf
    return padded
