"""Attribution metrics: return attribution, risk attribution, active return contribution."""

from __future__ import annotations

import numpy as np
import pandas as pd


def return_attribution_dollars(
    eom_values: pd.DataFrame,
) -> pd.DataFrame:
    """Per-scheme dollar contribution per month.

    For each period t and scheme i:
        contribution_i_t = value_i_t - value_i_{t-1}

    The sum across schemes equals the total portfolio value change (gain/loss).

    Args:
        eom_values: DataFrame with DatetimeIndex and scheme_code columns,
                    containing per-scheme values at each month-end.

    Returns:
        DataFrame of same shape with dollar contributions per scheme per period.
        First row is zeros (no prior period).
    """
    contributions = eom_values.diff()
    # First row has no prior period — set to zero
    contributions.iloc[0] = 0.0
    return contributions


def risk_attribution_percent(
    eom_weights: pd.DataFrame,
    eom_values: pd.DataFrame,
) -> pd.Series:
    """Percent contribution to portfolio variance per scheme.

    Uses the marginal contribution to risk (MCTR) approach:
        MCTR_i = (Cov * w)_i / portfolio_variance
        Risk_contrib_i = w_i * MCTR_i = w_i * (Cov * w)_i / portfolio_variance

    Sums to 100%.

    Args:
        eom_weights: DataFrame with DatetimeIndex and scheme_code columns,
                     containing per-scheme weights at each month-end.
        eom_values: DataFrame with DatetimeIndex and scheme_code columns,
                    containing per-scheme values at each month-end.

    Returns:
        Series indexed by scheme_code with percent risk contribution (sums to 1.0).
    """
    # Compute per-scheme returns from values
    values_arr = np.asarray(eom_values.values, dtype=np.float64)
    # Asset returns: r_i_t = value_i_t / value_i_{t-1} - 1
    # Use total portfolio value ratios for individual scheme returns
    # We need per-scheme price returns, approximate from value changes
    with np.errstate(divide="ignore", invalid="ignore"):
        asset_returns = np.where(
            values_arr[:-1] > 0,
            values_arr[1:] / values_arr[:-1] - 1.0,
            0.0,
        )

    n_periods, n_schemes = asset_returns.shape
    if n_periods < 2:
        return pd.Series(
            np.ones(n_schemes) / n_schemes,
            index=eom_values.columns,
        )

    # Average weights over the period (exclude first row for alignment with returns)
    avg_weights = np.asarray(
        eom_weights.iloc[:-1].values, dtype=np.float64
    ).mean(axis=0)

    # Covariance matrix of asset returns
    cov_matrix = np.cov(asset_returns, rowvar=False)
    if cov_matrix.ndim == 0:
        # Single scheme case
        cov_matrix = np.array([[float(cov_matrix)]])

    # Marginal contribution: Cov * w
    marginal = cov_matrix @ avg_weights

    # Portfolio variance = w' * Cov * w
    port_var = float(avg_weights @ marginal)

    if abs(port_var) < 1e-15:
        # Zero variance — equal attribution
        return pd.Series(
            np.ones(n_schemes) / n_schemes,
            index=eom_values.columns,
        )

    # Risk contribution = w_i * marginal_i / port_var
    risk_contrib = avg_weights * marginal / port_var

    return pd.Series(risk_contrib, index=eom_values.columns)


def active_return_contribution(
    eom_weights: pd.DataFrame,
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    eom_values: pd.DataFrame,
) -> pd.DataFrame:
    """Per-scheme contribution to active return with cumulative series.

    For each period t and scheme i:
        a_i_t = w_i_{t-1} * (r_i_t - r_b_t)

    where w_i_{t-1} is the scheme weight at the prior period end,
    r_i_t is the scheme return, and r_b_t is the benchmark return.

    Args:
        eom_weights: DataFrame with scheme weights at each month-end.
        portfolio_returns: Series of portfolio returns (indexed by date).
        benchmark_returns: Series of benchmark returns (indexed by date).
        eom_values: DataFrame of per-scheme values for computing scheme returns.

    Returns:
        DataFrame with cumulative active return contribution per scheme,
        indexed by date with scheme_code columns.
    """
    n_periods = len(eom_values)
    n_schemes = eom_values.shape[1]

    if n_periods < 2:
        return pd.DataFrame(
            np.zeros((n_periods, n_schemes)),
            index=eom_values.index,
            columns=eom_values.columns,
        )

    # Compute per-scheme returns from values
    values_arr = np.asarray(eom_values.values, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        asset_returns = np.where(
            values_arr[:-1] > 0,
            values_arr[1:] / values_arr[:-1] - 1.0,
            0.0,
        )

    # Weights at t-1 (prior period) for active contribution at t
    weights_prev = np.asarray(eom_weights.iloc[:-1].values, dtype=np.float64)

    # Benchmark returns aligned to return periods
    b_arr = np.asarray(benchmark_returns.values, dtype=np.float64)
    # benchmark_returns should have same length as portfolio_returns
    # Returns at t=0 are 0, so active returns for t=1..n_periods-1
    b_returns = b_arr[1:n_periods] if len(b_arr) >= n_periods else b_arr[:n_periods - 1]

    # a_i_t = w_i_{t-1} * (r_i_t - r_b_t)
    active_contrib = weights_prev * (asset_returns - b_returns[:, np.newaxis])

    # Build full array with zeros at t=0
    full_contrib = np.zeros((n_periods, n_schemes), dtype=np.float64)
    full_contrib[1:] = active_contrib

    # Cumulative sum
    cumulative = np.cumsum(full_contrib, axis=0)

    return pd.DataFrame(
        cumulative,
        index=eom_values.index,
        columns=eom_values.columns,
    )
