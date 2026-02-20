"""Risk metrics: volatility, downside deviation, drawdowns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pv_backtest.core.models import FrequencyConfig


@dataclass
class DrawdownEvent:
    """A single drawdown event with full detail."""

    rank: int
    start: pd.Timestamp
    trough: pd.Timestamp
    recovery: pd.Timestamp | None
    depth: float
    length_months: int
    recovery_months: int | None


def volatility(
    returns: pd.Series,
    freq: FrequencyConfig,
) -> tuple[float, float]:
    """Standard deviation of periodic returns.

    Returns (periodic_vol, annualized_vol) where
    annualized = periodic * sqrt(freq.periods_per_year).
    """
    if len(returns) < 2:
        return (0.0, 0.0)
    arr = np.asarray(returns.values, dtype=np.float64)
    periodic = float(np.std(arr, ddof=1))
    annualized = periodic * np.sqrt(freq.periods_per_year)
    return (periodic, float(annualized))


def downside_deviation(
    returns: pd.Series,
    freq: FrequencyConfig,
    target: float = 0.0,
) -> tuple[float, float]:
    """Downside deviation using full denominator n per PV convention.

    Only returns below target contribute to the sum, but the denominator
    is the total number of observations (not just the count of negatives).

    Returns (periodic_dd, annualized_dd).
    """
    n = len(returns)
    if n < 2:
        return (0.0, 0.0)
    arr = np.asarray(returns.values, dtype=np.float64)
    downside = np.minimum(arr - target, 0.0)
    periodic = float(np.sqrt(np.sum(downside**2) / n))
    annualized = periodic * np.sqrt(freq.periods_per_year)
    return (periodic, float(annualized))


def drawdown_series(values: pd.Series) -> pd.Series:
    """Drawdown series: values / cumulative_max - 1.

    Fully vectorized. All values <= 0.
    """
    cummax = values.cummax()
    dd: pd.Series = values / cummax - 1.0
    return dd


def max_drawdown(values: pd.Series) -> float:
    """Maximum drawdown: min of drawdown series.

    Returns a negative number (or 0 if no drawdown).
    """
    dd = drawdown_series(values)
    return float(dd.min())


def max_drawdown_period(
    values: pd.Series,
    dates: pd.DatetimeIndex,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp | None]:
    """Identify the max drawdown period: (start, trough, recovery).

    start = date of the peak before the max drawdown trough.
    trough = date of the max drawdown.
    recovery = first date where value >= peak after trough, or None if unrecovered.
    """
    dd = drawdown_series(values)
    trough_idx = int(np.asarray(dd.values, dtype=np.float64).argmin())
    trough_date = dates[trough_idx]

    # Find peak before trough: the last cummax value before/at trough
    cummax = values.cummax()
    peak_value = float(cummax.iloc[trough_idx])
    # Start is the first date where value equals the peak value (before trough)
    vals_arr = np.asarray(values.values, dtype=np.float64)
    # Find first index where value equals peak_value up to trough
    start_idx = 0
    for i in range(trough_idx + 1):
        if vals_arr[i] == peak_value:
            start_idx = i
            break
    start_date = dates[start_idx]

    # Find recovery: first date after trough where value >= peak_value
    recovery_date: pd.Timestamp | None = None
    for i in range(trough_idx + 1, len(values)):
        if vals_arr[i] >= peak_value:
            recovery_date = dates[i]
            break

    return (start_date, trough_date, recovery_date)


def drawdown_events_top_n(
    values: pd.Series,
    dates: pd.DatetimeIndex,
    n: int = 10,
) -> list[DrawdownEvent]:
    """Identify the worst N drawdown events.

    Each event has: rank, start, trough, recovery, depth, length_months,
    recovery_months. Events are non-overlapping.
    """
    if len(values) < 2:
        return []

    vals = np.asarray(values.values, dtype=np.float64)
    cummax_vals = np.maximum.accumulate(vals)
    dd_vals = vals / cummax_vals - 1.0

    # Identify drawdown periods: contiguous regions where dd < 0
    # A drawdown starts when dd goes below 0, ends when dd returns to 0
    events: list[DrawdownEvent] = []
    in_drawdown = False
    start_idx = 0
    trough_idx = 0
    trough_depth = 0.0

    for i in range(len(dd_vals)):
        if dd_vals[i] < 0:
            if not in_drawdown:
                # Drawdown starts: peak is the previous index
                in_drawdown = True
                start_idx = max(0, i - 1)
                trough_idx = i
                trough_depth = dd_vals[i]
            else:
                if dd_vals[i] < trough_depth:
                    trough_idx = i
                    trough_depth = dd_vals[i]
        else:
            if in_drawdown:
                # Drawdown recovered at index i
                recovery_idx = i
                _add_event(
                    events, dates, start_idx, trough_idx,
                    recovery_idx, trough_depth, recovered=True,
                )
                in_drawdown = False

    # Handle unrecovered drawdown at end of series
    if in_drawdown:
        _add_event(
            events, dates, start_idx, trough_idx,
            None, trough_depth, recovered=False,
        )

    # Sort by depth (most negative first) and take top N
    events.sort(key=lambda e: e.depth)
    result: list[DrawdownEvent] = []
    for rank, event in enumerate(events[:n], start=1):
        result.append(
            DrawdownEvent(
                rank=rank,
                start=event.start,
                trough=event.trough,
                recovery=event.recovery,
                depth=event.depth,
                length_months=event.length_months,
                recovery_months=event.recovery_months,
            )
        )
    return result


def _add_event(
    events: list[DrawdownEvent],
    dates: pd.DatetimeIndex,
    start_idx: int,
    trough_idx: int,
    recovery_idx: int | None,
    depth: float,
    *,
    recovered: bool,
) -> None:
    """Helper to create and append a DrawdownEvent."""
    start_date = dates[start_idx]
    trough_date = dates[trough_idx]

    if recovered and recovery_idx is not None:
        rec_date = dates[recovery_idx]
        recovery_date: pd.Timestamp | None = rec_date
        # Length = peak to recovery in months
        length_months = _months_between(start_date, rec_date)
        recovery_months: int | None = _months_between(
            trough_date, rec_date
        )
    else:
        recovery_date = None
        # Length = peak to end of series
        length_months = _months_between(start_date, dates[-1])
        recovery_months = None

    events.append(
        DrawdownEvent(
            rank=0,  # Will be assigned after sorting
            start=start_date,
            trough=trough_date,
            recovery=recovery_date,
            depth=depth,
            length_months=length_months,
            recovery_months=recovery_months,
        )
    )


def _months_between(d1: pd.Timestamp, d2: pd.Timestamp) -> int:
    """Count months between two timestamps."""
    return (d2.year - d1.year) * 12 + (d2.month - d1.month)
