"""Drawdowns module: stress period analysis."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd


@dataclass
class StressPeriod:
    """A named market stress period with date boundaries."""

    name: str
    start_date: date
    end_date: date


@dataclass
class StressPeriodResult:
    """Result of portfolio performance during a stress period."""

    name: str
    start_date: date
    end_date: date
    return_pct: float


# Built-in library of Indian market stress periods (2006–2026 window)
INDIAN_STRESS_PERIODS: list[StressPeriod] = [
    StressPeriod(
        name="May 2006 Crash",
        start_date=date(2006, 5, 1),
        end_date=date(2006, 7, 31),
    ),
    StressPeriod(
        name="Global Financial Crisis 2008",
        start_date=date(2008, 1, 1),
        end_date=date(2009, 3, 31),
    ),
    StressPeriod(
        name="European Debt Crisis 2011",
        start_date=date(2011, 7, 1),
        end_date=date(2011, 12, 31),
    ),
    StressPeriod(
        name="Taper Tantrum 2013",
        start_date=date(2013, 5, 1),
        end_date=date(2013, 9, 30),
    ),
    StressPeriod(
        name="China Devaluation 2015-16",
        start_date=date(2015, 8, 1),
        end_date=date(2016, 2, 29),
    ),
    StressPeriod(
        name="Demonetization 2016",
        start_date=date(2016, 11, 1),
        end_date=date(2017, 3, 31),
    ),
    StressPeriod(
        name="IL&FS / NBFC Crisis 2018",
        start_date=date(2018, 8, 1),
        end_date=date(2019, 2, 28),
    ),
    StressPeriod(
        name="COVID-19 Crash 2020",
        start_date=date(2020, 1, 1),
        end_date=date(2020, 3, 31),
    ),
    StressPeriod(
        name="Russia-Ukraine War 2022",
        start_date=date(2022, 2, 1),
        end_date=date(2022, 6, 30),
    ),
    StressPeriod(
        name="FII Sell-off Oct 2024",
        start_date=date(2024, 9, 1),
        end_date=date(2025, 1, 31),
    ),
]


def stress_period_drawdowns(
    values: pd.Series,
    dates: pd.DatetimeIndex,
    backtest_start: date,
    backtest_end: date,
    stress_periods: list[StressPeriod] | None = None,
) -> list[StressPeriodResult]:
    """Compute portfolio returns during stress periods.

    Only returns periods that intersect the backtest date range.
    Uses the built-in INDIAN_STRESS_PERIODS library if none provided.

    Args:
        values: Portfolio value series (indexed numerically, aligned with dates).
        dates: DatetimeIndex of month-end dates.
        backtest_start: Backtest start date.
        backtest_end: Backtest end date.
        stress_periods: Optional custom list of stress periods.

    Returns:
        List of StressPeriodResult for periods intersecting the backtest window.
    """
    if stress_periods is None:
        stress_periods = INDIAN_STRESS_PERIODS

    results: list[StressPeriodResult] = []
    vals_arr = np.asarray(values.values, dtype=np.float64)

    for sp in stress_periods:
        # Check if stress period intersects backtest window
        if sp.end_date < backtest_start or sp.start_date > backtest_end:
            continue

        # Clamp stress period to backtest window
        effective_start = max(sp.start_date, backtest_start)
        effective_end = min(sp.end_date, backtest_end)

        # Find the nearest month-end dates in our time axis
        start_ts = pd.Timestamp(effective_start)
        end_ts = pd.Timestamp(effective_end)

        # Find last date on or before effective_start (or first date if none)
        start_mask = dates <= start_ts
        if start_mask.any():
            start_idx = int(np.asarray(start_mask).nonzero()[0][-1])
        else:
            start_idx = 0

        # Find last date on or before effective_end
        end_mask = dates <= end_ts
        if end_mask.any():
            end_idx = int(np.asarray(end_mask).nonzero()[0][-1])
        else:
            continue  # No data in range

        # Need at least 2 data points to compute a return
        if end_idx <= start_idx:
            continue

        return_pct = float(
            vals_arr[end_idx] / vals_arr[start_idx] - 1.0
        )

        results.append(
            StressPeriodResult(
                name=sp.name,
                start_date=sp.start_date,
                end_date=sp.end_date,
                return_pct=return_pct,
            )
        )

    return results
