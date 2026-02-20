"""Month-end resampler for daily NAV data."""

from __future__ import annotations

import pandas as pd

from pv_backtest.core.models import FrequencyConfig


class MonthEndResampler:
    """Resamples daily NAV data to month-end frequency.

    Implements the Resampler protocol defined in core/interfaces.py.

    Month-end is determined by the last available trading day in each
    calendar month (not necessarily the calendar month-end date).
    """

    def resample(
        self, daily_nav: pd.DataFrame, freq: FrequencyConfig
    ) -> pd.DataFrame:
        """Resample daily NAV data to month-end frequency.

        Args:
            daily_nav: DataFrame with columns: date (datetime64 tz-naive),
                scheme_code (int64), nav (float64). Must be sorted by
                scheme_code, date.
            freq: Frequency configuration. Only 'ME' is currently supported.

        Returns:
            New DataFrame with same columns, containing one row per scheme
            per month (last available trading day). Sorted by scheme_code,
            date. All timestamps are timezone-naive.

        Raises:
            NotImplementedError: If freq.frequency is not 'ME'.
        """
        if freq.frequency != "ME":
            raise NotImplementedError("Reserved for future implementation")

        # Work on a copy — never mutate input
        df = daily_nav[["date", "scheme_code", "nav"]].copy()

        # Ensure date is timezone-naive
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

        # Set date as index for resampling
        df = df.set_index("date")

        # Vectorized: group by scheme_code, resample to month-end, take last
        # available observation. This picks the last trading day per month.
        resampled = (
            df.groupby("scheme_code")
            .resample("ME")
            .last()
        )

        # After groupby+resample, index is (scheme_code, date).
        # The date level is the calendar month-end (e.g., 2020-01-31),
        # but we want the actual last trading day's date.
        # We need a different approach: use the original dates.

        # Reset to get a flat DataFrame and recompute
        df_flat = daily_nav[["date", "scheme_code", "nav"]].copy()
        df_flat["date"] = pd.to_datetime(df_flat["date"]).dt.tz_localize(None)

        # Create a year-month period column for grouping
        df_flat["_ym"] = df_flat["date"].dt.to_period("M")

        # For each scheme_code + year-month, take the last available date
        # (sort by date, take last row per group)
        df_flat = df_flat.sort_values(["scheme_code", "date"])
        result = (
            df_flat.groupby(["scheme_code", "_ym"], sort=False)
            .last()
            .reset_index()
        )

        # Drop the helper column
        result = result.drop(columns=["_ym"])

        # Sort by scheme_code, date
        result = result.sort_values(
            ["scheme_code", "date"], ignore_index=True
        )

        # Enforce dtypes
        result["scheme_code"] = result["scheme_code"].astype("int64")
        result["nav"] = result["nav"].astype("float64")

        return result
