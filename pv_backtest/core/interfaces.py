"""Abstract interfaces (protocols) for dependency injection.

All concrete implementations are injected at the API/CLI boundary.
No framework imports (FastAPI, Click) allowed in this module.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

from pv_backtest.core.models import (
    BacktestConfig,
    FrequencyConfig,
    ValidationResult,
)


@runtime_checkable
class NAVLoader(Protocol):
    """Loads daily NAV history data."""

    def load(self, path: str) -> pd.DataFrame:
        """Load NAV data from the given path.

        Returns DataFrame with columns: date, scheme_code, nav.
        """
        ...


@runtime_checkable
class MetadataLoader(Protocol):
    """Loads scheme metadata."""

    def load(self, path: str) -> pd.DataFrame:
        """Load metadata from the given path.

        Returns DataFrame indexed by scheme_code with columns:
        fund_house, scheme_type, scheme_category, scheme_name, and
        optional columns (isin_growth, etc.).
        """
        ...


@runtime_checkable
class Resampler(Protocol):
    """Resamples daily data to target frequency."""

    def resample(
        self, daily_nav: pd.DataFrame, freq: FrequencyConfig
    ) -> pd.DataFrame:
        """Resample daily NAV data to the target frequency.

        Returns new DataFrame — does not mutate input.
        """
        ...


@runtime_checkable
class RebalanceStrategy(Protocol):
    """Determines when and how portfolios are rebalanced."""

    def should_rebalance(self, date: pd.Timestamp) -> bool:
        """Return True if a rebalance should occur on the given date."""
        ...

    def get_schedule(
        self, time_axis: pd.DatetimeIndex
    ) -> list[pd.Timestamp]:
        """Return the list of rebalance dates on the time axis."""
        ...


@runtime_checkable
class DataValidator(Protocol):
    """Validates input data and configuration."""

    def validate(
        self,
        config: BacktestConfig,
        nav_data: pd.DataFrame,
        metadata: pd.DataFrame,
    ) -> ValidationResult:
        """Validate inputs and return a ValidationResult."""
        ...
