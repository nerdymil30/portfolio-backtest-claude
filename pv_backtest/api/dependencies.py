"""Dependency injection factories for the FastAPI application."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import pandas as pd

from pv_backtest.core.models import FrequencyConfig, SimulationResult
from pv_backtest.ingestion.loaders import (
    ParquetMetadataLoader,
    ParquetNAVLoader,
    RiskFreeLoader,
)
from pv_backtest.ingestion.resampler import MonthEndResampler
from pv_backtest.ingestion.validators import InputValidator


class AppSettings:
    """Application settings resolved from environment variables."""

    def __init__(self) -> None:
        self.nav_history_path: str = os.environ.get(
            "PV_NAV_HISTORY", "nav_history.parquet"
        )
        self.metadata_path: str = os.environ.get(
            "PV_METADATA", "metadata.parquet"
        )
        self.risk_free_path: str | None = os.environ.get("PV_RISK_FREE")
        self.cpi_path: str | None = os.environ.get("PV_CPI")


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings."""
    return AppSettings()


@lru_cache(maxsize=1)
def get_nav_data() -> pd.DataFrame:
    """Load and cache NAV history data."""
    settings = get_settings()
    loader = ParquetNAVLoader()
    return loader.load(settings.nav_history_path)


@lru_cache(maxsize=1)
def get_metadata() -> pd.DataFrame:
    """Load and cache metadata."""
    settings = get_settings()
    loader = ParquetMetadataLoader()
    return loader.load(settings.metadata_path)


@lru_cache(maxsize=1)
def get_monthly_prices() -> pd.DataFrame:
    """Load NAV data and resample to month-end, cached."""
    nav_data = get_nav_data()
    freq = FrequencyConfig.monthly()
    resampler = MonthEndResampler()
    return resampler.resample(nav_data, freq)


@lru_cache(maxsize=1)
def get_risk_free_data() -> pd.DataFrame:
    """Load and cache risk-free rate data."""
    settings = get_settings()
    loader = RiskFreeLoader()
    return loader.load(settings.risk_free_path)


def get_validator() -> InputValidator:
    """Return an InputValidator instance."""
    return InputValidator()


def get_freq() -> FrequencyConfig:
    """Return the standard monthly FrequencyConfig."""
    return FrequencyConfig.monthly()


# In-memory results store for completed runs
_results_store: dict[str, dict[str, Any]] = {}


def get_results_store() -> dict[str, dict[str, Any]]:
    """Return the in-memory results store."""
    return _results_store
