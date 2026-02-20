"""Data loaders for NAV history, metadata, CPI, and risk-free rate data."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd


class ParquetNAVLoader:
    """Loads daily NAV history from a Parquet file.

    Implements the NAVLoader protocol defined in core/interfaces.py.
    """

    _REQUIRED_COLUMNS = {"date", "scheme_code", "nav"}

    def load(self, path: str) -> pd.DataFrame:
        """Load NAV data from a Parquet file.

        Args:
            path: Path to the nav_history.parquet file.

        Returns:
            DataFrame with columns: date (datetime64, tz-naive),
            scheme_code (int64), nav (float64), sorted by
            scheme_code then date.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required columns are missing.
        """
        try:
            df = pd.read_parquet(path)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise FileNotFoundError(
                f"NAV history file not found: {path}"
            ) from exc

        missing = self._REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"NAV history missing required columns: {sorted(missing)}"
            )

        # Ensure date is timezone-naive datetime
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

        # Enforce dtypes
        df["scheme_code"] = df["scheme_code"].astype("int64")
        df["nav"] = df["nav"].astype("float64")

        # Sort by scheme_code, date
        df = df.sort_values(
            ["scheme_code", "date"], ignore_index=True
        )

        return df


class ParquetMetadataLoader:
    """Loads scheme metadata from a Parquet file.

    Implements the MetadataLoader protocol defined in core/interfaces.py.
    """

    _REQUIRED_COLUMNS = {
        "scheme_code",
        "fund_house",
        "scheme_type",
        "scheme_category",
        "scheme_name",
    }

    _OPTIONAL_COLUMNS = [
        "isin_growth",
        "isin_div_reinvestment",
        "sec_yield",
        "ttm_yield",
        "expense_ratio_net",
        "expense_ratio_gross",
        "pe_ratio",
        "duration_years",
    ]

    def load(self, path: str) -> pd.DataFrame:
        """Load metadata from a Parquet file.

        Args:
            path: Path to the metadata.parquet file.

        Returns:
            DataFrame indexed by scheme_code with required columns
            (fund_house, scheme_type, scheme_category, scheme_name)
            plus any available optional columns.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required columns are missing.
        """
        try:
            df = pd.read_parquet(path)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise FileNotFoundError(
                f"Metadata file not found: {path}"
            ) from exc

        missing = self._REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"Metadata missing required columns: {sorted(missing)}"
            )

        # Add missing optional columns as NaN/None
        for col in self._OPTIONAL_COLUMNS:
            if col not in df.columns:
                df[col] = None

        # Ensure scheme_code is int64 and set as index
        df["scheme_code"] = df["scheme_code"].astype("int64")
        df = df.set_index("scheme_code")

        return df


def _read_csv_or_parquet(path: str) -> pd.DataFrame:
    """Read a file as CSV or Parquet based on extension."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    elif suffix == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}', expected .csv or .parquet"
        )


class CPILoader:
    """Loads CPI (Consumer Price Index) data from CSV or Parquet.

    Expected columns: date (month-end), cpi_index (float).
    Returns DataFrame indexed by date.
    """

    _REQUIRED_COLUMNS = {"date", "cpi_index"}

    def load(self, path: str | None, inflation_adjusted: bool) -> pd.DataFrame:
        """Load CPI data.

        Args:
            path: Path to CPI data file (CSV or Parquet).
            inflation_adjusted: Whether inflation adjustment is requested.

        Returns:
            DataFrame indexed by date with column cpi_index (float64).

        Raises:
            FileNotFoundError: If inflation_adjusted=True and path is None
                or file doesn't exist.
            ValueError: If required columns are missing.
        """
        if path is None or path == "":
            if inflation_adjusted:
                raise FileNotFoundError(
                    "CPI data file required when inflation_adjusted=True, "
                    "but no path was provided"
                )
            return pd.DataFrame(
                columns=["cpi_index"],
                index=pd.DatetimeIndex([], name="date"),
            )

        df = _read_csv_or_parquet(path)

        missing = self._REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"CPI data missing required columns: {sorted(missing)}"
            )

        # Ensure date is timezone-naive datetime and set as index
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df["cpi_index"] = df["cpi_index"].astype("float64")
        df = df.set_index("date").sort_index()

        return df[["cpi_index"]]


class RiskFreeLoader:
    """Loads risk-free rate data from CSV or Parquet.

    Expected columns: date, and either rf_return_monthly or rf_rate_annualized.
    If rf_rate_annualized is provided, converts to monthly:
        rf_monthly = (1 + rf_annual)^(1/12) - 1
    Returns DataFrame indexed by date with column rf_return_monthly.
    """

    def load(self, path: str | None) -> pd.DataFrame:
        """Load risk-free rate data.

        Args:
            path: Path to risk-free rate data file (CSV or Parquet).

        Returns:
            DataFrame indexed by date with column rf_return_monthly (float64).
            Returns zero-filled series with a warning if path is None
            or file doesn't exist.
        """
        if path is None or path == "":
            warnings.warn(
                "No risk-free rate file provided; using zero risk-free rate",
                UserWarning,
                stacklevel=2,
            )
            return pd.DataFrame(
                columns=["rf_return_monthly"],
                index=pd.DatetimeIndex([], name="date"),
            )

        try:
            df = _read_csv_or_parquet(path)
        except FileNotFoundError:
            warnings.warn(
                f"Risk-free rate file not found: {path}; "
                "using zero risk-free rate",
                UserWarning,
                stacklevel=2,
            )
            return pd.DataFrame(
                columns=["rf_return_monthly"],
                index=pd.DatetimeIndex([], name="date"),
            )

        if "date" not in df.columns:
            raise ValueError("Risk-free data missing required column: 'date'")

        # Ensure date is timezone-naive datetime and set as index
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df.set_index("date").sort_index()

        if "rf_return_monthly" in df.columns:
            df["rf_return_monthly"] = df["rf_return_monthly"].astype("float64")
            return df[["rf_return_monthly"]]
        elif "rf_rate_annualized" in df.columns:
            annual = df["rf_rate_annualized"].astype("float64")
            df["rf_return_monthly"] = np.power(1.0 + annual, 1.0 / 12.0) - 1.0
            return df[["rf_return_monthly"]]
        else:
            raise ValueError(
                "Risk-free data must contain either 'rf_return_monthly' "
                "or 'rf_rate_annualized' column"
            )
