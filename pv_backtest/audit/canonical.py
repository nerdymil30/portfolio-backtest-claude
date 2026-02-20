"""Canonical series exporter.

Exports canonical time series to parquet files via pyarrow for
deterministic, reproducible serialization. The exported values match
exactly what is used to compute charts and tables.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from pv_backtest.core.models import BacktestConfig, SimulationResult

logger = logging.getLogger(__name__)


class CanonicalSeriesExporter:
    """Exports canonical time series to parquet files.

    Produces five deterministic parquet files:
      - eom_prices.parquet: end-of-month NAV prices (wide format)
      - eom_asset_returns.parquet: per-scheme monthly returns
      - eom_portfolio_values.parquet: total portfolio value per period
      - eom_portfolio_returns.parquet: total portfolio return per period
      - eom_portfolio_weights.parquet: per-scheme weights per portfolio
    """

    def export(
        self,
        output_dir: str | Path,
        config: BacktestConfig,
        simulation_results: dict[str, SimulationResult],
        monthly_prices: pd.DataFrame,
    ) -> dict[str, Path]:
        """Export all canonical series to the given directory.

        Args:
            output_dir: Directory to write parquet files into.
            config: The backtest configuration.
            simulation_results: Simulation results keyed by portfolio_id
                and ``"benchmark_{scheme_code}"``.
            monthly_prices: Long-format month-end prices DataFrame with
                columns ``date``, ``scheme_code``, ``nav``.

        Returns:
            Dictionary mapping filename to written file path.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        written: dict[str, Path] = {}

        prices_df = self._build_eom_prices(monthly_prices)
        written["eom_prices.parquet"] = self._write_parquet(
            out / "eom_prices.parquet", prices_df
        )

        asset_returns_df = self._build_eom_asset_returns(
            config, simulation_results
        )
        written["eom_asset_returns.parquet"] = self._write_parquet(
            out / "eom_asset_returns.parquet", asset_returns_df
        )

        values_df = self._build_eom_portfolio_values(simulation_results)
        written["eom_portfolio_values.parquet"] = self._write_parquet(
            out / "eom_portfolio_values.parquet", values_df
        )

        returns_df = self._build_eom_portfolio_returns(simulation_results)
        written["eom_portfolio_returns.parquet"] = self._write_parquet(
            out / "eom_portfolio_returns.parquet", returns_df
        )

        weights_df = self._build_eom_portfolio_weights(
            config, simulation_results
        )
        written["eom_portfolio_weights.parquet"] = self._write_parquet(
            out / "eom_portfolio_weights.parquet", weights_df
        )

        logger.info(
            "Canonical series exported to %s (%d files)",
            out, len(written),
        )
        return written

    @staticmethod
    def _build_eom_prices(monthly_prices: pd.DataFrame) -> pd.DataFrame:
        """Build wide-format EOM prices from long-format monthly prices."""
        return monthly_prices.pivot(
            index="date", columns="scheme_code", values="nav"
        )

    @staticmethod
    def _build_eom_asset_returns(
        config: BacktestConfig,
        simulation_results: dict[str, SimulationResult],
    ) -> pd.DataFrame:
        """Build per-scheme monthly returns from simulation results.

        Collects scheme-level values from both portfolios and computes
        period-over-period returns. First period return is set to 0.0.
        """
        p1_id = config.portfolios[0].portfolio_id
        p2_id = config.portfolios[1].portfolio_id

        p1_result = simulation_results[p1_id]
        asset_returns = p1_result.eom_values.pct_change()
        asset_returns.iloc[0] = 0.0

        # Add schemes only present in P2
        p2_result = simulation_results[p2_id]
        for col in p2_result.eom_values.columns:
            if col not in asset_returns.columns:
                scheme_rets = p2_result.eom_values[col].pct_change()
                scheme_rets.iloc[0] = 0.0
                asset_returns[col] = scheme_rets

        return asset_returns

    @staticmethod
    def _build_eom_portfolio_values(
        simulation_results: dict[str, SimulationResult],
    ) -> pd.DataFrame:
        """Build total portfolio values for each portfolio + benchmark."""
        values_dict: dict[str, pd.Series[Any]] = {}
        for key, result in simulation_results.items():
            total = result.eom_values.sum(axis=1)
            values_dict[key] = total
        return pd.DataFrame(values_dict)

    @staticmethod
    def _build_eom_portfolio_returns(
        simulation_results: dict[str, SimulationResult],
    ) -> pd.DataFrame:
        """Build total portfolio returns for each portfolio + benchmark."""
        returns_dict: dict[str, pd.Series[Any]] = {}
        for key, result in simulation_results.items():
            returns_dict[key] = result.eom_returns["total"]
        return pd.DataFrame(returns_dict)

    @staticmethod
    def _build_eom_portfolio_weights(
        config: BacktestConfig,
        simulation_results: dict[str, SimulationResult],
    ) -> pd.DataFrame:
        """Build per-scheme weights for each portfolio (prefixed columns)."""
        p1_id = config.portfolios[0].portfolio_id
        p2_id = config.portfolios[1].portfolio_id

        frames: list[pd.DataFrame] = []
        for pid in [p1_id, p2_id]:
            result = simulation_results[pid]
            w = result.eom_weights.copy()
            w.columns = [f"{pid}_{c}" for c in w.columns]
            frames.append(w)
        return pd.concat(frames, axis=1)

    @staticmethod
    def _write_parquet(path: Path, df: pd.DataFrame) -> Path:
        """Write a DataFrame to parquet via pyarrow for deterministic output."""
        table = pa.Table.from_pandas(df)
        pq.write_table(table, str(path))
        return path
