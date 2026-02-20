"""Audit bundle directory writer.

Writes a complete, traceable record of each backtest run to a directory
structure under run_<id>/.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from pv_backtest.audit.canonical import CanonicalSeriesExporter
from pv_backtest.core.models import BacktestConfig, SimulationResult
from pv_backtest.outputs.schemas import ChartOutput, TableOutput

logger = logging.getLogger(__name__)


class AuditBundleWriter:
    """Writes a full audit bundle for a completed backtest run.

    Creates the directory structure:
        run_<id>/
            inputs/
                portfolio_config.json
                benchmark_config.json
                input_hashes.json
            canonical/
                eom_prices.parquet
                eom_asset_returns.parquet
                eom_portfolio_values.parquet
                eom_portfolio_returns.parquet
                eom_portfolio_weights.parquet
            events/
                cash_flows.csv
                trades.csv
                rebalances.csv
            metrics/
                portfolio_metrics.json
                asset_metrics.json
                attribution_return.csv
                attribution_risk.csv
            outputs/
                charts/
                    chart01.json .. chart22.json
                tables/
                    table01.json .. table22.json
    """

    def __init__(self, base_dir: str | Path, run_id: str) -> None:
        self._base_dir = Path(base_dir)
        self._run_id = run_id
        self._run_dir = self._base_dir / f"run_{run_id}"

    @property
    def run_dir(self) -> Path:
        """Return the root directory for this run's audit bundle."""
        return self._run_dir

    def write(
        self,
        config: BacktestConfig,
        simulation_results: dict[str, SimulationResult],
        charts: list[ChartOutput],
        tables: list[TableOutput],
        portfolio_metrics: dict[str, Any],
        asset_metrics: dict[str, Any],
        attribution_return_df: pd.DataFrame,
        attribution_risk_df: pd.DataFrame,
        input_hashes: dict[str, str],
        monthly_prices: pd.DataFrame,
    ) -> Path:
        """Write the full audit bundle to disk.

        Returns the path to the run directory.
        """
        self._create_directories()
        self._write_inputs(config, input_hashes)
        self._write_canonical(config, simulation_results, monthly_prices)
        self._write_events(config, simulation_results)
        self._write_metrics(
            portfolio_metrics, asset_metrics,
            attribution_return_df, attribution_risk_df,
        )
        self._write_charts(charts)
        self._write_tables(tables)

        logger.info("Audit bundle written to %s", self._run_dir)
        return self._run_dir

    def _create_directories(self) -> None:
        """Create the full directory structure."""
        dirs = [
            self._run_dir / "inputs",
            self._run_dir / "canonical",
            self._run_dir / "events",
            self._run_dir / "metrics",
            self._run_dir / "outputs" / "charts",
            self._run_dir / "outputs" / "tables",
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _write_inputs(
        self, config: BacktestConfig, input_hashes: dict[str, str]
    ) -> None:
        """Write input configuration and hashes."""
        inputs_dir = self._run_dir / "inputs"

        # Portfolio configs — one JSON with both portfolios
        portfolio_configs = [
            json.loads(p.model_dump_json()) for p in config.portfolios
        ]
        self._write_json(
            inputs_dir / "portfolio_config.json", portfolio_configs
        )

        # Benchmark config
        benchmark_data = json.loads(config.benchmark.model_dump_json())
        self._write_json(
            inputs_dir / "benchmark_config.json", benchmark_data
        )

        # Input hashes
        self._write_json(inputs_dir / "input_hashes.json", input_hashes)

    def _write_canonical(
        self,
        config: BacktestConfig,
        simulation_results: dict[str, SimulationResult],
        monthly_prices: pd.DataFrame,
    ) -> None:
        """Write canonical time series as parquet files via CanonicalSeriesExporter."""
        canonical_dir = self._run_dir / "canonical"
        exporter = CanonicalSeriesExporter()
        exporter.export(canonical_dir, config, simulation_results, monthly_prices)

    def _write_events(
        self,
        config: BacktestConfig,
        simulation_results: dict[str, SimulationResult],
    ) -> None:
        """Write event CSVs: trades, cash flows, rebalances."""
        events_dir = self._run_dir / "events"

        # Collect all trades across portfolios
        all_trades: list[dict[str, Any]] = []
        rebalance_trades: list[dict[str, Any]] = []
        for key, result in sorted(simulation_results.items()):
            for trade in result.trade_ledger:
                trade_dict = json.loads(trade.model_dump_json())
                all_trades.append(trade_dict)

        trades_df = pd.DataFrame(all_trades) if all_trades else pd.DataFrame(
            columns=["date", "portfolio_id", "scheme_code", "action",
                     "shares", "price", "notional", "cost"]
        )
        trades_df.to_csv(events_dir / "trades.csv", index=False)

        # Cash flows from config
        flow_rows: list[dict[str, Any]] = []
        for cf in config.cash_flows:
            flow_rows.append(json.loads(cf.model_dump_json()))
        flows_df = pd.DataFrame(flow_rows) if flow_rows else pd.DataFrame(
            columns=["portfolio_id", "date", "amount", "deploy_rule"]
        )
        flows_df.to_csv(events_dir / "cash_flows.csv", index=False)

        # Rebalances: extract rebalance events from trade ledger
        # A rebalance event is a set of trades at a given date that aren't
        # initial allocation (t=0) and aren't flow-related
        # We identify rebalance dates as dates with both buys and sells
        # (initial allocation is all buys, flows are either all buys or all sells)
        if all_trades:
            tdf = trades_df.copy()
            # Group by date + portfolio_id, check for mixed actions
            grouped = tdf.groupby(["date", "portfolio_id"])["action"].nunique()
            rebalance_keys = grouped[grouped > 1].index.tolist()
            for date_val, pid in rebalance_keys:
                mask = (tdf["date"] == date_val) & (tdf["portfolio_id"] == pid)
                subset = tdf[mask]
                rebalance_trades.append({
                    "date": date_val,
                    "portfolio_id": pid,
                    "num_trades": len(subset),
                    "total_notional": float(subset["notional"].sum()),
                    "total_cost": float(subset["cost"].sum()),
                })

        rebal_df = pd.DataFrame(rebalance_trades) if rebalance_trades else pd.DataFrame(
            columns=["date", "portfolio_id", "num_trades",
                     "total_notional", "total_cost"]
        )
        rebal_df.to_csv(events_dir / "rebalances.csv", index=False)

    def _write_metrics(
        self,
        portfolio_metrics: dict[str, Any],
        asset_metrics: dict[str, Any],
        attribution_return_df: pd.DataFrame,
        attribution_risk_df: pd.DataFrame,
    ) -> None:
        """Write metric JSONs and attribution CSVs."""
        metrics_dir = self._run_dir / "metrics"

        self._write_json(
            metrics_dir / "portfolio_metrics.json", portfolio_metrics
        )
        self._write_json(
            metrics_dir / "asset_metrics.json", asset_metrics
        )
        attribution_return_df.to_csv(
            metrics_dir / "attribution_return.csv", index=True
        )
        attribution_risk_df.to_csv(
            metrics_dir / "attribution_risk.csv", index=True
        )

    def _write_charts(self, charts: list[ChartOutput]) -> None:
        """Write chart JSON files."""
        charts_dir = self._run_dir / "outputs" / "charts"
        for chart in charts:
            chart_id: int = chart._chart_id
            filename = f"chart{chart_id:02d}.json"
            data = json.loads(chart.model_dump_json())
            self._write_json(charts_dir / filename, data)

    def _write_tables(self, tables: list[TableOutput]) -> None:
        """Write table JSON files."""
        tables_dir = self._run_dir / "outputs" / "tables"
        for table in tables:
            table_id: int = table._table_id
            filename = f"table{table_id:02d}.json"
            data = json.loads(table.model_dump_json())
            self._write_json(tables_dir / filename, data)

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        """Write JSON with sorted keys for determinism."""
        content = json.dumps(data, sort_keys=True, indent=2, default=str)
        path.write_text(content + "\n", encoding="utf-8")

    @staticmethod
    def compute_input_hashes(config: BacktestConfig) -> dict[str, str]:
        """Compute SHA-256 hashes of all input files.

        Returns:
            Dictionary mapping file description to hex hash string.
        """
        hashes: dict[str, str] = {}
        paths = {
            "nav_history": config.data.nav_history,
            "metadata": config.data.metadata,
        }
        if config.data.cpi:
            paths["cpi"] = config.data.cpi
        if config.data.risk_free:
            paths["risk_free"] = config.data.risk_free

        for name, filepath in sorted(paths.items()):
            h = hashlib.sha256()
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            hashes[name] = h.hexdigest()

        return hashes
