"""CLI entry point for pv_backtest."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd
import yaml

from pv_backtest.audit.bundle import AuditBundleWriter
from pv_backtest.audit.manifest import ManifestGenerator
from pv_backtest.core.models import (
    BacktestConfig,
    FrequencyConfig,
    SimulationResult,
)
from pv_backtest.core.runner import BacktestRunner, RunContext
from pv_backtest.metrics.attribution import (
    return_attribution_dollars,
    risk_attribution_percent,
)
from pv_backtest.outputs.chart_builder import (
    build_chart_01,
    build_chart_02,
    build_chart_03,
    build_chart_04,
    build_chart_05,
    build_chart_06,
    build_chart_07,
    build_chart_08,
    build_chart_09,
    build_chart_10,
    build_chart_11,
    build_chart_12,
    build_chart_13,
    build_chart_14,
    build_chart_15,
    build_chart_16,
    build_chart_17,
    build_chart_18,
    build_chart_19,
    build_chart_20,
    build_chart_21,
    build_chart_22,
)
from pv_backtest.outputs.schemas import ChartOutput, TableOutput
from pv_backtest.outputs.table_builder import (
    build_table_01,
    build_table_02,
    build_table_03,
    build_table_04,
    build_table_05,
    build_table_06,
    build_table_07,
    build_table_08,
    build_table_09,
    build_table_10,
    build_table_11,
    build_table_12,
    build_table_13,
    build_table_14,
    build_table_15,
    build_table_16,
    build_table_17,
    build_table_18,
    build_table_19,
    build_table_20,
    build_table_21,
    build_table_22,
)


def _load_config(config_path: str) -> BacktestConfig:
    """Load and parse a YAML or JSON config file."""
    path = Path(config_path)
    if not path.exists():
        raise click.BadParameter(f"Config file not found: {config_path}")

    raw = path.read_text(encoding="utf-8")
    ext = path.suffix.lower()
    if ext in (".yaml", ".yml"):
        data = yaml.safe_load(raw)
    elif ext == ".json":
        data = json.loads(raw)
    else:
        raise click.BadParameter(
            f"Unsupported config format '{ext}'. Use .yaml, .yml, or .json"
        )

    return BacktestConfig.model_validate(data)


def _get_rf_series(ctx: RunContext) -> "pd.Series[float]":
    """Extract risk-free monthly return series from RunContext."""
    if ctx.risk_free_data is not None and not ctx.risk_free_data.empty:
        rf_df: pd.DataFrame = ctx.risk_free_data
        if "rf_return_monthly" in rf_df.columns:
            return rf_df["rf_return_monthly"]
    return pd.Series(dtype=np.float64)


def _build_all_charts(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
    freq: FrequencyConfig,
) -> list[ChartOutput]:
    """Build all 22 charts."""
    return [
        build_chart_01(config, metadata_df),
        build_chart_02(config, metadata_df),
        build_chart_03(config, simulation_results),
        build_chart_04(config, simulation_results),
        build_chart_05(),
        build_chart_06(),
        build_chart_07(),
        build_chart_08(),
        build_chart_09(),
        build_chart_10(),
        build_chart_11(),
        build_chart_12(),
        build_chart_13(config, simulation_results),
        build_chart_14(config, simulation_results, metadata_df),
        build_chart_15(config, simulation_results, freq),
        build_chart_16(config, simulation_results, freq),
        build_chart_17(config, simulation_results),
        build_chart_18(config, simulation_results),
        build_chart_19(config, simulation_results),
        build_chart_20(config, simulation_results, metadata_df),
        build_chart_21(config, simulation_results, freq),
        build_chart_22(config, simulation_results, freq),
    ]


def _build_all_tables(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
    metadata_df: pd.DataFrame,
    freq: FrequencyConfig,
    rf_returns: "pd.Series[float]",
) -> list[TableOutput]:
    """Build all 22 tables."""
    return [
        build_table_01(config, metadata_df),
        build_table_02(config, metadata_df),
        build_table_03(config, simulation_results, freq, rf_returns),
        build_table_04(config, simulation_results, freq),
        build_table_05(config, simulation_results, metadata_df),
        build_table_06(config, simulation_results, metadata_df),
        build_table_07(config, simulation_results, metadata_df, freq),
        build_table_08(config, simulation_results),
        build_table_09(config, simulation_results),
        build_table_10(config, simulation_results, freq, rf_returns),
        build_table_11(config, simulation_results, metadata_df, freq),
        build_table_12(config, simulation_results, metadata_df),
        build_table_13(config, simulation_results),
        build_table_14(config, simulation_results),
        build_table_15(config, simulation_results),
        build_table_16(config, simulation_results),
        build_table_17(config, simulation_results, metadata_df, freq, rf_returns),
        build_table_18(config, simulation_results, metadata_df, freq),
        build_table_19(config, simulation_results, metadata_df),
        build_table_20(config, simulation_results, metadata_df),
        build_table_21(config, simulation_results, metadata_df),
        build_table_22(config, simulation_results, freq),
    ]


def _build_portfolio_metrics(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> dict[str, Any]:
    """Build summary portfolio metrics dict for audit bundle."""
    metrics: dict[str, Any] = {}
    for portfolio in config.portfolios:
        pid = portfolio.portfolio_id
        result = simulation_results.get(pid)
        if result is None:
            continue
        total_values = result.eom_values.sum(axis=1)
        metrics[pid] = {
            "start_balance": float(total_values.iloc[0]),
            "end_balance": float(total_values.iloc[-1]),
            "num_periods": len(total_values),
        }
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    bench_result = simulation_results.get(bench_key)
    if bench_result is not None:
        bench_values = bench_result.eom_values.sum(axis=1)
        metrics[bench_key] = {
            "start_balance": float(bench_values.iloc[0]),
            "end_balance": float(bench_values.iloc[-1]),
            "num_periods": len(bench_values),
        }
    return metrics


def _build_asset_metrics(
    config: BacktestConfig,
    simulation_results: dict[str, SimulationResult],
) -> dict[str, Any]:
    """Build per-scheme asset metrics dict for audit bundle."""
    metrics: dict[str, Any] = {}
    for portfolio in config.portfolios:
        pid = portfolio.portfolio_id
        result = simulation_results.get(pid)
        if result is None:
            continue
        for sc in portfolio.target_allocations:
            if str(sc) in metrics:
                continue
            if sc in result.eom_values.columns:
                vals = result.eom_values[sc]
                metrics[str(sc)] = {
                    "start_value": float(vals.iloc[0]),
                    "end_value": float(vals.iloc[-1]),
                }
    return metrics


@click.group()
def cli() -> None:
    """PV Replica Backtest Engine CLI."""


@cli.command()
@click.option(
    "--config",
    "config_path",
    required=True,
    help="Path to YAML or JSON config file.",
)
@click.option(
    "--output-dir",
    required=True,
    help="Directory to write output bundle.",
)
def run(config_path: str, output_dir: str) -> None:
    """Run a full backtest from a config file."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    # 1. Load config
    click.echo("Loading config...", err=True)
    try:
        config = _load_config(config_path)
    except Exception as exc:
        click.echo(f"Error loading config: {exc}", err=True)
        sys.exit(1)

    freq = FrequencyConfig.monthly()

    # 2. Run backtest (load, validate, simulate)
    click.echo("Running backtest...", err=True)
    runner = BacktestRunner(config)
    ctx = runner.run()

    if ctx.state.value == "failed":
        if ctx.validation_result and not ctx.validation_result.is_valid:
            click.echo("Validation failed:", err=True)
            for err in ctx.validation_result.errors:
                click.echo(f"  - {err}", err=True)
            sys.exit(1)
        click.echo(f"Runtime error: {ctx.error}", err=True)
        sys.exit(2)

    assert ctx.simulation_results is not None
    assert ctx.metadata is not None
    assert ctx.monthly_prices is not None

    sim_results = ctx.simulation_results
    metadata_df = ctx.metadata

    # 3. Extract risk-free series
    rf_returns = _get_rf_series(ctx)

    # 4. Build all 22 charts
    click.echo("Building charts...", err=True)
    charts = _build_all_charts(config, sim_results, metadata_df, freq)

    # 5. Build all 22 tables
    click.echo("Building tables...", err=True)
    tables = _build_all_tables(config, sim_results, metadata_df, freq, rf_returns)

    # 6. Compute metrics for audit
    portfolio_metrics = _build_portfolio_metrics(config, sim_results)
    asset_metrics = _build_asset_metrics(config, sim_results)

    # Attribution DataFrames for audit
    p1_result = sim_results[config.portfolios[0].portfolio_id]
    attr_return_df = return_attribution_dollars(p1_result.eom_values)
    attr_risk_series = risk_attribution_percent(
        p1_result.eom_weights, p1_result.eom_values
    )
    attr_risk_df = pd.DataFrame({"risk_pct": attr_risk_series})

    # 7. Write audit bundle
    click.echo("Writing output bundle...", err=True)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    input_hashes = AuditBundleWriter.compute_input_hashes(config)
    audit_writer = AuditBundleWriter(str(out_path), ctx.run_id)
    audit_writer.write(
        config=config,
        simulation_results=sim_results,
        charts=charts,
        tables=tables,
        portfolio_metrics=portfolio_metrics,
        asset_metrics=asset_metrics,
        attribution_return_df=attr_return_df,
        attribution_risk_df=attr_risk_df,
        input_hashes=input_hashes,
        monthly_prices=ctx.monthly_prices,
    )

    # 8. Generate manifest
    manifest_gen = ManifestGenerator(ctx.run_id)
    manifest = manifest_gen.generate_manifest(
        config=config,
        validation_result=ctx.validation_result,
        warnings=ctx.validation_result.warnings if ctx.validation_result else [],
    )
    manifest_path = audit_writer.run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    # 9. Print summary to stdout
    summary = {
        "run_id": ctx.run_id,
        "status": "completed",
        "output_dir": str(audit_writer.run_dir),
        "portfolios": [p.name for p in config.portfolios],
        "benchmark": config.benchmark.name,
        "start_date": str(config.start_date),
        "end_date": str(config.end_date),
        "charts": len(charts),
        "tables": len(tables),
    }
    click.echo(json.dumps(summary, indent=2))


@cli.command()
@click.option(
    "--config",
    "config_path",
    required=True,
    help="Path to YAML or JSON config file.",
)
def validate(config_path: str) -> None:
    """Validate a config file without running the backtest."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    # 1. Load config
    try:
        config = _load_config(config_path)
    except Exception as exc:
        click.echo(f"Error loading config: {exc}", err=True)
        sys.exit(1)

    # 2. Load data for validation
    click.echo("Loading data for validation...", err=True)
    from pv_backtest.ingestion.loaders import (
        CPILoader,
        ParquetMetadataLoader,
        ParquetNAVLoader,
    )
    from pv_backtest.ingestion.validators import InputValidator

    try:
        nav_loader = ParquetNAVLoader()
        nav_data = nav_loader.load(config.data.nav_history)

        metadata_loader = ParquetMetadataLoader()
        metadata = metadata_loader.load(config.data.metadata)

        cpi_data = None
        if config.inflation_adjusted and config.data.cpi:
            cpi_loader = CPILoader()
            cpi_data = cpi_loader.load(config.data.cpi, config.inflation_adjusted)
    except Exception as exc:
        click.echo(f"Error loading data: {exc}", err=True)
        sys.exit(1)

    # 3. Validate
    validator = InputValidator()
    result = validator.validate(config, nav_data, metadata, cpi_data=cpi_data)

    # 4. Output results
    output = {
        "is_valid": result.is_valid,
        "errors": result.errors,
        "warnings": result.warnings,
    }
    click.echo(json.dumps(output, indent=2))

    if not result.is_valid:
        sys.exit(1)


if __name__ == "__main__":
    cli()
