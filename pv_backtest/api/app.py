"""FastAPI application for the PV Backtest engine."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, HTTPException

from pv_backtest.api.dependencies import (
    AppSettings,
    get_freq,
    get_metadata,
    get_monthly_prices,
    get_nav_data,
    get_results_store,
    get_risk_free_data,
    get_settings,
    get_validator,
)
from pv_backtest.audit.bundle import AuditBundleWriter
from pv_backtest.audit.manifest import ManifestGenerator
from pv_backtest.core.models import (
    BacktestConfig,
    FrequencyConfig,
    SimulationResult,
    ValidationResult,
)
from pv_backtest.core.runner import BacktestRunner, RunContext
from pv_backtest.ingestion.validators import InputValidator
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

logger = logging.getLogger(__name__)

app = FastAPI(
    title="PV Backtest Engine",
    description="Portfolio backtesting engine API",
    version="0.1.0",
)

router = APIRouter(prefix="/api/v1")

_executor = ThreadPoolExecutor(max_workers=2)


def _safe_total(result: SimulationResult) -> pd.Series:
    """Sum only active columns (initial value > 0), ffill NaN gaps."""
    initial = result.eom_values.iloc[0]
    active_cols = initial[initial > 0].index.tolist()
    if not active_cols:
        return result.eom_values.sum(axis=1)
    filled = result.eom_values[active_cols].ffill()
    total: pd.Series = filled.sum(axis=1)
    return total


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
    rf_returns: pd.Series,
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


def _get_rf_series(ctx: RunContext) -> pd.Series:
    """Extract risk-free monthly return series from RunContext."""
    if ctx.risk_free_data is not None and not ctx.risk_free_data.empty:
        rf_df: pd.DataFrame = ctx.risk_free_data
        if "rf_return_monthly" in rf_df.columns:
            return rf_df["rf_return_monthly"]
    return pd.Series(dtype=np.float64)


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
        total_values = _safe_total(result)
        metrics[pid] = {
            "start_balance": float(total_values.iloc[0]),
            "end_balance": float(total_values.iloc[-1]),
            "num_periods": len(total_values),
        }
    bench_key = f"benchmark_{config.benchmark.scheme_code}"
    bench_result = simulation_results.get(bench_key)
    if bench_result is not None:
        bench_values = _safe_total(bench_result)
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


def _run_full_pipeline_sync(config: BacktestConfig) -> dict[str, Any]:
    """Run the full backtest pipeline synchronously.

    Includes: validate -> simulate -> metrics -> charts -> tables -> audit.
    Returns a dict with all results for storage.
    """
    freq = FrequencyConfig.monthly()

    # 1. Run backtest (load, validate, simulate)
    runner = BacktestRunner(config)
    ctx = runner.run()

    if ctx.state.value == "failed":
        return {"context": ctx, "failed": True}

    assert ctx.simulation_results is not None
    assert ctx.metadata is not None
    assert ctx.monthly_prices is not None

    sim_results = ctx.simulation_results
    metadata_df = ctx.metadata

    # 2. Extract risk-free series
    rf_returns = _get_rf_series(ctx)

    # 3. Build all 22 charts
    charts = _build_all_charts(config, sim_results, metadata_df, freq)

    # 4. Build all 22 tables
    tables = _build_all_tables(config, sim_results, metadata_df, freq, rf_returns)

    # 5. Compute metrics for audit
    portfolio_metrics = _build_portfolio_metrics(config, sim_results)
    asset_metrics = _build_asset_metrics(config, sim_results)

    # Attribution DataFrames for audit
    p1_result = sim_results[config.portfolios[0].portfolio_id]
    attr_return_df = return_attribution_dollars(p1_result.eom_values)
    attr_risk_series = risk_attribution_percent(
        p1_result.eom_weights, p1_result.eom_values
    )
    attr_risk_df = pd.DataFrame({"risk_pct": attr_risk_series})

    # 6. Write audit bundle to temp directory
    input_hashes = AuditBundleWriter.compute_input_hashes(config)
    audit_writer = AuditBundleWriter(tempfile.mkdtemp(), ctx.run_id)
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

    # 7. Generate manifest
    manifest_gen = ManifestGenerator(ctx.run_id)
    manifest = manifest_gen.generate_manifest(
        config=config,
        validation_result=ctx.validation_result,
        warnings=ctx.validation_result.warnings if ctx.validation_result else [],
    )

    return {
        "context": ctx,
        "failed": False,
        "config": config,
        "simulation_results": sim_results,
        "metadata": metadata_df,
        "monthly_prices": ctx.monthly_prices,
        "risk_free_data": ctx.risk_free_data,
        "charts": charts,
        "tables": tables,
        "portfolio_metrics": portfolio_metrics,
        "asset_metrics": asset_metrics,
        "manifest": manifest,
        "audit_dir": str(audit_writer.run_dir),
    }


@router.post("/backtest/run")
async def run_backtest(
    config: BacktestConfig,
    results_store: dict[str, dict[str, Any]] = Depends(get_results_store),
) -> dict[str, Any]:
    """Execute a full backtest run.

    Runs the full pipeline: validate -> simulate -> metrics -> outputs -> audit.
    Returns {run_id, status, summary} on success.
    Returns 400 on validation failure, 500 on runtime error.
    """
    loop = asyncio.get_event_loop()
    pipeline_result = await loop.run_in_executor(
        _executor, _run_full_pipeline_sync, config
    )

    ctx: RunContext = pipeline_result["context"]

    if pipeline_result.get("failed", False):
        if ctx.validation_result and not ctx.validation_result.is_valid:
            raise HTTPException(
                status_code=400,
                detail={
                    "errors": ctx.validation_result.errors,
                    "warnings": ctx.validation_result.warnings,
                },
            )
        raise HTTPException(status_code=500, detail=ctx.error or "Unknown error")

    # Store full results in memory
    results_store[ctx.run_id] = {
        "config": config,
        "context": ctx,
        "simulation_results": pipeline_result["simulation_results"],
        "metadata": pipeline_result["metadata"],
        "monthly_prices": pipeline_result["monthly_prices"],
        "risk_free_data": pipeline_result["risk_free_data"],
        "charts": pipeline_result["charts"],
        "tables": pipeline_result["tables"],
        "portfolio_metrics": pipeline_result["portfolio_metrics"],
        "asset_metrics": pipeline_result["asset_metrics"],
        "manifest": pipeline_result["manifest"],
        "audit_dir": pipeline_result["audit_dir"],
    }

    summary: dict[str, Any] = {
        "run_id": ctx.run_id,
        "status": "completed",
        "summary": {
            "portfolios": [p.name for p in config.portfolios],
            "benchmark": config.benchmark.name,
            "start_date": str(config.start_date),
            "end_date": str(config.end_date),
        },
    }
    return summary


@router.post("/backtest/validate")
async def validate_config(
    config: BacktestConfig,
    validator: InputValidator = Depends(get_validator),
    nav_data: Any = Depends(get_nav_data),
    metadata: Any = Depends(get_metadata),
) -> dict[str, Any]:
    """Validate a backtest config without running simulation."""
    result: ValidationResult = validator.validate(
        config, nav_data, metadata
    )
    return {
        "is_valid": result.is_valid,
        "errors": result.errors,
        "warnings": result.warnings,
    }


@router.get("/backtest/{run_id}/results")
async def get_results(
    run_id: str,
    results_store: dict[str, dict[str, Any]] = Depends(get_results_store),
) -> dict[str, Any]:
    """Retrieve full results for a completed run.

    Returns {charts, tables, metrics, summary} with all objects JSON-serializable.
    """
    if run_id not in results_store:
        raise HTTPException(status_code=404, detail="Run not found")

    stored = results_store[run_id]
    config: BacktestConfig = stored["config"]
    charts: list[ChartOutput] = stored["charts"]
    tables: list[TableOutput] = stored["tables"]

    response: dict[str, Any] = {
        "run_id": run_id,
        "status": "completed",
        "charts": [c.model_dump() for c in charts],
        "tables": [t.model_dump() for t in tables],
        "metrics": stored["portfolio_metrics"],
        "summary": {
            "portfolios": [p.name for p in config.portfolios],
            "benchmark": config.benchmark.name,
            "start_date": str(config.start_date),
            "end_date": str(config.end_date),
        },
    }
    return response


@router.get("/backtest/{run_id}/chart/{chart_id}")
async def get_chart(
    run_id: str,
    chart_id: int,
    results_store: dict[str, dict[str, Any]] = Depends(get_results_store),
) -> dict[str, Any]:
    """Retrieve a specific chart by ID (1-22).

    Returns the Highcharts JSON configuration for the requested chart.
    """
    if run_id not in results_store:
        raise HTTPException(status_code=404, detail="Run not found")
    if chart_id < 1 or chart_id > 22:
        raise HTTPException(
            status_code=400, detail="chart_id must be between 1 and 22"
        )

    charts: list[ChartOutput] = results_store[run_id]["charts"]
    chart = charts[chart_id - 1]
    return chart.model_dump()


@router.get("/backtest/{run_id}/table/{table_id}")
async def get_table(
    run_id: str,
    table_id: int,
    results_store: dict[str, dict[str, Any]] = Depends(get_results_store),
) -> dict[str, Any]:
    """Retrieve a specific table by ID (1-22)."""
    if run_id not in results_store:
        raise HTTPException(status_code=404, detail="Run not found")
    if table_id < 1 or table_id > 22:
        raise HTTPException(
            status_code=400, detail="table_id must be between 1 and 22"
        )

    tables: list[TableOutput] = results_store[run_id]["tables"]
    table = tables[table_id - 1]
    return table.model_dump()


@router.get("/backtest/{run_id}/audit")
async def get_audit(
    run_id: str,
    results_store: dict[str, dict[str, Any]] = Depends(get_results_store),
) -> dict[str, Any]:
    """Retrieve audit manifest for a completed run.

    Returns manifest JSON, canonical series shapes, and event log row counts.
    """
    if run_id not in results_store:
        raise HTTPException(status_code=404, detail="Run not found")

    stored = results_store[run_id]
    manifest: dict[str, Any] = stored["manifest"]
    sim_results: dict[str, SimulationResult] = stored["simulation_results"]

    # Build canonical series shapes
    series_shapes: dict[str, dict[str, int]] = {}
    for key, result in sorted(sim_results.items()):
        series_shapes[key] = {
            "eom_values": result.eom_values.shape[0],
            "eom_values_cols": result.eom_values.shape[1],
            "eom_returns": result.eom_returns.shape[0],
            "eom_returns_cols": result.eom_returns.shape[1],
            "eom_weights": result.eom_weights.shape[0],
            "eom_weights_cols": result.eom_weights.shape[1],
        }

    # Build event log row counts
    event_log_counts: dict[str, int] = {}
    total_trades = 0
    total_flows = len(stored["config"].cash_flows)
    for key, result in sorted(sim_results.items()):
        total_trades += len(result.trade_ledger)
    event_log_counts["trades"] = total_trades
    event_log_counts["cash_flows"] = total_flows

    # Count rebalance events (dates with both buys and sells)
    rebalance_count = 0
    for key, result in sorted(sim_results.items()):
        if not result.trade_ledger:
            continue
        from collections import defaultdict
        date_actions: dict[tuple[str, str], set[str]] = defaultdict(set)
        for trade in result.trade_ledger:
            date_key = (str(trade.date), trade.portfolio_id)
            date_actions[date_key].add(trade.action)
        rebalance_count += sum(
            1 for actions in date_actions.values() if len(actions) > 1
        )
    event_log_counts["rebalances"] = rebalance_count

    return {
        "run_id": run_id,
        "manifest": manifest,
        "series_shapes": series_shapes,
        "event_log_counts": event_log_counts,
    }


@router.get("/schemes/search")
async def search_schemes(
    q: str = "",
    limit: int = 50,
    offset: int = 0,
    metadata: Any = Depends(get_metadata),
) -> list[dict[str, Any]]:
    """Search mutual fund schemes by name or code."""
    import pandas as pd

    df: pd.DataFrame = metadata

    if q:
        # Try exact scheme_code match first
        try:
            code = int(q)
            mask = df.index == code
            if mask.any():
                filtered = df.loc[mask]
            else:
                # Fall back to name search
                filtered = df[
                    df["scheme_name"].str.contains(q, case=False, na=False)
                ]
        except ValueError:
            # Not a number — search by name
            filtered = df[
                df["scheme_name"].str.contains(q, case=False, na=False)
            ]
    else:
        filtered = df

    # Apply pagination
    page = filtered.iloc[offset : offset + limit]

    results: list[dict[str, Any]] = []
    for scheme_code, row in page.iterrows():
        results.append(
            {
                "scheme_code": int(str(scheme_code)),
                "scheme_name": str(row["scheme_name"]),
                "fund_house": str(row["fund_house"]),
                "scheme_category": str(row["scheme_category"]),
            }
        )

    return results


app.include_router(router)
