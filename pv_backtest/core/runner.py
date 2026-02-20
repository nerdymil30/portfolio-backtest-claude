"""BacktestRunner orchestrator — manages the backtest lifecycle."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pv_backtest.core.interfaces import RebalanceStrategy
from pv_backtest.core.models import (
    BacktestConfig,
    FrequencyConfig,
    RunState,
    SimulationResult,
    ValidationResult,
    validate_run_state_transition,
)
from pv_backtest.ingestion.loaders import (
    CPILoader,
    ParquetMetadataLoader,
    ParquetNAVLoader,
    RiskFreeLoader,
)
from pv_backtest.ingestion.resampler import MonthEndResampler
from pv_backtest.ingestion.validators import InputValidator
from pv_backtest.simulation.engine import SimulationEngine
from pv_backtest.simulation.rebalancer import (
    NoRebalancer,
    PeriodicRebalancer,
    ThresholdRebalancer,
)

logger = logging.getLogger(__name__)


@dataclass
class RunContext:
    """Mutable context for a single backtest run."""

    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    state: RunState = RunState.DRAFT
    error: str | None = None
    validation_result: ValidationResult | None = None
    simulation_results: dict[str, SimulationResult] | None = None
    metadata: pd.DataFrame | None = None
    nav_data: pd.DataFrame | None = None
    monthly_prices: pd.DataFrame | None = None
    cpi_data: pd.DataFrame | None = None
    risk_free_data: pd.DataFrame | None = None

    def transition(self, target: RunState) -> None:
        """Transition to a new state, validating the transition."""
        validate_run_state_transition(self.state, target)
        logger.info(
            "Run %s: %s -> %s", self.run_id, self.state.value, target.value
        )
        self.state = target


class BacktestRunner:
    """Orchestrates the full backtest pipeline.

    Lifecycle: load data -> validate -> simulate -> (metrics/outputs/audit
    are future stories). Each state transition is logged. On failure, state
    is set to FAILED with error message.
    """

    def __init__(self, config: BacktestConfig) -> None:
        self._config = config
        self._freq = FrequencyConfig.monthly()

    def run(self) -> RunContext:
        """Execute the full backtest pipeline.

        Returns a RunContext with state=COMPLETED on success or
        state=FAILED with error message on failure.
        """
        ctx = RunContext()
        logger.info("Run %s: created (draft)", ctx.run_id)

        try:
            # draft -> validating
            ctx.transition(RunState.VALIDATING)
            self._load_data(ctx)
            self._validate(ctx)

            # validating -> running
            ctx.transition(RunState.RUNNING)
            self._simulate(ctx)

            # running -> completed
            ctx.transition(RunState.COMPLETED)

        except Exception as exc:
            ctx.error = str(exc)
            # Transition to FAILED from whatever state we're in
            try:
                ctx.transition(RunState.FAILED)
            except ValueError:
                # Already in a terminal state — force it
                ctx.state = RunState.FAILED
            logger.error("Run %s failed: %s", ctx.run_id, exc)

        return ctx

    def _load_data(self, ctx: RunContext) -> None:
        """Load all input data files."""
        data = self._config.data

        nav_loader = ParquetNAVLoader()
        ctx.nav_data = nav_loader.load(data.nav_history)

        metadata_loader = ParquetMetadataLoader()
        ctx.metadata = metadata_loader.load(data.metadata)

        cpi_loader = CPILoader()
        ctx.cpi_data = cpi_loader.load(
            data.cpi, self._config.inflation_adjusted
        )

        rf_loader = RiskFreeLoader()
        ctx.risk_free_data = rf_loader.load(data.risk_free)

        # Resample to month-end
        resampler = MonthEndResampler()
        ctx.monthly_prices = resampler.resample(ctx.nav_data, self._freq)

    def _validate(self, ctx: RunContext) -> None:
        """Validate inputs. Raises on validation failure."""
        assert ctx.nav_data is not None
        assert ctx.metadata is not None

        validator = InputValidator()
        result = validator.validate(
            self._config,
            ctx.nav_data,
            ctx.metadata,
            cpi_data=ctx.cpi_data,
        )
        ctx.validation_result = result

        if not result.is_valid:
            raise ValueError(
                "Validation failed: " + "; ".join(result.errors)
            )

        if result.warnings:
            for w in result.warnings:
                logger.warning("Run %s validation warning: %s", ctx.run_id, w)

    def _simulate(self, ctx: RunContext) -> None:
        """Run the simulation engine."""
        assert ctx.monthly_prices is not None

        strategies = self._build_rebalance_strategies(ctx)

        engine = SimulationEngine(
            config=self._config,
            prices=ctx.monthly_prices,
            rebalance_strategies=strategies,
            freq=self._freq,
            cpi_data=(
                ctx.cpi_data
                if self._config.inflation_adjusted
                else None
            ),
        )

        ctx.simulation_results = engine.run()

    def _build_rebalance_strategies(
        self, ctx: RunContext
    ) -> dict[str, RebalanceStrategy]:
        """Build rebalance strategy instances from portfolio configs."""
        assert ctx.monthly_prices is not None

        strategies: dict[str, RebalanceStrategy] = {}

        for portfolio in self._config.portfolios:
            rebal = portfolio.rebalance
            if rebal.type == "none":
                strategies[portfolio.portfolio_id] = NoRebalancer()
            elif rebal.type in ("monthly", "quarterly", "annual"):
                strategies[portfolio.portfolio_id] = PeriodicRebalancer(
                    period=rebal.type,  # type: ignore[arg-type]
                )
            elif rebal.type == "threshold":
                if rebal.thresholds is None:
                    raise ValueError(
                        f"Portfolio '{portfolio.portfolio_id}': "
                        "threshold rebalancing requires thresholds config"
                    )
                # Build scheme codes list from price data
                scheme_codes = sorted(
                    set(ctx.monthly_prices["scheme_code"].unique())
                )
                target_weights = np.array(
                    [
                        portfolio.target_allocations.get(sc, 0.0) / 100.0
                        for sc in scheme_codes
                    ],
                    dtype=np.float64,
                )
                strategies[portfolio.portfolio_id] = ThresholdRebalancer(
                    absolute_threshold=rebal.thresholds.absolute,
                    relative_threshold=rebal.thresholds.relative,
                    target_weights=target_weights,
                )

        return strategies
