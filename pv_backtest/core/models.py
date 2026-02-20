"""Core domain models for the PV Backtest engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Literal

import pandas as pd
from pydantic import BaseModel, field_validator


@dataclass(frozen=True)
class FrequencyConfig:
    """Configuration for time series frequency used across all metrics."""

    frequency: Literal["D", "W-FRI", "ME"]
    periods_per_year: int
    label: str

    @classmethod
    def daily(cls) -> FrequencyConfig:
        """Reserved for future implementation."""
        raise NotImplementedError("Reserved for future implementation")

    @classmethod
    def weekly(cls) -> FrequencyConfig:
        """Reserved for future implementation."""
        raise NotImplementedError("Reserved for future implementation")

    @classmethod
    def monthly(cls) -> FrequencyConfig:
        """Return monthly frequency configuration."""
        return cls("ME", 12, "Monthly")


class RunState(Enum):
    """State machine for backtest run lifecycle."""

    DRAFT = "draft"
    VALIDATING = "validating"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# Allowed state transitions: current_state -> set of valid next states
_RUN_STATE_TRANSITIONS: dict[RunState, set[RunState]] = {
    RunState.DRAFT: {RunState.VALIDATING},
    RunState.VALIDATING: {RunState.RUNNING, RunState.FAILED},
    RunState.RUNNING: {RunState.COMPLETED, RunState.FAILED},
    RunState.COMPLETED: set(),
    RunState.FAILED: set(),
}


def validate_run_state_transition(
    current: RunState, target: RunState
) -> None:
    """Validate that a state transition is allowed.

    Raises:
        ValueError: If the transition is not allowed.
    """
    allowed = _RUN_STATE_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise ValueError(
            f"Invalid state transition: {current.value} -> {target.value}"
        )


# --- Pydantic v2 Domain Models ---


class ThresholdConfig(BaseModel):
    """Threshold configuration for threshold-based rebalancing."""

    absolute: float
    relative: float


class RebalanceConfig(BaseModel):
    """Rebalancing strategy configuration."""

    type: Literal["none", "monthly", "quarterly", "annual", "threshold"]
    thresholds: ThresholdConfig | None = None


class DividendConfig(BaseModel):
    """Dividend handling configuration."""

    reinvest: bool = True


class TransactionCostConfig(BaseModel):
    """Transaction cost configuration in basis points."""

    buy_bps: float = 0.0
    sell_bps: float = 0.0


class PortfolioConfig(BaseModel):
    """Configuration for a single portfolio."""

    portfolio_id: str
    name: str
    target_allocations: dict[int, float]
    rebalance: RebalanceConfig
    dividends: DividendConfig = DividendConfig()
    transaction_costs: TransactionCostConfig | None = None

    @field_validator("target_allocations")
    @classmethod
    def validate_allocations_sum(
        cls, v: dict[int, float]
    ) -> dict[int, float]:
        total = sum(v.values())
        if abs(total - 100.0) > 0.01:
            msg = (
                f"Target allocations must sum to 100%, got {total:.4f}%"
            )
            raise ValueError(msg)
        return v


class BenchmarkConfig(BaseModel):
    """Configuration for the benchmark index."""

    scheme_code: int
    name: str


class DataPathsConfig(BaseModel):
    """Paths to input data files."""

    nav_history: str
    metadata: str
    cpi: str | None = None
    risk_free: str | None = None


class CashFlowEvent(BaseModel):
    """A single cash flow event (contribution or withdrawal)."""

    portfolio_id: str
    date: date
    amount: float
    deploy_rule: Literal["target", "pro_rata"]


class BacktestConfig(BaseModel):
    """Top-level configuration for a backtest run."""

    portfolios: list[PortfolioConfig]
    benchmark: BenchmarkConfig
    initial_amount: float
    start_date: date
    end_date: date
    frequency: Literal["ME"] = "ME"
    inflation_adjusted: bool = False
    cash_flows: list[CashFlowEvent] = []
    data: DataPathsConfig

    @field_validator("portfolios")
    @classmethod
    def validate_exactly_two_portfolios(
        cls, v: list[PortfolioConfig]
    ) -> list[PortfolioConfig]:
        if len(v) != 2:
            msg = f"Exactly 2 portfolios required, got {len(v)}"
            raise ValueError(msg)
        return v


class TradeRecord(BaseModel):
    """Record of a single trade execution."""

    date: date
    portfolio_id: str
    scheme_code: int
    action: Literal["buy", "sell"]
    shares: float
    price: float
    notional: float
    cost: float


class ValidationResult(BaseModel):
    """Result of input validation."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]


class SimulationResult(BaseModel):
    """Result of a portfolio simulation run.

    Contains canonical output DataFrames for values, returns, weights,
    holdings, and ledger records. When inflation_adjusted=True, also
    contains real (inflation-adjusted) values and returns.
    """

    model_config = {"arbitrary_types_allowed": True}

    eom_values: pd.DataFrame
    eom_returns: pd.DataFrame
    eom_weights: pd.DataFrame
    holdings: pd.DataFrame
    trade_ledger: list[TradeRecord]
    cash_ledger: pd.DataFrame
    flow_ledger: pd.DataFrame
    real_eom_values: pd.DataFrame | None = None
    real_eom_returns: pd.DataFrame | None = None
