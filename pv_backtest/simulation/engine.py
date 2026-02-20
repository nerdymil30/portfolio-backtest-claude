"""Buy-and-hold simulation engine for portfolio backtesting."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from pv_backtest.core.interfaces import RebalanceStrategy
from pv_backtest.core.models import (
    BacktestConfig,
    BenchmarkConfig,
    CashFlowEvent,
    FrequencyConfig,
    PortfolioConfig,
    RebalanceConfig,
    SimulationResult,
    TradeRecord,
)
from pv_backtest.simulation.cash_flows import CashFlowHandler


def _simulate_portfolio(
    portfolio_id: str,
    target_allocations: dict[int, float],
    initial_amount: float,
    prices_2d: np.ndarray,
    scheme_codes: list[int],
    time_axis: pd.DatetimeIndex,
    rebalance_strategy: RebalanceStrategy,
    cash_flow_handler: CashFlowHandler | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[TradeRecord],
    np.ndarray,
]:
    """Simulate a single portfolio over the time axis.

    Args:
        portfolio_id: Identifier for this portfolio.
        target_allocations: Mapping of scheme_code -> allocation percent.
        initial_amount: Starting investment amount.
        prices_2d: 2D array of shape (n_periods, n_schemes) with month-end prices.
        scheme_codes: List of scheme codes matching columns of prices_2d.
        time_axis: DatetimeIndex of month-end dates.
        rebalance_strategy: Strategy determining when to rebalance.
        cash_flow_handler: Optional handler for cash flows.

    Returns:
        Tuple of (values_2d, returns_1d, weights_2d, holdings_2d, trades, flow_amounts).
        values_2d: shape (n_periods, n_schemes) — per-scheme values
        returns_1d: shape (n_periods,) — portfolio returns (first period = 0)
        weights_2d: shape (n_periods, n_schemes) — per-scheme weights
        holdings_2d: shape (n_periods, n_schemes) — per-scheme share counts
        trades: list of TradeRecord for initial allocation + rebalancing + flows
        flow_amounts: shape (n_periods,) — net cash flow amount per period
    """
    n_periods = len(time_axis)
    n_schemes = len(scheme_codes)

    # Build target weight vector aligned to scheme_codes order
    target_weights = np.array(
        [target_allocations.get(sc, 0.0) / 100.0 for sc in scheme_codes],
        dtype=np.float64,
    )

    # Output arrays
    holdings_2d = np.zeros((n_periods, n_schemes), dtype=np.float64)
    values_2d = np.zeros((n_periods, n_schemes), dtype=np.float64)
    weights_2d = np.zeros((n_periods, n_schemes), dtype=np.float64)
    returns_1d = np.zeros(n_periods, dtype=np.float64)
    flow_amounts = np.zeros(n_periods, dtype=np.float64)
    trades: list[TradeRecord] = []

    # Initial allocation at first period prices
    initial_prices = prices_2d[0]
    initial_values = target_weights * initial_amount
    initial_holdings = np.where(
        initial_prices > 0, initial_values / initial_prices, 0.0
    )

    holdings_2d[0] = initial_holdings
    values_2d[0] = initial_holdings * initial_prices
    total_value_0 = values_2d[0].sum()
    weights_2d[0] = (
        values_2d[0] / total_value_0 if total_value_0 > 0 else target_weights
    )
    returns_1d[0] = 0.0

    # Record initial allocation trades
    trade_date = time_axis[0].date()
    for i, sc in enumerate(scheme_codes):
        if initial_holdings[i] > 0:
            trades.append(
                TradeRecord(
                    date=trade_date,
                    portfolio_id=portfolio_id,
                    scheme_code=sc,
                    action="buy",
                    shares=float(initial_holdings[i]),
                    price=float(initial_prices[i]),
                    notional=float(initial_values[i]),
                    cost=0.0,
                )
            )

    # Step through remaining periods
    for t in range(1, n_periods):
        current_prices = prices_2d[t]

        # Carry forward holdings (buy-and-hold)
        holdings_2d[t] = holdings_2d[t - 1]

        # Apply cash flows before rebalancing
        if cash_flow_handler is not None:
            flows = cash_flow_handler.get_flows_at(t)
            for flow in flows:
                if flow.portfolio_id == portfolio_id:
                    new_h, flow_trades = cash_flow_handler.apply_flow(
                        flow, holdings_2d[t], current_prices, target_weights
                    )
                    holdings_2d[t] = new_h
                    trades.extend(flow_trades)
                    flow_amounts[t] += flow.amount

        # For threshold rebalancing, update effective weights before checking
        if hasattr(rebalance_strategy, "update_weights"):
            pre_vals = holdings_2d[t] * current_prices
            pre_tot = pre_vals.sum()
            if pre_tot > 0:
                rebalance_strategy.update_weights(pre_vals / pre_tot)

        # Check for rebalancing
        if rebalance_strategy.should_rebalance(time_axis[t]):
            # Compute pre-rebalance values with current prices
            pre_values = holdings_2d[t] * current_prices
            pre_total = pre_values.sum()

            if pre_total > 0:
                # Target values after rebalance
                target_values = target_weights * pre_total
                new_holdings = np.where(
                    current_prices > 0,
                    target_values / current_prices,
                    0.0,
                )

                # Record rebalance trades
                delta_holdings = new_holdings - holdings_2d[t]
                rebal_date = time_axis[t].date()
                for i, sc in enumerate(scheme_codes):
                    if abs(delta_holdings[i]) > 1e-12:
                        action: Literal["buy", "sell"] = (
                            "buy" if delta_holdings[i] > 0 else "sell"
                        )
                        shares = abs(float(delta_holdings[i]))
                        notional = shares * float(current_prices[i])
                        trades.append(
                            TradeRecord(
                                date=rebal_date,
                                portfolio_id=portfolio_id,
                                scheme_code=sc,
                                action=action,
                                shares=shares,
                                price=float(current_prices[i]),
                                notional=notional,
                                cost=0.0,
                            )
                        )

                holdings_2d[t] = new_holdings

        # Compute values, weights, returns
        values_2d[t] = holdings_2d[t] * current_prices
        total_value_t = values_2d[t].sum()
        total_value_prev = values_2d[t - 1].sum()

        weights_2d[t] = (
            values_2d[t] / total_value_t
            if total_value_t > 0
            else np.zeros(n_schemes)
        )

        # Use TWR when cash flows exist at this period
        if flow_amounts[t] != 0.0:
            adjusted_base = total_value_prev + flow_amounts[t]
            returns_1d[t] = (
                (total_value_t / adjusted_base - 1.0)
                if adjusted_base > 0
                else 0.0
            )
        else:
            returns_1d[t] = (
                (total_value_t / total_value_prev - 1.0)
                if total_value_prev > 0
                else 0.0
            )

    return values_2d, returns_1d, weights_2d, holdings_2d, trades, flow_amounts


class SimulationEngine:
    """Portfolio simulation engine for backtesting.

    Computes portfolio values, returns, and weights over time from
    month-end prices. Supports buy-and-hold and rebalancing strategies.
    """

    def __init__(
        self,
        config: BacktestConfig,
        prices: pd.DataFrame,
        rebalance_strategies: dict[str, RebalanceStrategy],
        freq: FrequencyConfig,
        cpi_data: pd.DataFrame | None = None,
    ) -> None:
        """Initialize SimulationEngine.

        Args:
            config: Backtest configuration with portfolios and benchmark.
            prices: Month-end prices DataFrame with columns:
                    date, scheme_code, nav.
            rebalance_strategies: Mapping of portfolio_id -> RebalanceStrategy.
            freq: Frequency configuration for the time axis.
            cpi_data: Optional CPI DataFrame indexed by date with column
                      cpi_index. Required when config.inflation_adjusted=True.
        """
        self.config = config
        self.freq = freq

        # Build time axis and 2D price matrix
        self._time_axis, self._scheme_codes, self._prices_2d = (
            self._build_price_matrix(prices, config)
        )
        self._rebalance_strategies = rebalance_strategies
        self._cpi_data = cpi_data

    @staticmethod
    def _build_price_matrix(
        prices: pd.DataFrame,
        config: BacktestConfig,
    ) -> tuple[pd.DatetimeIndex, list[int], np.ndarray]:
        """Build 2D price matrix from long-format prices DataFrame.

        Returns (time_axis, scheme_codes, prices_2d) where prices_2d has
        shape (n_periods, n_schemes).
        """
        # Collect all scheme codes needed
        all_codes: set[int] = set()
        for p in config.portfolios:
            all_codes.update(p.target_allocations.keys())
        all_codes.add(config.benchmark.scheme_code)
        scheme_codes = sorted(all_codes)

        # Filter and pivot to wide format
        mask = prices["scheme_code"].isin(scheme_codes)
        filtered = prices.loc[mask].copy()

        pivot = filtered.pivot(
            index="date", columns="scheme_code", values="nav"
        )
        pivot = pivot.sort_index()

        # Filter to config date range
        start = pd.Timestamp(config.start_date)
        end = pd.Timestamp(config.end_date)
        pivot = pivot.loc[
            (pivot.index >= start) & (pivot.index <= end)
        ]

        # Ensure all scheme codes are present as columns
        for sc in scheme_codes:
            if sc not in pivot.columns:
                pivot[sc] = np.nan

        # Reorder columns to match scheme_codes
        pivot = pivot[scheme_codes]

        time_axis = pd.DatetimeIndex(pivot.index)
        prices_2d = pivot.values.astype(np.float64)

        return time_axis, scheme_codes, prices_2d

    def run(self) -> dict[str, SimulationResult]:
        """Run simulation for all portfolios and benchmark.

        Returns dict mapping portfolio_id/benchmark_id to SimulationResult.
        """
        results: dict[str, SimulationResult] = {}

        # Build cash flow handler if there are flows
        cfh: CashFlowHandler | None = None
        if self.config.cash_flows:
            cfh = CashFlowHandler(
                cash_flows=self.config.cash_flows,
                time_axis=self._time_axis,
                scheme_codes=self._scheme_codes,
            )

        # Simulate each portfolio
        for portfolio in self.config.portfolios:
            result = self._simulate_single_portfolio(portfolio, cfh)
            results[portfolio.portfolio_id] = result

        # Simulate benchmark as single-scheme portfolio (no cash flows)
        benchmark_result = self._simulate_benchmark()
        results[f"benchmark_{self.config.benchmark.scheme_code}"] = (
            benchmark_result
        )

        return results

    def _simulate_single_portfolio(
        self,
        portfolio: PortfolioConfig,
        cash_flow_handler: CashFlowHandler | None = None,
    ) -> SimulationResult:
        """Simulate a single portfolio."""
        strategy = self._rebalance_strategies[portfolio.portfolio_id]

        values_2d, returns_1d, weights_2d, holdings_2d, trades, flow_amounts = (
            _simulate_portfolio(
                portfolio_id=portfolio.portfolio_id,
                target_allocations=portfolio.target_allocations,
                initial_amount=self.config.initial_amount,
                prices_2d=self._prices_2d,
                scheme_codes=self._scheme_codes,
                time_axis=self._time_axis,
                rebalance_strategy=strategy,
                cash_flow_handler=cash_flow_handler,
            )
        )

        return self._build_result(
            portfolio.portfolio_id,
            values_2d,
            returns_1d,
            weights_2d,
            holdings_2d,
            trades,
            flow_amounts,
        )

    def _simulate_benchmark(self) -> SimulationResult:
        """Simulate benchmark as a single-scheme 100% allocation portfolio."""
        benchmark_code = self.config.benchmark.scheme_code
        benchmark_id = f"benchmark_{benchmark_code}"

        # Create a no-rebalance strategy for benchmark
        # Benchmark is just buy-and-hold by nature
        from pv_backtest.simulation.rebalancer import NoRebalancer

        no_rebal = NoRebalancer()

        values_2d, returns_1d, weights_2d, holdings_2d, trades, flow_amounts = (
            _simulate_portfolio(
                portfolio_id=benchmark_id,
                target_allocations={benchmark_code: 100.0},
                initial_amount=self.config.initial_amount,
                prices_2d=self._prices_2d,
                scheme_codes=self._scheme_codes,
                time_axis=self._time_axis,
                rebalance_strategy=no_rebal,
            )
        )

        return self._build_result(
            benchmark_id,
            values_2d,
            returns_1d,
            weights_2d,
            holdings_2d,
            trades,
            flow_amounts,
        )

    def _build_result(
        self,
        portfolio_id: str,
        values_2d: np.ndarray,
        returns_1d: np.ndarray,
        weights_2d: np.ndarray,
        holdings_2d: np.ndarray,
        trades: list[TradeRecord],
        flow_amounts: np.ndarray,
    ) -> SimulationResult:
        """Build SimulationResult from numpy arrays."""
        columns = self._scheme_codes

        eom_values = pd.DataFrame(
            values_2d,
            index=self._time_axis,
            columns=columns,
        )
        eom_values.index.name = "date"

        eom_returns = pd.DataFrame(
            {"total": returns_1d},
            index=self._time_axis,
        )
        eom_returns.index.name = "date"

        eom_weights = pd.DataFrame(
            weights_2d,
            index=self._time_axis,
            columns=columns,
        )
        eom_weights.index.name = "date"

        holdings = pd.DataFrame(
            holdings_2d,
            index=self._time_axis,
            columns=columns,
        )
        holdings.index.name = "date"

        # Build flow ledger from flow_amounts
        flow_rows: list[dict[str, object]] = []
        for t in range(len(self._time_axis)):
            if flow_amounts[t] != 0.0:
                # Find the matching cash flow events for deploy_rule
                deploy_rule = "target"
                for cf in self.config.cash_flows:
                    if cf.portfolio_id == portfolio_id:
                        cf_ts = pd.Timestamp(cf.date)
                        diffs = np.abs(
                            (self._time_axis - cf_ts).total_seconds()
                        )
                        idx = int(np.argmin(diffs))
                        if idx == t:
                            deploy_rule = cf.deploy_rule
                            break
                flow_rows.append(
                    {
                        "date": self._time_axis[t],
                        "portfolio_id": portfolio_id,
                        "amount": float(flow_amounts[t]),
                        "deploy_rule": deploy_rule,
                    }
                )

        flow_ledger = pd.DataFrame(
            flow_rows,
            columns=["date", "portfolio_id", "amount", "deploy_rule"],
        )

        # Empty cash ledger (populated by CashLedgerBuilder in US-016)
        cash_ledger = pd.DataFrame(
            columns=[
                "date",
                "portfolio_id",
                "reason",
                "amount",
                "running_balance",
            ]
        )

        # Compute inflation-adjusted (real) values and returns
        real_eom_values: pd.DataFrame | None = None
        real_eom_returns: pd.DataFrame | None = None

        cpi_series = self._build_cpi_series()
        if cpi_series is not None:
            # CPI_base is CPI at first period (start of backtest)
            cpi_base = cpi_series[0]
            # deflator[t] = CPI_base / CPI_t
            deflator = cpi_base / cpi_series  # shape (n_periods,)

            # Real values: real_value_t = nominal_value_t * deflator_t
            real_values_2d = values_2d * deflator[:, np.newaxis]
            real_eom_values = pd.DataFrame(
                real_values_2d,
                index=self._time_axis,
                columns=columns,
            )
            real_eom_values.index.name = "date"

            # Real returns from real value series
            real_total = real_values_2d.sum(axis=1)
            real_returns = np.zeros(len(real_total), dtype=np.float64)
            for t in range(1, len(real_total)):
                # Use TWR when cash flows exist
                if flow_amounts[t] != 0.0:
                    # Deflate the flow amount to real terms
                    real_flow = flow_amounts[t] * deflator[t]
                    adjusted_base = real_total[t - 1] + real_flow
                    real_returns[t] = (
                        (real_total[t] / adjusted_base - 1.0)
                        if adjusted_base > 0
                        else 0.0
                    )
                else:
                    real_returns[t] = (
                        (real_total[t] / real_total[t - 1] - 1.0)
                        if real_total[t - 1] > 0
                        else 0.0
                    )

            real_eom_returns = pd.DataFrame(
                {"total": real_returns},
                index=self._time_axis,
            )
            real_eom_returns.index.name = "date"

        return SimulationResult(
            eom_values=eom_values,
            eom_returns=eom_returns,
            eom_weights=eom_weights,
            holdings=holdings,
            trade_ledger=trades,
            cash_ledger=cash_ledger,
            flow_ledger=flow_ledger,
            real_eom_values=real_eom_values,
            real_eom_returns=real_eom_returns,
        )

    def _build_cpi_series(self) -> np.ndarray | None:
        """Build CPI values aligned to time axis.

        Returns 1D array of CPI values at each month-end, or None if
        inflation adjustment is not enabled.
        """
        if not self.config.inflation_adjusted or self._cpi_data is None:
            return None

        cpi = self._cpi_data.copy()
        if not isinstance(cpi.index, pd.DatetimeIndex):
            cpi.index = pd.DatetimeIndex(cpi.index)

        # Reindex to time axis using nearest-available method (forward fill)
        cpi_aligned = cpi["cpi_index"].reindex(
            self._time_axis, method="ffill"
        )

        result: np.ndarray = np.asarray(cpi_aligned.values, dtype=np.float64)
        return result

    @property
    def time_axis(self) -> pd.DatetimeIndex:
        """Return the time axis used in simulation."""
        return self._time_axis

    @property
    def scheme_codes(self) -> list[int]:
        """Return scheme codes used in simulation."""
        return self._scheme_codes
