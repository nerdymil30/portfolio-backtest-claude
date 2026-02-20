"""Ledger generators for recording and auditing simulation trades, cash, and flows."""

from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd

from pv_backtest.core.models import (
    CashFlowEvent,
    PortfolioConfig,
    TradeRecord,
    TransactionCostConfig,
)


class TradeLedgerBuilder:
    """Builds a sorted, auditable trade ledger from simulation trades.

    Collects trades from initial allocation, rebalancing, and cash flow
    deployment. Optionally applies transaction costs based on portfolio config.
    """

    def __init__(
        self,
        portfolio_configs: dict[str, PortfolioConfig],
    ) -> None:
        """Initialize TradeLedgerBuilder.

        Args:
            portfolio_configs: Mapping of portfolio_id -> PortfolioConfig,
                used to look up transaction_costs per portfolio.
        """
        self._portfolio_configs = portfolio_configs

    def build(
        self,
        trades: list[TradeRecord],
    ) -> list[TradeRecord]:
        """Build the final trade ledger with optional transaction costs.

        Applies transaction costs (if configured) to each trade's notional
        amount. Returns a new list of TradeRecord sorted by date,
        portfolio_id, scheme_code.

        Args:
            trades: Raw trade records from simulation engine.

        Returns:
            Sorted list of TradeRecord with costs applied.
        """
        result: list[TradeRecord] = []
        for trade in trades:
            cost = self._compute_cost(trade)
            if cost != trade.cost:
                result.append(
                    TradeRecord(
                        date=trade.date,
                        portfolio_id=trade.portfolio_id,
                        scheme_code=trade.scheme_code,
                        action=trade.action,
                        shares=trade.shares,
                        price=trade.price,
                        notional=trade.notional,
                        cost=cost,
                    )
                )
            else:
                result.append(trade)

        # Sort by date, portfolio_id, scheme_code
        result.sort(
            key=lambda t: (t.date, t.portfolio_id, t.scheme_code)
        )
        return result

    def _compute_cost(self, trade: TradeRecord) -> float:
        """Compute transaction cost for a trade.

        If the portfolio has transaction_costs configured, applies the
        appropriate bps rate to the trade notional. Otherwise returns 0.

        Args:
            trade: The trade record to compute cost for.

        Returns:
            Transaction cost amount.
        """
        config = self._portfolio_configs.get(trade.portfolio_id)
        if config is None or config.transaction_costs is None:
            return 0.0

        tc: TransactionCostConfig = config.transaction_costs
        if trade.action == "buy":
            bps = tc.buy_bps
        else:
            bps = tc.sell_bps

        return trade.notional * bps / 10_000.0


class CashLedgerBuilder:
    """Builds a cash ledger recording all cash balance changes.

    Records entries for initial allocation, rebalancing, cash flows,
    and transaction costs with a running balance that reconciles all
    inflows and outflows.
    """

    def build(
        self,
        portfolio_id: str,
        initial_amount: float,
        trades: list[TradeRecord],
        cash_flows: list[CashFlowEvent],
    ) -> pd.DataFrame:
        """Build the cash ledger for a single portfolio.

        The cash ledger tracks the cash account:
        - initial: investor deposits initial_amount (+)
        - initial: initial share purchases use cash (-)
        - rebalance: net trade notional from rebalancing (~0 net)
        - flow: investor contribution (+) or withdrawal (-)
        - flow: deployment trades for flows (-)
        - transaction_cost: costs deducted (-)

        Running balance reconciles all inflows/outflows (should end ~0).

        Args:
            portfolio_id: The portfolio to build ledger for.
            initial_amount: Starting investment amount.
            trades: Trade records (with costs applied) for this portfolio.
            cash_flows: Cash flow events for this portfolio.

        Returns:
            DataFrame sorted by date with columns:
            date, portfolio_id, reason, amount, running_balance.
        """
        rows: list[dict[str, object]] = []

        portfolio_trades = [
            t for t in trades if t.portfolio_id == portfolio_id
        ]
        portfolio_flows = [
            cf for cf in cash_flows if cf.portfolio_id == portfolio_id
        ]

        if not portfolio_trades and not portfolio_flows and initial_amount == 0.0:
            return self._empty_df()

        # Determine initial allocation date (first trade date)
        trade_dates = sorted({t.date for t in portfolio_trades})
        initial_date = trade_dates[0] if trade_dates else None

        # Build set of cash flow dates for this portfolio
        flow_dates: set[date] = {cf.date for cf in portfolio_flows}

        # Record initial deposit
        if initial_date is not None:
            rows.append(
                self._row(initial_date, portfolio_id, "initial", initial_amount)
            )

        # Record cash flow events (deposits/withdrawals)
        for cf in portfolio_flows:
            rows.append(
                self._row(cf.date, portfolio_id, "flow", cf.amount)
            )

        # Process trades grouped by date — these are cash outflows/inflows
        for trade_date in trade_dates:
            date_trades = [
                t for t in portfolio_trades if t.date == trade_date
            ]

            # Classify reason
            is_initial = trade_date == initial_date
            is_flow = trade_date in flow_dates

            if is_initial:
                reason: str = "initial"
            elif is_flow:
                reason = "flow"
            else:
                reason = "rebalance"

            # Net trade amount: buys consume cash (-), sells generate cash (+)
            net_trade_amount = 0.0
            total_cost = 0.0
            for t in date_trades:
                if t.action == "buy":
                    net_trade_amount -= t.notional
                else:
                    net_trade_amount += t.notional
                total_cost += t.cost

            rows.append(
                self._row(trade_date, portfolio_id, reason, net_trade_amount)
            )

            # Record transaction costs separately if nonzero
            if total_cost > 0.0:
                rows.append(
                    self._row(
                        trade_date,
                        portfolio_id,
                        "transaction_cost",
                        -total_cost,
                    )
                )

        # Sort by date (stable sort preserves insertion order within same date)
        rows.sort(key=lambda r: r["date"])  # type: ignore[arg-type, return-value]

        # Compute running balance
        balance = 0.0
        for row in rows:
            balance += float(row["amount"])  # type: ignore[arg-type]
            row["running_balance"] = balance

        return pd.DataFrame(
            rows,
            columns=[
                "date",
                "portfolio_id",
                "reason",
                "amount",
                "running_balance",
            ],
        )

    @staticmethod
    def _row(
        d: date,
        portfolio_id: str,
        reason: str,
        amount: float,
    ) -> dict[str, object]:
        return {
            "date": d,
            "portfolio_id": portfolio_id,
            "reason": reason,
            "amount": amount,
            "running_balance": 0.0,
        }

    @staticmethod
    def _empty_df() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "date",
                "portfolio_id",
                "reason",
                "amount",
                "running_balance",
            ]
        )


class FlowLedgerBuilder:
    """Builds a flow ledger recording investor cash flow deployments.

    Records each cash flow event with its deploy rule and per-scheme
    deployment amounts. Per-scheme amounts sum to the flow amount.
    """

    def build(
        self,
        portfolio_id: str,
        cash_flows: list[CashFlowEvent],
        trades: list[TradeRecord],
        scheme_codes: list[int],
    ) -> pd.DataFrame:
        """Build the flow ledger for a single portfolio.

        Args:
            portfolio_id: The portfolio to build ledger for.
            cash_flows: Cash flow events for this portfolio.
            trades: All trade records (used to find per-scheme deployment).
            scheme_codes: Ordered scheme codes for column alignment.

        Returns:
            DataFrame sorted by date with columns:
            date, portfolio_id, amount, deploy_rule, and one column
            per scheme_code showing deployment amounts.
        """
        portfolio_flows = [
            cf for cf in cash_flows if cf.portfolio_id == portfolio_id
        ]

        if not portfolio_flows:
            return self._empty_df(scheme_codes)

        rows: list[dict[str, object]] = []
        for flow in portfolio_flows:
            row: dict[str, object] = {
                "date": flow.date,
                "portfolio_id": portfolio_id,
                "amount": flow.amount,
                "deploy_rule": flow.deploy_rule,
            }

            # Find trades from this flow deployment (same date, same portfolio)
            flow_trades = [
                t
                for t in trades
                if t.portfolio_id == portfolio_id and t.date == flow.date
            ]

            # Per-scheme amounts from trades
            for sc in scheme_codes:
                scheme_notional = 0.0
                for t in flow_trades:
                    if t.scheme_code == sc:
                        if t.action == "buy":
                            scheme_notional += t.notional
                        else:
                            scheme_notional -= t.notional
                row[f"scheme_{sc}"] = scheme_notional

            rows.append(row)

        # Sort by date
        rows.sort(key=lambda r: r["date"])  # type: ignore[arg-type, return-value]

        columns = [
            "date",
            "portfolio_id",
            "amount",
            "deploy_rule",
        ] + [f"scheme_{sc}" for sc in scheme_codes]

        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def _empty_df(scheme_codes: list[int]) -> pd.DataFrame:
        columns = [
            "date",
            "portfolio_id",
            "amount",
            "deploy_rule",
        ] + [f"scheme_{sc}" for sc in scheme_codes]
        return pd.DataFrame(columns=columns)
