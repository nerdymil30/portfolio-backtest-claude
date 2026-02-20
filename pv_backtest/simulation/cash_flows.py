"""Cash flow handler for investor contributions and withdrawals."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from pv_backtest.core.models import CashFlowEvent, TradeRecord


class CashFlowHandler:
    """Handles investor contributions and withdrawals during simulation.

    Aligns cash flow dates to nearest month-end on the time axis,
    deploys contributions across schemes using the specified deploy rule,
    and raises cash for withdrawals by selling from schemes.
    """

    def __init__(
        self,
        cash_flows: list[CashFlowEvent],
        time_axis: pd.DatetimeIndex,
        scheme_codes: list[int],
    ) -> None:
        """Initialize CashFlowHandler.

        Args:
            cash_flows: List of cash flow events from config.
            time_axis: Month-end dates from simulation.
            scheme_codes: Ordered scheme codes matching price matrix columns.
        """
        self._time_axis = time_axis
        self._scheme_codes = scheme_codes
        self._aligned_flows = self._align_to_month_end(cash_flows)

    def _align_to_month_end(
        self, cash_flows: list[CashFlowEvent]
    ) -> dict[int, list[CashFlowEvent]]:
        """Align cash flow dates to nearest month-end index on time axis.

        Returns mapping of time_axis index -> list of CashFlowEvents at that date.
        """
        aligned: dict[int, list[CashFlowEvent]] = {}
        for flow in cash_flows:
            flow_ts = pd.Timestamp(flow.date)
            # Find nearest month-end in time_axis
            idx = self._find_nearest_index(flow_ts)
            if idx is not None:
                aligned.setdefault(idx, []).append(flow)
        return aligned

    def _find_nearest_index(self, target: pd.Timestamp) -> int | None:
        """Find the index of the nearest date in time_axis."""
        if len(self._time_axis) == 0:
            return None
        diffs = np.abs((self._time_axis - target).total_seconds())
        idx = int(np.argmin(diffs))
        return idx

    def get_flows_at(self, t: int) -> list[CashFlowEvent]:
        """Get cash flow events aligned to time index t."""
        return self._aligned_flows.get(t, [])

    def apply_flow(
        self,
        flow: CashFlowEvent,
        holdings: np.ndarray,
        prices: np.ndarray,
        target_weights: np.ndarray,
    ) -> tuple[np.ndarray, list[TradeRecord]]:
        """Apply a single cash flow to holdings.

        Args:
            flow: The cash flow event to apply.
            holdings: Current holdings array (shares per scheme).
            prices: Current prices array.
            target_weights: Target allocation weights (fractions summing to 1).

        Returns:
            Tuple of (new_holdings, trades).
        """
        if flow.amount > 0:
            return self._apply_contribution(
                flow, holdings, prices, target_weights
            )
        else:
            return self._apply_withdrawal(
                flow, holdings, prices, target_weights
            )

    def _apply_contribution(
        self,
        flow: CashFlowEvent,
        holdings: np.ndarray,
        prices: np.ndarray,
        target_weights: np.ndarray,
    ) -> tuple[np.ndarray, list[TradeRecord]]:
        """Deploy contribution across schemes per deploy rule."""
        amount = flow.amount
        deploy_weights = self._get_deploy_weights(
            flow.deploy_rule, holdings, prices, target_weights
        )

        deploy_values = deploy_weights * amount
        new_shares = np.where(
            prices > 0, deploy_values / prices, 0.0
        )

        new_holdings = holdings + new_shares
        trades = self._make_trades(
            flow, new_shares, prices, "buy"
        )
        return new_holdings, trades

    def _apply_withdrawal(
        self,
        flow: CashFlowEvent,
        holdings: np.ndarray,
        prices: np.ndarray,
        target_weights: np.ndarray,
    ) -> tuple[np.ndarray, list[TradeRecord]]:
        """Raise cash by selling from schemes per deploy rule (reverse)."""
        amount = abs(flow.amount)
        deploy_weights = self._get_deploy_weights(
            flow.deploy_rule, holdings, prices, target_weights
        )

        sell_values = deploy_weights * amount
        sell_shares = np.where(
            prices > 0, sell_values / prices, 0.0
        )

        # Clamp to available holdings (can't sell more than you own)
        sell_shares = np.minimum(sell_shares, holdings)

        new_holdings = holdings - sell_shares
        trades = self._make_trades(
            flow, sell_shares, prices, "sell"
        )
        return new_holdings, trades

    def _get_deploy_weights(
        self,
        deploy_rule: str,
        holdings: np.ndarray,
        prices: np.ndarray,
        target_weights: np.ndarray,
    ) -> np.ndarray:
        """Compute deployment weights based on deploy rule.

        Args:
            deploy_rule: "target" (by target weights) or "pro_rata" (by effective weights).
            holdings: Current holdings.
            prices: Current prices.
            target_weights: Target allocation fractions.

        Returns:
            Weight array summing to ~1.0.
        """
        if deploy_rule == "target":
            return target_weights

        # pro_rata: use effective (current) weights
        values = holdings * prices
        total = values.sum()
        if total > 0:
            result: np.ndarray = values / total
            return result
        # Fallback to target weights if portfolio is empty
        return target_weights

    def _make_trades(
        self,
        flow: CashFlowEvent,
        shares: np.ndarray,
        prices: np.ndarray,
        action_type: str,
    ) -> list[TradeRecord]:
        """Create trade records for cash flow deployment."""
        trades: list[TradeRecord] = []
        trade_date = pd.Timestamp(flow.date).date()
        action: Literal["buy", "sell"] = (
            "buy" if action_type == "buy" else "sell"
        )

        for i, sc in enumerate(self._scheme_codes):
            if shares[i] > 1e-12:
                notional = float(shares[i]) * float(prices[i])
                trades.append(
                    TradeRecord(
                        date=trade_date,
                        portfolio_id=flow.portfolio_id,
                        scheme_code=sc,
                        action=action,
                        shares=float(shares[i]),
                        price=float(prices[i]),
                        notional=notional,
                        cost=0.0,
                    )
                )
        return trades

    @staticmethod
    def compute_twr(
        values: np.ndarray,
        flow_amounts: np.ndarray,
    ) -> np.ndarray:
        """Compute time-weighted returns with cash flows using sub-period linking.

        TWR at period t = ((V_t) / (V_{t-1} + CF_t)) - 1
        where CF_t is the net cash flow applied at period t (before valuation).

        Args:
            values: Array of portfolio total values at each period end.
            flow_amounts: Array of net cash flow amounts at each period (0 if none).

        Returns:
            Array of TWR returns (first period = 0).
        """
        n = len(values)
        returns = np.zeros(n, dtype=np.float64)

        for t in range(1, n):
            adjusted_base = values[t - 1] + flow_amounts[t]
            if adjusted_base > 0:
                returns[t] = values[t] / adjusted_base - 1.0
            else:
                returns[t] = 0.0

        return returns
