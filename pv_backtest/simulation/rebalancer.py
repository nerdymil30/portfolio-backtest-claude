"""Rebalancing strategies for portfolio simulation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


class NoRebalancer:
    """Buy-and-hold strategy: never rebalances.

    Implements the RebalanceStrategy protocol.
    """

    def should_rebalance(self, date: pd.Timestamp) -> bool:
        """Always returns False — no rebalancing."""
        return False

    def get_schedule(
        self, time_axis: pd.DatetimeIndex
    ) -> list[pd.Timestamp]:
        """Returns empty list — no scheduled rebalances."""
        return []


class PeriodicRebalancer:
    """Periodic rebalancing strategy: monthly, quarterly, or annual.

    Implements the RebalanceStrategy protocol.

    - monthly: rebalance at every month-end
    - quarterly: rebalance at Mar, Jun, Sep, Dec month-ends
    - annual: rebalance at Dec month-end
    """

    QUARTERLY_MONTHS = {3, 6, 9, 12}
    ANNUAL_MONTHS = {12}

    def __init__(
        self,
        period: Literal["monthly", "quarterly", "annual"],
    ) -> None:
        self._period = period

    @property
    def period(self) -> str:
        """Return the rebalancing period."""
        return self._period

    def should_rebalance(self, date: pd.Timestamp) -> bool:
        """Return True if date qualifies for periodic rebalancing.

        Note: The simulation engine skips the first period (initial
        allocation), so this method only checks the period rule.
        """
        if self._period == "monthly":
            return True
        if self._period == "quarterly":
            return date.month in self.QUARTERLY_MONTHS
        if self._period == "annual":
            return date.month in self.ANNUAL_MONTHS
        return False

    def get_schedule(
        self, time_axis: pd.DatetimeIndex
    ) -> list[pd.Timestamp]:
        """Return list of rebalance dates on the month-end time axis.

        Skips the first date (initial allocation, not a rebalance).
        """
        schedule: list[pd.Timestamp] = []

        for i, dt in enumerate(time_axis):
            # Skip first period — that's the initial allocation
            if i == 0:
                continue
            if self.should_rebalance(dt):
                schedule.append(dt)

        return schedule


class ThresholdRebalancer:
    """Threshold-based rebalancing strategy.

    Implements the RebalanceStrategy protocol.

    Triggers rebalance when ANY scheme's effective weight drifts beyond
    configured absolute or relative thresholds from target weights.

    - absolute drift: |effective_weight - target_weight| > threshold (pct pts)
    - relative drift: |effective_weight - target_weight| / target_weight > threshold
    """

    def __init__(
        self,
        absolute_threshold: float,
        relative_threshold: float,
        target_weights: np.ndarray,
    ) -> None:
        """Initialize ThresholdRebalancer.

        Args:
            absolute_threshold: Max absolute drift in decimal (e.g. 0.05 for 5pp).
            relative_threshold: Max relative drift in decimal (e.g. 0.25 for 25%).
            target_weights: Array of target weight fractions aligned to scheme_codes.
        """
        self._absolute_threshold = absolute_threshold
        self._relative_threshold = relative_threshold
        self._target_weights = target_weights
        self._effective_weights: np.ndarray | None = None

    def update_weights(self, effective_weights: np.ndarray) -> None:
        """Update current effective weights (called by engine before should_rebalance)."""
        self._effective_weights = effective_weights

    def should_rebalance(self, date: pd.Timestamp) -> bool:
        """Return True if any scheme exceeds drift thresholds.

        Must call update_weights() before calling this method.
        """
        if self._effective_weights is None:
            return False

        abs_drift = np.abs(self._effective_weights - self._target_weights)

        # Check absolute drift
        if np.any(abs_drift > self._absolute_threshold):
            return True

        # Check relative drift (avoid division by zero for zero-target schemes)
        nonzero_mask = self._target_weights > 1e-12
        if np.any(nonzero_mask):
            rel_drift = np.zeros_like(abs_drift)
            rel_drift[nonzero_mask] = (
                abs_drift[nonzero_mask] / self._target_weights[nonzero_mask]
            )
            if np.any(rel_drift > self._relative_threshold):
                return True

        return False

    def get_schedule(
        self, time_axis: pd.DatetimeIndex
    ) -> list[pd.Timestamp]:
        """Return empty list — threshold rebalancing is event-driven, not scheduled."""
        return []
