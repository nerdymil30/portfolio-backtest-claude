"""Input data validator for backtest configuration and data."""

from __future__ import annotations

import pandas as pd

from pv_backtest.core.models import BacktestConfig, ValidationResult


_OPTIONAL_METADATA_COLUMNS = [
    "sec_yield",
    "ttm_yield",
    "expense_ratio_net",
    "expense_ratio_gross",
    "pe_ratio",
    "duration_years",
]


class InputValidator:
    """Validates backtest configuration and input data.

    Implements the DataValidator protocol defined in core/interfaces.py.
    """

    def validate(
        self,
        config: BacktestConfig,
        nav_data: pd.DataFrame,
        metadata: pd.DataFrame,
        cpi_data: pd.DataFrame | None = None,
    ) -> ValidationResult:
        """Validate inputs and return a ValidationResult.

        Args:
            config: The backtest configuration.
            nav_data: Daily NAV data with columns: date, scheme_code, nav.
            metadata: Metadata DataFrame indexed by scheme_code.
            cpi_data: Optional CPI DataFrame indexed by date with cpi_index.

        Returns:
            ValidationResult with is_valid, errors, and warnings.
        """
        errors: list[str] = []
        warnings: list[str] = []

        # Validate exactly 2 portfolios
        if len(config.portfolios) != 2:
            errors.append(
                f"Exactly 2 portfolios required, got {len(config.portfolios)}"
            )

        # Collect all referenced scheme codes
        portfolio_scheme_codes: set[int] = set()
        for portfolio in config.portfolios:
            portfolio_scheme_codes.update(portfolio.target_allocations.keys())
        benchmark_code = config.benchmark.scheme_code
        all_scheme_codes = portfolio_scheme_codes | {benchmark_code}

        # Available scheme codes from data
        nav_scheme_codes = set(nav_data["scheme_code"].unique())
        metadata_scheme_codes = set(metadata.index)

        # Validate portfolio scheme codes exist in nav_history
        for portfolio in config.portfolios:
            for code in portfolio.target_allocations:
                if code not in nav_scheme_codes:
                    errors.append(
                        f"Portfolio '{portfolio.portfolio_id}': scheme_code "
                        f"{code} not found in NAV history"
                    )
                if code not in metadata_scheme_codes:
                    errors.append(
                        f"Portfolio '{portfolio.portfolio_id}': scheme_code "
                        f"{code} not found in metadata"
                    )

        # Validate benchmark scheme code
        if benchmark_code not in nav_scheme_codes:
            errors.append(
                f"Benchmark scheme_code {benchmark_code} not found in NAV history"
            )
        if benchmark_code not in metadata_scheme_codes:
            errors.append(
                f"Benchmark scheme_code {benchmark_code} not found in metadata"
            )

        # Validate target allocations sum to 100%
        for portfolio in config.portfolios:
            total = sum(portfolio.target_allocations.values())
            if abs(total - 100.0) > 0.01:
                errors.append(
                    f"Portfolio '{portfolio.portfolio_id}': target allocations "
                    f"sum to {total:.4f}%, expected 100%"
                )

        # Validate NAV data covers requested date range for all schemes
        start = pd.Timestamp(config.start_date)
        end = pd.Timestamp(config.end_date)

        for code in sorted(all_scheme_codes):
            if code not in nav_scheme_codes:
                continue  # Already reported as missing above
            scheme_nav = nav_data.loc[nav_data["scheme_code"] == code, "date"]
            scheme_start = scheme_nav.min()
            scheme_end = scheme_nav.max()
            if scheme_start > start:
                errors.append(
                    f"Scheme {code}: NAV data starts at {scheme_start.date()}, "
                    f"but backtest requires {config.start_date}"
                )
            if scheme_end < end:
                errors.append(
                    f"Scheme {code}: NAV data ends at {scheme_end.date()}, "
                    f"but backtest requires {config.end_date}"
                )

        # Validate CPI data covers date range if inflation_adjusted=True
        if config.inflation_adjusted:
            if config.data.cpi is None or config.data.cpi == "":
                errors.append(
                    "inflation_adjusted=True but no CPI data path provided"
                )
            elif cpi_data is not None and not cpi_data.empty:
                cpi_start = cpi_data.index.min()
                cpi_end = cpi_data.index.max()
                if cpi_start > start:
                    errors.append(
                        f"CPI data starts at {cpi_start.date()}, "
                        f"but backtest requires {config.start_date}"
                    )
                if cpi_end < end:
                    errors.append(
                        f"CPI data ends at {cpi_end.date()}, "
                        f"but backtest requires {config.end_date}"
                    )

        # Validate cash flow dates fall within backtest window
        for cf in config.cash_flows:
            cf_date = pd.Timestamp(cf.date)
            if cf_date < start or cf_date > end:
                errors.append(
                    f"Cash flow on {cf.date} for portfolio "
                    f"'{cf.portfolio_id}' is outside the backtest window "
                    f"[{config.start_date}, {config.end_date}]"
                )

        # Non-fatal warnings for missing optional metadata columns
        for col in _OPTIONAL_METADATA_COLUMNS:
            if col not in metadata.columns:
                warnings.append(
                    f"Optional metadata column '{col}' not present"
                )

        is_valid = len(errors) == 0
        return ValidationResult(
            is_valid=is_valid, errors=errors, warnings=warnings
        )
