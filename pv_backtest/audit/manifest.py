"""Manifest generator for audit bundles.

Generates a self-describing manifest.json for each backtest run,
recording run metadata, versions, config summary, and validation results.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pv_backtest
from pv_backtest.core.models import BacktestConfig, ValidationResult


def _get_package_version(package: str) -> str:
    """Get installed version of a package, or 'unknown' if not found."""
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:
        return "unknown"


_TRACKED_PACKAGES = [
    "pandas",
    "numpy",
    "pyarrow",
    "pydantic",
    "scipy",
    "fastapi",
    "uvicorn",
    "click",
]


class ManifestGenerator:
    """Generates manifest.json and input_hashes.json for a backtest run.

    The manifest is a self-describing record of the run environment,
    configuration summary, and validation results.
    """

    def __init__(self, run_id: str) -> None:
        self._run_id = run_id

    def generate_manifest(
        self,
        config: BacktestConfig,
        validation_result: ValidationResult | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate the manifest dictionary.

        Args:
            config: The backtest configuration used for this run.
            validation_result: Optional validation result to include.
            warnings: Optional list of warning messages.

        Returns:
            Dictionary suitable for JSON serialization as manifest.json.
        """
        now = datetime.now(timezone.utc)

        config_summary = self._build_config_summary(config)
        package_versions = {
            pkg: _get_package_version(pkg) for pkg in _TRACKED_PACKAGES
        }

        validation_data: dict[str, Any] | None = None
        if validation_result is not None:
            validation_data = {
                "is_valid": validation_result.is_valid,
                "errors": validation_result.errors,
                "warnings": validation_result.warnings,
            }

        manifest: dict[str, Any] = {
            "config_summary": config_summary,
            "created_at": now.isoformat(),
            "engine_version": pv_backtest.__version__,
            "package_versions": package_versions,
            "python_version": platform.python_version(),
            "run_id": self._run_id,
            "validation_results": validation_data,
            "warnings": warnings or [],
        }
        return manifest

    def write_manifest(
        self,
        run_dir: str | Path,
        config: BacktestConfig,
        validation_result: ValidationResult | None = None,
        warnings: list[str] | None = None,
    ) -> Path:
        """Generate and write manifest.json to the run directory.

        Args:
            run_dir: Path to the run directory.
            config: The backtest configuration used for this run.
            validation_result: Optional validation result to include.
            warnings: Optional list of warning messages.

        Returns:
            Path to the written manifest.json file.
        """
        manifest = self.generate_manifest(config, validation_result, warnings)
        path = Path(run_dir) / "manifest.json"
        content = json.dumps(manifest, sort_keys=True, indent=2, default=str)
        path.write_text(content + "\n", encoding="utf-8")
        return path

    @staticmethod
    def compute_input_hashes(config: BacktestConfig) -> dict[str, str]:
        """Compute SHA-256 hashes of all input files.

        Returns:
            Dictionary mapping file description to hex hash string.
        """
        hashes: dict[str, str] = {}
        paths: dict[str, str] = {
            "metadata": config.data.metadata,
            "nav_history": config.data.nav_history,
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

    @staticmethod
    def write_input_hashes(
        run_dir: str | Path,
        input_hashes: dict[str, str],
    ) -> Path:
        """Write input_hashes.json to the run directory.

        Args:
            run_dir: Path to the run directory.
            input_hashes: Dictionary of file description -> SHA-256 hex hash.

        Returns:
            Path to the written input_hashes.json file.
        """
        path = Path(run_dir) / "input_hashes.json"
        content = json.dumps(input_hashes, sort_keys=True, indent=2)
        path.write_text(content + "\n", encoding="utf-8")
        return path

    @staticmethod
    def _build_config_summary(config: BacktestConfig) -> dict[str, Any]:
        """Build a summary of the backtest configuration."""
        portfolios_summary: list[dict[str, Any]] = []
        for p in config.portfolios:
            portfolios_summary.append({
                "name": p.name,
                "num_schemes": len(p.target_allocations),
                "portfolio_id": p.portfolio_id,
                "rebalance_type": p.rebalance.type,
            })

        return {
            "benchmark_code": config.benchmark.scheme_code,
            "benchmark_name": config.benchmark.name,
            "end_date": config.end_date.isoformat(),
            "frequency": config.frequency,
            "inflation_adjusted": config.inflation_adjusted,
            "initial_amount": config.initial_amount,
            "num_cash_flows": len(config.cash_flows),
            "portfolios": portfolios_summary,
            "start_date": config.start_date.isoformat(),
        }
