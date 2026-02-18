"""Typed API client for the PV Backtest FastAPI backend."""

from __future__ import annotations

from typing import Any

import requests


class APIError(Exception):
    """Raised when an API call fails."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class BacktestAPIClient:
    """HTTP client for the PV Backtest FastAPI backend."""

    def __init__(self, base_url: str = "http://localhost:8000") -> None:
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()

    # ------------------------------------------------------------------
    # Scheme search
    # ------------------------------------------------------------------

    def search_schemes(self, query: str, limit: int = 50) -> list[dict[str, Any]] | None:
        """Search schemes via GET /api/v1/schemes/search."""
        try:
            params: dict[str, str | int] = {"q": query, "limit": limit}
            resp = self._session.get(
                f"{self.base_url}/api/v1/schemes/search",
                params=params,
                timeout=10,
            )
            resp.raise_for_status()
            result: list[dict[str, Any]] = resp.json()
            return result
        except requests.ConnectionError:
            return None
        except requests.HTTPError as exc:
            raise APIError(
                f"Scheme search failed: {exc}",
                status_code=exc.response.status_code if exc.response is not None else None,
            ) from exc

    # ------------------------------------------------------------------
    # Backtest lifecycle
    # ------------------------------------------------------------------

    def validate(self, config: dict[str, Any]) -> dict[str, Any] | None:
        """Validate a backtest config via POST /api/v1/backtest/validate."""
        try:
            resp = self._session.post(
                f"{self.base_url}/api/v1/backtest/validate",
                json=config,
                timeout=30,
            )
            resp.raise_for_status()
            result: dict[str, Any] = resp.json()
            return result
        except requests.ConnectionError:
            return None
        except requests.HTTPError as exc:
            raise APIError(
                f"Validation failed: {exc}",
                status_code=exc.response.status_code if exc.response is not None else None,
            ) from exc

    def run_backtest(self, config: dict[str, Any]) -> dict[str, Any] | None:
        """Run a backtest via POST /api/v1/backtest/run."""
        try:
            resp = self._session.post(
                f"{self.base_url}/api/v1/backtest/run",
                json=config,
                timeout=120,
            )
            resp.raise_for_status()
            result: dict[str, Any] = resp.json()
            return result
        except requests.ConnectionError:
            return None
        except requests.HTTPError as exc:
            raise APIError(
                f"Backtest run failed: {exc}",
                status_code=exc.response.status_code if exc.response is not None else None,
            ) from exc

    def get_results(self, run_id: str) -> dict[str, Any] | None:
        """Fetch full results via GET /api/v1/backtest/{run_id}/results."""
        try:
            resp = self._session.get(
                f"{self.base_url}/api/v1/backtest/{run_id}/results",
                timeout=30,
            )
            resp.raise_for_status()
            result: dict[str, Any] = resp.json()
            return result
        except requests.ConnectionError:
            return None
        except requests.HTTPError as exc:
            raise APIError(
                f"Failed to fetch results: {exc}",
                status_code=exc.response.status_code if exc.response is not None else None,
            ) from exc

    def get_chart(self, run_id: str, chart_id: int) -> dict[str, Any] | None:
        """Fetch a single chart via GET /api/v1/backtest/{run_id}/chart/{chart_id}."""
        try:
            resp = self._session.get(
                f"{self.base_url}/api/v1/backtest/{run_id}/chart/{chart_id}",
                timeout=10,
            )
            resp.raise_for_status()
            result: dict[str, Any] = resp.json()
            return result
        except requests.ConnectionError:
            return None
        except requests.HTTPError as exc:
            raise APIError(
                f"Failed to fetch chart {chart_id}: {exc}",
                status_code=exc.response.status_code if exc.response is not None else None,
            ) from exc

    def get_table(self, run_id: str, table_id: int) -> dict[str, Any] | None:
        """Fetch a single table via GET /api/v1/backtest/{run_id}/table/{table_id}."""
        try:
            resp = self._session.get(
                f"{self.base_url}/api/v1/backtest/{run_id}/table/{table_id}",
                timeout=10,
            )
            resp.raise_for_status()
            result: dict[str, Any] = resp.json()
            return result
        except requests.ConnectionError:
            return None
        except requests.HTTPError as exc:
            raise APIError(
                f"Failed to fetch table {table_id}: {exc}",
                status_code=exc.response.status_code if exc.response is not None else None,
            ) from exc

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """Check API health via GET /."""
        try:
            resp = self._session.get(f"{self.base_url}/", timeout=5)
            return resp.ok
        except requests.ConnectionError:
            return False
